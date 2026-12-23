# Architecture

Study Assistant Hub is a static vanilla-JS single-page app plus one **FastAPI** application. In production Vercel's CDN
serves the SPA and one Python function (`api/index.py`) serves `/api/*`. Locally, `run.py` serves both from one process.

```
Browser (SPA, frontend/)
   |-- /, /assets/*  -> Vercel CDN (local dev: FastAPI)
   `-- /api/*        -> FastAPI (backend/main.py)
                          |-- LLM chain: Anthropic -> Groq x2 -> Gemini x2   (backend/llm/llm_chain.py)
                          |-- Gemini embeddings + NumPy/BM25 index           (backend/rag/vector_store.py)
                          |-- MongoDB Atlas: history, uploads, user indexes  (backend/storage/db.py, optional)
                          |-- Upstash Redis: shared cache                    (backend/storage/cache.py, optional)
                          `-- Clerk JWKS: session verification               (backend/core/auth.py, optional)
```

A local run needs one Gemini key: it covers embeddings and the last steps of the LLM chain. MongoDB, Redis and Clerk are
optional locally; on Vercel, Clerk and `SESSION_SECRET` are required (see DEPLOYMENT.md).

---

## 1. Configuration

`backend/core/config.py` loads the root `.env` (local only), reads the main settings and validates them at startup
(`validate_config()`). A local server refuses to start when something required is missing. A few modules read their own
tuning knobs (for example `AGENTIC_RAG_*` and `UPLOAD_MAX_*`). The model ids of the LLM chain are fixed in
`backend/llm/llm_chain.py`. The SPA gets its public settings from `GET /api/config`.

See the [Config reference](#config-reference) at the bottom.

---

## 2. Startup

- **Vercel**: importing `backend.main` starts short-lived background threads (`backend/core/prewarm.py`) that connect to
  MongoDB, load the bundled indexes and fetch Clerk's signing keys while the app is still importing.
- **Local**: the same prewarm runs, then the FastAPI lifespan validates the configuration and logs a startup banner.
- There is no long-running background work. Cleanup of expired guests is a daily Vercel Cron call to
  `/api/cron/janitor`.

`/api/health` is a liveness check without database or LLM calls; `/api/health/deep` also checks MongoDB and the
configuration.

---

## 3. Two content pipelines

There are two distinct ways content reaches the LLM. Don't confuse them.

### 3a. Chat → **RAG pipeline** (`backend/rag/*`, orchestrated by `backend/rag/agentic_rag.py`)

Chat answers a *specific question* from the notes. The default path is retrieval-first: **no LLM
call happens before the answer streams** unless retrieval is weak.

```
plan (no LLM) ─▶ hybrid retrieve (dense+BM25 RRF, pool 24) ─▶ rerank ─▶ MMR + per-PDF balance
   ─▶ neighbour merge ─▶ confidence ─┬─(strong)──────────────────────────────▶ generate (cited)
                                     └─(weak, <0.2)─▶ 1 LLM rephrase + re-retrieve ─▶ generate
generate ─┬─ model asks <search>…</search> (≤ AGENTIC_RAG_HOPS, deadline-bounded) ─▶ fuse ─▶ generate
          └─ verify citations (no LLM) ─▶ done.sources / done.citations
```

- **Query understanding** (`backend/rag/query.py`): follow-ups ("Why is it needed?") are condensed with
  the topic of the previous user question; explicit file names ("in Lec-2") become a reranking hint.
- **Retrieval** (`backend/rag/retrieve.py`): per query, the subject index's hybrid search (embedding RRF
  plus BM25) with a candidate pool larger than the final k; a keyword-only pass
  runs only when no query got an embedding; fused by weighted RRF. Rerank = fused rank + keyword coverage + dense cosine + position prior.
  MMR drops near-duplicates, the balance step keeps a strongly-matching second PDF, and the best
  chunks are merged with their adjacent chunks from the same file/page range.
- **Confidence** = best keyword coverage (blended with dense cosine when embeddings are present).
  Below `AGENTIC_RAG_WEAK_CONF` (0.25) the model is told to say "I couldn't find this in your notes"
  and to mark any general-knowledge answer as such.
- **Adaptive pass** (only when confidence < `AGENTIC_RAG_LOW_CONF`, 0.2): one LLM call proposes
  alternative queries and a hypothetical passage (HyDE); results are fused into the first pass.
- **Generation** (`backend/rag/grounding.py`): numbered blocks `[1] Lec-1.pdf p.14-15`; the system
  prompt requires answering only from them and citing inline `[1][2]`.
- **Citation verification** (no LLM): citation numbers that do not exist are stripped. An
  abstention answer has no sources.
- **Failure paths**: embeddings slow or down → BM25-only retrieval (mode `lexical`); every provider
  down → `error` event labelled `Model: none (all providers failed)`; a rephrase step that fails is
  skipped, and generation then reports the dead chain.
- **Cross-subject search** (`subject = "*"`, "All subjects"): one retriever per subject the owner can
  see (bundled + their own), fused like the passages of one subject. Owner isolation is enforced by
  `vector_store` access checks, so a user can never retrieve another user's chunks.

#### Concept graph + agentic planner (`backend/rag/graph.py`, `rag/query.py::decompose`)

Built at INDEX time from the chunks alone (no API call, no LLM): RAKE-style noun phrases + definition /
heading / acronym patterns -> tf-idf-scored **concepts**, PMI-weighted co-occurrence **edges** (same chunk or
adjacent chunks of one file), concept->chunk **membership**, label-propagation **communities** with an
extractive summary each. Stored as `graph.json` beside `chunks.json` (also inside the user-index zip in
Mongo), stamped in the manifest (`graph: {sig, n_concepts, n_edges, n_communities}`) and tied to the exact
chunk texts by a signature: a graph that does not match its chunks (re-index, other blob, old algorithm
version) is ignored and rebuilt in memory, so it can never outlive or leak across the index it describes
(user indexes are only reachable through the owner-checked `vector_store._get_index`). Bundled graphs:
`backend/scripts/build_index.py --graph-only`. Optional LLM labelling, index time only, JSON mode, `sensitive` for
user content: `GRAPH_LLM_RELATIONS=1` (one call per ~20 chunks, max `GRAPH_LLM_MAX_CALLS`=5, edges typed
is-a / part-of / requires / contrasts) and `GRAPH_LLM_SUMMARIES=1` (one call for all community summaries).

Used for: (a) **global questions** ("summarise the whole subject", "main themes"): `global_retrieval` picks
the chunks that jointly cover the central concepts (greedy weighted set cover, formula/exercise chunks
discounted), in reading order, + themes in the prompt; 0 embeddings, 0 LLM, ~2 ms; (b) **related concepts**
(`done.related`, PPR neighbours) for follow-up chips; (c) optionally a **third ranker** (personalised
PageRank / bounded BFS over the concept graph, fused in the same RRF): `GRAPH_RAG_RANK=1`, OFF by default
because it did not help (numbers below). Query-time cost: 0.2 ms bundled, ~0.9 ms at 10k chunks; build 0.3 s
for 135 chunks, ~4 s for 5k, ~10 s for 10k (extraction stops after 20 s).

**Planner** (heuristic, no LLM): compare / contrast / relate ("difference between X and Y", "compare A, B and
C", "X vs Y", "how do X and Y relate") and multi-part questions ("... and how ...", "?" lists) are split into
<= 3 sub-queries. Each part is searched in parallel (`asyncio.gather`, one worker thread per part, inside
the request deadline; speculative by default so latency = max not sum, `AGENTIC_RAG_SPECULATE=0` for lazy);
parts the first pass already covers are dropped (early stop), the rest are fused with the first pass and
`balance_parts` guarantees every part's best passage a place; MMR dedupes across all results. Steps stream as
`rewrite` events. No new LLM call: the existing adaptive LLM expansion (confidence < 0.2) now asks for one
query per part. Hops stay <= `AGENTIC_RAG_HOPS` (2) and only below confidence 0.6. Knobs: `GRAPH_RAG_GLOBAL`,
`GRAPH_RAG_RELATED`, `GRAPH_RAG_RANK`, `GRAPH_RAG_BUILD` (index time), `AGENTIC_RAG_PARTS`,
`AGENTIC_RAG_SUBQUERIES`, `AGENTIC_RAG_SPECULATE`.

**Measured** (`evals/retrieval.py --graph`, `evals/rag.py --pipeline`; 32 new questions in
`evals/datasets/multihop_eval.json`: 6 compare, 18 cross-chunk, 8 global; knobs tuned on the dev half only; the
whole set is small and saturated, differences < ~0.05 are noise):

| retrieval over 135 chunks | hit@1 | MRR | recall@5 | recall@8 |
|---|---|---|---|---|
| dense | 0.875 | 0.938 | 0.820 | 0.863 |
| BM25 | 0.781 | 0.852 | 0.720 | 0.779 |
| hybrid (baseline) | 0.844 | 0.922 | 0.833 | 0.879 |
| hybrid + graph ranker (3rd RRF list) | 0.875 | 0.938 | 0.724 | 0.824 |
| hybrid + global routing (shipped) | 0.938 | 0.969 | 0.909 | 0.948 |

The graph as a RANKER does not help here: hybrid already finds 100 % of the compare / cross-chunk anchors at
k=8 (the bundled subjects are tiny), the graph never won a question at recall@5 and cost ~0.1 recall@5; test
half MRR +0.03 is inside the bootstrap CI (+0.00..+0.05). Single-hop regression: MRR 0.989 -> 0.972 with the
ranker on. What does help is the community view on global questions (8 near-duplicate phrasings of 2
subject-level tasks, so n_eff ~ 2; the global heuristics were adjusted while looking at these two subjects, no
held-out set): topic-group recall@8 0.52 -> 0.79. Whole-pipeline (`retrieve_events`, cached vectors, 300 ms
simulated embedding, no LLM) pre-generation latency: baseline p50 316 / p95 327 ms; parts lazy p95 635 ms
(a second embedding round trip when a part is uncovered); parts speculative p50 341 / p95 401 ms; global
questions 2-3 ms (no embedding). Pipeline recall (final merged blocks): 0.888 -> 0.930 (global 0.65 -> 0.81;
decomposed questions unchanged at 0.975, already saturated). The real gain of the planner is that a comparison
no longer relies on the model emitting `<search>` (one extra LLM round trip, seconds) to find its second half.

**`done` event shape (additive; the frontend keeps reading `sources` as filenames):**

| field | shape |
|---|---|
| `sources` | `["Lec-1.pdf", …]`: distinct files of the cited passages (`[]` when the answer abstains) |
| `citations` | `[{n, source, file, page, text, snippet, score, cited, subject?}]`: one per retrieved passage; `source`/`page`/`text` are the original keys; `page` is 1-based or null |

**Env knobs:** `AGENTIC_RAG_QUERIES` (2), `AGENTIC_RAG_POOL` (24),
`AGENTIC_RAG_FINAL_K` (8), `AGENTIC_RAG_LOW_CONF` (0.2), `AGENTIC_RAG_WEAK_CONF` (0.25),
`AGENTIC_RAG_ADAPTIVE` (on), `AGENTIC_RAG_HOPS` (2), `AGENTIC_RAG_LLM_REWRITE` (off: always run the LLM
query expansion), `AGENTIC_RAG_LLM_RERANK` (off: listwise LLM rerank), `AGENTIC_RAG_MAX_ITERS` (1: the
legacy LLM rewrite/grade loop, kept as an opt-in).

**Evaluation** (one entry point, metrics and limits: [EVALUATION.md](EVALUATION.md)): `evals/rag.py` runs `evals/datasets/rag_eval.json` (37 questions over the bundled
Operating System and Mathematics PDFs, including follow-ups, out-of-scope questions and multi-chunk
questions) through the real chat turn. `--mode fake` checks the plumbing against
`backend/scripts/fake_providers.py`; `--mode live --only-live` makes the real provider calls (22 questions).

### 3b. The other tools: direct document content

Quiz, Flashcards, Mock Exam, Cheat Sheet, Mind Map, Planner, Predictor and Teach-back work on whole documents or a typed
topic, so they do not retrieve passages. Each request extracts the PDF text (`backend/rag/documents.py`) and passes it to the
LLM chain, which trims it only for providers that need a smaller prompt (Groq, `GROQ_MAX_INPUT_TOKENS`). Structured
replies are requested as JSON and validated before they are returned.

The Planner also offers per-PDF **summaries** (`services/planner.py`), saved to history as their own kind. Scan Notes sends
photos to the vision-capable models in the chain.

---

### 3c. Spend guards on the paid provider (`backend/llm/spend.py`)
`llm_chain` bills ACTUAL Anthropic tokens (non-streaming `usage`, streaming `message_start`/`message_delta`; estimated
when absent) to a per-UTC-day ledger: scope `global` plus `owner:<sha256(owner)[:24]>`, kept in memory per instance and
flushed with `$inc` upserts to `usage_daily` (or Redis `INCRBY`) every ~20 s. The owner comes from a request-scoped
ContextVar holder (`spend.begin_request()` in the middleware, filled by `auth.current_owner`) or an explicit `owner=`
kwarg. Before each run `_Run.gate()` checks estimated prompt tokens + usage so far against the global/owner budgets
(shared totals cached ~30 s) and the per-request cap; a tripped budget adds `anthropic budget` / `anthropic too-large`
to `skipped` and the chain continues with Groq/Gemini. Store errors fail open to the per-instance counters.
`LLMRequestTooLarge` (HTTP 413) is raised only when no non-Anthropic model may take an oversize prompt.

## 4. Embeddings & search index (`backend/rag/vector_store.py`)

Each subject's PDFs are split into 1,500-character chunks and embedded with `gemini-embedding-2` (768 dimensions) through
`backend/llm/gemini_embeddings.py`. An index is a directory of plain files: `chunks.json`, `vectors.npy`, `graph.json` and a
`manifest.json` that fingerprints the PDFs and settings, so an index is rebuilt only when they change.

- **Bundled subjects** are built offline by `backend/scripts/build_index.py` into `data/index/<subject>/` and shipped read-only.
- **User subjects** are indexed on upload within a time budget; the rest is finished by `continue-index` calls. The index
  is stored in MongoDB (GridFS) and cached under the temp directory of each instance.

Search combines cosine similarity and BM25 by reciprocal-rank fusion. If the embedding call fails, BM25 answers alone.

**Storage decision (graph + vectors): keep numpy + BM25 + `graph.json` in-process, one blob per user subject.**
Compared for this deployment (Vercel serverless, Atlas M0 ~100 ops/s, many users, $0 budget):

| | in-process numpy+BM25+graph (chosen) | Atlas Vector Search (`$vectorSearch`, `$graphLookup`) | pgvector (Supabase/Neon) |
|---|---|---|---|
| Mongo ops per chat turn | 0 when the instance is warm (RAM LRU), 1 version check / revalidation window | >= 1 per query (2-4 per turn: main + parts + hops) against the 100 ops/s cap | 0 Mongo, but a second database |
| Cold load of a user subject | 1 GridFS read of the zip: 0.9 MB / 500 chunks, 8.7 MB / 5k (float16 vectors + chunks + graph); unpack + load 5 ms / 38 ms; graph parse 4 / 18 ms | none, but every query pays a 30-80 ms round trip from the function region | none, same round trip |
| Query latency | hybrid rank 0.05 ms @135 chunks, 0.7 ms @10k; graph 0.2-0.9 ms | 30-80 ms network + ANN | 20-60 ms |
| Hybrid + graph | RRF of dense, BM25 and PPR in one numpy pass | BM25 needs a separate Atlas Search index; fusion client side (no `$rankFusion` on M0); PPR is iterative, `$graphLookup` is a parent-pointer walk (one hop per round trip) | would need a tsvector + custom SQL |
| Storage | 8.7 MB zip per 5k-chunk subject | one 768-float document (6 KB) per chunk = ~30 MB per 5k chunks of the 512 MB M0, + index build lag (seconds, eventually consistent) | free tier 500 MB, new infra |
| Isolation | the owner-checked `_get_index` (existing tests) | owner filter must be on every query | row-level security to add |

Atlas Vector Search would ADD Mongo load per request and per-query latency, and it cannot run the graph
step, so it is not implemented behind a flag (it would be dead weight on M0). Revisit only if a single user
subject routinely exceeds ~50k chunks (the 20 ms hybrid rank and ~80 MB RAM stop being cheap) or the
deployment moves to a dedicated cluster (M10+, `$rankFusion`).


---

## 5. Persistence (`backend/storage/db.py`, optional MongoDB)

Active only when `MONGODB_URI` is set; otherwise every function is a graceful no-op.

- **History**: one collection per kind (chats, quizzes, flashcards, plans, mind maps, summaries, exams, teach-backs,
  predictions, attempts, cheat sheets, scans), always scoped by `owner`.
- **Uploaded PDFs and user indexes**: stored in GridFS and fetched on demand when an instance has no local copy.
  Owner-less legacy records are never restored (they would leak as bundled subjects).

`owner` is the Clerk user id (`backend/core/auth.py`), or an anonymous guest id
(`guest_<uuid>`, auto-expiring via a Mongo TTL index), or `"local"` when auth is off.

---

### 5a. Database load, the shared cache, and the "advanced database" evaluation

**Measured on this app** (200 scripted guest sessions, fake LLMs, real Atlas M0, one local uvicorn worker):

| | before this work | after |
|---|---|---|
| Mongo ops per full session (touch, subjects, 2 history lists, chat start + 3 turns, quiz, flashcards, progress) | 12.0 | see [PERFORMANCE.md](PERFORMANCE.md) |
| ops per idle open dashboard (4 requests / 4 s) | ~0.18 ops/s, 7.9 ops/user per 24 requests | ~2.5 ops/user per 24 requests |
| M0 ceiling (probe, `find_one` loop) | ~100 ops/s | unchanged |

How: one `$unionWith` aggregation per owner (`db.warm_owner`) serves every history list *and* the dashboard; the app's own
writes are patched into it instead of invalidating it; the guest touch is a single `findAndModify` that also returns a
`hasUploads` flag (a guest that never uploaded skips the GridFS aggregation); the chat document is created by the first
turn's upsert (and carries its LLM title), so `chat/start` is free. What remains per session is the floor: 1 guest
validation, 1 snapshot read, 3 chat-turn writes, quiz and flashcards saves (writes are not cacheable and must be durable).

| option | throughput ceiling | monthly cost | migration effort | verdict for this app |
|---|---|---|---|---|
| Atlas M0 + this cache (now) | ~100 ops/s => ~14 full sessions/s per cluster, more with Redis (shared snapshots, touch markers) | $0 | none | enough for hundreds of concurrent users |
| Atlas M10 | no ops cap (provisioned 2 GB RAM, ~1-3K ops/s typical), 3-node replica set | ~$57 (dedicated) | zero code change: change `MONGODB_URI`, `mongodump`/`mongorestore` | **first paid step** when sustained load passes ~8 sessions/s or M0's 512 MB fills |
| Neon/Supabase Postgres + pgvector | thousands of qps | free tiers exist (0.5 GB / 500 MB); Pro ~$19-25 | high: ~14 collections of nested documents (chat messages, quiz questions) -> JSONB tables, GridFS PDFs/indexes -> object storage, rewrite `db.py` and 8 services' queries and the test fake | not justified: the access pattern is document-shaped, owner-keyed and mostly point reads; the vector index is a small per-subject file, not a server-side ANN workload |
| Hybrid (Mongo for documents, Postgres only for vectors) | n/a | n/a | medium | no benefit: retrieval already runs from an in-process index shipped with the deployment |

**Recommendation:** stay on M0 + the shared Redis cache (both free), keep the op budget as a regression test
(`backend/tests/storage/test_cache.py::TestSessionOpBudget`), and when `command` p95 stays above ~150 ms under real traffic move to Atlas
M10 (connection-string change only). Do not migrate to Postgres. Upgrade steps for the rest: (1) enable Upstash (see
DEPLOYMENT.md); (2) M10: create the cluster, restore, set `MONGODB_URI`, raise `MONGO_MAX_POOL`; (3) with M10 the snapshot
TTL and the cache can stay as they are (they only reduce cost).

## 6. Request flow examples

**Chat message** → `POST /api/chat/message` → `chat.ask()` → `chat.stream_turn()` → RAG pipeline (§3a)
→ reply, `sources` and `citations` saved to history (if enabled).

**Generate a quiz** → `POST /api/quiz/generate` → the PDF text goes to `services/quiz.py::make_quiz()` → one LLM chain call
(JSON mode) → every question is validated → saved to history → returned.

Errors are normalized by global handlers in `main.py`: every LLM provider failed or no key → 503, prompt too large → 413,
embedding quota → 429, unknown subject/PDF → 404, database unavailable → 503. Unusable model output is a 502 from the
tool's router.

---

## 7. Deployment

`vercel.json` builds the SPA with `backend/scripts/build_frontend.py`, rewrites `/api/*` to `api/index.py`, sets the security and
cache headers and schedules the daily cron. The full guide is [DEPLOYMENT.md](DEPLOYMENT.md).

---

## 8. Directory map

```
api/index.py             Vercel entry point
backend/
  main.py                app, middleware, exception handlers, health/config/cron routes
  core/                  config, auth, schemas, errors, privacy, rate and body limits, deadlines, cold start
  llm/                   provider chain, spend guards, Gemini embeddings: the only code that calls a provider
  rag/                   documents, search index, query planning, retrieval, concept graph, grounding, orchestration
  storage/               MongoDB persistence; memory or shared Redis cache; /tmp cache
  services/              the logic behind each tool
  routers/               one router per API area
  scripts/               build, indexing, load tests, benchmarks
  tests/                 pytest suite, in folders that mirror the backend
frontend/                vanilla-JS SPA (index.html + assets/) and the evaluation page
data/                    bundled sample PDFs (documents/) and their prebuilt indexes (index/)
evals/                   evaluation runner, judge, metrics, datasets/, results/ (see EVALUATION.md)
docs/                    architecture, deployment, evaluation, performance, security, decisions/
```

---

## Config reference

The main settings. `.env.example` has the comments and defaults; DEPLOYMENT.md lists what production needs.

| Variable | Required | Purpose |
|---|---|---|
| `APP_ENV`, `HOST`, `PORT` | local only | `development` or `production`; bind address |
| `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, `GROQ_API_KEY_2`, `GEMINI_API_KEY`, `GEMINI_API_KEY_2` | at least one | LLM chain, in this order |
| `GEMINI_API_KEY` or `GEMINI_API_KEY_2` | yes locally | embeddings (without one, search is BM25 only) |
| `SESSION_SECRET`, `CRON_SECRET` | on Vercel | sign chat sessions; authorize the cron route |
| `MONGODB_URI`, `MONGODB_DB_NAME` | no | persistence (history, uploads, indexes, guests) |
| `CLERK_PUBLISHABLE_KEY` | on Vercel | sign-in and API token verification |
| `AGENTIC_RAG_*`, `GRAPH_RAG_*`, `GRAPH_LLM_*` | no | chat retrieval knobs, see §3a |
| `CORS_ORIGINS`, `FRONTEND_PORT`, `API_BASE_URL` | no | serve the SPA on its own port (single server by default) |
