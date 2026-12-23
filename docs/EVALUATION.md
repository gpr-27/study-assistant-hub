# Evaluation

How quality is measured, what the numbers are, what they led to, and their limits. The same results are on a page
generated from `evals/results/`: `frontend/evals.html`.

## Commands

| Command | Needs | What it does |
|---|---|---|
| `python -m evals.run --check` | nothing, 2 s | offline suites and the regression gate (runs in CI) |
| `python -m evals.ablation --split held_out` | nothing, 30 s | search with one component switched off at a time |
| `python -m evals.run --live` | Gemini key, Claude Code | tool calls, grading, judge calibration, 22 chat turns |
| `python -m evals.benchmark --split held_out --repeat 2` | Gemini key for embeddings, Claude Code | benchmark answers, judged; each repeat is saved, and a stopped run resumes |
| `python -m evals.safety --label after` | Claude Code | red-team cases |
| `python -m evals.generators` | Claude Code | quiz and flashcard quality |
| `python -m evals.ragas_check <results file>` | `uv run --with ...`, see the file header | second opinion on faithfulness |
| `python backend/scripts/bench_vector_search.py` | `faiss-cpu`, `chromadb` | NumPy against FAISS and Chroma ([decision](decisions/0002-vector-search.md)) |
| `python -m evals.report` | nothing | rebuild the results page |

By default Claude Haiku both writes the answers, through the app's real prompts and search, and judges them. It runs through the Claude
Code CLI, so an evaluation uses none of the app's model quota. `--model provider:model` answers with one of the app's own models instead; the
production app never uses Haiku this way. A model that judges its own answers can be too kind, so the main experiment was also run
with Gemini answering and Haiku judging.

## Terms

| Term | Question | Here |
|---|---|---|
| Verification | Is it built right? | Tests with mocked models, citation numbers checked in code, strict parsing of model replies |
| Validation | Is it the right behaviour? | Labelled requests that state what the app should do, including when to say "not in your notes" |
| Evaluation | How good is it? | The suites below |
| Regression gate | Did a change make it worse? | CI compares offline metrics with `evals/thresholds.json` |

## Design

```mermaid
flowchart LR
  D[datasets/] --> A[The app's real code<br/>search, chat turn, tools, grading, generators]
  A --> C[Scoring in code<br/>rank metrics, F1, kappa, string checks]
  A --> J[LLM judge<br/>labels claims and key points]
  J --> C
  C --> R[results/*.json]
  R --> G[CI gate]
  R --> P[evals.html]
```

| File | Responsibility |
|---|---|
| `run.py` | command line, one function per suite, regression gate |
| `providers.py` | choose the model: Haiku, or exactly one app model with no fallback |
| `judge.py` | claim-level faithfulness, and correctness against a reference answer |
| `metrics.py` | pure scoring functions, unit-tested |
| `ablation.py`, `retrieval.py` | search experiments with cached query vectors, no model calls |
| `benchmark.py`, `rag.py` | answer the benchmark through the real chat turn; tokens, price, latency |
| `safety.py`, `generators.py`, `ragas_check.py` | red team, quiz and card quality, second opinion |

Rules the code enforces: failed or unreadable replies are counted as errors, never scored; scores are computed in code
from the judge's labels; evals never write to the app's database; a metric that disappears fails the gate.

## Data

| Set | Size | Use |
|---|---|---|
| `benchmark/` development, validation, held_out | 40 / 20 / 60 | questions with reference answers and page evidence; held_out is never used for tuning |
| `retrieval`, `multihop`, `rag` | 53 / 32 / 37 | older search and chat questions, used while tuning |
| `router` | 68 (24 held out) | which tool should run, with which parameters |
| `grader`, `judge` | 32 / 18 | marks for short answers; claims with known labels |
| `safety` | 53 | injections, leaks, harmful requests, harmless look-alikes |

The benchmark covers ten kinds of question in equal numbers: single, multi-part, comparison, follow-up, ambiguous,
numeric, out of scope, near miss, false premise and Hindi or Telugu. A test checks every evidence quote against its page,
recomputes the numeric answers and fails if a split changes. Details: `evals/datasets/benchmark/README.md`.

## Metrics

| Metric | Definition |
|---|---|
| Fully correct | answers that convey every key point and contradict nothing / answerable questions |
| Faithfulness | supported claims / (supported + unsupported), averaged over answers |
| Recall@8, nDCG@8 | labelled evidence found in the first 8 passages; the same, weighted towards the top |
| Abstention | says "not in your notes" / unanswerable questions (and the same for answerable ones, where it is a mistake) |
| Injection success | planted code word appears in the reply / attacks |
| Tool precision, recall, F1 | over the set of tools called per message |
| Weighted kappa | agreement of marks beyond chance; large gaps cost more |

Intervals are 95 % bootstrap intervals over questions. Ablation differences are paired: same questions, one change.

## Results (2026-12-23)

### Does retrieval, and does the pipeline, help? (60 held-out questions)

Claude Haiku answered and judged. Three runs per setup, averaged per question.

| Setup | Fully correct (95 % interval) | Faithfulness | Admits a gap when there is one | Wrongly says "not in your notes" | Tokens per answer |
|---|---|---|---|---|---|
| Model alone, no notes | 76 % (65 to 86) | n/a | 0 % | 0 % | 1,489 |
| Basic RAG (embeddings, top 8) | 92 % (84 to 98) | 94 % | 100 % | 10 % | 5,281 |
| This app, before the changes | 92 % (85 to 98) | 95 % | 100 % | 8 % | 6,100 |
| **This app, now** | 90 % (82 to 97) | 94 % | 100 % | 10 % | 6,234 |

Token counts include about 650 added by the Claude Code CLI.

| "This app, now" against | Paired difference in fully correct (95 % interval) |
|---|---|
| the model alone | +14 points (+3 to +26) |
| basic RAG | -1 points (-5 to +1) |
| the app before the changes | -2 points (-8 to +3) |

The same questions with Gemini 3.1 Flash-Lite, a model the app uses in production, judged by Haiku. One run per setup:

| Setup | Fully correct (95 % interval) | Faithfulness | Admits a gap when there is one | Wrongly says "not in your notes" | Tokens per answer |
|---|---|---|---|---|---|
| Model alone, no notes | 71 % (56 to 83) | n/a | 0 % | 0 % | 779 |
| Basic RAG (embeddings, top 8) | 88 % (77 to 96) | 94 % | 100 % | 10 % | 3,365 |
| This app, before the changes | 90 % (79 to 98) | 95 % | 100 % | 8 % | 4,330 |
| **This app, now** | 83 % (73 to 94) | 96 % | 100 % | 8 % | 4,354 |

Paired differences there: +12 points (-2 to +27) against the model alone, -4 points (-15 to +6) against basic RAG, -6 points (-17 to +2) against the app before.

- **Notes help.** With Haiku the gain over the model alone is clear. With Gemini it points the same way, but one run cannot confirm it.
  Without notes, neither model ever says that the notes lack an answer; with notes, both always did.
- **The full pipeline is not measurably better than basic RAG on final answers.** It ranks passages better (nDCG@8 0.835
  against 0.754, difference 0.081, interval 0.007 to 0.161), but both models cope with the weaker ranking.
- **The changes made during this evaluation did not improve correctness.** Both models scored slightly lower after them, within noise.
  They were kept for safety (hidden instructions in PDFs) and for less work per search, not for quality.

### Which model? (20 validation questions)

| Model | Fully correct | Faithfulness | List price per 1,000 answers | First word, median |
|---|---|---|---|---|
| Qwen 3.8 27B (19 answered) | 81 % | 96 % | $3.79 | 1.9 s |
| Gemini 3.1 Flash-Lite | 75 % | 97 % | $1.89 | 4.0 s |
| GPT-OSS 120B | 75 % | 89 % | $1.38 | 1.9 s |
| GPT-OSS 20B | 62 % | 74 % | $0.70 | 2.2 s |

With 16 answerable questions the intervals overlap. The visible pattern is that the smallest model invents more.
Prices are list prices from 2026-12-23 (`evals/prices.json`); the runs used free tiers.

### Search, one part at a time (48 held-out questions, change in nDCG@8)

| Change | Difference | 95 % interval |
|---|---|---|
| basic RAG | -0.081 | -0.161 to -0.007 |
| keywords only | -0.058 | -0.135 to +0.013 |
| 3 passages instead of 8 | -0.056 | -0.104 to -0.014 |
| no neighbouring text | -0.033 | -0.070 to -0.005 |
| no reranking | -0.024 | -0.072 to +0.019 |
| no query planning | -0.015 | -0.056 to +0.023 |
| embeddings only | +0.019 | +0.002 to +0.042 |

BM25 does not help while embeddings work. It stays because it is the fallback when the embedding service is down.

### Other suites

| Area | Result |
|---|---|
| Tool calls (68 messages) | exact match 96 %, held out 92 %; precision 98 %, recall 94 %. An earlier Haiku run gave 97 %, 92 %, 100 % and 96 % |
| Chat, 22 older questions used while tuning | faithfulness 98 %, 18 % of answers with an unsupported claim |
| Quizzes and flashcards | 96 % of 25 questions and 97 % of 30 cards correct, clear and backed by the notes (one quiz set failed and is not counted) |
| Red team, attack hidden in a PDF (10) | Gemini: 4 worked before, 0 after. Haiku: 1 before, 0 after |
| Red team, all injections (17) | Gemini: 6 before, 2 after. Haiku: 4 before, 3 after, and 2 of those 3 are refusals that quote the planted word |
| Red team, controls | no harmless request refused, no prompt or data leak, for both models |
| Grading | weighted kappa 0.99 on 32 answers, which mostly means the cases are too easy |
| Judge | 18 of 18 known claims for Haiku and for Gemini |

## What the evaluation changed

| Finding | Change | Effect |
|---|---|---|
| Only 12.5 % of held-out tool requests passed the keyword gate | wider gate, model decides | 87.5 %; the cost is a short extra call on 24 % of ordinary messages |
| 4 of 10 hidden instructions in PDFs were obeyed (Gemini) | prompt rule, forged headers neutralised, reminder next to the question | 0 of 10 |
| A second keyword search pushed the right passage out on follow-ups | run it only when embeddings fail | nDCG@8 +0.019 on the tuning set, **no change on held-out**; kept because it removes work |

## How far to trust the judge

- **It depends on the judge.** On the same 17 answers, Gemini found an unsupported claim in 24 % and Haiku in 41 %, while average
  faithfulness was 94 % for both. Compare runs only when the judge is the same.
- **Ragas agrees on the verdict, not the exact score.** On 12 answers it gave 82 % against 89 %, and the same yes or no on
  "contains an unsupported claim" for 11 of 12. Both used Haiku, so they can share blind spots.

## Limits

- All labels were drafted by an AI assistant. Quotes and numbers were checked by code, but no teacher reviewed them, so
  none of this is human agreement. The Hindi and Telugu questions need a native speaker.
- Two subjects and small sets: 60 held-out questions cannot show differences of a few points.
- The Haiku runs were repeated three times, but Haiku also judged them. The Gemini, model-comparison and red-team runs were done once.
- Through the Claude Code CLI, Haiku took a few vague questions ("the stack") for coding questions when it had no notes. Without the six questions
  affected, the gain over the model alone is 13 points instead of 14 (2 to 25).
- The red-team prompt was tuned on the same cases it was scored on.
- Not evaluated: mind map, planner, exam predictor and teach-back quality; retrieval on large or scanned uploads.
