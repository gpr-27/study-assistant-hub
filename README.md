# Study Assistant Hub

A study companion that works from your own lecture PDFs. Upload your notes and chat with them, or turn them into
quizzes, flashcards, mock exams, study plans and more. Answers about your notes cite the page they came from.

[![CI](https://github.com/gpr-27/study-assistant-hub/actions/workflows/ci.yml/badge.svg)](https://github.com/gpr-27/study-assistant-hub/actions/workflows/ci.yml)

**[Live app](https://study-assistant-hub.vercel.app)** (try it as a guest) · **[Evaluation results](https://study-assistant-hub.vercel.app/evals.html)** ·
[Architecture](docs/ARCHITECTURE.md) · [How it was evaluated](docs/EVALUATION.md) · [Performance](docs/PERFORMANCE.md) ·
[Security](docs/SECURITY.md) · [Deployment](docs/DEPLOYMENT.md)

## What it does

| Tool | What you get |
|---|---|
| **Apex Agent** (chat) | Answers grounded in your PDFs with numbered citations. It can also create quizzes, plans and other items for you from a chat message. |
| **Quiz Generator** | Multiple-choice quizzes with scoring and explanations. |
| **Flashcards** | Generated cards and editable decks, spaced repetition (SM-2 style), import and export. |
| **Study Planner** | Per-PDF summaries and a day-by-day plan up to your exam date. |
| **Mind Map** | A concept map of a PDF or a topic. |
| **Mock Exam** | A timed paper with multiple-choice and short-answer questions, graded with feedback. |
| **Teach-back Tutor** | You explain a concept, the tutor asks follow-up questions, then scores your understanding. |
| **Question Predictor** | Finds patterns in past papers and predicts likely questions. |
| **Cheat Sheet** | A dense one-page revision sheet. |
| **Scan Notes** | Turns photos of handwritten notes into Markdown. |

Around the tools:

- **Subjects**: add, rename and remove your own subjects. Large PDFs upload in resumable chunks.
- **Library**: your files and activity, grouped by subject.
- **Analytics**: scores, weak topics and a short AI read-out of your progress.
- **Accounts**: sign in with Clerk or continue as a guest. Guest work moves to your account when you sign up.

PDFs need a text layer. Scanned PDFs contain no readable text.

## Tech stack

| Part | Built with |
|---|---|
| Frontend | Vanilla HTML, CSS and JavaScript, no framework |
| API | FastAPI on Python 3.12, one Vercel serverless function |
| LLM | Five-key fallback chain over plain HTTPS: Anthropic, then Groq (two keys), then Gemini (two keys) |
| Retrieval | NumPy vectors and BM25, with Gemini embeddings |
| Data | MongoDB Atlas (history, uploads, search indexes), optional Upstash Redis cache |
| Auth | Clerk |

## Quick start

You need [uv](https://docs.astral.sh/uv/) and a Gemini API key, which is used for embeddings. That key alone can also run the chat models.
Add an Anthropic or Groq key if you want to generate from PDFs you upload: by default, uploaded content is not sent to
the Gemini chat models.

```bash
git clone https://github.com/gpr-27/study-assistant-hub.git
cd study-assistant-hub
uv sync                       # Python 3.12 and the exact locked packages, in .venv
cp .env.example .env          # then set GEMINI_API_KEY (and any other keys)
uv run run.py                 # http://127.0.0.1:8000
```

Two sample subjects, Mathematics and Operating System, are included with ready-made search indexes. Without MongoDB and
Clerk the app runs open and does not save history.

## How chat answers a question

1. **Plan**: rewrite follow-up questions so they stand alone, and split comparisons into parts. No LLM call.
2. **Retrieve**: search by meaning (embeddings) and by keyword (BM25), and combine the two rankings.
3. **Rerank**: reorder the passages, drop near-duplicates and join neighbouring chunks.
4. **Check confidence**: only if the match is weak, ask an LLM for better search queries and search again.
5. **Answer**: stream a reply that uses the numbered passages, or say the notes do not cover the question.
6. **Verify citations**: remove citation numbers that do not match a real passage.

If embeddings are unavailable, keyword search answers alone. The other tools read the document text directly instead of
retrieving passages. Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Evaluation

```bash
python -m evals.run            # offline: free, no network
python -m evals.run --check    # the same, and fail on a regression (runs in CI)
python -m evals.run --live     # real models, spends tokens
```

| Measured on 2026-12-23 | Result |
|---|---|
| Held-out questions fully correct (60 questions, 3 runs) | 90 %, against 76 % for the same model without the notes and 92 % for basic RAG |
| Says so when the notes lack the answer | 100 %, against 0 % without the notes |
| Claims backed by the notes | 94 % |
| Chat picks the right tool (24 held-out messages) | 92 % |
| Instructions hidden in a PDF that worked (Gemini, 10 attacks) | 4 before hardening, 0 after |
| Search over 10,000 chunks | about 1 ms, the same as exact FAISS |

Claude Haiku wrote and judged the answers unless noted. The questions were drafted by an AI assistant and checked against the PDFs by code, not
by a teacher.

[docs/EVALUATION.md](docs/EVALUATION.md) has the method, all results and their limits. The same results are on the app's `/evals.html` page.
Why the app does not use FAISS or a vector database: [docs/decisions/0002-vector-search.md](docs/decisions/0002-vector-search.md).

## Configuration

Settings come from environment variables, or from `.env` when running locally. [`.env.example`](.env.example) lists the
common ones with comments. At startup `run.py` checks the configuration and prints anything missing or invalid.

## Project structure

```
backend/      the API and everything it runs on
  core/         configuration, login, limits, privacy, tracing
  llm/          model fallback chain, embeddings, spending guards
  rag/          PDF reading, search index, retrieval, grounded answers
  routers/      one file per API area
  services/     the logic behind each tool
  storage/      MongoDB and caches
  scripts/      build, indexing, load tests, benchmarks
  tests/        test suite, in folders that mirror the above
frontend/     the web app and the evaluation page
evals/        evaluation: datasets, judge, metrics, saved results
data/         sample PDFs and their search indexes
docs/         architecture, deployment, evaluation, performance, security, decisions
api/          one-file entry point that Vercel requires
```

At the top level: `run.py` starts the app locally, `pyproject.toml` and `uv.lock` hold the dependencies and tool settings, and `vercel.json`
configures the deployment.

## Tests

```bash
uv run pytest -q
```

The LLM is mocked, so the tests need no API keys. Every push runs, in GitHub Actions: lint and security rules (Ruff), a scan of the
pinned dependencies for known vulnerabilities, all tests, the evaluation gate, and a build of the Docker image.

Dependencies and tool settings are in `pyproject.toml`; `uv.lock` pins every version.

## Deployment

The app runs on Vercel: static files from the CDN and `/api/*` from one Python function.
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) covers environment variables, limits, security and rollback.
[docs/PERFORMANCE.md](docs/PERFORMANCE.md) has the load-test results and scaling limits.

To run it anywhere else, use the container:

```bash
docker build -f backend/Dockerfile -t study-assistant . && docker run --env-file .env -p 8000:8000 study-assistant
```

## Author

**Gandra Praneeth Reddy** ([LinkedIn](https://www.linkedin.com/in/praneeth-gandra-411ab3309/)).
Built for the hackathon at **IIITT**.
