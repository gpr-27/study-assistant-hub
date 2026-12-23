# Performance

Load tests ran on one busy laptop against the real MongoDB Atlas free tier with **fake AI providers**, so they
measure the app, not the models. Real model latency is in [EVALUATION.md](EVALUATION.md).

```bash
.venv/bin/python backend/scripts/loadtest.py --help     # needs MONGODB_URI in .env; creates throwaway guests and deletes them
```

## Measured

| Test | Result |
|---|---|
| 200 users, full sessions (chat, quiz, flashcards, history) | 0 errors; first word p50 0.74 s, p95 1.6 s; 39 s in total |
| 60 users, re-run 2026-12-23 | 600 requests, 0 errors; first word p50 1.3 s, p95 2.0 s |
| Provider faults injected (429 and 529 replies) | 600 of 600 streams completed through fallback |
| 8 uploads at once (1.5 MB each) | 0 errors; about 1.3 s of CPU per upload |
| MongoDB free tier ceiling | about 110 operations per second |
| MongoDB operations per full session | 31 before, 12 after (one aggregation for progress, short per-owner caches) |
| Card duplicate check, 1,000 new against 5,000 saved | minutes (extrapolated) before, 0.17 s after |

What made the difference: PDF text is parsed once per file version instead of on every request, worker threads
were raised to 64, database reads were merged and cached per owner, and a provider that goes silent is dropped
after 10 s.

## Guards against getting stuck

| Risk | Guard |
|---|---|
| A provider accepts a request, then goes silent | The next model takes over after 10 s without data; the last one gets 25 s |
| A provider is down or out of quota | Circuit breaker plus memory of dead keys and used-up quotas |
| A browser request hangs | 30 s limit on reads, 75 s on writes, with a clear message. Uploads have no limit |
| The chat stream dies silently | Keep-alive every 8 s; after 30 s of silence the browser keeps the partial answer and offers to continue |

## What breaks first

| Traffic | Expected limit | Fix |
|---|---|---|
| Now | Free AI quota: Groq allows 100 requests a day per model and key, Gemini Flash-Lite 15 a minute | Paid keys |
| 10x | The MongoDB free tier, at about 9 full sessions a second | A dedicated MongoDB tier |
| 100x | Per-instance rate limits and caches stop being accurate; uploads compete for CPU | Shared Redis counters, a queue for uploads, a vector database once a subject no longer fits in memory |

The 10x and 100x rows are reasoning from the limits above, not load-test results.

## Finding a slow request

Every response has a `Server-Timing` header and an `X-Request-ID`. Each request that used AI also prints one
`trace {...}` log line (`backend/core/trace.py`): the steps with their start and duration, the model, tokens and
fallbacks. Names follow the OpenTelemetry GenAI conventions. It never contains questions, answers or file names.
`TRACE_LOG=0` turns it off.
