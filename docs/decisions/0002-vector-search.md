# 0002: Exact in-memory search instead of FAISS or a vector database

Status: accepted, 2026-12-23. Benchmark: `backend/scripts/bench_vector_search.py`, results in `evals/results/vector_search.json`.

## Context

An earlier version used LangChain with FAISS. The app now runs as one serverless function on Vercel. A subject is a few PDFs:
the bundled ones have 135 chunks between them. Every search is limited to one owner and one subject.

## Measured

One query at a time, one thread, 768 dimensions, 200 queries. Sizes above 135 are **simulated** from the real vectors plus noise.
Recall is the share of the true top 8 found.

| Chunks | NumPy exact (the app) | FAISS flat | FAISS HNSW | Chroma |
|---|---|---|---|---|
| 135 | 0.01 ms | 0.01 ms | 0.03 ms | 0.63 ms |
| 1,000 | 0.03 ms | 0.07 ms | 0.05 ms | 0.69 ms |
| 10,000 | 1.0 ms | 0.9 ms | 0.3 ms, recall 93 % | 1.8 ms, recall 78 % |
| 100,000 | 11 ms | 13 ms | not run | not run |

Median times on a laptop with other programs open; they vary by a factor of two or three between runs, so read the order of magnitude.
HNSW and Chroma took about 14 s to build at 10,000 chunks. Their recall used settings close to the defaults, and the simulated vectors are
near-copies of each other, which is hard for a graph index. Tuning would raise it.

## Decision

Keep exact search with NumPy, plus BM25, inside the function.

- **Speed is not the bottleneck.** At 10,000 chunks a search takes about 1 ms. The first word of an answer takes seconds.
- **Exact search never misses a passage.** An approximate index trades recall for speed we do not need.
- **Fewer parts.** No service to run, no index to keep in step with the PDFs, no extra network call. FAISS would add 20 MB to the function.
- **Isolation is simple.** Each owner's index is a separate file behind one access check, not a filter that every query must remember.

| Alternative | Better when | Why not now |
|---|---|---|
| FAISS | millions of vectors on one long-running machine | same speed as NumPy for exact search at our sizes |
| Chroma | a local prototype that wants storage and metadata filters included | slower here, and it needs a disk that a serverless function does not keep |
| pgvector | the data already lives in Postgres and queries join vectors with rows | the app's data is in MongoDB; it would be a second database |
| Atlas Vector Search | subjects too large for memory, on a paid cluster | a network call per query against a free tier of about 110 operations a second |
| Pinecone, Qdrant, Weaviate | many large tenants, heavy filtering, frequent updates | another paid service and another copy of student notes |

## When to change

When one subject regularly exceeds about 50,000 chunks (about 150 MB of vectors in memory), or when search must cover all users at once. The
first step would be Atlas Vector Search, because the data is already there. Only `backend/rag/vector_store.py` would change.
