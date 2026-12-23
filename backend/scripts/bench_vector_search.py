"""Is a vector database needed? Times the app's exact NumPy search against FAISS and Chroma.

    pip install faiss-cpu chromadb            # in a throwaway virtualenv; the app needs neither
    python backend/scripts/bench_vector_search.py

The base vectors are the bundled subjects' real 768-d embeddings. Larger sizes are SIMULATED: real vectors plus
noise. A "query" is a noisy copy of a stored vector. Single thread, one query at a time, as in a chat turn.
Results: evals/results/vector_search.json, discussed in docs/decisions/0002-vector-search.md.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SIZES = (135, 1_000, 10_000, 100_000)
GRAPH_LIMIT = 10_000      # graph indexes take minutes to build beyond this, so 100,000 is exact search only
K, QUERIES = 8, 200


def unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def base_vectors() -> np.ndarray:
    parts = [np.load(p) for p in sorted((ROOT / "data" / "index").glob("*/vectors.npy"))]
    return unit(np.concatenate(parts).astype(np.float32))


def timed(search, queries: np.ndarray) -> tuple[list[float], list[set]]:
    ms, found = [], []
    for q in queries:
        t0 = time.perf_counter()
        ids = search(q)
        ms.append((time.perf_counter() - t0) * 1000)
        found.append({int(i) for i in ids})
    return ms, found


def main() -> int:
    import chromadb
    import faiss

    faiss.omp_set_num_threads(1)
    rng = np.random.default_rng(7)
    real = base_vectors()
    scale = 0.6 / np.sqrt(real.shape[1])
    rows = []
    for n in SIZES:
        extra = max(0, n - len(real))
        noisy = real[rng.integers(0, len(real), extra)] + rng.normal(0, scale, (extra, real.shape[1]))
        data = unit(np.concatenate([real, noisy]))[:n] if extra else real[:n]
        queries = unit(data[rng.integers(0, n, QUERIES)] + rng.normal(0, scale, (QUERIES, data.shape[1])))

        def exact(q, data=data):
            s = data @ q
            top = np.argpartition(-s, K)[:K]
            return top[np.argsort(-s[top])]

        def build_flat(data=data):
            ix = faiss.IndexFlatIP(data.shape[1])
            ix.add(data)
            return lambda q: ix.search(q[None], K)[1][0]

        def build_hnsw(data=data):
            ix = faiss.IndexHNSWFlat(data.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            ix.hnsw.efConstruction, ix.hnsw.efSearch = 200, 64
            ix.add(data)
            return lambda q: ix.search(q[None], K)[1][0]

        def build_chroma(data=data, n=n):
            col = chromadb.EphemeralClient().create_collection(f"c{n}", metadata={"hnsw:space": "ip"})
            for i in range(0, n, 5000):
                col.add(ids=[str(j) for j in range(i, min(n, i + 5000))], embeddings=data[i:i + 5000])
            return lambda q: col.query(query_embeddings=[q], n_results=K, include=[])["ids"][0]

        truth = timed(exact, queries)[1]
        for name, build in (("NumPy exact (the app)", lambda: exact), ("FAISS flat (exact)", build_flat),
                            ("FAISS HNSW", build_hnsw), ("Chroma", build_chroma)):
            if n > GRAPH_LIMIT and name in ("FAISS HNSW", "Chroma"):
                continue
            t0 = time.perf_counter()
            search = build()
            build_s = time.perf_counter() - t0
            search(queries[0])
            ms, found = timed(search, queries)
            rows.append({"chunks": n, "engine": name, "p50_ms": round(float(np.percentile(ms, 50)), 3),
                         "p95_ms": round(float(np.percentile(ms, 95)), 3), "build_s": round(build_s, 3),
                         "recall@8": round(sum(len(a & b) for a, b in zip(truth, found, strict=True)) / (K * QUERIES), 3)})
            print(rows[-1], flush=True)
    out = ROOT / "evals" / "results" / "vector_search.json"
    out.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "machine": platform.platform(), "python": sys.version.split()[0],
                               "versions": {"numpy": np.__version__, "faiss": faiss.__version__, "chromadb": chromadb.__version__},
                               "rows": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
