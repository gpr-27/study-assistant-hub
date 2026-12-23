"""Retrieval ablations: switch one component of the chat's real pipeline off and measure what is lost.

    python -m evals.ablation                          # existing question sets (used while tuning the app)
    python -m evals.ablation --split validation       # a split of the benchmark; repeatable
    python -m evals.ablation --embed                  # first fetch query vectors that are not cached yet

Every variant runs ``agentic_rag.retrieve_events`` unchanged except for the named part, with query vectors
from a cache and no LLM call, so runs are free and repeatable. The LLM-driven second pass is off for all
variants (it needs a model). ``delta`` is the paired difference to the full pipeline on the same questions,
with a 95 % bootstrap interval; an interval that contains 0 is not evidence of a difference.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from unittest import mock

from evals import metrics as m
from evals.run import DATA, ROOT

VECTORS = DATA / "ablation_qvecs.json"
OUT = ROOT / "evals" / "results" / "ablation.json"
METRICS = ("hit@1", "hit@3", "recall@8", "mrr", "ndcg@8", "precision@8")


# ── variants ──────────────────────────────────────────────────────────────────
def _rank_mode(mode: str):
    from backend.rag import vector_store as vs

    real = vs.VectorIndex.rank
    return mock.patch.object(vs.VectorIndex, "rank", lambda s, q, v, k, _m="hybrid": real(s, q, v, k, mode))


def _keyword_pass():
    """The behaviour before December 2026: always add a second, keyword-only list on top of hybrid search."""
    from backend.rag import retrieve

    gather = retrieve.gather_lists

    def both(searchers, queries, lexical_query="", **k):
        lists = gather(searchers, queries, lexical_query, **k)
        if k.get("lexical_only") or not lexical_query or lexical_query in queries or any(x.lexical for x in lists):
            return lists
        return lists + gather(searchers, [lexical_query], "", **{**k, "lexical_only": True})
    return mock.patch.object(retrieve, "gather_lists", both)


def _no_rerank():
    from backend.rag import retrieve

    real = retrieve.rerank

    def by_fusion(cands, *a, **k):
        ranked = real(cands, *a, **k)                   # still fills the fields later stages read
        top = max((c.rrf for c in ranked), default=1.0) or 1.0
        for c in ranked:
            c.final = c.rrf / top
        return sorted(ranked, key=lambda c: -c.final)
    return mock.patch.object(retrieve, "rerank", by_fusion)


def _no_mmr():
    from backend.rag import retrieve
    return mock.patch.object(retrieve, "mmr_select", lambda ranked, k, lam=0: ranked[:k])


def _no_expand():
    from backend.rag import retrieve
    return mock.patch.object(retrieve, "EXPAND_TOP", 0)


def _no_plan():
    """Search the student's words as typed: no history, no sub-questions, no overview route."""
    from backend.rag import agentic_rag, query

    def raw(message, *_a, **_k):
        return query.QueryPlan(message, message, [message], "", query._stems(message))
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.object(agentic_rag, "plan_query", raw))
    stack.enter_context(_env(GRAPH_RAG_GLOBAL="0"))
    return stack


def _env(**kv: str):
    return mock.patch.dict(os.environ, kv)


def _all(*makers):
    stack = contextlib.ExitStack()
    for make in makers:
        stack.enter_context(make())
    return stack


VARIANTS = {
    "full": contextlib.nullcontext,
    "keywords only (no embeddings)": lambda: _rank_mode("bm25"),
    "embeddings only (no BM25)": lambda: _rank_mode("dense"),
    "with extra keyword pass (old)": _keyword_pass,
    "no reranking": _no_rerank,
    "no MMR": _no_mmr,
    "no neighbour expansion": _no_expand,
    "no part search": lambda: _env(AGENTIC_RAG_PARTS="0"),
    "no overview route": lambda: _env(GRAPH_RAG_GLOBAL="0"),
    "no query planning": _no_plan,
    "naive RAG (embeddings, top 8)": lambda: _all(lambda: _rank_mode("dense"), _no_rerank, _no_mmr, _no_expand, _no_plan),
    "3 passages": lambda: _env(AGENTIC_RAG_FINAL_K="3"),
    "5 passages": lambda: _env(AGENTIC_RAG_FINAL_K="5"),
    "12 passages": lambda: _env(AGENTIC_RAG_FINAL_K="12"),
}


# ── questions ─────────────────────────────────────────────────────────────────
def load(splits: list[str]) -> list[dict]:
    if splits:
        files = [DATA / "benchmark" / f"{s}.json" for s in splits]
        raw = [q for f in files for q in _records(f)]
        return [q for q in raw if q["gold"]]
    out = [q for q in _records(DATA / "rag_eval.json") if q["gold"]]
    for name in ("retrieval_eval.json", "multihop_eval.json"):
        out += [{"id": f"{name[:3]}-{i}", "subject": q["subject"], "question": q["q"], "gold": q["gold"], "category": q["type"]}
                for i, q in enumerate(_records(DATA / name)) if q["gold"]]
    return out


def _records(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))


# ── one question ──────────────────────────────────────────────────────────────
def score(blocks: list, gold: list) -> dict:
    """Ranking metrics. A gold entry is a page range or an anchor string that the passage must contain."""
    from backend.rag import metrics as rag_metrics
    from evals.retrieval import anchor_hit, norm

    def found(b, g) -> bool:
        if isinstance(g, str):
            return anchor_hit(g, norm(b.text))
        return rag_metrics.covers((b.source, None if b.page is None else b.page + 1,
                                   None if b.page_end is None else b.page_end + 1), g)
    top = blocks[:8]
    hits = [[found(b, g) for g in gold] for b in top]
    rel = [any(h) for h in hits]
    first = next((i for i, r in enumerate(rel) if r), None)
    # nDCG over gold entries: a passage gains only for entries no earlier passage has covered
    seen, dcg = set(), 0.0
    for i, h in enumerate(hits):
        new = {j for j, ok in enumerate(h) if ok} - seen
        dcg += len(new) / math.log2(i + 2)
        seen |= new
    ideal = sum(1 / math.log2(i + 2) for i in range(len(gold)))
    return {"hit@1": float(first == 0), "hit@3": float(first is not None and first < 3), "recall@8": len(seen) / len(gold),
            "mrr": 0.0 if first is None else 1 / (first + 1), "ndcg@8": min(1.0, dcg / ideal),
            "precision@8": sum(rel) / len(rel) if rel else 0.0, "tokens": sum(len(b.text) for b in blocks) / 4}


async def _retrieve(q: dict):
    from backend.rag import agentic_rag, vector_store
    from backend.services import chat

    retriever = vector_store.get_subject_retriever(q["subject"], chat._RETRIEVE_K, None)
    history = chat._history_messages(chat._clean_client_history(q.get("history") or None))
    plan = agentic_rag.plan_query(q["question"], history, retriever)
    async for ev in agentic_rag.retrieve_events(retriever, q["question"], history, budget_s=30.0, plan=plan):
        if ev["type"] == "_evidence":
            return ev["evidence"]
    raise RuntimeError("the pipeline returned no evidence")


def run_variant(name: str, questions: list[dict]) -> list[dict]:
    rows = []
    with VARIANTS[name]():
        for q in questions:
            t0 = time.perf_counter()
            ev = asyncio.run(_retrieve(q))
            ms = (time.perf_counter() - t0) * 1000
            rows.append({"id": q["id"], "category": q.get("category") or q.get("type"), **score(ev.blocks, q["gold"]), "ms": ms})
    return rows


# ── query vectors ─────────────────────────────────────────────────────────────
class Vectors:
    """Stands in for ``gemini_embeddings.embed_query``: cached vectors only; a miss is recorded."""

    def __init__(self) -> None:
        import numpy as np

        from evals.retrieval import load_qvecs
        own = json.loads(VECTORS.read_text()) if VECTORS.is_file() else {}
        self.own, self.missing = own, {}
        self.data = {k: np.asarray(v, dtype=np.float32) for k, v in {**load_qvecs(), **own}.items()}

    def __call__(self, text: str, *, model: str, dim: int | None = None, **_):
        key = f"{model}|{dim}|{text}"
        if key not in self.data:
            self.missing[key] = (text, model, dim)
            raise RuntimeError("no cached vector")      # the index then answers from keywords only
        return self.data[key]

    def fetch(self, embed) -> int:
        from backend.llm import gemini_embeddings as ge

        done = 0
        for key, (text, model, dim) in list(self.missing.items()):
            for attempt in range(4):
                try:
                    self.own[key] = [round(float(x), 6) for x in embed(text, model=model, dim=dim, deadline_s=20.0)]
                    done += 1
                    break
                except ge.GeminiEmbeddingError as exc:
                    print(f"  retry {attempt + 1}: {type(exc).__name__}", file=sys.stderr)
                    ge._breaker["until"] = 0.0
                    time.sleep(8 * (attempt + 1))
            time.sleep(0.7)
        VECTORS.write_text(json.dumps(self.own, separators=(",", ":")), encoding="utf-8")
        return done


def summarise(rows: list[dict], full: list[dict]) -> dict:
    out = {k: m.mean(r[k] for r in rows) for k in (*METRICS, "tokens")}
    out["ms_p50"] = sorted(r["ms"] for r in rows)[len(rows) // 2]
    if rows is not full:
        for k in ("recall@8", "ndcg@8"):
            diff = [a[k] - b[k] for a, b in zip(rows, full)]
            out[f"delta_{k}"] = [m.mean(diff), *m.bootstrap_ci(diff)]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.ablation", description=__doc__.split("\n")[0])
    ap.add_argument("--split", action="append", default=[], choices=("development", "validation", "held_out"))
    ap.add_argument("--only", action="append", choices=sorted(VARIANTS), help="repeatable; 'full' is always run")
    ap.add_argument("--embed", action="store_true", help="fetch missing query vectors with the Gemini key in .env")
    ap.add_argument("--json", default=str(OUT))
    args = ap.parse_args(argv)
    os.environ["MONGODB_URI"] = ""
    os.environ["AGENTIC_RAG_ADAPTIVE"] = "0"
    from backend.llm import gemini_embeddings as ge

    questions = load(args.split)
    names = ["full", *[n for n in VARIANTS if n != "full" and (not args.only or n in args.only)]]
    real = ge.embed_query
    if args.embed:
        from evals import rag as eval_rag
        eval_rag._setup_env("live")
        with mock.patch.object(ge, "embed_query", Vectors()) as probe:
            for n in ("full", "no query planning"):     # between them they issue every query text
                run_variant(n, questions)
        print(f"embedding {len(probe.missing)} new query texts", file=sys.stderr)
        probe.fetch(real)
    result, details = {}, {}
    with mock.patch.object(ge, "embed_query", Vectors()) as vectors:
        for n in names:
            details[n] = run_variant(n, questions)
            result[n] = summarise(details[n], details["full"])
    if vectors.missing:
        print(f"{len(vectors.missing)} query texts have no cached vector; run once with --embed", file=sys.stderr)
        return 2
    label = "+".join(args.split) or "existing sets"
    print(f"{len(questions)} answerable questions ({label})")
    print(f"{'variant':<32}" + "".join(f"{k:>12}" for k in METRICS) + f"{'tokens':>8}   delta ndcg@8 [95% CI]")
    for n, s in result.items():
        d = s.get("delta_ndcg@8")
        print(f"{n:<32}" + "".join(f"{s[k]:>12.3f}" for k in METRICS) + f"{s['tokens']:>8.0f}"
              + (f"   {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" if d else ""))
    path = Path(args.json)
    saved = json.loads(path.read_text()) if path.is_file() else {}
    saved[label] = {"date": time.strftime("%Y-%m-%d"), "n": len(questions), "variants": result,
                    "rows": {n: [{"id": r["id"], "category": r["category"], **{k: round(r[k], 3) for k in ("recall@8", "ndcg@8")}}
                                 for r in rows] for n, rows in details.items()}}
    path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
