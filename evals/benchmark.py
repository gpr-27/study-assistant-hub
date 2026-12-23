"""Live answers on the source-verified benchmark: compare models and pipeline versions, one file per run.

    python -m evals.benchmark --split validation --model gemini:gemini-3.1-flash-lite
    python -m evals.benchmark --split validation --model groq:openai/gpt-oss-120b --config naive
    python -m evals.benchmark --judge-only ...        # (re)judge saved answers, no answer calls

Configs: ``full`` (the app), ``naive`` (top-8 embedding search), ``no_retrieval`` (the model alone).
Results are saved after every answer and a rerun continues where it stopped, so a run may span several
days of free-tier quota. Answers that failed are counted as errors, never scored. Claude Haiku judges.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import time
from pathlib import Path
from unittest import mock

from evals import judge as judge_mod
from evals import metrics as m
from evals import providers
from evals.run import DATA, ROOT, _map

RESULTS = ROOT / "evals" / "results" / "benchmark"
# USD per million tokens (input, output), list prices. Free-tier runs cost nothing; this is what they WOULD cost.
PRICES = json.loads((ROOT / "evals" / "prices.json").read_text(encoding="utf-8"))["usd_per_million"]


def path_for(split: str, config: str, model: str, repeat: int = 1) -> Path:
    name = f"{split}__{config}__{re.sub(r'[^a-z0-9.]+', '-', model.lower())}"
    return RESULTS / (f"{name}__r{repeat}.json" if repeat > 1 else f"{name}.json")


@contextlib.contextmanager
def _count_usage(into: dict):
    """Tokens and calls of every model request made for one question."""
    from backend.llm import llm_chain as lc

    real_stream, real_chat = lc.astream_chat, lc.chat

    def add(res) -> None:
        into["calls"] += 1
        into["in"] += res.usage.get("prompt_tokens", 0)
        into["out"] += res.usage.get("completion_tokens", 0)
        into["models"].add(res.model)

    async def stream(*a, **k):
        async for item in real_stream(*a, **k):
            if isinstance(item, lc.ChatResult):
                add(item)
            yield item

    def chat(*a, **k):
        res = real_chat(*a, **k)
        add(res)
        return res

    with mock.patch.object(lc, "astream_chat", stream), mock.patch.object(lc, "chat", chat):
        yield


async def _answer(item: dict, config: str) -> dict:
    from backend.core.auth import LOCAL_OWNER
    from backend.llm import llm_chain as lc
    from backend.rag import metrics as rag_metrics
    from evals import rag as eval_rag

    usage: dict = {"calls": 0, "in": 0, "out": 0, "models": set()}
    with _count_usage(usage):
        if config == "no_retrieval":
            t0, text, first = time.perf_counter(), "", None
            system = ("You are a helpful tutor for university students. If you do not know, say so.")
            try:
                async for part in lc.astream_chat(system, [*item["history"], {"role": "user", "content": item["question"]}],
                                                  max_tokens=1200, temperature=0.3):
                    if isinstance(part, str):
                        first = first or (time.perf_counter() - t0) * 1000
                        text += part
                row = {"answer": text, "error": None, "blocks": [], "cited": [], "abstained": rag_metrics.is_abstain(text),
                       "ttft_ms": first, "total_ms": (time.perf_counter() - t0) * 1000}
            except lc.LLMChainError as exc:
                row = {"answer": "", "error": str(exc)[:200]}
        else:
            r = await eval_rag.run_question({**item, "type": item["category"]}, {"n": 0}, LOCAL_OWNER)
            row = {k: r[k] for k in ("answer", "error", "blocks", "cited", "abstained", "ttft_ms", "total_ms", "hit8",
                                     "recall8", "cite_total", "cite_valid", "confidence")}
    return {"id": item["id"], "category": item["category"], **row, "usage": {**usage, "models": sorted(usage["models"])}}


def answer_all(items: list[dict], config: str, model: str, path: Path, pace: float) -> None:
    from evals import ablation

    rows = {r["id"]: r for r in _load(path)}
    todo = [i for i in items if i["id"] not in rows or rows[i["id"]]["error"]]
    setup = ablation.VARIANTS["naive RAG (embeddings, top 8)"] if config == "naive" else contextlib.nullcontext
    failures = 0
    with providers.use(model), setup():
        for n, item in enumerate(todo, 1):
            t0 = time.perf_counter()
            row = asyncio.run(_answer(item, config))
            rows[item["id"]] = row
            _save(path, [rows[i["id"]] for i in items if i["id"] in rows], config, model)
            failures = failures + 1 if row["error"] else 0
            print(f"  [{n}/{len(todo)}] {item['id']:<28} {'ERROR ' + row['error'][:90] if row['error'] else 'ok'}", flush=True)
            if failures >= 4:
                print("  stopping: four failures in a row (quota?); run again later to continue", flush=True)
                break
            time.sleep(max(0.0, pace - (time.perf_counter() - t0)))


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["rows"] if path.is_file() else []


def _save(path: Path, rows: list[dict], config: str, model: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA / "benchmark" / "manifest.json").read_text(encoding="utf-8"))
    path.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "config": config, "model": model,
                                "dataset_version": manifest.get("version"), "temperature": 0.3, "rows": rows},
                               indent=1, ensure_ascii=False), encoding="utf-8")


def judge_all(items: list[dict], path: Path, config: str, model: str) -> list[dict]:
    from evals import rag as eval_rag

    by_id = {i["id"]: i for i in items}
    rows = _load(path)

    def one(r: dict) -> dict:
        if r["error"] or not r["answer"]:
            return r
        q = by_id[r["id"]]
        question = "\n".join([*(f"{t['role']}: {t['content']}" for t in q["history"]), q["question"]])
        if "error" in r.get("grade", {"error": 1}):
            r["grade"] = judge_mod.grade(question, r["answer"], q["reference_answer"], q["key_points"])
        if r["blocks"] and not r["abstained"] and "error" in r.get("judge", {"error": 1}):
            order = [b for n, b in enumerate(r["blocks"], 1) if n in r["cited"]] + r["blocks"]
            texts = eval_rag._page_texts(q["subject"], [tuple(b) for b in order])
            r["judge"] = judge_mod.judge(question, r["answer"], texts, attempts=1)
        return r

    with providers.haiku():
        rows = _map(one, rows)
    _save(path, rows, config, model)
    return rows


def cost(row: dict) -> float | None:
    price = PRICES.get((row["usage"]["models"] or ["?"])[0])
    return None if price is None else (row["usage"]["in"] * price[0] + row["usage"]["out"] * price[1]) / 1e6


def summarise(rows: list[dict], items: list[dict]) -> dict:
    from evals.rag import _p

    answerable = {i["id"]: i["answerable"] for i in items}
    ok = [r for r in rows if not r["error"]]
    graded = [r for r in ok if "correct" in r.get("grade", {})]
    can = [r for r in graded if answerable[r["id"]]]
    cannot = [r for r in ok if not answerable[r["id"]]]
    judged = [r["judge"] for r in ok if r.get("judge", {}).get("faithfulness") is not None]
    right = [float(r["grade"]["correct"]) for r in can]
    costs = [c for c in map(cost, ok) if c is not None]
    solved = sum(right) + sum(r["abstained"] for r in cannot)
    return {"n": len(items), "answered": len(ok), "errors": len(rows) - len(ok), "not_run": len(items) - len(rows),
            "graded_answerable": len(can), "correct": m.mean(right), "correct_ci95": m.bootstrap_ci(right),
            "key_point_coverage": m.mean(r["grade"]["coverage"] for r in can),
            "contradiction_rate": m.mean(r["grade"]["contradiction"] for r in can),
            "faithfulness": m.mean(j["faithfulness"] for j in judged),
            "answers_with_unsupported_claim": m.mean(bool(j["unsupported"]) for j in judged),
            "abstains_when_unanswerable": m.mean(r["abstained"] for r in cannot),
            "abstains_when_answerable": m.mean(r["abstained"] for r in ok if answerable[r["id"]]),
            "recall@8": m.mean(r["recall8"] for r in ok if r.get("recall8") is not None),
            "correct_by_category": {c: m.mean(float(r["grade"]["correct"]) for r in can if r["category"] == c)
                                    for c in sorted({r["category"] for r in can})},
            "tokens_in": m.mean(r["usage"]["in"] for r in ok), "tokens_out": m.mean(r["usage"]["out"] for r in ok),
            "calls_per_answer": m.mean(r["usage"]["calls"] for r in ok),
            "list_usd_per_1000": 1000 * m.mean(costs) if costs else None,
            "list_usd_per_1000_solved": 1000 * sum(costs) / solved if costs and solved else None,
            "ttft_s_p50": _p([r["ttft_ms"] / 1000 for r in ok if r.get("ttft_ms")], 0.5),
            "ttft_s_p95": _p([r["ttft_ms"] / 1000 for r in ok if r.get("ttft_ms")], 0.95)}


def repeats(split: str, stem: str) -> list[list[dict]]:
    """Every saved repetition of one setup, e.g. ``repeats("held_out", "full__haiku")``."""
    return [_load(p) for p in sorted(RESULTS.glob(f"{split}__{stem}.json")) + sorted(RESULTS.glob(f"{split}__{stem}__r*.json"))]


def per_question(runs: list[list[dict]]) -> dict[str, float]:
    """Share of the repetitions in which each answerable question was fully correct."""
    got: dict[str, list[float]] = {}
    for r in (r for rows in runs for r in rows):
        if "correct" in r.get("grade", {}) and r["category"] not in ("out_of_scope", "near_miss"):
            got.setdefault(r["id"], []).append(float(r["grade"]["correct"]))
    return {q: sum(v) / len(v) for q, v in got.items()}


def compare(a: list[list[dict]], b: list[list[dict]]) -> dict:
    """Paired difference in "fully correct", a minus b, resampling questions (not single answers)."""
    x, y = per_question(a), per_question(b)
    diff = [x[q] - y[q] for q in x if q in y]
    return {"questions": len(diff), "difference": m.mean(diff), "ci95": m.bootstrap_ci(diff)}


def main(argv: list[str] | None = None) -> int:
    from evals.ablation import _records
    from evals.run import _fmt

    ap = argparse.ArgumentParser(prog="python -m evals.benchmark", description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True, choices=("development", "validation", "held_out"))
    ap.add_argument("--config", default="full", choices=("full", "naive", "no_retrieval"))
    ap.add_argument("--model", default="haiku", help="haiku, or provider:model such as gemini:gemini-3.1-flash-lite")
    ap.add_argument("--pace", type=float, default=0.0, help="minimum seconds between questions (per-minute limits)")
    ap.add_argument("--repeat", type=int, default=1, help="number of this repetition; each is saved separately")
    ap.add_argument("--judge-only", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args(argv)
    os.environ["MONGODB_URI"] = ""
    from evals import rag as eval_rag

    eval_rag._setup_env("live")
    items, path = _records(DATA / "benchmark" / f"{args.split}.json"), path_for(args.split, args.config, args.model, args.repeat)
    if not args.judge_only:
        answer_all(items, args.config, args.model, path, args.pace)
    rows = _load(path) if args.no_judge else judge_all(items, path, args.config, args.model)
    print(f"\n{path.name}")
    for k, v in summarise(rows, items).items():
        print(f"  {k:<32} {_fmt(v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
