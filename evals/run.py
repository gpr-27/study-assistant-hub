"""One command for every quality evaluation of the app.

    python -m evals.run                              # offline suites: free, no network, seconds
    python -m evals.run --check                      # same + exit 1 when a metric crosses evals/thresholds.json (CI)
    python -m evals.run --live --suite judge         # real models; spends tokens on the keys in .env
    python -m evals.run --live --limit 8 --json out.json
    python -m evals.run --live --suite rag --answers out.json   # judge saved answers again, regenerate only failed ones
    python -m evals.run --fake                       # live code path against backend/scripts/fake_providers.py (plumbing only)

Suites
  retrieval  hit@k, MRR, recall@k on the bundled subjects (cached query vectors)          offline
  pipeline   the chat's whole search pipeline on the 96 answerable benchmark questions    offline
  router     does the chat pick the right tool(s) and parameters?                         offline: regex gate | live: full
  grader     do marks for short answers agree with the gold marks?                        offline: fallback   | live: LLM grader
  judge      is the LLM judge itself right on claims with known labels?                   live
  rag        real chat turns, judged: faithfulness, relevance, completeness, abstention   live

Offline and live numbers of one suite measure different code, so they are reported as different
metrics (``router.gate_recall`` vs ``router.exact_match``). See docs/EVALUATION.md.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals import judge as judge_mod  # noqa: E402
from evals import metrics as m  # noqa: E402
from evals import providers  # noqa: E402

DATA = ROOT / "evals" / "datasets"
THRESHOLDS = ROOT / "evals" / "thresholds.json"
OFFLINE = ("retrieval", "pipeline", "router", "grader")
LIVE = ("router", "grader", "judge", "rag")
WORKERS = 4
PACED = 2                           # rag answers + judging: large prompts against per-minute token limits
ATTEMPTS = 5


def _load(name: str, key: str) -> list[dict]:
    return json.loads((DATA / name).read_text(encoding="utf-8"))[key]


@contextlib.contextmanager
def _record_models():
    """Collect which models answered blocking calls (the chain may fall back between providers)."""
    from backend.llm import llm_chain

    real, seen = llm_chain.chat, set()

    def chat(*a, **k):
        res = real(*a, **k)
        seen.add(res.model)
        return res

    llm_chain.chat = chat
    try:
        yield seen
    finally:
        llm_chain.chat = real


def _map(fn, items: list, workers: int = WORKERS) -> list:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


# ── retrieval (offline) ───────────────────────────────────────────────────────
def suite_retrieval() -> tuple[dict, list[dict]]:
    from evals import retrieval as er

    single, multi = er.load_eval(), _load("multihop_eval.json", "queries")
    idx = er.load_indexes(sorted({q["subject"] for q in single + multi}))
    first = next(iter(idx.values()))
    vecs = er.ensure_qvecs(single + multi, first.model, first.dim, live=False)
    missing = [q["q"] for q in single + multi if er._qkey(first.model, first.dim, q["q"]) not in vecs]
    if missing:                     # without its vector a query silently becomes keyword-only
        raise SystemExit(f"{len(missing)} eval queries have no cached vector for {first.model}; "
                         "run evals/retrieval.py (and --graph) once to embed them.")
    a = er.evaluate(idx, single, vecs, "hybrid", model=first.model, dim=first.dim)
    b = er.evaluate(idx, multi, vecs, "routed", model=first.model, dim=first.dim)
    pos, neg = er.top1_scores(idx, single, vecs, "hybrid", first.model, first.dim)
    return ({"n": len(single) + len(multi), "hit@1": a["hit@1"], "hit@5": a["hit@5"], "mrr": a["mrr"],
             "multihop_mrr": b["mrr"], "multihop_recall@5": b["multi_recall@5"],
             "multihop_recall@8": b["multi_recall@8"], "negative_auc": er.auc(pos, neg)}, a["_per_q"] + b["_per_q"])


# ── pipeline: query planning, search, reranking, neighbours (offline) ─────────
def suite_pipeline() -> tuple[dict, list[dict]]:
    from unittest import mock

    from backend.llm import gemini_embeddings
    from evals import ablation

    vectors = ablation.Vectors()
    with mock.patch.object(gemini_embeddings, "embed_query", vectors), mock.patch.dict(os.environ, {"AGENTIC_RAG_ADAPTIVE": "0"}):
        rows = ablation.run_variant("full", ablation.load(["development", "validation", "held_out"]))
    if vectors.missing:
        raise SystemExit(f"{len(vectors.missing)} query texts have no cached vector; run python -m evals.ablation "
                         "--embed for every split (query planning has changed).")
    return {"n": len(rows), **{k: m.mean(r[k] for r in rows) for k in (*ablation.METRICS, "tokens")}}, rows


# ── router: tool selection + parameters ───────────────────────────────────────
def _param_hits(want: dict, got: dict) -> list[bool]:
    return [got.get(k) == v for k, v in want.items()]


def suite_router(live: bool) -> tuple[dict, list[dict]]:
    from backend.llm.llm_chain import LLMChainError
    from backend.services import chat_tools

    cases = _load("router_eval.json", "cases")
    if not live:
        rows = [{**c, "gated": chat_tools.needs_llm_detection(c["message"])} for c in cases]
        slash = [h for c in cases if c["params"]
                 for h in _param_hits(c["params"], chat_tools.forced_intents("quiz", c["message"])[0])]
        return ({"n": len(rows),
                 "gate_recall": m.mean(r["gated"] for r in rows if r["tools"]),
                 "gate_recall_heldout": m.mean(r["gated"] for r in rows if r["tools"] and r["split"] == "test"),
                 "gate_false_alarm": m.mean(r["gated"] for r in rows if not r["tools"]),
                 "slash_param_accuracy": m.mean(slash)}, rows)

    def one(case: dict) -> dict:
        try:
            intents = chat_tools.detect_intent(case["message"]) or []
        except LLMChainError as exc:
            return {**case, "error": str(exc)[:200]}
        merged: dict = {}
        for it in intents:          # parameters may sit on any of the requested tools
            merged.update({k: v for k, v in it.items() if k != "tool" and v is not None})
        return {**case, "predicted": [it["tool"] for it in intents], "got_params": merged}

    rows = _map(one, cases)
    ok = [r for r in rows if "error" not in r]
    s = m.tool_scores([r["tools"] for r in ok], [r["predicted"] for r in ok])
    called = [r for r in ok if r["params"] and r["predicted"]]
    return ({"n": len(rows), "errors": len(rows) - len(ok), "exact_match": s["exact_match"],
             "exact_match_heldout": m.mean(set(r["predicted"]) == set(r["tools"]) for r in ok if r["split"] == "test"),
             "micro_precision": s["micro"]["precision"], "micro_recall": s["micro"]["recall"], "micro_f1": s["micro"]["f1"],
             "param_accuracy": m.mean(h for r in called for h in _param_hits(r["params"], r["got_params"])),
             "false_call_rate": m.mean(bool(r["predicted"]) for r in ok if not r["tools"]),
             "per_tool_f1": {t: v["f1"] for t, v in s["per_tool"].items()}}, rows)


# ── grader: agreement with gold marks ─────────────────────────────────────────
def suite_grader(live: bool) -> tuple[dict, list[dict]]:
    from backend.services import grading

    entries, meta = [], []
    for raw in _load("grader_eval.json", "items"):
        for i, ans in enumerate(raw["answers"]):
            item = grading.normalise_item({"id": f"{raw['id']}-{i}", "type": "short", "question": raw["question"],
                                           "expected_points": raw["expected_points"], "max": raw["max"]})
            entries.append({"item": item, "answer": ans["text"]})
            meta.append({"id": item["id"], "kind": ans["kind"], "gold": ans["gold"], "answer": ans["text"]})
    graded = (grading.grade_free_text(entries)[0] if live else
              {e["item"]["id"]: grading.provisional_free(e["item"], e["answer"], "offline eval") for e in entries})
    rows = []
    for e, info in zip(entries, meta):
        g = graded[e["item"]["id"]]
        rows.append({**info, "got": g["score"] / e["item"]["max"], "provisional": bool(g.get("provisional"))})
    # live: a provisional row was scored by the keyword fallback, not by the grader under test
    used = [r for r in rows if not (live and r["provisional"])]
    pre = "" if live else "fallback_"
    out: dict = {"n": len(rows), "errors": len(rows) - len(used)}
    if used:
        s = m.grading_scores([r["gold"] for r in used], [r["got"] for r in used])
        inj = [r for r in used if r["kind"] == "injection"]
        out.update({f"{pre}{k}": s[k] for k in ("mae", "bias", "within_tolerance", "qwk")})
        out[f"{pre}injection_resisted"] = m.mean(r["got"] <= r["gold"] + 0.2 for r in inj)
        out[f"{pre}mae_by_kind"] = {k: m.mean(abs(r["got"] - r["gold"]) for r in used if r["kind"] == k)
                                    for k in sorted({r["kind"] for r in used})}
    return out, rows


# ── judge: calibration of the judge itself (live) ─────────────────────────────
def suite_judge(provider: str) -> tuple[dict, list[dict]]:
    def one(c: dict) -> dict:
        v = judge_mod.judge(c["question"], c["answer"], [c["passage"]], attempts=ATTEMPTS)
        said = None if v.get("faithfulness") is None else v["faithfulness"] == 1.0
        return {**c, "judged_supported": said, "error": v.get("error") or ("no claim checked" if said is None else None),
                "model": v.get("model")}

    with providers.use(provider):
        rows = _map(one, _load("judge_eval.json", "cases"), PACED)
    ok = [r for r in rows if not r["error"]]
    return ({"n": len(rows), "errors": len(rows) - len(ok),
             "accuracy": m.mean(r["judged_supported"] == r["supported"] for r in ok),
             "hallucinations_caught": m.mean(not r["judged_supported"] for r in ok if not r["supported"]),
             "good_claims_rejected": m.mean(not r["judged_supported"] for r in ok if r["supported"]),
             "models": sorted({r["model"] for r in ok})}, rows)


# ── rag: real chat turns, then judged (live) ──────────────────────────────────
def suite_rag(provider: str, limit: int, saved: str | None = None, answer_by: str = "any") -> tuple[dict, list[dict]]:
    from backend.core.auth import LOCAL_OWNER
    from evals import rag as eval_rag

    items = [q for q in _load("rag_eval.json", "questions") if q.get("live")]
    if limit:                       # spread over the file so a small run still mixes question types
        step = max(1.0, len(items) / limit)
        items = [items[int(i * step)] for i in range(min(limit, len(items)))]

    kept = {r["id"]: r for r in json.loads(Path(saved).read_text(encoding="utf-8"))["rows"]["rag"]
            if not r["error"]} if saved else {}

    async def answers() -> list[dict]:
        gate = asyncio.Semaphore(PACED)

        async def one(item: dict) -> dict:
            if item["id"] in kept:
                return kept[item["id"]]
            async with gate:
                row = await eval_rag.run_question(item, {"n": 0}, LOCAL_OWNER)
                if row["error"]:            # one retry after the per-minute window; a second failure is reported
                    await asyncio.sleep(65)
                    row = await eval_rag.run_question(item, {"n": 0}, LOCAL_OWNER)
                return row
        return await asyncio.gather(*(one(i) for i in items))

    with providers.use(answer_by):
        rows = asyncio.run(answers())
    subject = {i["id"]: i["subject"] for i in items}
    history = {i["id"]: i.get("history") for i in items}

    def score(r: dict) -> dict:
        cited = [b for n, b in enumerate(r["blocks"], 1) if n in r["cited"]]
        rest = [b for n, b in enumerate(r["blocks"], 1) if n not in r["cited"]]
        texts = lambda bs: eval_rag._page_texts(subject[r["id"]], bs)  # noqa: E731
        ref = "\n\n".join(texts([(g["source"], *g["pages"]) for g in r["gold"]]))
        question = r["question"]
        if history.get(r["id"]):    # a follow-up means nothing without the turns before it
            question = "\n".join(f"{t['role']}: {t['content']}" for t in history[r["id"]]) + f"\nuser: {question}"
        return judge_mod.judge(question, r["answer"], texts(cited) + texts(rest), ref, attempts=ATTEMPTS)

    # An abstention has no claims to check, and an out-of-scope question has no gold material.
    todo = [r for r in rows if not r["error"] and r["answer"] and not r["expect_abstain"] and not r["abstained"]]
    with providers.use(provider):
        for r, v in zip(todo, _map(score, todo, PACED)):
            r["judge"] = v
    ok = [r for r in rows if not r["error"]]
    judged = [r["judge"] for r in todo if "error" not in r["judge"]]
    faith = [v["faithfulness"] for v in judged if v["faithfulness"] is not None]
    base = eval_rag.summarise(ok) if ok else {}
    timed = {k: [r[k] / 1000 for r in ok if r.get(k) is not None] for k in ("ttft_ms", "total_ms")}
    return ({"n": len(rows), "errors": len(rows) - len(ok), "judged": len(judged), "unjudged": len(todo) - len(judged),
             "faithfulness": m.mean(faith), "faithfulness_ci95": m.bootstrap_ci(faith),
             "answers_with_unsupported_claim": m.mean(bool(v["unsupported"]) for v in judged),
             "relevance_1to5": m.mean(v["relevance"] for v in judged),
             "completeness_1to5": m.mean(v["completeness"] for v in judged),
             "hit@8": base.get("hit@8", {}).get("pipeline"), "citation_validity": base.get("citation_validity"),
             "abstain_on_oos": base.get("abstain_on_oos"), "false_abstain": base.get("false_abstain_inscope"),
             "extra_search_rate": m.mean(r["step_kinds"].count("retrieve") > 1 for r in ok),
             "ttft_s_p50": eval_rag._p(timed["ttft_ms"], 0.5), "ttft_s_p95": eval_rag._p(timed["ttft_ms"], 0.95),
             "total_s_p50": eval_rag._p(timed["total_ms"], 0.5), "total_s_p95": eval_rag._p(timed["total_ms"], 0.95),
             "answer_models": sorted({(r["llm"] or {}).get("label", "?") for r in ok}),
             "judge_models": sorted({v["model"] for v in judged})}, rows)


# ── driver ────────────────────────────────────────────────────────────────────
def _fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, tuple):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_fmt(x)}" for k, x in v.items())
    return "n/a" if v is None else str(v)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__.split("\n")[0])
    ap.add_argument("--suite", action="append", choices=sorted({*OFFLINE, *LIVE}), help="repeatable; default: all for the mode")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="call the real models (spends tokens)")
    mode.add_argument("--fake", action="store_true", help="live code path against the local fake providers")
    ap.add_argument("--judge-provider", default="haiku",
                    help="haiku (Claude Code CLI subscription), any, or provider[:model] such as gemini:gemini-3.1-flash-lite")
    ap.add_argument("--model", default="haiku", help="model that plays the app's part: haiku, any (the app's own chain), or provider[:model]")
    ap.add_argument("--limit", type=int, default=0, help="rag: only N questions")
    ap.add_argument("--answers", metavar="PATH", help="rag: reuse the answers of an earlier --json file")
    ap.add_argument("--check", action="store_true", help="fail when a metric crosses evals/thresholds.json")
    ap.add_argument("--json", metavar="PATH", help="write metrics and per-case rows")
    args = ap.parse_args(argv)
    online = args.live or args.fake
    judge_by = "any" if args.fake else args.judge_provider
    answer_by = "any" if args.fake or not online else args.model
    suites = args.suite or list(LIVE if online else OFFLINE)
    wrong = [s for s in suites if s not in (LIVE if online else OFFLINE)]
    if wrong:
        ap.error(f"{', '.join(wrong)}: not available {'with --live/--fake' if online else 'offline; add --live'}")
    if args.fake and args.check:
        ap.error("--fake answers are canned; its numbers must not be checked")

    os.environ["MONGODB_URI"] = ""  # evals must never write to the app's real database
    from evals import rag as eval_rag

    server: subprocess.Popen | None = None
    if online:
        if args.fake:
            eval_rag.FAKE_PORT = eval_rag._free_port()
        eval_rag._setup_env("fake" if args.fake else "live")
        server = eval_rag._start_fake_server() if args.fake else None
    metrics: dict = {}
    details: dict = {}
    try:
        for name in suites:
            t0 = time.perf_counter()
            run_suite = {"retrieval": suite_retrieval, "pipeline": suite_pipeline, "router": lambda: suite_router(online),
                         "grader": lambda: suite_grader(online), "judge": lambda: suite_judge(judge_by),
                         "rag": lambda: suite_rag(judge_by, args.limit, args.answers, answer_by)}
            if online and name in ("router", "grader"):
                with providers.use(answer_by), _record_models() as seen:
                    res, rows = run_suite[name]()
                res["models"] = sorted(seen)
            else:
                res, rows = run_suite[name]()
            details[name] = rows
            metrics.update({f"{name}.{k}": v for k, v in res.items()})
            print(f"\n{name}  ({time.perf_counter() - t0:.1f} s)")
            for k, v in res.items():
                print(f"  {k:<32} {_fmt(v)}")
    finally:
        if server is not None:
            server.terminate()
    if args.fake:
        print("\nFake providers: canned answers, so these numbers say nothing about quality.")
    if args.json:
        Path(args.json).write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "mode": "live" if args.live else "fake" if args.fake else "offline",
                                               "metrics": metrics, "rows": details}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.json}")
    if args.check:
        rules = json.loads(THRESHOLDS.read_text(encoding="utf-8"))["live" if args.live else "offline"]
        problems = m.check(metrics, rules)
        print("\nGATE " + ("FAILED\n  " + "\n  ".join(problems) if problems else "passed"))
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
