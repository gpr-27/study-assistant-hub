"""Second opinion on faithfulness: score saved answers with Ragas and compare with our own judge.

    uv run --isolated --with ragas==0.4.4 --with scikit-learn==1.10.0 --with langchain==1.7.1 \\
      --with langchain-core==1.9.6 --with langchain-community==0.4.2 --with langchain-openai==1.8.11 \\
      --with instructor==1.18.0 --with openai==3.76.1 --with datasets==5.2.0 \\
      python -m evals.ragas_check evals/results/benchmark/<run>.json

The versions are pinned because Ragas leaves them open. The app needs none of these (about 100 packages).

Ragas has no "disclosed" label, so a claim the answer openly marks as general knowledge counts as
unsupported there. See docs/decisions/0001-evaluation-frameworks.md.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

os.environ["RAGAS_DO_NOT_TRACK"] = "true"            # must be set before ragas is imported

from ragas.llms.base import InstructorBaseRagasLLM  # noqa: E402
from ragas.metrics.collections import Faithfulness  # noqa: E402

from evals import judge as judge_mod  # noqa: E402
from evals import metrics as m  # noqa: E402
from evals import providers  # noqa: E402
from evals.run import DATA, ROOT, _map  # noqa: E402


class ChainLLM(InstructorBaseRagasLLM):
    """Ragas on whatever model ``llm_chain`` currently points at, with no hidden retries."""

    def __init__(self) -> None:
        self.last = None

    def generate(self, prompt, response_model):
        from backend.llm import llm_chain
        from backend.services.llm_json import extract_json_object

        res = llm_chain.chat("Reply with one JSON object and nothing else.", [{"role": "user", "content": prompt}],
                             max_tokens=3000, temperature=0.0, json_mode=True)
        self.last = response_model.model_validate(extract_json_object(res.text))
        return self.last

    async def agenerate(self, prompt, response_model):
        return await asyncio.to_thread(self.generate, prompt, response_model)


def score(question: str, answer: str, passages: list[str]) -> dict:
    llm = ChainLLM()
    try:
        value = Faithfulness(llm=llm).score(user_input=question, response=answer,
                                            retrieved_contexts=judge_mod.clip_passages(passages)).value
    except Exception as exc:  # noqa: BLE001 - counted as an error, never scored
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}
    if value != value:
        return {"error": "no statement checked"}
    return {"faithfulness": value, "unsupported": [s.statement for s in llm.last.statements if not s.verdict]}


def main(path: str) -> int:
    from evals import rag as eval_rag

    questions = {q["id"]: q for s in ("development", "validation", "held_out")
                 for q in json.loads((DATA / "benchmark" / f"{s}.json").read_text(encoding="utf-8"))["questions"]}
    rows = [r for r in json.loads(Path(path).read_text(encoding="utf-8"))["rows"]
            if (r.get("judge") or {}).get("faithfulness") is not None]

    def one(r: dict) -> dict:
        q = questions[r["id"]]
        order = [b for n, b in enumerate(r["blocks"], 1) if n in r["cited"]] + r["blocks"]
        text = "\n".join([*(f"{t['role']}: {t['content']}" for t in q["history"]), q["question"]])
        return score(text, r["answer"], eval_rag._page_texts(q["subject"], [tuple(b) for b in order]))

    with providers.haiku():
        got = _map(one, rows)
    pairs = [(r["judge"], g) for r, g in zip(rows, got) if "error" not in g]
    ours, theirs = [a["faithfulness"] for a, _ in pairs], [b["faithfulness"] for _, b in pairs]
    flag = [(bool(a["unsupported"]), bool(b["unsupported"])) for a, b in pairs]
    out = {"n": len(pairs), "errors": len(rows) - len(pairs), "our_judge": m.mean(ours), "ragas": m.mean(theirs),
           "mean_abs_difference": m.mean(abs(a - b) for a, b in zip(ours, theirs)),
           "same_verdict_any_unsupported": m.mean(float(a == b) for a, b in flag),
           "model": providers.HAIKU, "source": Path(path).name}
    print(json.dumps(out, indent=1))
    (ROOT / "evals" / "results" / "ragas_check.json").write_text(json.dumps(
        {**out, "rows": [{"id": r["id"], "ours": r["judge"]["faithfulness"], "ragas": g} for r, g in zip(rows, got)]},
        indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
