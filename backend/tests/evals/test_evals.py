"""The evaluation package: scoring maths, judge parsing, dataset integrity and the regression gate."""
import json
import unittest
from unittest import mock

from backend.llm import llm_chain
from backend.services import chat_tools
from evals import judge, providers, run
from evals import metrics as m


def _reply(labels, relevance=5, completeness=4):
    return json.dumps({"claims": [{"claim": f"c{i}", "label": x} for i, x in enumerate(labels)],
                       "relevance": relevance, "completeness": completeness})


class MetricTests(unittest.TestCase):
    def test_tool_scores(self):
        s = m.tool_scores([["quiz"], ["quiz", "plan"], []], [["quiz"], ["quiz"], ["exam"]])
        self.assertAlmostEqual(s["exact_match"], 1 / 3)
        self.assertEqual((s["micro"]["tp"], s["micro"]["fp"], s["micro"]["fn"]), (2, 1, 1))
        self.assertEqual(s["per_tool"]["plan"]["f1"], 0.0)
        self.assertEqual(s["per_tool"]["quiz"]["f1"], 1.0)

    def test_weighted_kappa_known_values(self):
        self.assertEqual(m.weighted_kappa([0, 1, 2], [0, 1, 2], 3), 1.0)
        self.assertEqual(m.weighted_kappa([0, 2], [2, 0], 3), -1.0)
        self.assertIsNone(m.weighted_kappa([1, 1], [1, 1], 3))      # no variation: undefined, not perfect

    def test_grading_scores(self):
        s = m.grading_scores([1.0, 0.5, 0.0], [0.8, 0.5, 0.5])
        self.assertAlmostEqual(s["mae"], 0.7 / 3)
        self.assertAlmostEqual(s["bias"], 0.1)
        self.assertAlmostEqual(s["within_tolerance"], 2 / 3)

    def test_bootstrap_ci_brackets_the_mean(self):
        lo, hi = m.bootstrap_ci([0.0, 1.0] * 20)
        self.assertTrue(lo < 0.5 < hi)
        self.assertIsNone(m.bootstrap_ci([1.0]))

    def test_check_flags_regressions_and_vanished_metrics(self):
        rules = {"a.x": {"min": 0.9}, "a.y": {"max": 0.1}, "a.gone": {"min": 0}, "b.z": {"min": 1}}
        self.assertEqual(len(m.check({"a.x": 0.8, "a.y": 0.2}, rules)), 3)
        self.assertEqual(m.check({"a.x": 0.9, "a.y": 0.1, "a.gone": 0}, rules), [])


class JudgeTests(unittest.TestCase):
    def test_score_is_computed_from_claims_and_ignores_disclosed(self):
        v = judge.parse(_reply(["supported", "supported", "unsupported", "disclosed"]))
        self.assertAlmostEqual(v["faithfulness"], 2 / 3)
        self.assertEqual(v["unsupported"], ["c2"])

    def test_bad_replies_are_unusable_not_scored(self):
        for raw in ("", "sorry", '{"claims": []}', _reply(["maybe"]), _reply(["supported"], relevance=9)):
            self.assertIsNone(judge.parse(raw), raw)

    def test_no_claims_means_no_faithfulness_score(self):
        self.assertIsNone(judge.parse(_reply([]))["faithfulness"])

    def test_provider_failure_is_reported(self):
        with mock.patch.object(llm_chain, "chat", side_effect=llm_chain.LLMChainError("down")):
            self.assertIn("error", judge.judge("q", "a", ["p"]))

    def test_pin_leaves_one_model_and_restores_the_chain(self):
        before = llm_chain.STEPS
        with self.assertRaises(RuntimeError), providers.pin("groq", "openai/gpt-oss-20b"):
            self.assertEqual({(s.provider, s.models) for s in llm_chain.STEPS}, {("groq", ("openai/gpt-oss-20b",))})
            raise RuntimeError
        self.assertIs(llm_chain.STEPS, before)

    def test_haiku_replaces_the_chain_only_inside_the_block(self):
        reply = mock.Mock(stdout=json.dumps({"result": "ok", "usage": {"input_tokens": 3, "output_tokens": 1}}))
        real = llm_chain.chat
        with mock.patch("evals.providers.subprocess.run", return_value=reply) as call, providers.haiku():
            res = llm_chain.chat("s", [{"role": "user", "content": "hi"}], json_mode=True, max_tokens=5)
        self.assertEqual((res.text, res.model, res.usage["total_tokens"]), ("ok", providers.HAIKU, 4))
        self.assertNotIn("ANTHROPIC_API_KEY", call.call_args.kwargs["env"])
        self.assertIs(llm_chain.chat, real)

    def test_clip_keeps_order_and_drops_duplicates(self):
        self.assertEqual(judge.clip_passages(["aa", "aa", "bb", "cc"], limit=4), ["aa", "bb"])


class DatasetTests(unittest.TestCase):
    def test_router_cases(self):
        cases = run._load("router_eval.json", "cases")
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        for c in cases:
            self.assertLessEqual(set(c["tools"]), set(chat_tools._TOOL_ROUTES), c["id"])
            self.assertLessEqual(set(c["params"]), {"count", "days", "difficulty"}, c["id"])

    def test_grader_and_judge_cases(self):
        for item in run._load("grader_eval.json", "items"):
            for a in item["answers"]:
                self.assertTrue(0 <= a["gold"] <= 1, item["id"])
        labels = [c["supported"] for c in run._load("judge_eval.json", "cases")]
        self.assertEqual(labels.count(True), labels.count(False))   # balanced: always-yes scores 50 %


class RunnerTests(unittest.TestCase):
    def test_live_router_counts_provider_errors_separately(self):
        def detect(message):
            if message.startswith("Make me a quiz"):
                raise llm_chain.LLMChainError("down")
            return next(([{"tool": t, **c["params"]} for t in c["tools"]] for c in cases if c["message"] == message), None)

        cases = run._load("router_eval.json", "cases")
        with mock.patch.object(chat_tools, "detect_intent", side_effect=detect):
            res, _rows = run.suite_router(live=True)
        self.assertEqual((res["errors"], res["exact_match"], res["param_accuracy"]), (1, 1.0, 1.0))

    def test_live_grader_excludes_fallback_marks(self):
        with mock.patch.object(llm_chain, "chat", side_effect=llm_chain.LLMChainError("down")):
            res, _rows = run.suite_grader(live=True)
        self.assertEqual(res["errors"], res["n"])
        self.assertNotIn("mae", res)

    def test_every_offline_threshold_names_a_real_metric(self):
        results = {}
        for name, res in (("retrieval", run.suite_retrieval()[0]), ("pipeline", run.suite_pipeline()[0]), ("router", run.suite_router(False)[0]),
                          ("grader", run.suite_grader(False)[0])):
            results.update({f"{name}.{k}": v for k, v in res.items()})
        rules = json.loads(run.THRESHOLDS.read_text())["offline"]
        self.assertLessEqual(set(rules), set(results))
        self.assertEqual(m.check(results, rules), [])



    def test_repeats_are_averaged_per_question_before_comparing(self):
        from evals.benchmark import compare, per_question

        def run(**marks):
            return [{"id": q, "category": "near_miss" if q == "gap" else "single", "grade": {"correct": ok}} for q, ok in marks.items()]
        now, old = [run(a=True, b=True, gap=False), run(a=False, b=True)], [run(a=False, b=True), run(a=False, b=True)]
        self.assertEqual(per_question(now), {"a": 0.5, "b": 1.0})
        self.assertEqual((compare(now, old)["questions"], compare(now, old)["difference"]), (2, 0.25))
