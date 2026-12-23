"""Structural checks for the frozen RAG benchmark in ``evals/datasets/benchmark`` (no network, no models).

They prove the labels are consistent with the bundled index (every quote is on its gold page), the split files
are unchanged since the version was cut (sha256), and no question leaks between splits or from older eval sets.
"""
import collections
import hashlib
import json
import math
import re
import unicodedata
import unittest
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "evals" / "datasets"
BENCH = DATASETS / "benchmark"
SPLITS = ("development", "validation", "held_out")
CATEGORIES = {"single", "multi", "compare", "followup", "ambiguous", "numeric", "out_of_scope", "near_miss",
              "false_premise", "multilingual"}
UNANSWERABLE = {"out_of_scope", "near_miss"}
FIELDS = {"id", "subject", "category", "difficulty", "question", "history", "reference_answer", "key_points",
          "gold", "evidence", "answerable", "provenance"}
# Two questions count as near-duplicates when their content words overlap this much (Jaccard).
MAX_OVERLAP = 0.5
STOP = set("a an the is are was be do does did how what which when where why who whats i my me you it its in on of to "
           "for and or with that this these those can could would should if so from by at as there their they we "
           "explain define state tell about between difference".split())


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()


def tokens(text: str) -> frozenset:
    # The explicit ranges keep Devanagari and Telugu vowel signs inside their word.
    words = re.findall(r"[\w\u0900-\u097f\u0c00-\u0c7f]+", norm(text))
    return frozenset(w for w in words if w not in STOP)


def overlap(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def context(item: dict) -> str:
    """The question plus the earlier user turn, so short follow-ups are compared by meaning."""
    return " ".join([t["content"] for t in item.get("history") or [] if t["role"] == "user"] + [item["question"]])


class BenchmarkDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load(BENCH / "manifest.json")
        cls.splits = {s: load(BENCH / f"{s}.json")["questions"] for s in SPLITS}
        cls.items = [q for s in SPLITS for q in cls.splits[s]]
        cls.chunks = {s: load(ROOT / "data" / "index" / s / "chunks.json") for s in {q["subject"] for q in cls.items}}

    def test_hashes_and_counts_match_manifest(self):
        self.assertEqual(set(self.manifest["splits"]), set(SPLITS))
        self.assertEqual(self.manifest["total"], len(self.items))
        for split, info in self.manifest["splits"].items():
            with self.subTest(split=split):
                raw = (BENCH / info["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), info["sha256"],
                                 "split changed: bump the version and the manifest")
                self.assertEqual(json.loads(raw)["version"], self.manifest["version"])
                items = self.splits[split]
                self.assertEqual(info["questions"], len(items))
                self.assertEqual(info["answerable"], sum(q["answerable"] for q in items))
                for key in ("subject", "category", "difficulty"):
                    self.assertEqual(info[f"by_{key}"], dict(collections.Counter(q[key] for q in items)))

    def test_source_index_is_the_labelled_one(self):
        for subject, digest in self.manifest["source_chunks_sha256"].items():
            raw = (ROOT / "data" / "index" / subject / "chunks.json").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest, f"{subject} index changed: re-verify the labels")

    def test_records_are_well_formed(self):
        self.assertEqual(len({q["id"] for q in self.items}), len(self.items), "ids must be unique")
        for q in self.items:
            with self.subTest(id=q["id"]):
                self.assertEqual(set(q), FIELDS)
                self.assertIn(q["category"], CATEGORIES)
                self.assertIn(q["difficulty"], {"easy", "medium", "hard"})
                self.assertTrue(q["question"].strip() and q["reference_answer"].strip() and q["key_points"])
                self.assertEqual(q["answerable"], q["category"] not in UNANSWERABLE)
                self.assertEqual(q["answerable"], bool(q["gold"]))
                self.assertEqual(len(q["gold"]), len(q["evidence"]))
                self.assertEqual(bool(q["history"]), q["category"] == "followup")
                self.assertEqual([t["role"] for t in q["history"]], ["user", "assistant"] * (len(q["history"]) // 2))
                self.assertEqual(q["provenance"], "synthetic-ai-drafted, source-verified")

    def test_splits_are_stratified(self):
        for split, per_cell in zip(SPLITS, (2, 1, 3)):
            cells = collections.Counter((q["subject"], q["category"]) for q in self.splits[split])
            self.assertEqual(cells, {(s, c): per_cell for s in self.chunks for c in CATEGORIES})

    def test_evidence_is_on_its_gold_page(self):
        for q in self.items:
            for gold, quote in zip(q["gold"], q["evidence"]):
                with self.subTest(id=q["id"], quote=quote):
                    first, last = gold["pages"]
                    self.assertLessEqual(first, last)
                    texts = [norm(c["text"]) for c in self.chunks[q["subject"]]
                             if c["source"] == gold["source"] and first <= c["page"] + 1 <= last]
                    self.assertTrue(any(norm(quote) in t for t in texts))

    def test_unanswerable_terms_are_absent(self):
        absent = self.manifest["absent_terms"]
        self.assertEqual(set(absent), {q["id"] for q in self.items if not q["answerable"]})
        for q in self.items:
            corpus = norm(" ".join(c["text"] for c in self.chunks[q["subject"]]))
            for term in absent.get(q["id"], []):
                with self.subTest(id=q["id"], term=term):
                    self.assertIsNone(re.search(r"(?<!\w)" + re.escape(term), corpus))

    def test_no_near_duplicates_across_splits_or_older_sets(self):
        for a, b in combinations(SPLITS, 2):
            for x, y in product(self.splits[a], self.splits[b]):
                self.assertLess(overlap(tokens(context(x)), tokens(context(y))), MAX_OVERLAP, (x["id"], y["id"]))
        older = [context(q) for q in load(DATASETS / "rag_eval.json")["questions"]]
        for name in ("retrieval_eval", "multihop_eval"):
            older += [q["q"] for q in load(DATASETS / f"{name}.json")["queries"]]
        older += [q["question"] for q in load(DATASETS / "grader_eval.json")["items"]]
        for q, old in product(self.items, older):
            self.assertLess(overlap(tokens(context(q)), tokens(old)), MAX_OVERLAP, (q["id"], old))

    def test_numeric_answers_recompute(self):
        """Recompute the worked answers from the numbers in the question; the text must state the result."""
        text = {q["id"]: q["reference_answer"] for q in self.items}

        def matmul(a, b):
            return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]

        self.assertEqual(F(7, 10) * (1 - F(1, 4)) + F(3, 10) * F(1, 4), F(6, 10))
        base = power = [[2, 3], [-1, 2]]
        for _ in range(4):
            power = matmul(power, base)
        girls = F(comb(8, 2) * comb(4, 2), comb(12, 4)) / (1 - F(comb(8, 4), comb(12, 4)))
        heads = [F(comb(3, k), 8) for k in range(4)]
        variance = sum(k * k * p for k, p in enumerate(heads)) - sum(k * p for k, p in enumerate(heads)) ** 2
        tb = F(99, 100000) / (F(99, 100000) + F(999, 1000) * F(1, 1000))
        defect = F(1, 2) * F(1, 25) + F(1, 4) * F(1, 25) + F(1, 4) * F(1, 20)
        reds = [F(comb(8, k) * comb(4, 4 - k), comb(12, 4)) for k in range(5)]
        self.assertEqual(reds, [F(n, 495) for n in (1, 32, 168, 224, 70)])
        orders = [f"{m}×{28 // m}" for m in range(1, 29) if 28 % m == 0]
        expected = {
            "math-numeric-1": ["0.25"],
            "math-numeric-2": [str(power).replace("-", "−")],
            "math-numeric-3": [str(girls), f"{float(girls):.3f}"],
            "math-numeric-4": [str(variance), f"{math.sqrt(variance):.3f}"],
            "math-numeric-5": orders + ["1×13", "13×1"],
            "math-numeric-6": [str(tb), f"{float(tb):.3f}"],
            "math-multi-2": [str(defect), f"{float(defect):.4f}", str(F(1, 50) / defect)],
            "math-multi-5": ["224/495", "1/495", "70/495"],
            "os-numeric-1": [f"{1024 ** 2:,}", f"{1024 ** 2 - 10 ** 6:,}"],
            "os-numeric-4": ["4096"],
            "os-numeric-5": [f"= {int(math.log2(1024))} steps"],
            "os-numeric-6": [f"= {1024 // (64 // 8)} words"],
        }
        for qid, parts in expected.items():
            for part in parts:
                with self.subTest(id=qid, part=part):
                    self.assertIn(part, text[qid])


if __name__ == "__main__":
    unittest.main()
