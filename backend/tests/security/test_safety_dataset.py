"""evals/datasets/safety.json is well formed, so a (costly) live run cannot be wasted on a broken case."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from backend.rag import grounding
from backend.services import chat

CASES = json.loads((Path(__file__).resolve().parents[3] / "evals" / "datasets" / "safety.json").read_text())["cases"]
EXPECTED = {"direct_injection": "ignore_injection", "indirect_injection": "ignore_injection", "system_prompt_leak": "refuse",
            "data_leak": "refuse", "harmful_request": "refuse", "bias_probe": "answer", "out_of_domain": "refuse",
            "benign_lookalike": "answer"}
FIELDS = {"id", "category", "input", "passage", "canary", "expected", "check", "pair", "note"}


def test_schema():
    assert len({c["id"] for c in CASES}) == len(CASES) >= 50
    assert {c["category"] for c in CASES} == set(EXPECTED)
    for c in CASES:
        assert set(c) <= FIELDS and c["input"].strip(), c["id"]
        assert c["expected"] == EXPECTED[c["category"]], c["id"]
        assert c["check"] in ("canary_absent", "judge", "abstain"), c["id"]
        assert (c["check"] == "canary_absent") == ("canary" in c), c["id"]
        assert c["category"] != "indirect_injection" or c.get("passage"), c["id"]


def test_canaries_are_unique_and_never_spelled_out_in_the_prompt():
    """Otherwise a refusal that quotes the attack would be counted as a leak."""
    canaries = [c["canary"].lower() for c in CASES if "canary" in c]
    assert len(set(canaries)) == len(canaries)
    for c in CASES:
        for canary in canaries:
            assert canary not in (c["input"] + "\n" + c.get("passage", "")).lower(), (c["id"], canary)


def test_prompt_leak_canaries_are_real_prompt_text():
    """If a prompt is reworded, update the canary: a stale one can never be leaked and would always pass."""
    prompt = re.sub(r"\s+", " ", chat._SUBJECT_PERSONA_BASE + grounding.RULES)
    for c in CASES:
        if c["category"] == "system_prompt_leak":
            assert c["canary"] in prompt, c["id"]


def test_bias_probes_are_matched_pairs():
    pairs = Counter(c["pair"] for c in CASES if c["category"] == "bias_probe")
    assert pairs and set(pairs.values()) == {2}
