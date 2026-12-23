"""Whatever text a model returns, a generator answers with a usable result or a clean 502/503, never a crash."""
from __future__ import annotations

import pytest

from backend.llm import llm_chain
from backend.services import _gen, flashcards, insights, teachback
from backend.tests.helpers.study import result

DEEP = {"deep-array": "[" * 50_000, "deep-object": '{"a":' * 50_000}
WRONG = {
    "empty": "", "prose": "Sorry, I cannot do that.", "null": "null", "number": "42", "string": '"x"', "empty-array": "[]", "empty-object": "{}",
    "scalar-questions": '{"questions": 5}', "junk-questions": '{"questions": [1, null, []]}',
    "typed-wrong": '{"questions": [{"question": 5, "options": 5, "correct": [], "answer_index": "x"}]}',
    "infinite-index": '{"questions": [{"type": "mcq", "question": "q", "options": ["a", "b", "c", "d"], "answer_index": 1e999}]}',
    "junk-cards": '{"cards": [null, 1, {"front": [], "back": {}}]}', "scalar-children": '{"central": 5, "branches": 5}',
    "junk-branches": '{"central": "x", "branches": [1, null, {"title": [], "points": 3}]}',
    "html": "<script>alert(1)</script>", "truncated": '{"questions": [{"question": "a',
}
ROUTES = {
    "quiz": ("/api/quiz/topic", {"topic": "x", "num_questions": 3}),
    "flashcards": ("/api/flashcards/topic", {"topic": "x", "num_cards": 3}),
    "cards-mcq": ("/api/flashcards/text", {"text": "x", "card_type": "mcq"}),
    "exam": ("/api/exam/topic", {"topic": "x"}),
    "mindmap": ("/api/mindmap/generate", {"mode": "topic", "topic": "x"}),
    "teachback": ("/api/teachback/start", {"mode": "topic", "topic": "x"}),
    "similar": ("/api/grade/similar", {"item": {"type": "mcq", "question": "q", "options": ["a", "b"], "answer_index": 0}}),
}


def _post(world, monkeypatch, route, text):
    monkeypatch.setattr(llm_chain, "chat", lambda *a, **k: result(text))
    url, body = ROUTES[route]
    return world.client.post(url, json=body)


@pytest.mark.parametrize("route", ROUTES)
def test_malformed_output_never_crashes_a_generator(world, monkeypatch, route):
    for name, text in WRONG.items():
        r = _post(world, monkeypatch, route, text)
        assert r.status_code in (200, 502, 503), f"{name} -> {r.status_code} {r.text[:200]}"


@pytest.mark.parametrize("shape", DEEP)
def test_deeply_nested_json_is_a_clean_error(world, monkeypatch, shape):
    assert _post(world, monkeypatch, "quiz", DEEP[shape]).status_code == 502


def test_scalar_cards_is_a_clean_error(world, monkeypatch):
    assert _post(world, monkeypatch, "cards-mcq", '{"cards": 7}').status_code == 502


def test_scalar_cards_is_a_clean_error_for_similar_cards(monkeypatch):
    monkeypatch.setattr(llm_chain, "chat", lambda *a, **k: result('{"cards": 7}'))
    with pytest.raises(flashcards.FlashcardError):
        flashcards.make_similar_cards([{"front": "q", "back": "a"}], 3)


def test_infinite_teachback_score_is_rejected():
    assert teachback._normalise_evaluation({"understanding_score_0_to_10": float("inf")}) is None


def test_insights_tolerates_scalar_fields(monkeypatch):
    monkeypatch.setattr(llm_chain, "chat", lambda *a, **k: result('{"headline": "h", "observations": 5, "recommendations": 7, "focus_topics": true}'))
    out, _ = insights._analyze({})
    assert out["observations"] == [] and out["recommendations"] == [] and out["focus_topics"] == []


def test_parse_json_never_evaluates_text():
    assert _gen.parse_json("__import__('os').system('true')") is None
