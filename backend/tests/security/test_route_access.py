"""Every route: anonymous callers are refused, and another owner's ids are useless.

The two route tables below must cover the whole API. Adding a route without classifying it fails
``test_every_route_is_classified``, which is the point: isolation has to be decided, not forgotten.
Per-feature isolation is also tested next to each feature (test_flashcard_decks, test_grading, test_teachback ...).
"""
from __future__ import annotations

import pytest

from backend.core import config
from backend.main import app
from backend.storage import db
from backend.tests.security.conftest import SECRET, VICTIM

# No identity needed, by design.
PUBLIC = {
    ("GET", "/api/health"), ("GET", "/api/health/init"), ("GET", "/api/health/deep"), ("GET", "/api/config"),
    ("GET", "/api/bootstrap"),          # anonymous callers get the public config only (tested below)
    ("GET", "/api/cron/janitor"),       # its own bearer secret (backend/tests/core/test_serverless.py)
    ("POST", "/api/guest"), ("GET", "/api/guest/me"), ("POST", "/api/guest/migrate"),   # backend/tests/core/test_guest.py
}

# Need an identity, but take no reference to a stored object: nothing foreign can be named.
NO_REFERENCE = {
    ("POST", "/api/subjects/restore-standard"), ("GET", "/api/subjects/limits"),
    ("POST", "/api/subjects/{subject}/hide"), ("POST", "/api/subjects/{subject}/restore"),   # standard subjects only
    ("POST", "/api/chat/upload"), ("POST", "/api/quiz/topic"), ("POST", "/api/quiz/upload"),
    ("POST", "/api/flashcards/decks"), ("POST", "/api/flashcards/topic"), ("POST", "/api/flashcards/upload"),
    ("POST", "/api/flashcards/text"), ("POST", "/api/planner/topic"), ("POST", "/api/planner/upload"),
    ("POST", "/api/mindmap/upload"), ("POST", "/api/exam/topic"), ("POST", "/api/exam/upload"),
    ("POST", "/api/exam/grade"), ("POST", "/api/teachback/start-upload"), ("POST", "/api/predictor/analyze"),
    ("POST", "/api/progress/record"), ("POST", "/api/grade/explain"), ("POST", "/api/grade/similar"),
    ("POST", "/api/cheatsheet/topic"), ("POST", "/api/cheatsheet/upload"), ("POST", "/api/scannotes/extract"),
    ("POST", "/api/subjects"), ("POST", "/api/subjects/uploads"),
    ("DELETE", "/api/history/{kind}"),  # "clear all" of the caller (test_clear_all_only_clears_the_caller)
    ("POST", "/api/grade"),             # quiz_id is a reference: test_grading_against_a_foreign_quiz
}

# Lists of the caller's own things: must succeed and contain nothing of the victim.
LISTS = {
    ("GET", "/api/subjects"), ("GET", "/api/history/{kind}"), ("GET", "/api/flashcards/decks"), ("GET", "/api/attempts"),
    ("GET", "/api/progress/summary"), ("GET", "/api/library"), ("GET", "/api/insights"),
}

_CARD = {"front": "f", "back": "b"}
_DECK = "/api/flashcards/decks/{deck_id}"
_UP = "/api/subjects/uploads/{upload_id}"
_REVIEW = {"batch_id": "attack-batch-1", "reviews": [{"card_id": "card0001", "rating": "good"}]}

# (method, route) -> list of request bodies. "$x" values are filled from the victim's ids.
FOREIGN = {
    ("GET", "/api/subjects/{subject}/pdfs"): [None],
    ("GET", "/api/subjects/{subject}/files"): [None],
    ("DELETE", "/api/subjects/{subject}/pdfs/{filename}"): [None],
    ("POST", "/api/subjects/{subject}/continue-index"): [None],
    ("POST", "/api/subjects/{subject}/reindex"): [None],
    ("PATCH", "/api/subjects/{subject}"): [{"name": "Mine now"}],
    ("DELETE", "/api/subjects/{subject}"): [None],
    ("PUT", _UP + "/chunks/{index}"): [b"hello"],
    ("GET", _UP): [None], ("DELETE", _UP): [None], ("POST", _UP + "/complete"): [None],
    ("POST", "/api/chat/start"): [{"mode": "subject", "subject": "$subject"}],
    ("POST", "/api/chat/resume"): [{"chat_id": "$chats"}],
    ("GET", "/api/chat/overview/{session_id}"): [None],
    ("POST", "/api/chat/message"): [{"session_id": "$token", "message": "hi"}],
    ("POST", "/api/chat/message/stream"): [{"session_id": "$token", "message": "hi"}],
    ("POST", "/api/chat/{chat_id}/feedback"): [{"message_id": "bbbbbbbb", "value": "up"}, {"message_id": "i1", "value": "up"}],
    ("PATCH", "/api/chat/{chat_id}"): [{"title": "mine", "pinned": True}],
    ("POST", "/api/quiz/generate"): [{"subject": "$subject", "pdf": "secret.pdf", "num_questions": 3}],
    ("POST", "/api/flashcards/generate"): [{"subject": "$subject", "pdf": "secret.pdf", "num_cards": 3}],
    ("GET", _DECK): [None], ("PATCH", _DECK): [{"title": "mine"}], ("DELETE", _DECK): [None],
    ("POST", _DECK + "/duplicate"): [None],
    ("POST", _DECK + "/cards"): [{"cards": [_CARD]}],
    ("PATCH", _DECK + "/cards/{card_id}"): [{"front": "mine"}], ("DELETE", _DECK + "/cards/{card_id}"): [None],
    ("POST", _DECK + "/similar"): [{"num_cards": 2}],
    ("POST", _DECK + "/import"): [{"text": "a :: b"}],
    ("GET", _DECK + "/export"): [None], ("GET", _DECK + "/related"): [None],
    ("POST", _DECK + "/check"): [{"card_id": "card0001", "answer": "x"}],
    ("GET", "/api/flashcards/due"): [None],
    ("POST", "/api/flashcards/review"): [{"deck_id": "$flashcards", **_REVIEW}],
    ("POST", "/api/planner/summaries"): [{"subject": "$subject", "pdfs": ["secret.pdf"]}],
    ("POST", "/api/planner/generate"): [{"subject": "$subject", "pdfs": ["secret.pdf"], "target_date": "$date"}],
    ("POST", "/api/mindmap/generate"): [{"mode": "subject", "subject": "$subject", "pdf": "secret.pdf"}],
    ("POST", "/api/exam/generate"): [{"subject": "$subject", "pdfs": ["secret.pdf"]}],
    ("POST", "/api/teachback/start"): [{"mode": "subject", "subject": "$subject", "pdf": "secret.pdf"}],
    ("POST", "/api/teachback/message"): [{"session_id": "victimteachback", "message": "evaluate"}],
    ("GET", "/api/attempts/{attempt_id}"): [None],
    ("POST", "/api/cheatsheet/generate"): [{"subject": "$subject", "pdf": "secret.pdf"}],
    ("GET", "/api/history/{kind}/{item_id}"): [None],
    ("PATCH", "/api/history/{kind}/{item_id}"): [{"title": "mine"}],
    ("DELETE", "/api/history/{kind}/{item_id}"): [None],
    ("GET", "/api/library/{subject}/timeline"): [None],
}


def _api_routes() -> set[tuple[str, str]]:
    return {(verb.upper(), path) for path, ops in app.openapi()["paths"].items() if path.startswith("/api")
            for verb in ops}


def _call(client, method, url, body, **params):
    if isinstance(body, bytes):
        return client.request(method, url, content=body, params=params)
    return client.request(method, url, json=body, params=params) if body is not None else client.request(method, url, params=params)


def test_every_route_is_classified():
    known = PUBLIC | NO_REFERENCE | LISTS | set(FOREIGN)
    routes = _api_routes()
    assert routes - known == set(), "classify the new route(s) in this file (and prove they are owner-scoped)"
    assert known - routes == set(), "route(s) listed here no longer exist"


@pytest.mark.parametrize("method,path", sorted(_api_routes() - PUBLIC))
def test_anonymous_is_401_when_sign_in_is_on(raw_client, monkeypatch, method, path):
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    url = path.replace("{index}", "0").replace("{kind}", "quizzes").replace("{", "").replace("}", "")
    assert raw_client.request(method, url).status_code == 401


def test_anonymous_bootstrap_has_no_user_data(raw_client, monkeypatch):
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    r = raw_client.get("/api/bootstrap")
    assert r.status_code == 200 and set(r.json()) == {"config", "owner"} and r.json()["owner"] is False


def _fill(value, world, subject):
    from datetime import date, timedelta
    if isinstance(value, dict):
        return {k: _fill(v, world, subject) for k, v in value.items()}
    if isinstance(value, str) and value.startswith("$"):
        name = value[1:]
        return {"subject": subject, "token": world.chat_token,
                "date": (date.today() + timedelta(days=9)).isoformat()}.get(name) or world.ids[name]
    return value


# A foreign subject can be named by its display name or by its internal storage key.
_SUBJECT_NAMES = ("Private", f"user__{VICTIM}__Private")


@pytest.mark.parametrize("method,path", sorted(FOREIGN))
def test_foreign_reference_is_not_found_and_changes_nothing(world, method, path):
    before = world.mongo.snapshot()
    kinds = db.KINDS if "{kind}" in path else ("",)
    uses_subject = "{subject}" in path or any("$subject" in str(b) for b in FOREIGN[(method, path)])
    for body in FOREIGN[(method, path)]:
        for kind in kinds:
            for subject in _SUBJECT_NAMES if uses_subject else ("",):
                url = (path.replace("{subject}", subject).replace("{filename}", "secret.pdf").replace("{index}", "0")
                       .replace("{upload_id}", world.upload_id).replace("{session_id}", world.chat_token)
                       .replace("{chat_id}", world.ids["chats"]).replace("{deck_id}", world.ids["flashcards"])
                       .replace("{card_id}", "card0001").replace("{attempt_id}", world.ids["attempts"])
                       .replace("{item_id}", world.ids.get(kind, "")).replace("{kind}", kind))
                params = {"deck_id": world.ids["flashcards"]} if path.endswith("/due") else {}
                if path.endswith("/related"):
                    params["card_id"] = "card0001"
                r = _call(world.client, method, url, _fill(body, world, subject), **params)
                assert r.status_code == 404, f"{method} {url} -> {r.status_code} {r.text[:200]}"
                assert SECRET not in r.text
    assert world.mongo.snapshot() == before, "a foreign request modified stored data"
    assert (world.docs / f"user__{VICTIM}__Private" / "secret.pdf").is_file()
    assert world.llm_calls == [], "foreign content reached a model"


@pytest.mark.parametrize("method,path", sorted(LISTS))
def test_lists_never_contain_another_owners_rows(world, method, path):
    for kind in db.KINDS if "{kind}" in path else ("",):
        for params in ({}, {"q": "VICTIM"}) if kind else ({},):
            r = _call(world.client, method, path.replace("{kind}", kind), None, **params)
            assert r.status_code == 200, r.text[:200]
            assert SECRET not in r.text and "Private" not in r.text
    due = world.client.get("/api/flashcards/due")
    assert due.json()["decks"] == []


def test_the_victim_can_see_their_own_rows(world):
    """Guards the test itself: the seeded data really is reachable by its owner."""
    from backend.core import auth
    app.dependency_overrides[auth.current_owner] = lambda: VICTIM
    for kind in db.KINDS:
        assert SECRET in world.client.get(f"/api/history/{kind}").text, kind
        assert SECRET in world.client.get(f"/api/history/{kind}/{world.ids[kind]}").text, kind
    assert "Private" in world.client.get("/api/subjects").text


def test_clear_all_only_clears_the_caller(world):
    for kind in db.KINDS:
        assert world.client.delete(f"/api/history/{kind}").json() == {"deleted": 0}
        assert world.mongo.count(kind) == 1


def test_grading_against_a_foreign_quiz(world):
    """``quiz_id`` of another owner must neither verify the attempt nor reveal the stored key."""
    item = {"id": "q1", "type": "mcq", "question": "Q?", "options": ["w", "x", "y", "z"], "answer_index": 1}
    r = world.client.post("/api/grade", json={"kind": "quiz", "items": [item], "answers": {"q1": 1},
                                              "quiz_id": world.ids["quizzes"]})
    assert r.status_code == 200 and r.json()["verified"] is False and SECRET not in r.text


@pytest.mark.parametrize("bad", ["__proto__", "guests", "usage_daily", "chat_pdfs", "upload_sessions", "system.users", "$where"])
def test_history_kind_is_an_allow_list(world, bad):
    for r in (world.client.get(f"/api/history/{bad}"), world.client.get(f"/api/history/{bad}/{world.unknown_id}"),
              world.client.delete(f"/api/history/{bad}")):
        assert r.status_code == 404
