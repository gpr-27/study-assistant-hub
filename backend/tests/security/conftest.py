"""Fixtures: a two-tenant world (a victim with data everywhere, and an attacker) on the REAL app."""
from __future__ import annotations

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient

from backend.core import auth, config
from backend.llm import llm_chain
from backend.main import app
from backend.rag import documents
from backend.services import attempts, chat, insights, library, prefs, progress
from backend.storage import db
from backend.tests.helpers.routes_mongo import Mongo

VICTIM, ATTACKER = "user_victim", "user_attacker"
SECRET = "VICTIM-SECRET-7f3a"


def _reset_state() -> None:
    attempts.clear_memory()
    db._epochs.clear()
    db.clear_list_cache()
    db.clear_snapshots()
    progress.clear_cache()
    library.clear_cache()
    insights._cache.clear()
    prefs.reset_for_tests()
    documents.forget_remote_subjects()
    chat._STATE.clear()
    chat._LOCAL.clear()


@pytest.fixture()
def raw_client():
    """The real app with NO identity override; server errors come back as 500 responses."""
    app.dependency_overrides.pop(auth.current_owner, None)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture()
def world(monkeypatch, tmp_path):
    """Victim + attacker. ``world.client`` speaks as the attacker; any LLM call is recorded as a failure."""
    _reset_state()
    mongo = Mongo()
    monkeypatch.setattr(db, "_get_db", lambda: mongo)
    monkeypatch.setattr(db, "is_enabled", lambda: True)
    monkeypatch.setattr(db, "_gridfs", lambda: None)
    monkeypatch.setattr(db, "_index_gridfs", lambda: None)
    monkeypatch.setattr(db, "list_user_subjects", lambda owner: ["Private"] if owner == VICTIM else [])
    monkeypatch.setattr(db, "has_no_uploads", lambda owner: False)
    monkeypatch.setattr(config, "PERSISTENCE_ENABLED", True)

    docs = tmp_path / "documents"
    private = docs / f"user__{VICTIM}__Private"
    private.mkdir(parents=True)
    (private / "secret.pdf").write_bytes(b"%PDF-1.4 " + SECRET.encode())
    (docs / "Mathematics").mkdir()
    monkeypatch.setattr(documents, "DOCUMENTS_DIR", docs)

    llm_calls: list = []

    def _no_llm(*args, **kwargs):
        llm_calls.append(args)
        raise llm_chain.LLMChainError("no provider in security tests", status=503, attempts=[])

    monkeypatch.setattr(llm_chain, "chat", _no_llm)

    ids = {}
    for kind in db.KINDS:
        doc = {"owner": VICTIM, "title": SECRET, "label": SECRET, "mode": "topic", "topic": SECRET, "created_at": db.now(),
               "attempt_id": "victim-attempt-1", "result": {"title": SECRET, "attempt_id": "victim-attempt-1"},
               "messages": [{"role": "user", "content": SECRET, "id": "aaaaaaaa"},
                            {"role": "assistant", "content": SECRET, "id": "bbbbbbbb"}],
               "cards": [{"id": "card0001", "type": "basic", "front": SECRET, "back": SECRET, "tags": [], "starred": True}],
               "questions": [{"question": "Q?", "options": {"A": SECRET, "B": "b", "C": "c", "D": "d"}, "correct": "A"}],
               "srs": {}, "srs_due": "2000-01-01", "ver": 0}
        ids[kind] = str(mongo[kind].insert_one(doc).inserted_id)
    mongo["teachback_sessions"].insert_one({"_id": "victimteachback", "owner": VICTIM, "messages": [], "exchanges": 0,
                                            "persona": SECRET, "concept": SECRET, "label": SECRET, "mode": "topic"})
    upload_id = "V" * 32
    mongo["upload_sessions"].insert_one({"_id": upload_id, "owner": VICTIM, "subject": "Private", "filename": SECRET,
                                         "size": 5, "chunk_size": 5, "total_chunks": 1, "state": "open",
                                         "created_at": db.now()})
    mongo["chat_pdfs"].insert_one({"_id": ids["chats"], "owner": VICTIM, "chunks": [{"text": SECRET}]})

    class World:
        pass

    w = World()
    w.mongo, w.ids, w.upload_id, w.docs, w.llm_calls = mongo, ids, upload_id, docs, llm_calls
    w.chat_token = chat._mint(VICTIM, "topic", SECRET, None, SECRET, ids["chats"]).id
    w.unknown_id = str(ObjectId())
    app.dependency_overrides[auth.current_owner] = lambda: ATTACKER
    w.client = TestClient(app, raise_server_exceptions=False)
    yield w
    app.dependency_overrides.pop(auth.current_owner, None)
    _reset_state()
