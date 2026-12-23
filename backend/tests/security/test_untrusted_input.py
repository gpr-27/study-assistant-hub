"""Path-like names over HTTP, odd request values, expensive input and unsafe exports."""
from __future__ import annotations

import io
import math
import random

import pytest

from backend.services import deckio, subjects
from backend.tests.security.conftest import SECRET, VICTIM

_SIBLING = f"../user__{VICTIM}__Private/secret.pdf"
BAD_PDFS = [_SIBLING, _SIBLING.replace("/", "\\"), "..", "/etc/passwd", "%2e%2e%2fsecret.pdf", "secret.pdf\x00.pdf", "....//secret.pdf"]
BAD_SUBJECTS = [f"../documents/user__{VICTIM}__Private", f"Mathematics/../user__{VICTIM}__Private", "..", "/", f"user__{VICTIM}__Private",
                f"USER__{VICTIM}__Private", "Private\x00"]


def _bodies(subject: str, pdf: str):
    from datetime import date, timedelta
    day = (date.today() + timedelta(days=9)).isoformat()
    return [
        ("/api/quiz/generate", {"subject": subject, "pdf": pdf, "num_questions": 3}),
        ("/api/flashcards/generate", {"subject": subject, "pdf": pdf, "num_cards": 3}),
        ("/api/planner/summaries", {"subject": subject, "pdfs": [pdf]}),
        ("/api/planner/generate", {"subject": subject, "pdfs": [pdf], "target_date": day}),
        ("/api/mindmap/generate", {"mode": "subject", "subject": subject, "pdf": pdf}),
        ("/api/exam/generate", {"subject": subject, "pdfs": [pdf]}),
        ("/api/cheatsheet/generate", {"subject": subject, "pdf": pdf}),
        ("/api/teachback/start", {"mode": "subject", "subject": subject, "pdf": pdf}),
    ]


@pytest.mark.parametrize("subject,pdf", [("Mathematics", p) for p in BAD_PDFS] + [(s, "secret.pdf") for s in BAD_SUBJECTS])
def test_generators_cannot_be_steered_to_another_owners_file(world, subject, pdf):
    for url, body in _bodies(subject, pdf):
        r = world.client.post(url, json=body)
        assert r.status_code in (400, 404, 422), f"{url} -> {r.status_code} {r.text[:200]}"
        assert SECRET not in r.text
    assert world.llm_calls == []


def test_oversized_and_odd_ids_are_clean_errors(world):
    for bad in ("x" * 5000, "%00", "%24ne", "null", "[object Object]", "%F0%9F%92%A9"):
        for url in (f"/api/history/quizzes/{bad}", f"/api/flashcards/decks/{bad}", f"/api/attempts/{bad}", f"/api/chat/overview/{bad}"):
            assert world.client.get(url).status_code in (400, 404, 422), url[:80]


def _csv_cells(front: str) -> str:
    return deckio.export_csv([{"front": front, "back": "b", "type": "basic"}]).splitlines()[1]


def test_csv_export_neutralises_formulas():
    for cell in ("=HYPERLINK(1)", "+1+1", "-1+1", "@SUM(1)", "\t=1+1"):
        assert not _csv_cells(cell).lstrip('"').startswith(cell[0]), cell


def test_csv_export_still_round_trips():
    cards = [{"front": f, "back": b, "type": "basic", "tags": ["=t", "x"], "hint": "@h", "explanation": "", "topic": "-1"}
             for f, b in (("=A1", "-5"), ("'=A1", "''+x"), ("'quoted'", "a, \"b\"\n=c"), ("plain", "\t=1"))]
    back = deckio.parse_csv(deckio.export_csv(cards))
    assert back == cards
    assert deckio.parse_csv("front,back\n'=A1,b\n")[0]["front"] == "'=A1"        # someone else's file is left alone


def _slow_duplicates(new, existing, vecs=None):
    """The original pairwise definition of a duplicate."""
    pool, keys, out = list(existing), {deckio._key(c): c for c in existing}, []
    for i, c in enumerate(new):
        k = deckio._key(c)
        hit, how = keys.get(k), "exact"
        if hit is None:
            hit, how = next((p for p in pool if deckio._jaccard(k, deckio._key(p)) >= deckio.DUP_JACCARD), None), "similar"
        if hit is None and vecs:
            near = (p for p in pool[:1000] if sum(a * b for a, b in zip(vecs[k], vecs[deckio._key(p)])) >= deckio.DUP_COSINE)
            hit, how = next(near, None), "semantic"
        if hit is not None:
            out.append({"index": i, "match_id": hit.get("id"), "match_front": hit.get("front"), "how": how})
        else:
            pool.append(c)
            keys[k] = c
    return out


@pytest.mark.parametrize("n_old", [0, 1, 30, 1010])
def test_duplicate_check_matches_the_pairwise_definition(monkeypatch, n_old):
    rng = random.Random(n_old)
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "of", "x"]

    def cards(n, tag):
        return [{"id": f"{tag}{i}", "front": " ".join(rng.choices(words, k=rng.randint(1, 7))), "back": "b"} for i in range(n)]

    old, new = cards(n_old, "o"), cards(60, "n") + [{"id": "s", "front": "?!", "back": "b"}]
    assert deckio.find_duplicates(new, old, semantic=False) == _slow_duplicates(new, old)
    vecs = {}
    for c in old + new:
        a = rng.random() * 6.28
        vecs.setdefault(deckio._key(c), [math.cos(a), math.sin(a)])
    monkeypatch.setattr(deckio, "_embeddings", lambda texts: [vecs[t] for t in texts])
    got = deckio.find_duplicates(new, old)
    assert got == _slow_duplicates(new, old, vecs if old else None)
    assert not old or {"exact", "similar", "semantic"} >= {d["how"] for d in got} != set()


def test_duplicate_check_work_grows_linearly(monkeypatch):
    calls = []
    real = deckio._key
    monkeypatch.setattr(deckio, "_key", lambda c: calls.append(1) or real(c))
    new = [{"front": f"alpha{i} beta{i} gamma{i}", "back": "x"} for i in range(40)]
    old = [{"front": f"delta{i} omega{i} sigma{i}", "back": "x"} for i in range(200)]
    deckio.find_duplicates(new, old, semantic=False)
    assert len(calls) <= 5 * (len(new) + len(old))


@pytest.mark.parametrize("url,field", [("/api/quiz/upload", "file"), ("/api/chat/upload", "file"),
                                       ("/api/teachback/start-upload", "file"), ("/api/predictor/analyze", "files")])
def test_one_off_pdf_upload_has_a_page_limit(world, monkeypatch, url, field):
    from pypdf import PdfWriter
    monkeypatch.setattr(subjects, "MAX_PAGES_PER_PDF", 2)
    monkeypatch.setattr("backend.routers.teachback.require_llm_key", lambda: None)
    monkeypatch.setattr("backend.routers.predictor.require_llm_key", lambda: None)
    w, buf = PdfWriter(), io.BytesIO()
    for _ in range(5):
        w.add_blank_page(72, 72)
    w.write(buf)
    r = world.client.post(url, files={field: ("a.pdf", buf.getvalue(), "application/pdf")})
    assert r.status_code == 413 and "5 pages" in r.text


def test_non_ascii_signature_is_just_unverified(world):
    item = {"type": "mcq", "question": "q", "options": ["a", "b"], "answer_index": 0, "sig": "\u00e9"}
    r = world.client.post("/api/grade", json={"items": [item], "answers": {}})
    assert r.status_code == 200 and r.json()["verified"] is False
