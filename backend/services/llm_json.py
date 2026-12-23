"""Tiny helpers shared by the chat-side services: tolerant JSON extraction from a model reply.
No provider code lives here (that is ``backend.llm.llm_chain``)."""
from __future__ import annotations

from typing import Any


def extract_json(text: str | None) -> Any:
    """Parse the first JSON object/array in ``text`` (fences, prose, truncation tolerated).

    Delegates to the shared ``_gen.parse_json``; returns ``None`` when nothing parses.
    """
    if not text:
        return None
    from backend.services import _gen

    return _gen.parse_json(text)


def extract_json_object(text: str | None) -> dict:
    """Like :func:`extract_json` but always returns a dict (``{}`` if the reply is not an object)."""
    data = extract_json(text)
    return data if isinstance(data, dict) else {}
