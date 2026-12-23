"""One structured trace line per AI request: which steps ran, how long they took, what they cost in tokens.

``backend.main`` calls :func:`start` and :func:`emit`; the model chain, retrieval, embeddings and chat tools add
spans. Attribute names follow the OpenTelemetry GenAI conventions, so the line can be shipped to a tracing
backend later. Never put questions, answers, passages, file names or user ids in a span.
Requests that used no AI step print nothing. ``TRACE_LOG=0`` turns it off.
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar

log = logging.getLogger(__name__)
_MAX_SPANS = 60
_current: ContextVar[dict | None] = ContextVar("request_trace", default=None)


def start(request_id: str) -> None:
    on = os.environ.get("TRACE_LOG", "1").strip().lower() not in {"0", "false", "no", "off"}
    _current.set({"id": request_id, "t0": time.perf_counter(), "spans": []} if on else None)


def add(name: str, ms: float, **attrs) -> None:
    """Record a finished step. Safe from worker threads (they share the request's list)."""
    tr = _current.get()
    if tr is not None and len(tr["spans"]) < _MAX_SPANS:
        begin = (time.perf_counter() - tr["t0"]) * 1000 - ms
        tr["spans"].append({"name": name, "start_ms": round(max(0.0, begin)), "ms": round(ms),
                            **{k: v for k, v in attrs.items() if v is not None}})


@contextmanager
def span(name: str, **attrs):
    """Time a block. The yielded dict takes attributes that are only known at the end."""
    t0 = time.perf_counter()
    try:
        yield attrs
    except BaseException as exc:
        attrs["error.type"] = type(exc).__name__
        raise
    finally:
        add(name, (time.perf_counter() - t0) * 1000, **attrs)


def emit(route: str, status: int) -> None:
    tr = _current.get()
    if tr and tr["spans"]:
        spans = sorted(tr["spans"], key=lambda s: s["start_ms"])
        log.info("trace %s", json.dumps({
            "request_id": tr["id"], "route": route, "status": status,
            "ms": round((time.perf_counter() - tr["t0"]) * 1000),
            "input_tokens": sum(s.get("gen_ai.usage.input_tokens", 0) for s in spans),
            "output_tokens": sum(s.get("gen_ai.usage.output_tokens", 0) for s in spans),
            "spans": spans}, separators=(",", ":")))
        tr["spans"] = []
