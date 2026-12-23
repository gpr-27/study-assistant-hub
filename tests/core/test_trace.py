"""The per-request trace: complete, correlated, and free of user text."""
import json
import logging
import threading

from backend.core import trace


def _lines(caplog):
    return [json.loads(r.getMessage()[6:]) for r in caplog.records if r.getMessage().startswith("trace ")]


def test_spans_tokens_and_errors_are_reported(caplog):
    caplog.set_level(logging.INFO, "backend.core.trace")
    trace.start("req1")
    with trace.span("retrieval") as info:
        info["passages"] = 8
    try:
        with trace.span("execute_tool", **{"gen_ai.tool.name": "quiz"}):
            raise ValueError("private text")
    except ValueError:
        pass
    trace.add("chat", 12.0, **{"gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 7})
    trace.emit("/api/chat", 200)
    line, = _lines(caplog)
    assert (line["request_id"], line["input_tokens"], line["output_tokens"]) == ("req1", 100, 7)
    assert {s["name"] for s in line["spans"]} == {"retrieval", "execute_tool", "chat"}
    assert next(s for s in line["spans"] if s["name"] == "execute_tool")["error.type"] == "ValueError"
    assert "private text" not in json.dumps(line)


def test_nothing_is_printed_without_ai_work_or_when_off(caplog, monkeypatch):
    caplog.set_level(logging.INFO, "backend.core.trace")
    trace.start("a")
    trace.emit("/api/health", 200)
    monkeypatch.setenv("TRACE_LOG", "0")
    trace.start("b")
    trace.add("chat", 1.0)
    trace.emit("/api/chat", 200)
    assert _lines(caplog) == []


def test_worker_threads_share_the_request_and_spans_are_capped(caplog):
    import contextvars

    caplog.set_level(logging.INFO, "backend.core.trace")
    trace.start("c")
    ctx = contextvars.copy_context()
    t = threading.Thread(target=lambda: ctx.run(lambda: [trace.add("x", 1.0) for _ in range(200)]))
    t.start()
    t.join()
    trace.emit("/api/chat", 200)
    assert len(_lines(caplog)[0]["spans"]) == 60
