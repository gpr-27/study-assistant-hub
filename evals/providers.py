"""Choose which model the app's code talks to during an evaluation.

* ``haiku()``       Claude Haiku through the Claude Code CLI, on the subscription of whoever runs the
                    evaluation. Evaluation only: the app never uses it.
* ``pin(...)``      exactly one provider + model of the app's own chain, with no fallback, so an
                    experiment never mixes models without saying so.

Both patch ``llm_chain`` for the whole process: run one phase at a time.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Iterator

HAIKU = "claude-haiku-5-5"
_slots = threading.Semaphore(4)
_empty_dir = tempfile.TemporaryDirectory(prefix="evals-")     # the CLI indexes its working folder, so give it an empty one
usage_log: list[dict] = []          # one entry per Haiku call: tokens, list-price cost, seconds


def haiku_available() -> bool:
    return shutil.which("claude") is not None


def _prompt(messages: list[dict]) -> str:
    if len(messages) == 1:
        return messages[0]["content"]
    return "\n\n".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>" for m in messages) + "\n\nReply to the last user turn."


def haiku_call(system: str, messages: list[dict], *, json_mode: bool = False, timeout_s: float = 120.0):
    """One text completion, with no tools, plugins, project settings or saved session."""
    from backend.llm import llm_chain as lc

    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "ANTHROPIC_API_KEY")}
    cmd = ["claude", "-p", "--model", HAIKU, "--tools", "", "--setting-sources", "", "--strict-mcp-config",
           "--no-session-persistence", "--output-format", "json",
           "--system-prompt", system + ("\nReply with one JSON object and nothing else." if json_mode else "")]
    t0 = time.perf_counter()
    try:
        with _slots:
            t0 = time.perf_counter()
            out = subprocess.run(cmd, input=_prompt(messages), env=env, cwd=_empty_dir.name,
                                 capture_output=True, text=True, timeout=timeout_s)
        data = json.loads(out.stdout)
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError) as exc:
        raise lc.LLMChainError(f"Claude CLI failed: {type(exc).__name__}") from exc
    if data.get("is_error") or not data.get("result"):
        raise lc.LLMChainError(f"Claude CLI error: {str(data.get('result') or data.get('subtype'))[:200]}")
    u = data.get("usage") or {}
    n_in = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    n_out = int(u.get("output_tokens") or 0)
    ms = int((time.perf_counter() - t0) * 1000)
    usage_log.append({"in": n_in, "out": n_out, "list_usd": data.get("total_cost_usd"), "s": ms / 1000})
    return lc.ChatResult(text=data["result"], provider="claude-cli", model=HAIKU, step=0, step_name="subscription",
                         usage={"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
                         latency_ms=ms, finish="stop")


@contextlib.contextmanager
def haiku() -> Iterator[None]:
    from backend.llm import llm_chain as lc

    def chat(system, messages, *, json_mode=False, **_):
        return haiku_call(system, messages, json_mode=json_mode)

    async def achat(system, messages, *, json_mode=False, **_):
        return await asyncio.to_thread(haiku_call, system, messages, json_mode=json_mode)

    async def astream_chat(system, messages, **_):
        res = await achat(system, messages)
        yield lc.StreamStart(res.provider, res.model, res.step, res.step_name)
        yield res.text
        yield res

    real = lc.chat, lc.achat, lc.astream_chat
    lc.chat, lc.achat, lc.astream_chat = chat, achat, astream_chat
    try:
        yield
    finally:
        lc.chat, lc.achat, lc.astream_chat = real


@contextlib.contextmanager
def pin(provider: str, model: str | None = None) -> Iterator[None]:
    """Only ``provider`` (and only ``model``) may answer; both of its keys stay usable."""
    from backend.llm import llm_chain as lc

    real = lc.STEPS
    steps = tuple(dataclasses.replace(s, models=(model,) if model else s.models) for s in real if s.provider == provider)
    if not steps:
        raise ValueError(f"unknown provider {provider!r}")
    lc.STEPS = steps
    try:
        yield
    finally:
        lc.STEPS = real


def use(name: str):
    """"haiku", "any", "groq", or "groq:openai/gpt-oss-120b" -> context manager."""
    if name == "any":
        return contextlib.nullcontext()
    if name == "haiku":
        return haiku()
    provider, _, model = name.partition(":")
    return pin(provider, model or None)
