"""Launch the Study Assistant Hub LOCALLY (single FastAPI/uvicorn server, serves SPA + APIs).

Production runs on Vercel (static frontend + the serverless function api/index.py); this script
is the dev entry point only. For a closer-to-production local run use `vercel dev` (see
docs/DEPLOYMENT.md). Requires the dev dependencies:  pip install -r requirements-dev.txt

Host, port, and auto-reload come entirely from configuration (backend.core.config,
which reads .env) — nothing about the environment is hardcoded here. The server
refuses to start if required configuration is missing.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"


def _reexec_in_venv_if_needed() -> None:
    """Re-launch under the project's .venv interpreter when started with a
    different Python (e.g. a base conda env that lacks the dependencies).

    Without this, running `python run.py` from the wrong shell fails with
    ModuleNotFoundError (fastapi, uvicorn, …) and leaves nothing serving,
    which shows up in the browser as ERR_CONNECTION_REFUSED. (A dangling .venv symlink -- e.g.
    after the base Python was upgraded -- is skipped: recreate it with
    `python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt`.)
    """
    if not VENV_PYTHON.exists():
        return
    if Path(sys.prefix).resolve() == (ROOT / ".venv").resolve():
        return  # already running inside the project venv
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), str(ROOT / "run.py"), *sys.argv[1:]])


_reexec_in_venv_if_needed()

import uvicorn  # noqa: E402 — imported only after the venv re-exec guard

from backend.core import config  # noqa: E402 — imported after the venv re-exec guard


def main() -> None:
    config.configure_logging()
    try:
        config.validate_config()
    except config.ConfigError as exc:
        # Fail fast with a clear, actionable message instead of crashing deep in
        # uvicorn or an LLM call later. Nothing is started until configuration is valid.
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    # Split-origin mode: also serve the static SPA on its own port (FRONTEND_PORT). The SPA
    # talks to the API cross-origin at API_BASE_URL (allowed via CORS_ORIGINS). Single-server
    # mode (FRONTEND_PORT unset) skips this entirely — backend.main serves the SPA itself.
    # The frontend server runs in a daemon thread: it serves static files straight from disk
    # (no reload needed), so the API process keeps its auto-reload behaviour unchanged.
    if config.SPLIT_ORIGIN:
        import threading

        from scripts.frontend_server import serve as serve_frontend

        threading.Thread(target=serve_frontend, daemon=True, name="frontend-server").start()

    # Auto-reload watches ONLY the source dirs (backend/, frontend/), so writing data files
    # (documents/, data/) is never mistaken for a code change. RELOAD is derived from APP_ENV
    # (development → reload, production → no reload).
    uvicorn.run(
        "backend.main:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.RELOAD,
        reload_dirs=["backend", "frontend"],
        log_level=config.LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    main()
