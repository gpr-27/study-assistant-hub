"""Test suite for the Study Assistant Hub backend (stdlib unittest).

Seed the configuration the app validates at startup BEFORE any backend module is
imported, so the test suite is hermetic (it does not depend on a developer's local
.env). ``setdefault`` is used so a real .env / real environment still wins, and
``load_dotenv`` (called in backend.core.config) does not override already-set values.
This runs first because importing any test module imports this package.
"""
import os
import socket

_TEST_DEFAULTS = {
    "APP_ENV": "development",
    "HOST": "127.0.0.1",
    "PORT": "8000",
    "LOG_LEVEL": "WARNING",
    "LLM_PROVIDER": "groq",
    "GROQ_API_KEY": "test-key-not-used-mocks-only",
    "AVAILABLE_MODELS": "test-model-a,test-model-b",
    "DEFAULT_MODEL": "test-model-a",
    "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
    # Keep auth + persistence OFF in tests regardless of a developer's local .env,
    # so the suite never reaches out to Clerk or MongoDB.
    "CLERK_PUBLISHABLE_KEY": "",
    "CLERK_SECRET_KEY": "",
    "MONGODB_URI": "",
    # The per-owner limiter would trip the many repeated calls of one test owner (tests that
    # exercise it patch the module directly). Honoured only when VERCEL is unset.
    "RATE_LIMIT_DISABLED": "1",
}
for _key, _value in _TEST_DEFAULTS.items():
    os.environ.setdefault(_key, _value)


# No test may reach the internet: a forgotten mock would spend real quota with a developer's keys.
_real_getaddrinfo = socket.getaddrinfo


def _local_only(host, *args, **kwargs):
    if host in (None, "", "localhost", "127.0.0.1", "::1", "0.0.0.0", b"localhost", b"127.0.0.1"):
        return _real_getaddrinfo(host, *args, **kwargs)
    raise socket.gaierror(f"tests must not use the network (tried {host!r})")


socket.getaddrinfo = _local_only
