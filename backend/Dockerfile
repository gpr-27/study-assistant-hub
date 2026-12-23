# Production-style image: the API plus the static app on one port. Vercel does not use it (see vercel.json).
#   docker build -f backend/Dockerfile -t study-assistant . && docker run --env-file .env -p 8000:8000 study-assistant
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 APP_ENV=production HOST=0.0.0.0 PORT=8000
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --group server --no-cache
ENV PATH="/app/.venv/bin:$PATH"
COPY backend backend
COPY frontend frontend
COPY api api
COPY data data
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=2)"]
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
