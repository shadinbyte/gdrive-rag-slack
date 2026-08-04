# Build stage: compile dependencies into a venv, nothing else ships from here
FROM python:3.14-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

# pyproject.toml + uv.lock -> reproducible installs from the lockfile
# (--frozen fails the build if they drift, same guard as CI). --no-dev
# keeps pytest/ruff/mypy out of the runtime image.
COPY pyproject.toml uv.lock ./
COPY app ./app

# Installs into /app/.venv from uv.lock; the project itself is installed
# editable, pointing at /app/app which exists in both stages at the same path.
RUN uv sync --frozen --no-dev
ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Runtime stage: slim image, no compilers, non-root user, healthcheck
FROM python:3.14-slim AS runtime

# curl is required by the HEALTHCHECK below to call /health
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system app && useradd --system --gid app --home /app app

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY app ./app

RUN mkdir -p /app/chroma_data /app/logs && chown -R app:app /app

ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV CHROMA_PERSIST_DIR=/app/chroma_data

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["granian", "--interface", "asgi", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "app.main:app"]
