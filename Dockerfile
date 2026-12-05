# Base images are pinned by digest. The defaults below are deliberately invalid so an
# unpinned build fails fast; `make docker-build` passes the digests from docker/images.env
# (written by `make pin-images`). No `# syntax=` directive: it would pull an unpinned frontend.
ARG PYTHON_IMAGE=python:3.11-slim
ARG PYTHON_DIGEST=UNPINNED
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.32
ARG UV_DIGEST=UNPINNED

FROM ${UV_IMAGE}@${UV_DIGEST} AS uv

# ---------------------------------------------------------------- base
FROM ${PYTHON_IMAGE}@${PYTHON_DIGEST} AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0
WORKDIR /app

# ---------------------------------------------------------------- builder: locked runtime deps
FROM base AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# ---------------------------------------------------------------- test: dev deps + suite
FROM builder AS test
RUN uv sync --locked --no-install-project
COPY config ./config
COPY data ./data
COPY tests ./tests
COPY Dockerfile SUBMISSION.md ./
RUN uv sync --locked --no-editable
CMD ["uv", "run", "--locked", "--no-sync", "pytest", "-m", "not stress"]

# ---------------------------------------------------------------- runtime: minimal, non-root
FROM base AS runtime
RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app --no-create-home app \
    && mkdir -p /app/out \
    && chown app:app /app/out
COPY --from=builder /app/.venv /app/.venv
COPY config ./config
COPY data ./data
ENV PATH="/app/.venv/bin:${PATH}"
USER app
ENTRYPOINT ["mm"]
CMD ["run", "--config", "config/default.toml"]
