# Base images are pinned by digest. The default digests below are well-formed but point at no
# image, so an unpinned build fails at the pull; `make docker-build` passes the real digests
# from docker/images.env (written by `make pin-images`). No `# syntax=` directive: it would
# pull an unpinned frontend.
ARG PYTHON_IMAGE=python:3.11-slim
ARG PYTHON_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.32
ARG UV_DIGEST=sha256:0000000000000000000000000000000000000000000000000000000000000000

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
COPY benchmarks/results/summary.csv ./benchmarks/results/summary.csv
COPY benchmarks/oos/summary.csv ./benchmarks/oos/summary.csv
COPY Dockerfile SUBMISSION.md ./
COPY scripts/run_all.sh ./scripts/run_all.sh
# Files copied from the build context keep their host modes (0600 on some checkouts), which a
# non-root user cannot read. Normalise once here; later stages copy from this stage.
RUN uv sync --locked --no-editable \
    && chmod -R a+rX /app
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
RUN chmod -R a+rX /app/config /app/data
ENV PATH="/app/.venv/bin:${PATH}"
USER app
ENTRYPOINT ["mm"]
CMD ["run", "--config", "config/default.toml"]

# ---------------------------------------------------------------- demo (default target): make run
# Fast test gate -> sample-data simulation (digest-checked) -> metrics. Non-root, no uv, no
# network; writes only to /tmp. `docker run <image>` runs scripts/run_all.sh.
FROM base AS demo
RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app --no-create-home app \
    && mkdir -p /app/out \
    && chown app:app /app/out
COPY --from=test /app /app
ENV PATH="/app/.venv/bin:${PATH}"
USER app
ENTRYPOINT ["sh", "scripts/run_all.sh"]
