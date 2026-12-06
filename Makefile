SHELL := /usr/bin/env bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help
MAKEFLAGS += --no-builtin-rules

include docker/images.env

UV       ?= uv
IMAGE    ?= yubi-mm
CONFIG   ?= config/default.toml
SCENARIO ?=
OUT_DIR  ?= out
SCENARIO_FLAG := $(if $(SCENARIO),--scenario $(SCENARIO),)
DOCKER_BUILD_ARGS := \
	--build-arg PYTHON_IMAGE=$(PYTHON_IMAGE) --build-arg PYTHON_DIGEST=$(PYTHON_DIGEST) \
	--build-arg UV_IMAGE=$(UV_IMAGE) --build-arg UV_DIGEST=$(UV_DIGEST)

.PHONY: help install lock lock-check fmt lint typecheck test test-all stress coverage \
        run run-local simulate sample-data bench bench-oos docker-guard docker-build docker-demo \
        docker-test pin-images pre-commit clean

help: ## List targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(firstword $(MAKEFILE_LIST)) | awk -F':.*?## ' '{printf "  %-14s %s\n", $$1, $$2}'

uv.lock: pyproject.toml
	$(UV) lock

install: uv.lock ## Create .venv from the lockfile and install git hooks
	$(UV) sync --locked
	$(UV) run --locked pre-commit install --install-hooks

lock: ## Re-resolve uv.lock after editing pyproject.toml
	$(UV) lock

lock-check: ## Fail if uv.lock is out of date
	$(UV) lock --check

fmt: ## Auto-format and auto-fix lint
	$(UV) run --locked ruff format src tests
	$(UV) run --locked ruff check --fix src tests

lint: ## ruff (format + lint) and mypy --strict
	$(UV) run --locked ruff format --check src tests
	$(UV) run --locked ruff check src tests
	$(UV) run --locked mypy

typecheck: ## mypy --strict only
	$(UV) run --locked mypy

test: ## Unit, property, invariant and adversarial tests with coverage
	$(UV) run --locked pytest -m "not stress" --cov --cov-report=term-missing

test-all: ## Every test including stress
	$(UV) run --locked pytest --cov --cov-report=term-missing

stress: ## Stress tests only
	$(UV) run --locked pytest -m stress

run: docker-demo ## Build, run the fast test gate, simulate the sample data, print metrics (< 3 min)
	@start=$$(date +%s); status=0; \
	docker run --rm $(IMAGE)-demo || status=$$?; \
	echo "make run: $$(( $$(date +%s) - start )) s inside the container (build time not included)"; \
	exit $$status

run-local: ## Same as `make run` without Docker, from the uv environment
	$(UV) run --locked sh scripts/run_all.sh

simulate: docker-build ## Run the minimal runtime image: one simulation, writes the tape to ./out
	mkdir -p $(OUT_DIR)
	docker run --rm --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/$(OUT_DIR):/app/out" $(IMAGE) \
		run --config $(CONFIG) $(SCENARIO_FLAG)

sample-data: ## Regenerate data/sample from the config (commit the result)
	$(UV) run --locked mm generate-data --config config/default.toml \
		--scenario config/scenarios/sample_data.toml --out data/sample

bench: ## In-sample benchmark grid -> benchmarks/results (about 3 min on 2 cores)
	$(UV) run --locked mm bench --config $(CONFIG)

bench-oos: ## Out-of-sample regimes + 10x stress -> benchmarks/oos
	$(UV) run --locked mm bench --config $(CONFIG) --scenario config/bench/oos.toml

docker-guard:
	@if [[ "$(PYTHON_DIGEST)" == UNPINNED || "$(UV_DIGEST)" == UNPINNED ]]; then \
		echo "Base images are not pinned. Run 'make pin-images' (needs Docker + network), then commit docker/images.env." >&2; \
		exit 1; \
	fi
	@test -f uv.lock || { echo "uv.lock missing. Run 'make lock' and commit it." >&2; exit 1; }

docker-build: docker-guard ## Build the minimal runtime image (mm CLI only)
	docker build $(DOCKER_BUILD_ARGS) --target runtime -t $(IMAGE) .

docker-demo: docker-guard ## Build the demo image (default target: tests + sample run)
	docker build $(DOCKER_BUILD_ARGS) --target demo -t $(IMAGE)-demo .

docker-test: docker-guard ## Run the test suite inside the test image
	docker build $(DOCKER_BUILD_ARGS) --target test -t $(IMAGE)-test .
	docker run --rm $(IMAGE)-test

pin-images: ## Resolve base-image tags to sha256 digests (writes docker/images.env)
	./scripts/pin_images.sh

pre-commit: ## Run every pre-commit hook on all files
	$(UV) run --locked pre-commit run --all-files

clean: ## Remove caches and outputs
	rm -rf .mypy_cache .pytest_cache .ruff_cache .coverage htmlcov $(OUT_DIR)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +