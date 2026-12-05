# YUBI: Adversarial Market-Making Agent (Problem 3)

An automated market maker that earns the spread on uninformed flow while staying resilient to adverse selection and toxic order flow: informed traders, latency snipers, spoofers and inventory pushers. Built as an event-driven simulator with integer-tick prices, seeded determinism and strict SOLID/dependency injection.

> **Status: Phase 2b.** Done and tested: domain model, order book and matching engine, and a deterministic event-driven exchange simulator (latency, regime-switching jump GBM, noise / informed / momentum / sniper traders, background liquidity). `mm run` simulates the market end to end (~2 s for 600 simulated seconds). The market-making strategy plugs in at Phase 4. Design: [`docs/DESIGN.md`](docs/DESIGN.md).

## Quick start

Requires `uv` 0.11.32 and Docker.

```bash
make lock          # first time only: resolve uv.lock (needs network), then commit it
make pin-images    # first time only: pin base images by digest (needs Docker + network), then commit
make install       # .venv from the lockfile + git hooks
make lint test     # ruff, mypy --strict, pytest
make run           # docker build + end-to-end run on sample data (< 3 min budget)
```

Other targets: `make help`. Sample data (tape, true price, labelled trades) is committed in `data/sample/`; regenerate it with `make sample-data`.

## One-time pinning (why two steps are manual)

The repo pins every direct dependency exactly in `pyproject.toml`, GitHub Actions by commit SHA, and pre-commit hooks by commit SHA. Two artifacts must be generated on a machine with network access, because they can't be written by hand without guessing:

| Artifact | Command | Guard |
|----------|---------|-------|
| `uv.lock` (transitive pins + hashes) | `make lock` | CI runs `uv lock --check`; Docker uses `--locked` |
| Base-image digests in `docker/images.env` | `make pin-images` | `make docker-guard` refuses to build while `UNPINNED` |

## Layout

```
src/mm/        domain/ book/ sim/ strategy/ signals/ risk/ metrics/ config/ cli.py composition_root.py
config/        default.toml + scenarios/ (calm, toxic, sniper, spoof, push, stress, replay_lobster)
tests/         unit/ property/ invariants/ adversarial/ stress/ support/
data/sample/   benchmarks/   docs/   scripts/   docker/
```

## Configuration

Everything tunable lives in `config/default.toml`. The pydantic schema has **no defaults**, rejects unknown keys and never coerces types. Scenarios are overlays:

```bash
uv run mm validate --config config/default.toml --scenario config/scenarios/toxic.toml
make run SCENARIO=config/scenarios/sniper.toml
```

## Engineering rules (enforced, not aspirational)

| Rule | Enforced by |
|------|-------------|
| `mypy --strict` | `make lint`, pre-commit, CI |
| Prices are `int` ticks; crossed/locked quotes and books can't be constructed | domain `__post_init__` checks + property tests |
| Agent can't see simulator internals (oracle, flow labels) | `tests/invariants/test_architecture.py` |
| Randomness only via injected, string-seeded streams | architecture test: `random` allowed only in `mm/sim/rng.py` |
| No wall clock in simulation logic | architecture test |
| Third-party code confined (`pydantic` only in `mm.config`) | architecture test |
| Config hash independent of `PYTHONHASHSEED` | `tests/invariants/test_determinism.py` |
| SUBMISSION.md ≤ 800 words, follows schema | `tests/invariants/test_deliverables.py` |
