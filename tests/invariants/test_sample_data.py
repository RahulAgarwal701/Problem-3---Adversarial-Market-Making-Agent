"""The committed data/sample/ is internally consistent and matches the current configuration.

If this fails after a config or simulator change, regenerate the sample:
    uv run mm generate-data --config config/default.toml \
        --scenario config/scenarios/sample_data.toml --out data/sample
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from mm.config import config_hash, load_config
from mm.config.schema import SyntheticDataConfig
from mm.domain.types import FlowLabel
from mm.sim.recording import LABELED_FILE, LATENT_FILE, TAPE_FILE
from tests.support.paths import DEFAULT_CONFIG, REPO_ROOT, SCENARIOS_DIR

pytestmark = pytest.mark.invariant

SAMPLE = REPO_ROOT / "data" / "sample"


def manifest() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((SAMPLE / "manifest.json").read_text(encoding="utf-8"))
    return loaded


def rows(name: str) -> list[dict[str, str]]:
    with (SAMPLE / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_manifest_matches_files() -> None:
    meta = manifest()
    for name, digest in meta["files_sha256"].items():
        assert hashlib.sha256((SAMPLE / name).read_bytes()).hexdigest() == digest, name
        assert len(rows(name)) == meta["rows"][name]


def test_sample_was_generated_from_current_config() -> None:
    config = load_config(DEFAULT_CONFIG, [SCENARIOS_DIR / "sample_data.toml"])
    assert manifest()["config_hash"] == config_hash(config), (
        "regenerate data/sample (see module doc)"
    )


def test_tape_is_valid_canonical_data() -> None:
    tape = rows(TAPE_FILE)
    ts = [int(r["ts_ns"]) for r in tape]
    assert ts == sorted(ts)
    for row in tape:
        if row["kind"] == "book":
            if row["bid_px"] and row["ask_px"]:
                assert int(row["bid_px"]) < int(row["ask_px"])
            for field in ("bid_px", "bid_qty", "ask_px", "ask_qty"):
                assert row[field] == "" or int(row[field]) > 0
        else:
            assert row["kind"] == "trade"
            assert row["aggressor"] in {"B", "S"}
            assert int(row["trade_px"]) > 0
            assert int(row["trade_qty"]) > 0


def test_public_trades_match_labeled_trades() -> None:
    public = [
        (r["ts_ns"], r["trade_px"], r["trade_qty"], r["aggressor"])
        for r in rows(TAPE_FILE)
        if r["kind"] == "trade"
    ]
    labeled = [(r["ts_ns"], r["px"], r["qty"], r["aggressor"]) for r in rows(LABELED_FILE)]
    assert public == labeled
    known = {label.value for label in FlowLabel}
    for row in rows(LABELED_FILE):
        assert row["taker_label"] in known
        assert row["maker_label"] in known
        assert row["taker"] != row["maker"]


def test_latent_path_on_grid_with_known_regimes() -> None:
    config = load_config(DEFAULT_CONFIG, [SCENARIOS_DIR / "sample_data.toml"])
    assert isinstance(config.data, SyntheticDataConfig)
    step_ns = config.data.step_ms * 1_000_000
    latent = rows(LATENT_FILE)
    assert len(latent) == round(config.run.duration_s * 1e9 / step_ns) + 1
    names = {r.name for r in config.data.regimes}
    for i, row in enumerate(latent):
        assert int(row["ts_ns"]) == i * step_ns
        assert float(row["latent_ticks"]) > 0
        assert row["regime"] in names


def test_sample_is_small_enough_to_commit() -> None:
    assert all(p.stat().st_size < 1024 * 1024 for p in Path(SAMPLE).iterdir())
