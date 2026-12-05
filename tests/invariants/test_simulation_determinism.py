"""Invariant I-8: a simulation is a pure function of (config, seed).

Covers: identical reruns, seed sensitivity, independence from process and PYTHONHASHSEED, and
isolation between random streams (changing one component never moves another's randomness).
"""

from __future__ import annotations

import csv
import io
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mm.composition_root import build_simulation
from mm.config import AppConfig, load_config
from mm.sim.recording import LATENT_FILE, TAPE_FILE, TapeRecorder
from tests.support.paths import DEFAULT_CONFIG, SCENARIOS_DIR, SRC_DIR

pytestmark = pytest.mark.invariant

DURATION = "[run]\nduration_s = 15.0\n"


def config(tmp_path: Path, extra: str = "", scenario: str | None = None) -> AppConfig:
    overlay = tmp_path / f"o{len(list(tmp_path.iterdir()))}.toml"
    overlay.write_text(DURATION + extra, encoding="utf-8")
    layers = [SCENARIOS_DIR / f"{scenario}.toml"] if scenario else []
    return load_config(DEFAULT_CONFIG, [*layers, overlay])


def simulate(cfg: AppConfig) -> TapeRecorder:
    recorder = TapeRecorder()
    build_simulation(cfg, [recorder]).run()
    return recorder


def latent_column(rec: TapeRecorder, column: str) -> list[str]:
    return [row[column] for row in csv.DictReader(io.StringIO(rec.contents()[LATENT_FILE]))]


@pytest.mark.parametrize("scenario", [None, "calm", "toxic", "sniper", "stress"])
def test_same_seed_reproduces_byte_for_byte(tmp_path: Path, scenario: str | None) -> None:
    cfg = config(tmp_path, scenario=scenario)
    first, second = simulate(cfg), simulate(cfg)
    assert first.contents() == second.contents()
    assert first.digest() == second.digest()


def test_different_seed_changes_everything(tmp_path: Path) -> None:
    a = simulate(config(tmp_path))
    b = simulate(config(tmp_path, "seed = 7\n"))
    assert a.digest() != b.digest()
    assert a.file_digests()[LATENT_FILE] != b.file_digests()[LATENT_FILE]


def test_identical_across_processes_and_hash_seeds(tmp_path: Path) -> None:
    overlay = tmp_path / "short.toml"
    overlay.write_text(DURATION, encoding="utf-8")
    outputs = []
    for hash_seed in ("0", "4242"):
        out = tmp_path / f"run{hash_seed}"
        env = {
            **os.environ,
            "PYTHONHASHSEED": hash_seed,
            "PYTHONPATH": os.pathsep.join([str(SRC_DIR), os.environ.get("PYTHONPATH", "")]),
        }
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mm",
                "generate-data",
                "--config",
                str(DEFAULT_CONFIG),
                "--scenario",
                str(overlay),
                "--out",
                str(out),
            ],
            check=True,
            capture_output=True,
            env=env,
        )
        outputs.append({p.name: p.read_bytes() for p in sorted(out.iterdir())})
    assert outputs[0] == outputs[1]


def test_participants_do_not_move_the_price_path(tmp_path: Path) -> None:
    """The latent path has its own streams: toggling or retuning agents leaves it unchanged."""
    base = simulate(config(tmp_path))
    no_momentum = simulate(config(tmp_path, "[adversaries.momentum]\nenabled = false\n"))
    busy_noise = simulate(config(tmp_path, "[adversaries.noise]\nrate_hz = 40.0\n"))
    for other in (no_momentum, busy_noise):
        assert other.file_digests()[LATENT_FILE] == base.file_digests()[LATENT_FILE]
        assert other.file_digests()[TAPE_FILE] != base.file_digests()[TAPE_FILE]


def test_jump_parameters_do_not_move_regime_timing(tmp_path: Path) -> None:
    jumpy = (
        '[[data.regimes]]\nname = "calm"\ndrift_per_s = 0.0\nvol_per_sqrt_s = 0.0002\n'
        "jump_rate_hz = 3.0\njump_mean_log = 0.0\njump_std_log = 0.002\nexit_rate_hz = 0.01\n"
        "next = { volatile = 1.0 }\n"
        '[[data.regimes]]\nname = "volatile"\ndrift_per_s = 0.0\nvol_per_sqrt_s = 0.0006\n'
        "jump_rate_hz = 3.0\njump_mean_log = 0.0\njump_std_log = 0.002\nexit_rate_hz = 0.05\n"
        "next = { calm = 1.0 }\n"
    )
    base, more_jumps = simulate(config(tmp_path)), simulate(config(tmp_path, jumpy))
    assert latent_column(base, "regime") == latent_column(more_jumps, "regime")
    # Diffusion has its own stream too: log-returns may differ only on the (few) jump steps.
    # If jumps shared the diffusion stream, every step after the first jump would differ.
    a = [math.log(float(x)) for x in latent_column(base, "latent_ticks")]
    b = [math.log(float(x)) for x in latent_column(more_jumps, "latent_ticks")]
    changed = sum(1 for i in range(1, len(a)) if abs((a[i] - a[i - 1]) - (b[i] - b[i - 1])) > 1e-9)
    assert 0 < changed < 0.1 * len(a)
