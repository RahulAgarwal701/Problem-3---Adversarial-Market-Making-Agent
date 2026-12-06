"""``mm bench`` end to end on a tiny grid: files, determinism across worker counts, the
profiler's neutrality, and the bench config validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from mm.cli import EXIT_OK, main
from mm.composition_root import assemble, build_market
from mm.config import load_config
from mm.domain.errors import ConfigError
from mm.metrics.collector import WallClockProfiler
from mm.sim.recording import TapeRecorder
from mm.sim.venue import SimulatedExchange
from tests.support.paths import DEFAULT_CONFIG


def tiny(tmp: Path, name: str, workers: int) -> Path:
    overlay = tmp / f"{name}.toml"
    overlay.write_text(
        "[bench]\nseeds = 2\nduration_s = 12.0\n"
        'scenarios = ["default", "toxic"]\n'
        'arms = ["naive", "avellaneda_stoikov", "as_defended"]\n'
        f"perf_seeds = 1\nworkers = {workers}\nbootstrap_samples = 200\n"
        f'out_dir = "{(tmp / name).as_posix()}"\n',
        encoding="utf-8",
    )
    return overlay


def test_bench_writes_results_identically_for_any_worker_count(tmp_path: Path) -> None:
    for name, workers in (("serial", 1), ("parallel", 2)):
        args = [
            "bench",
            "--config",
            str(DEFAULT_CONFIG),
            "--scenario",
            str(tiny(tmp_path, name, workers)),
        ]
        assert main(args) == EXIT_OK
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    expected = {
        "runs.csv",
        "summary.csv",
        "markouts.csv",
        "perf.csv",
        "latency.csv",
        "environment.json",
        "results.md",
        "markout_curves.svg",
        "pnl_decomposition.svg",
        "vs_baseline_naive.svg",
        "vs_baseline_as_defended.svg",
        "latency.svg",
    }
    assert {p.name for p in serial.iterdir()} == expected
    for deterministic in ("runs.csv", "summary.csv", "markouts.csv", "results.md"):
        if deterministic == "results.md":
            continue  # contains the machine section and the command line
        assert (serial / deterministic).read_bytes() == (parallel / deterministic).read_bytes()
    env_s = json.loads((serial / "environment.json").read_text(encoding="utf-8"))
    env_p = json.loads((parallel / "environment.json").read_text(encoding="utf-8"))
    assert env_s["grid_digest"] == env_p["grid_digest"]
    assert (env_s["workers"], env_p["workers"]) == (1, 2)

    rows = list(csv.DictReader((serial / "runs.csv").read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 2 * 3 * 2
    for row in rows:  # the decomposition identity holds in every run
        parts = sum(float(row[k]) for k in ("spread_capture", "adverse_selection", "inventory_pnl"))
        assert parts - float(row["fees"]) == pytest.approx(float(row["total_pnl"]), abs=1e-6)
    md = (serial / "results.md").read_text(encoding="utf-8")
    for heading in ("PnL decomposition", "Paired differences", "Markout curves", "Throughput"):
        assert heading in md
    latency = list(
        csv.DictReader((serial / "latency.csv").read_text(encoding="utf-8").splitlines())
    )
    assert any(r["event"] == "MarketDataDelivery:mm" for r in latency)


def test_profiler_does_not_change_the_simulation(tmp_path: Path) -> None:
    overlay = tmp_path / "o.toml"
    overlay.write_text("[run]\nduration_s = 15.0\n", encoding="utf-8")
    config = load_config(DEFAULT_CONFIG, [overlay])
    digests = []
    for profiler in (None, WallClockProfiler()):
        parts = build_market(config)
        recorder = TapeRecorder()
        exchange = SimulatedExchange(parts.engine, depth_levels=config.book.market_data_depth)
        result = assemble(config, parts, exchange, [recorder], profiler).run()
        digests.append((recorder.digest(), result.events_processed, dict(result.counts)))
        if profiler is not None:
            samples = profiler.samples()
            assert sum(len(v) for v in samples.values()) == result.events_processed
            assert "MarketDataDelivery:mm" in samples
            assert "OrderArrival" in samples
    assert digests[0] == digests[1]


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ('baseline_arm = "nope"\n', "baseline_arm"),
        ("markout_horizons_ms = [100, 0]\n", "increasing"),
        ("seeds = 1\n", "seeds"),
        ('arms = ["naive", "naive"]\nbaseline_arm = "naive"\n', "unique"),
        ('arms = ["a", "b", "c", "d", "e"]\nbaseline_arm = "a"\n', "arms"),
    ],
)
def test_bench_config_is_validated(tmp_path: Path, text: str, match: str) -> None:
    overlay = tmp_path / "bad.toml"
    overlay.write_text("[bench]\n" + text, encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_config(DEFAULT_CONFIG, [overlay])
