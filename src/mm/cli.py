"""Command-line entry point: ``mm validate | run | generate-data | bench``.

* ``validate``: check the configuration and print its hash.
* ``run``: simulate the market end to end; write a deterministic ``run_manifest.json``.
* ``generate-data``: simulate and write the tape, true-price path, labelled trades and a
  manifest to ``--out`` (used to produce ``data/sample/``).
* ``bench``: run the ``[bench]`` grid (scenarios x arms x seeds) in parallel processes, then a
  serial perf pass (throughput unprofiled, latency profiled), and write tables, CSVs and SVG
  charts to ``bench.out_dir`` (``metrics.report``). Grid scenarios and arms are overlay files in
  ``scenarios/`` and ``arms/`` next to the base config; ``--scenario`` overlays apply first.

With ``[market_maker] enabled = true`` (the default) our strategy trades in the simulated market;
the manifest's ``status`` records which of the two was run.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mm import __version__
from mm.composition_root import build_simulation, measure_run
from mm.config import AppConfig, config_hash, load_config
from mm.domain.errors import ConfigError
from mm.metrics.collector import LatencySummary, Stopwatch, WallClockProfiler
from mm.metrics.experiment import (
    PerfMeasurement,
    RunMetrics,
    curve_estimates,
    grid_digest,
    summarize,
)
from mm.metrics.report import (
    ResultsBundle,
    RunReportText,
    format_run_report,
    read_headline,
    write_results,
)
from mm.sim.base import SimulationResult
from mm.sim.recording import TapeRecorder
from mm.sim.rng import StreamRngFactory

EXIT_OK: Final[int] = 0
EXIT_CONFIG_ERROR: Final[int] = 2
EXIT_NOT_IMPLEMENTED: Final[int] = 3
MANIFEST_NAME: Final[str] = "run_manifest.json"
DATA_MANIFEST_NAME: Final[str] = "manifest.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mm", description="Adversarial market-making agent")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("validate", "validate configuration and print its hash"),
        ("run", "run the simulation end to end"),
        ("generate-data", "simulate and write sample data files"),
        ("bench", "run benchmarks and Monte Carlo"),
        ("report", "run once with every metric attached and print the metrics"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--config", type=Path, required=True, help="base TOML config")
        cmd.add_argument(
            "--scenario",
            type=Path,
            action="append",
            default=[],
            help="scenario overlay TOML (repeatable, applied in order)",
        )
        if name == "generate-data":
            cmd.add_argument("--out", type=Path, required=True, help="output directory")
        if name == "report":
            cmd.add_argument(
                "--expect-manifest",
                type=Path,
                help="data manifest whose tape digest the run must reproduce (e.g. the sample)",
            )
            cmd.add_argument(
                "--headline",
                type=Path,
                action="append",
                default=[],
                help="committed benchmark summary.csv to quote (repeatable)",
            )
            cmd.add_argument(
                "--headline-arm", help="arm whose paired difference vs the baseline to quote"
            )
    return parser


def _simulate(config: AppConfig) -> tuple[SimulationResult, TapeRecorder]:
    recorder = TapeRecorder()
    result = build_simulation(config, [recorder]).run()
    return result, recorder


def _manifest(
    config: AppConfig, digest: str, result: SimulationResult, recorder: TapeRecorder
) -> dict[str, object]:
    return {
        "config_hash": digest,
        "seed": config.run.seed,
        "duration_s": config.run.duration_s,
        "status": "market+market-maker" if config.market_maker.enabled else "market-only",
        "strategy": config.strategy.kind,
        "version": __version__,
        "events_processed": result.events_processed,
        "event_counts": dict(result.counts),
        "rows": recorder.row_counts(),
        "files_sha256": recorder.file_digests(),
        "digest": recorder.digest(),
    }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config_path: Path = args.config
    scenarios: list[Path] = args.scenario
    try:
        config = load_config(config_path, scenarios)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    digest = config_hash(config)
    command: str = args.command
    if command == "validate":
        print(digest)
        return EXIT_OK
    if command == "bench":
        return _bench(config_path, scenarios, config)
    if command == "report":
        return _report(config, args.expect_manifest, args.headline, args.headline_arm)
    try:
        result, recorder = _simulate(config)
    except NotImplementedError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
    manifest = _manifest(config, digest, result, recorder)
    if command == "generate-data":
        out_dir: Path = args.out
        recorder.write(out_dir)
        _write_json(out_dir / DATA_MANIFEST_NAME, manifest)
        written = ", ".join(sorted(recorder.row_counts()))
        print(f"wrote {written} and {DATA_MANIFEST_NAME} to {out_dir}")
    else:
        _write_json(Path(config.run.out_dir) / MANIFEST_NAME, manifest)
        print(
            f"config {digest[:12]}: {result.events_processed} events, "
            f"digest {recorder.digest()[:12]}"
        )
    return EXIT_OK


# ---------------------------------------------------------------------- bench

DEFAULT_SCENARIO: Final[str] = "default"


@dataclass(frozen=True)
class _Cell:
    """One grid run, picklable so it can be shipped to a worker process."""

    config_path: Path
    user_overlays: tuple[Path, ...]
    scenario: str
    arm: str
    seed: int


def _cell_config(cell: _Cell) -> AppConfig:
    root = cell.config_path.parent
    overlays = list(cell.user_overlays)
    if cell.scenario != DEFAULT_SCENARIO:
        overlays.append(root / "scenarios" / f"{cell.scenario}.toml")
    overlays.append(root / "arms" / f"{cell.arm}.toml")
    config = load_config(cell.config_path, overlays)
    run = config.run.model_copy(update={"seed": cell.seed, "duration_s": config.bench.duration_s})
    return config.model_copy(update={"run": run})


def _grid_run(cell: _Cell) -> RunMetrics:
    run, _ = measure_run(_cell_config(cell), scenario=cell.scenario, arm=cell.arm, profiler=None)
    return run


def _bench(config_path: Path, user_overlays: Sequence[Path], config: AppConfig) -> int:
    bench = config.bench
    seeds = range(bench.first_seed, bench.first_seed + bench.seeds)
    cells = [
        _Cell(config_path, tuple(user_overlays), scenario, arm, seed)
        for scenario in bench.scenarios
        for arm in bench.arms
        for seed in seeds
    ]
    workers = bench.workers or os.cpu_count() or 1
    watch = Stopwatch()
    with watch.running():
        if workers == 1:
            runs = [_grid_run(cell) for cell in cells]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                runs = list(pool.map(_grid_run, cells, chunksize=1))
    print(f"grid: {len(runs)} runs in {watch.elapsed_ns / 1e9:.1f} s on {workers} workers")

    perf: list[PerfMeasurement] = []
    latency: dict[str, dict[str, LatencySummary]] = {}
    for scenario in bench.scenarios:
        profiler = WallClockProfiler()
        for arm in bench.arms:
            for seed in list(seeds)[: bench.perf_seeds]:
                cell_config = _cell_config(
                    _Cell(config_path, tuple(user_overlays), scenario, arm, seed)
                )
                for active in (None, profiler):
                    _, measurement = measure_run(
                        cell_config, scenario=scenario, arm=arm, profiler=active
                    )
                    perf.append(measurement)
        latency[scenario] = profiler.summary()

    rngs = StreamRngFactory(bench.first_seed)
    summary = summarize(
        runs,
        baseline_arm=bench.baseline_arm,
        rngs=rngs,
        samples=bench.bootstrap_samples,
        level=bench.ci_level,
    )
    curves = {
        flow: curve_estimates(
            runs, flow, rngs=rngs, samples=bench.bootstrap_samples, level=bench.ci_level
        )
        for flow in ("all", "informed", "uninformed")
    }
    digest = grid_digest(runs)
    environment: dict[str, object] = {
        "command": " ".join(
            ["mm bench", "--config", str(config_path), *(f"--scenario {p}" for p in user_overlays)]
        ),
        "config_hash": config_hash(config),
        "grid_digest": digest,
        "seeds": bench.seeds,
        "first_seed": bench.first_seed,
        "last_seed": bench.first_seed + bench.seeds - 1,
        "duration_s": bench.duration_s,
        "sharpe_bucket_s": config.metrics.sharpe_bucket_s,
        "scenarios": list(bench.scenarios),
        "arms": list(bench.arms),
        "workers": workers,
        "grid_wall_s": round(watch.elapsed_ns / 1e9, 1),
        "machine": _machine(),
        "python": platform.python_version(),
        "version": __version__,
    }
    bundle = ResultsBundle(
        runs=runs,
        summary=summary,
        curves=curves,
        perf=perf,
        latency=latency,
        environment=environment,
        scenarios=list(bench.scenarios),
        arms=list(bench.arms),
        baseline_arm=bench.baseline_arm,
        horizons_ms=list(bench.markout_horizons_ms),
        ci_level=bench.ci_level,
    )
    written = write_results(bundle, Path(bench.out_dir))
    print(f"grid digest {digest[:16]}; wrote {len(written)} files to {bench.out_dir}")
    return EXIT_OK


def _machine() -> str:
    cpu = platform.processor() or platform.machine()
    return f"{cpu}, {os.cpu_count()} CPUs, {platform.system()} {platform.release()}"


# ---------------------------------------------------------------------- report

EXIT_DIGEST_MISMATCH: Final[int] = 4


def _report(
    config: AppConfig,
    expect_manifest: Path | None,
    headlines: Sequence[Path],
    headline_arm: str | None,
) -> int:
    """One run with every metric attached: an unprofiled pass (throughput, tape digest), then a
    profiled pass of the same seed (latency). Exits non-zero if the tape does not reproduce the
    expected manifest's digest."""
    if headlines and headline_arm is None:
        print("error: --headline needs --headline-arm", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    recorder = TapeRecorder()
    run, perf = measure_run(
        config, scenario="report", arm=config.strategy.kind, profiler=None, observers=[recorder]
    )
    profiler = WallClockProfiler()
    measure_run(config, scenario="report", arm=config.strategy.kind, profiler=profiler)
    expected = None
    if expect_manifest is not None:
        expected = str(json.loads(expect_manifest.read_text(encoding="utf-8"))["digest"])
    quoted = [(p, read_headline(p, headline_arm or "", "total_pnl")) for p in headlines]
    defense = "on" if config.defense.enabled else "off"
    text = RunReportText(
        title=(
            f"Simulation: {config.run.duration_s:g} s simulated, seed {config.run.seed}, "
            f"strategy {config.strategy.kind} (defense {defense}), "
            f"config {config_hash(config)[:12]}"
        ),
        digest=recorder.digest(),
        expected_digest=expected,
        run=run,
        events=perf.events,
        wall_ns=perf.wall_ns,
        latency=profiler.summary(),
        headlines=quoted,
        arm=headline_arm or "",
        baseline_arm=config.bench.baseline_arm,
    )
    print(format_run_report(text))
    if expected is not None and expected != recorder.digest():
        return EXIT_DIGEST_MISMATCH
    return EXIT_OK
