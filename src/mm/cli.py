"""Command-line entry point: ``mm validate | run | generate-data | bench``.

* ``validate``: check the configuration and print its hash.
* ``run``: simulate the market end to end; write a deterministic ``run_manifest.json``.
* ``generate-data``: simulate and write the tape, true-price path, labelled trades and a
  manifest to ``--out`` (used to produce ``data/sample/``).

Phase note: the market-making strategy is wired in Phase 4; until then ``run`` simulates the
market participants only (status "market-only" in the manifest).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from mm import __version__
from mm.composition_root import build_simulation
from mm.config import AppConfig, config_hash, load_config
from mm.domain.errors import ConfigError
from mm.sim.base import SimulationResult
from mm.sim.recording import TapeRecorder

EXIT_OK: Final[int] = 0
EXIT_CONFIG_ERROR: Final[int] = 2
EXIT_NOT_IMPLEMENTED: Final[int] = 3
MANIFEST_NAME: Final[str] = "run_manifest.json"
DATA_MANIFEST_NAME: Final[str] = "manifest.json"
STATUS: Final[str] = "market-only"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mm", description="Adversarial market-making agent")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("validate", "validate configuration and print its hash"),
        ("run", "run the simulation end to end"),
        ("generate-data", "simulate and write sample data files"),
        ("bench", "run benchmarks and Monte Carlo"),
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
        "status": STATUS,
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
        print("bench is implemented in Phase 7", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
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
        print("market-only run: the market-making strategy is wired in Phase 4")
    return EXIT_OK
