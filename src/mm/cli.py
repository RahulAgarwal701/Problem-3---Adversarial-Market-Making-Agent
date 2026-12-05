"""Command-line entry point: ``mm validate | run | bench``.

Skeleton phase: ``run`` validates the configuration and writes a deterministic run manifest.
The simulation itself is wired in ``composition_root`` in Phase 6.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from mm import __version__
from mm.config import AppConfig, config_hash, load_config
from mm.domain.errors import ConfigError

EXIT_OK: Final[int] = 0
EXIT_CONFIG_ERROR: Final[int] = 2
EXIT_NOT_IMPLEMENTED: Final[int] = 3
MANIFEST_NAME: Final[str] = "run_manifest.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mm", description="Adversarial market-making agent")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("validate", "validate configuration and print its hash"),
        ("run", "run the simulation end to end"),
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
    return parser


def _write_manifest(config: AppConfig, digest: str) -> Path:
    out_dir = Path(config.run.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config_hash": digest,
        "seed": config.run.seed,
        "status": "skeleton",
        "strategy": config.strategy.kind,
        "version": __version__,
    }
    path = out_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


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
    if command == "run":
        path = _write_manifest(config, digest)
        print(f"config {digest[:12]} validated; manifest written to {path}")
        print("skeleton build: the simulation pipeline is wired in Phase 6")
        return EXIT_OK
    print("bench is implemented in Phase 7", file=sys.stderr)
    return EXIT_NOT_IMPLEMENTED
