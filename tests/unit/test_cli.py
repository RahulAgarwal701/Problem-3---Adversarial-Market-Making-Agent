"""mm.cli and mm.__main__"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mm import __version__
from mm.cli import EXIT_CONFIG_ERROR, EXIT_NOT_IMPLEMENTED, EXIT_OK, MANIFEST_NAME, main
from tests.support.paths import DEFAULT_CONFIG, SRC_DIR


def _out_overlay(tmp_path: Path) -> Path:
    overlay = tmp_path / "out.toml"
    overlay.write_text(f'[run]\nout_dir = "{(tmp_path / "out").as_posix()}"\n', encoding="utf-8")
    return overlay


def test_validate_prints_hash(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", "--config", str(DEFAULT_CONFIG)]) == EXIT_OK
    digest = capsys.readouterr().out.strip()
    assert len(digest) == 64
    assert all(c in "0123456789abcdef" for c in digest)


def test_invalid_config_exits_with_config_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["validate", "--config", str(tmp_path / "missing.toml")])
    assert code == EXIT_CONFIG_ERROR
    assert "error:" in capsys.readouterr().err


def test_run_writes_deterministic_manifest(tmp_path: Path) -> None:
    args = ["run", "--config", str(DEFAULT_CONFIG), "--scenario", str(_out_overlay(tmp_path))]
    assert main(args) == EXIT_OK
    manifest_path = tmp_path / "out" / MANIFEST_NAME
    first = manifest_path.read_bytes()
    assert main(args) == EXIT_OK
    assert manifest_path.read_bytes() == first
    manifest = json.loads(first)
    assert manifest["status"] == "skeleton"
    assert manifest["version"] == __version__
    assert manifest["strategy"] == "adaptive"


def test_bench_reports_not_implemented(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bench", "--config", str(DEFAULT_CONFIG)]) == EXIT_NOT_IMPLEMENTED
    assert "Phase 7" in capsys.readouterr().err


def test_module_entry_point_runs() -> None:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(SRC_DIR), os.environ.get("PYTHONPATH", "")]),
    }
    result = subprocess.run(
        [sys.executable, "-m", "mm", "validate", "--config", str(DEFAULT_CONFIG)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == EXIT_OK, result.stderr
    assert len(result.stdout.strip()) == 64
