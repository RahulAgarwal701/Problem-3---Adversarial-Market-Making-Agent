"""I-8 (first slice): identical inputs give identical outputs across processes and hash seeds."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from tests.support.paths import DEFAULT_CONFIG, SRC_DIR

pytestmark = pytest.mark.invariant


def _validate_in_subprocess(hash_seed: str) -> str:
    env = {
        **os.environ,
        "PYTHONHASHSEED": hash_seed,
        "PYTHONPATH": os.pathsep.join([str(SRC_DIR), os.environ.get("PYTHONPATH", "")]),
    }
    result = subprocess.run(
        [sys.executable, "-m", "mm", "validate", "--config", str(DEFAULT_CONFIG)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return result.stdout.strip()


def test_config_hash_independent_of_python_hash_seed() -> None:
    assert _validate_in_subprocess("0") == _validate_in_subprocess("12345")
