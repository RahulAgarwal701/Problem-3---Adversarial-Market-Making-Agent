"""Repository paths used by tests."""

from __future__ import annotations

from pathlib import Path
from typing import Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
SRC_DIR: Final[Path] = REPO_ROOT / "src"
PACKAGE_DIR: Final[Path] = SRC_DIR / "mm"
CONFIG_DIR: Final[Path] = REPO_ROOT / "config"
DEFAULT_CONFIG: Final[Path] = CONFIG_DIR / "default.toml"
SCENARIOS_DIR: Final[Path] = CONFIG_DIR / "scenarios"
