"""Load TOML config, apply scenario overlays, validate, and fingerprint."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import ValidationError

from mm.config.schema import AppConfig
from mm.domain.errors import ConfigError

_DISCRIMINATOR = "kind"


def deep_merge(base: Mapping[str, object], overlay: Mapping[str, object]) -> dict[str, object]:
    """Recursively merge ``overlay`` into ``base`` without mutating either.

    Tables merge key by key; any other value in ``overlay`` replaces the base value. A table
    whose ``kind`` differs from the base table's ``kind`` replaces it whole, because the fields
    of one variant (e.g. strategy "naive") are invalid for another (e.g. "adaptive").
    """
    merged: dict[str, object] = dict(base)
    for key, value in overlay.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            switches_variant = _DISCRIMINATOR in value and value.get(_DISCRIMINATOR) != current.get(
                _DISCRIMINATOR
            )
            merged[key] = dict(value) if switches_variant else deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _read_toml(path: Path) -> dict[str, object]:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc.strerror or exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc


def load_config(path: Path, overlays: Sequence[Path] = ()) -> AppConfig:
    """Read ``path``, merge each overlay in order, and validate the result."""
    data = _read_toml(path)
    for overlay in overlays:
        data = deep_merge(data, _read_toml(overlay))
    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration ({path}): {exc}") from exc


def config_hash(config: AppConfig) -> str:
    """SHA-256 of the canonical JSON form; stable across processes and PYTHONHASHSEED."""
    canonical = json.dumps(
        config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
