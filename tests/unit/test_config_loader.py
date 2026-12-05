"""mm.config.loader"""

from __future__ import annotations

from pathlib import Path

import pytest

from mm.config import config_hash, deep_merge, load_config
from mm.domain.errors import ConfigError
from tests.support.paths import DEFAULT_CONFIG


def test_deep_merge_merges_nested_tables_without_mutation() -> None:
    base: dict[str, object] = {"a": {"x": 1, "y": 2}, "b": 1}
    overlay: dict[str, object] = {"a": {"y": 3}, "c": 4}
    merged = deep_merge(base, overlay)
    assert merged == {"a": {"x": 1, "y": 3}, "b": 1, "c": 4}
    assert base == {"a": {"x": 1, "y": 2}, "b": 1}
    assert overlay == {"a": {"y": 3}, "c": 4}


def test_deep_merge_replaces_table_when_kind_changes() -> None:
    base: dict[str, object] = {"s": {"kind": "adaptive", "gamma": 0.1}}
    overlay: dict[str, object] = {"s": {"kind": "naive", "qty": 1}}
    assert deep_merge(base, overlay) == {"s": {"kind": "naive", "qty": 1}}


def test_deep_merge_keeps_merging_when_kind_is_unchanged() -> None:
    base: dict[str, object] = {"s": {"kind": "naive", "qty": 1, "half_spread_ticks": 2}}
    overlay: dict[str, object] = {"s": {"kind": "naive", "qty": 5}}
    assert deep_merge(base, overlay) == {"s": {"kind": "naive", "qty": 5, "half_spread_ticks": 2}}


def test_deep_merge_scalar_replaces_table() -> None:
    assert deep_merge({"a": {"x": 1}}, {"a": 3}) == {"a": 3}


def test_load_default() -> None:
    assert load_config(DEFAULT_CONFIG).run.seed == 20261206


def test_load_applies_overlays_in_order(tmp_path: Path) -> None:
    first = tmp_path / "first.toml"
    second = tmp_path / "second.toml"
    first.write_text("[run]\nseed = 1\n", encoding="utf-8")
    second.write_text("[run]\nseed = 2\n", encoding="utf-8")
    assert load_config(DEFAULT_CONFIG, [first, second]).run.seed == 2


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read config"):
        load_config(tmp_path / "missing.toml")


def test_bad_toml_raises_config_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[run\nseed = ", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(bad)


def test_invalid_values_raise_config_error(tmp_path: Path) -> None:
    overlay = tmp_path / "o.toml"
    overlay.write_text("[risk]\nmax_position = -1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid configuration"):
        load_config(DEFAULT_CONFIG, [overlay])


def test_config_hash_is_stable_and_sensitive(tmp_path: Path) -> None:
    base = load_config(DEFAULT_CONFIG)
    assert config_hash(base) == config_hash(load_config(DEFAULT_CONFIG))
    assert len(config_hash(base)) == 64
    overlay = tmp_path / "o.toml"
    overlay.write_text("[run]\nseed = 7\n", encoding="utf-8")
    assert config_hash(load_config(DEFAULT_CONFIG, [overlay])) != config_hash(base)
