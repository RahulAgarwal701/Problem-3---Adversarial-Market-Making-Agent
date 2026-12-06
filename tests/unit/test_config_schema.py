"""mm.config.schema"""

from __future__ import annotations

import copy
import tomllib
from typing import Any

import pytest
from pydantic import ValidationError

from mm.config.schema import (
    AppConfig,
    AvellanedaStoikovConfig,
    NaiveStrategyConfig,
    ReplayDataConfig,
    SyntheticDataConfig,
)
from tests.support.paths import DEFAULT_CONFIG


@pytest.fixture
def raw() -> dict[str, Any]:
    with DEFAULT_CONFIG.open("rb") as fh:
        return tomllib.load(fh)


def test_default_config_is_valid(raw: dict[str, Any]) -> None:
    cfg = AppConfig.model_validate(raw)
    assert isinstance(cfg.data, SyntheticDataConfig)
    assert isinstance(cfg.strategy, AvellanedaStoikovConfig)
    assert cfg.defense.enabled
    assert cfg.market_maker.enabled
    assert cfg.signals.markout.horizons_ms == (100, 1000, 5000)


def test_config_is_frozen(raw: dict[str, Any]) -> None:
    cfg = AppConfig.model_validate(raw)
    with pytest.raises(ValidationError):
        cfg.run.seed = 1  # type: ignore[misc]


def test_every_field_is_required(raw: dict[str, Any]) -> None:
    del raw["risk"]["max_position"]
    with pytest.raises(ValidationError, match="max_position"):
        AppConfig.model_validate(raw)


def test_unknown_keys_rejected(raw: dict[str, Any]) -> None:
    raw["risk"]["max_positon"] = 5  # typo must not be silently ignored
    with pytest.raises(ValidationError, match="max_positon"):
        AppConfig.model_validate(raw)


def test_strings_are_not_coerced_to_numbers(raw: dict[str, Any]) -> None:
    raw["run"]["seed"] = "42"
    with pytest.raises(ValidationError, match="seed"):
        AppConfig.model_validate(raw)


def test_int_is_accepted_for_float_fields(raw: dict[str, Any]) -> None:
    raw["run"]["duration_s"] = 600
    assert AppConfig.model_validate(raw).run.duration_s == 600.0


def test_odd_cash_scale_rejected(raw: dict[str, Any]) -> None:
    raw["instrument"]["cash_scale"] = 10001
    with pytest.raises(ValidationError, match="cash_scale must be even"):
        AppConfig.model_validate(raw)


def test_order_size_above_position_limit_rejected(raw: dict[str, Any]) -> None:
    raw["risk"]["max_order_qty"] = raw["risk"]["max_position"] + 1
    with pytest.raises(ValidationError, match="max_order_qty"):
        AppConfig.model_validate(raw)


@pytest.mark.parametrize("horizons", [[100, 100], [1000, 100], []])
def test_markout_horizons_strictly_increasing_and_non_empty(
    raw: dict[str, Any], horizons: list[int]
) -> None:
    raw["signals"]["markout"]["horizons_ms"] = horizons
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


def test_noise_qty_range(raw: dict[str, Any]) -> None:
    raw["adversaries"]["noise"]["min_qty"] = 10
    raw["adversaries"]["noise"]["max_qty"] = 1
    with pytest.raises(ValidationError, match="min_qty"):
        AppConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("run", "duration_s", 0.0),
        ("risk", "max_position", 0),
        ("latency", "jitter_ns", -1),
        ("bench", "ci_level", 1.0),
        ("signals.fair_value", "imbalance_clip", 1.5),
    ],
)
def test_range_constraints(raw: dict[str, Any], section: str, key: str, value: object) -> None:
    node = raw
    for part in section.split("."):
        node = node[part]
    node[key] = value
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


def test_strategy_discriminated_union(raw: dict[str, Any]) -> None:
    raw["strategy"] = {"kind": "naive", "half_spread_ticks": 2, "qty": 1}
    assert isinstance(AppConfig.model_validate(raw).strategy, NaiveStrategyConfig)


def test_strategy_variant_rejects_foreign_fields(raw: dict[str, Any]) -> None:
    raw["strategy"]["kind"] = "naive"  # adaptive fields remain -> extra keys
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


def _replay(raw: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(raw)
    out["data"] = {
        "kind": "replay",
        "path": "data/raw/x.csv",
        "format": "canonical",
        "price_divisor": 1,
        "max_rows": 10,
    }
    return out


def test_replay_with_adversaries_rejected(raw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match=r"require data\.kind"):
        AppConfig.model_validate(_replay(raw))


def test_replay_without_adversaries_accepted(raw: dict[str, Any]) -> None:
    data = _replay(raw)
    for adversary in data["adversaries"].values():
        adversary["enabled"] = False
    with pytest.raises(ValidationError, match=r"require data\.kind"):
        AppConfig.model_validate(data)  # background liquidity is still on
    data["liquidity"]["enabled"] = False
    assert isinstance(AppConfig.model_validate(data).data, ReplayDataConfig)


@pytest.mark.parametrize("policy", ["cancel_resting", "cancel_aggressor"])
def test_self_trade_policy_values(raw: dict[str, Any], policy: str) -> None:
    raw["book"]["self_trade_prevention"] = policy
    assert AppConfig.model_validate(raw).book.self_trade_prevention == policy


def test_unknown_self_trade_policy_rejected(raw: dict[str, Any]) -> None:
    raw["book"]["self_trade_prevention"] = "decrement"
    with pytest.raises(ValidationError, match="self_trade_prevention"):
        AppConfig.model_validate(raw)


def _regimes(raw: dict[str, Any]) -> list[dict[str, Any]]:
    regimes: list[dict[str, Any]] = raw["data"]["regimes"]
    return regimes


def test_default_regimes_parse(raw: dict[str, Any]) -> None:
    data = AppConfig.model_validate(raw).data
    assert isinstance(data, SyntheticDataConfig)
    assert [r.name for r in data.regimes] == ["calm", "volatile"]
    assert data.regimes[0].next == {"volatile": 1.0}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: _regimes(r)[1].update(name="calm"), "unique"),
        (lambda r: r["data"].update(initial_regime="storm"), "initial_regime"),
        (lambda r: _regimes(r)[0].update(next={"storm": 1.0}), "unknown next"),
        (lambda r: _regimes(r)[0].update(next={"calm": 1.0}), "itself"),
        (lambda r: _regimes(r)[0].update(next={}), "no next"),
        (lambda r: _regimes(r)[0].update(next={"volatile": 0.0}), "greater than 0"),
        (lambda r: _regimes(r)[0].update(vol_per_sqrt_s=-0.1), "greater than or equal"),
        (lambda r: r["data"].update(regimes=[]), "at least 1"),
    ],
)
def test_regime_validation(raw: dict[str, Any], mutate: Any, message: str) -> None:
    mutate(raw)
    with pytest.raises(ValidationError, match=message):
        AppConfig.model_validate(raw)


def test_momentum_halflives_ordered(raw: dict[str, Any]) -> None:
    raw["adversaries"]["momentum"]["fast_halflife_s"] = 30.0
    with pytest.raises(ValidationError, match="fast_halflife_s"):
        AppConfig.model_validate(raw)
