"""Each adversary scenario overlay validates and switches on the behaviour it claims to test."""

from __future__ import annotations

from pathlib import Path

import pytest

from mm.config import AppConfig, config_hash, load_config
from mm.config.schema import ReplayDataConfig, SyntheticDataConfig
from mm.domain.errors import ConfigError
from tests.support.paths import DEFAULT_CONFIG, SCENARIOS_DIR

pytestmark = pytest.mark.adversarial

SCENARIOS = sorted(SCENARIOS_DIR.glob("*.toml"))


def _load(name: str) -> AppConfig:
    return load_config(DEFAULT_CONFIG, [SCENARIOS_DIR / f"{name}.toml"])


def test_expected_scenarios_exist() -> None:
    names = {p.stem for p in SCENARIOS}
    assert {"calm", "toxic", "sniper", "spoof", "push", "stress", "replay_lobster"} <= names


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_scenario_validates_and_differs_from_default(path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG, [path])
    assert config_hash(cfg) != config_hash(load_config(DEFAULT_CONFIG))


def test_calm_has_no_informed_flow_or_jumps() -> None:
    cfg = _load("calm")
    assert not cfg.adversaries.informed.enabled
    assert not cfg.adversaries.sniper.enabled
    assert isinstance(cfg.data, SyntheticDataConfig)
    assert cfg.data.jump_rate_hz == 0.0


def test_toxic_informed_dominates_noise() -> None:
    cfg = _load("toxic")
    assert cfg.adversaries.informed.enabled
    assert cfg.adversaries.informed.rate_hz > cfg.adversaries.noise.rate_hz


def test_sniper_is_faster_than_agent_round_trip() -> None:
    cfg = _load("sniper")
    agent_round_trip = cfg.latency.agent_market_data_ns + cfg.latency.agent_order_entry_ns
    assert cfg.adversaries.sniper.enabled
    assert cfg.adversaries.sniper.latency_ns < agent_round_trip


@pytest.mark.parametrize(("name", "adversary"), [("spoof", "spoofer"), ("push", "pusher")])
def test_targeted_adversary_enabled(name: str, adversary: str) -> None:
    assert getattr(_load(name).adversaries, adversary).enabled


def test_replay_scenario_switches_variant_and_disables_adversaries() -> None:
    cfg = _load("replay_lobster")
    assert isinstance(cfg.data, ReplayDataConfig)
    assert not cfg.adversaries.any_enabled()


def test_replay_plus_adversary_is_rejected(tmp_path: Path) -> None:
    overlay = tmp_path / "bad.toml"
    overlay.write_text("[adversaries.sniper]\nenabled = true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="adversaries require"):
        load_config(DEFAULT_CONFIG, [SCENARIOS_DIR / "replay_lobster.toml", overlay])
