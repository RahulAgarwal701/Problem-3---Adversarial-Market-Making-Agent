"""mm.composition_root: config -> simulation wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from mm.composition_root import (
    MARKET_MAKER,
    build_defended_strategy,
    build_latent_path,
    build_simulation,
    build_strategy,
    build_volatility,
)
from mm.config import AppConfig, load_config
from mm.config.schema import SyntheticDataConfig
from mm.domain.types import Nanos
from mm.metrics.adverse_selection import FillCollector
from mm.sim.recording import TapeRecorder
from mm.sim.rng import StreamRngFactory
from mm.strategy.avellaneda_stoikov import AvellanedaStoikovQuoter
from mm.strategy.naive import NaiveSymmetricQuoter
from mm.strategy.overlay import ToxicityOverlay
from tests.support.contexts import make_ctx
from tests.support.fakes import RecordingObserver
from tests.support.paths import DEFAULT_CONFIG, SCENARIOS_DIR


def short(tmp_path: Path, extra: str = "") -> AppConfig:
    overlay = tmp_path / "short.toml"
    overlay.write_text(f"[run]\nduration_s = 3.0\n{extra}", encoding="utf-8")
    return load_config(DEFAULT_CONFIG, [overlay])


def test_latent_path_spans_the_run() -> None:
    config = load_config(DEFAULT_CONFIG)
    assert isinstance(config.data, SyntheticDataConfig)
    path = build_latent_path(config.data, 2.0, StreamRngFactory(1))
    assert len(path) == 2000 // config.data.step_ms + 1
    assert path.price_at(0) == config.data.s0_ticks
    assert path.regime_at(0) == config.data.initial_regime


def test_default_market_runs_and_trades(tmp_path: Path) -> None:
    observer = RecordingObserver()
    result = build_simulation(short(tmp_path), [observer]).run()
    assert result.events_processed > 0
    assert result.counts["OrderArrival"] > 0
    assert observer.updates
    assert len(observer.latent) == 301


def test_disabled_participants_are_absent(tmp_path: Path) -> None:
    extra = "\n".join(
        f"[adversaries.{n}]\nenabled = false" for n in ("noise", "informed", "momentum", "sniper")
    )
    config = short(
        tmp_path, extra + "\n[liquidity]\nenabled = false\n[market_maker]\nenabled = false\n"
    )
    result = build_simulation(config, [TapeRecorder()]).run()
    assert set(result.counts) == {"PriceStep"}


@pytest.mark.parametrize("scenario", ["spoof", "push"])
def test_phase5_adversaries_fail_loudly(scenario: str) -> None:
    config = load_config(DEFAULT_CONFIG, [SCENARIOS_DIR / f"{scenario}.toml"])
    with pytest.raises(NotImplementedError, match="Phase 5"):
        build_simulation(config, [])


def test_replay_is_not_wired_yet() -> None:
    config = load_config(DEFAULT_CONFIG, [SCENARIOS_DIR / "replay_lobster.toml"])
    with pytest.raises(NotImplementedError, match="Phase 2b"):
        build_simulation(config, [])


def _with(tmp_path: Path, body: str) -> AppConfig:
    overlay = tmp_path / "strategy.toml"
    overlay.write_text(body, encoding="utf-8")
    return load_config(DEFAULT_CONFIG, [overlay])


def test_build_naive_strategy(tmp_path: Path) -> None:
    config = _with(tmp_path, '[strategy]\nkind = "naive"\nhalf_spread_ticks = 2\nqty = 3\n')
    strategy = build_strategy(config)
    assert isinstance(strategy, NaiveSymmetricQuoter)
    intent = strategy.target(make_ctx(position=config.risk.max_position))
    assert intent is not None
    assert intent.bid_qty == 0  # inventory limit comes from risk.max_position


def test_build_avellaneda_stoikov_strategy(tmp_path: Path) -> None:
    config = _with(
        tmp_path,
        '[strategy]\nkind = "avellaneda_stoikov"\ngamma = 0.1\nhorizon_s = 60.0\nqty = 2\n'
        "min_half_spread_ticks = 0.5\n",
    )
    strategy = build_strategy(config)
    assert isinstance(strategy, AvellanedaStoikovQuoter)
    assert strategy.time_to_horizon_s(Nanos(0)) == 60.0


def test_adaptive_strategy_not_wired_yet(tmp_path: Path) -> None:
    config = _with(
        tmp_path,
        '[strategy]\nkind = "adaptive"\ngamma = 0.1\nqty = 1\nmin_half_spread_ticks = 1.0\n',
    )
    with pytest.raises(NotImplementedError, match="Phase 4"):
        build_strategy(config)


def test_build_volatility_from_config() -> None:
    config = load_config(DEFAULT_CONFIG)
    vol = build_volatility(config)
    assert vol.sigma() == config.signals.volatility.floor_ticks_sqrt_s


def test_market_maker_participates_by_default(tmp_path: Path) -> None:
    collector = FillCollector(MARKET_MAKER)
    build_simulation(_with(tmp_path, "[run]\nduration_s = 30.0\n"), [collector]).run()
    assert collector.fills, "the market maker should trade in the default market"


def test_defense_toggle_wraps_strategy(tmp_path: Path) -> None:
    assert isinstance(build_defended_strategy(load_config(DEFAULT_CONFIG)), ToxicityOverlay)
    plain = _with(tmp_path, "[defense]\nenabled = false\n")
    assert isinstance(build_defended_strategy(plain), AvellanedaStoikovQuoter)
