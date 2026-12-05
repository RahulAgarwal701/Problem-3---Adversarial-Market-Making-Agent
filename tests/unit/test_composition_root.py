"""mm.composition_root: config -> simulation wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from mm.composition_root import build_latent_path, build_simulation
from mm.config import AppConfig, load_config
from mm.config.schema import SyntheticDataConfig
from mm.sim.recording import TapeRecorder
from mm.sim.rng import StreamRngFactory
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
    config = short(tmp_path, extra + "\n[liquidity]\nenabled = false\n")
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
