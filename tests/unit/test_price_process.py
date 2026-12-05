"""mm.sim.sources.synthetic: regime-switching jump GBM and the LatentPath oracle."""

from __future__ import annotations

import math
import statistics
from collections import Counter

import pytest

from mm.domain.types import Nanos
from mm.sim.rng import StreamRngFactory
from mm.sim.sources.synthetic import LatentPath, Regime, RegimeSwitchingJumpGBM

STEP_NS = 10_000_000  # 10 ms
DT = STEP_NS / 1e9


def regime(
    name: str = "r",
    *,
    drift: float = 0.0,
    vol: float = 0.0,
    jump_rate: float = 0.0,
    jump_mean: float = 0.0,
    jump_std: float = 0.0,
    exit_rate: float = 0.0,
    next_weights: tuple[tuple[int, float], ...] = (),
) -> Regime:
    return Regime(name, drift, vol, jump_rate, jump_mean, jump_std, exit_rate, next_weights)


def process(
    regimes: list[Regime], seed: int = 1, initial: int = 0, s0: float = 10_000.0
) -> RegimeSwitchingJumpGBM:
    rngs = StreamRngFactory(seed)
    return RegimeSwitchingJumpGBM(
        regimes,
        initial,
        s0=s0,
        step_ns=STEP_NS,
        diffusion_rng=rngs.for_component("d"),
        jump_rng=rngs.for_component("j"),
        regime_rng=rngs.for_component("r"),
    )


def log_returns(path: LatentPath) -> list[float]:
    return [math.log(path.price_at(i) / path.price_at(i - 1)) for i in range(1, len(path))]


def test_flat_regime_is_constant_and_grid_is_regular() -> None:
    path = process([regime()]).generate(101)
    assert len(path) == 101
    # exp(log(s0)) round-trips only to within an ulp or so, hence approx rather than ==.
    assert all(path.price_at(i) == pytest.approx(10_000.0, rel=1e-12) for i in range(101))
    assert path.price_at(0) == 10_000.0  # the first point is s0 exactly
    assert path.ts_of(100) == 100 * STEP_NS


def test_pure_drift_matches_closed_form() -> None:
    mu = 0.01
    path = process([regime(drift=mu)]).generate(1001)
    expected = 10_000.0 * math.exp(mu * 1000 * DT)
    assert path.price_at(1000) == pytest.approx(expected, rel=1e-9)


def test_diffusion_volatility_matches_parameter() -> None:
    sigma = 0.0005
    path = process([regime(vol=sigma)]).generate(50_001)
    realised = statistics.pstdev(log_returns(path)) / math.sqrt(DT)
    assert realised == pytest.approx(sigma, rel=0.02)
    assert min(path.price_at(i) for i in range(len(path))) > 0


def test_jump_count_and_size() -> None:
    rate, mean, std = 2.0, 0.003, 0.0005
    path = process([regime(jump_rate=rate, jump_mean=mean, jump_std=std)]).generate(100_001)
    jumps = [r for r in log_returns(path) if r != 0.0]
    expected = rate * 100_000 * DT
    assert abs(len(jumps) - expected) < 5 * math.sqrt(expected)
    assert statistics.fmean(jumps) == pytest.approx(mean, rel=0.1)


def test_regimes_switch_with_expected_occupancy() -> None:
    calm = regime("calm", exit_rate=0.5, next_weights=((1, 1.0),))
    wild = regime("wild", exit_rate=2.0, next_weights=((0, 1.0),))
    path = process([calm, wild]).generate(200_001)
    occupancy = Counter(path.regime_at(i) for i in range(len(path)))
    # stationary share of "calm" = 2 / (0.5 + 2) = 0.8
    assert occupancy["calm"] / len(path) == pytest.approx(0.8, abs=0.03)


def test_transition_weights_are_respected() -> None:
    hub = regime("hub", exit_rate=50.0, next_weights=((1, 3.0), (2, 1.0)))
    a = regime("a", exit_rate=50.0, next_weights=((0, 1.0),))
    b = regime("b", exit_rate=50.0, next_weights=((0, 1.0),))
    path = process([hub, a, b]).generate(100_001)
    entered = Counter(
        path.regime_at(i)
        for i in range(1, len(path))
        if path.regime_at(i) != path.regime_at(i - 1) and path.regime_at(i - 1) == "hub"
    )
    assert entered["a"] / (entered["a"] + entered["b"]) == pytest.approx(0.75, abs=0.03)


def test_no_exit_rate_means_no_switch() -> None:
    path = process([regime("only")], initial=0).generate(1000)
    assert {path.regime_at(i) for i in range(1000)} == {"only"}


def test_streams_are_isolated() -> None:
    """Changing jump parameters must not move the diffusion or the regime sequence."""
    calm = regime("calm", vol=0.0003, exit_rate=1.0, next_weights=((1, 1.0),))
    wild = regime("wild", vol=0.0009, exit_rate=1.0, next_weights=((0, 1.0),))
    jumpy = [
        regime(
            "calm",
            vol=0.0003,
            jump_rate=5.0,
            jump_std=0.001,
            exit_rate=1.0,
            next_weights=((1, 1.0),),
        ),
        regime(
            "wild",
            vol=0.0009,
            jump_rate=5.0,
            jump_std=0.001,
            exit_rate=1.0,
            next_weights=((0, 1.0),),
        ),
    ]
    plain = process([calm, wild]).generate(20_000)
    jumped = process(jumpy).generate(20_000)
    assert [plain.regime_at(i) for i in range(20_000)] == [
        jumped.regime_at(i) for i in range(20_000)
    ]
    diffs = [a - b for a, b in zip(log_returns(plain), log_returns(jumped), strict=True)]
    assert sum(1 for d in diffs if abs(d) > 1e-12) < 0.05 * len(diffs)  # only jump steps differ


def test_same_seed_same_path_different_seed_different_path() -> None:
    r = [regime(vol=0.0004, jump_rate=1.0, jump_std=0.001)]
    a, b, c = (process(r, seed=s).generate(5000) for s in (1, 1, 2))
    assert [a.price_at(i) for i in range(5000)] == [b.price_at(i) for i in range(5000)]
    assert [a.price_at(i) for i in range(5000)] != [c.price_at(i) for i in range(5000)]


def test_oracle_steps_and_clamps() -> None:
    path = process([regime(drift=0.1)]).generate(10)
    assert path.latent_fair(Nanos(0)) == path.price_at(0)
    assert path.latent_fair(Nanos(STEP_NS - 1)) == path.price_at(0)
    assert path.latent_fair(Nanos(STEP_NS)) == path.price_at(1)
    assert path.latent_fair(Nanos(10**15)) == path.price_at(9)


@pytest.mark.parametrize(
    "kwargs",
    [{"vol": -0.1}, {"jump_rate": -1.0}, {"exit_rate": -1.0}, {"exit_rate": 1.0}],
)
def test_regime_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="regime"):
        regime(**kwargs)  # type: ignore[arg-type]


def test_process_validation() -> None:
    with pytest.raises(ValueError, match="regimes are supported"):
        process([])
    with pytest.raises(ValueError, match="initial_regime"):
        process([regime()], initial=1)
    with pytest.raises(ValueError, match="s0"):
        process([regime()], s0=0.0)
    with pytest.raises(ValueError, match="transition"):
        process([regime(exit_rate=1.0, next_weights=((5, 1.0),))])
