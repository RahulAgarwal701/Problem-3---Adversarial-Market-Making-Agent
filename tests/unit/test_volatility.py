"""mm.signals.volatility.EwmaVolatility"""

from __future__ import annotations

import math
import random

import pytest

from mm.domain.errors import ClockRegressionError
from mm.domain.types import Nanos
from mm.signals.base import VolatilityEstimator
from mm.signals.volatility import EwmaVolatility

SEC = 1_000_000_000
FLOOR = 0.05


def estimator(
    halflife_s: float = 30.0, floor: float = FLOOR, interval_ns: int = 1
) -> EwmaVolatility:
    return EwmaVolatility(
        halflife_ns=round(halflife_s * SEC),
        floor_ticks_sqrt_s=floor,
        sample_interval_ns=interval_ns,
    )


def test_floor_before_any_increment() -> None:
    vol: VolatilityEstimator = estimator()
    assert vol.sigma() == FLOOR
    vol.update(Nanos(0), 100.0)
    assert vol.sigma() == FLOOR


def test_constant_price_stays_at_floor() -> None:
    vol = estimator()
    for i in range(100):
        vol.update(Nanos(i * SEC), 100.0)
    assert vol.sigma() == FLOOR
    assert vol.samples_weight > 0


def test_bias_correction_is_exact_on_constant_rate() -> None:
    """Five 1-tick moves per second: every sample's variance rate is 1, so the estimate must
    be exactly 1 already, although only a small fraction of the EWMA weight is on data."""
    vol = estimator(halflife_s=1000.0, floor=0.0)
    for i in range(6):
        vol.update(Nanos(i * SEC), 100.0 + i)
    assert vol.samples_weight < 0.01
    assert vol.sigma() == pytest.approx(1.0, rel=1e-12)


def _brownian(
    rng: random.Random,
    vol: EwmaVolatility,
    *,
    sigma: float,
    start_ns: int,
    end_ns: int,
    price: float,
) -> float:
    ts = start_ns
    while ts < end_ns:
        dt = max(1, int(rng.expovariate(20.0) * SEC))  # irregular, mean 50 ms
        ts += dt
        price += rng.gauss(0.0, sigma * math.sqrt(dt / SEC))
        vol.update(Nanos(ts), price)
    return price


def test_recovers_known_sigma_from_irregular_samples() -> None:
    vol = estimator(halflife_s=10_000.0, floor=0.0)
    _brownian(random.Random(1), vol, sigma=2.5, start_ns=0, end_ns=2_000 * SEC, price=10_000.0)
    assert vol.sigma() == pytest.approx(2.5, rel=0.03)


def test_adapts_to_a_volatility_shift_within_a_few_halflives() -> None:
    rng = random.Random(2)
    vol = estimator(halflife_s=30.0, floor=0.0)
    price = _brownian(rng, vol, sigma=1.0, start_ns=0, end_ns=1_000 * SEC, price=10_000.0)
    assert vol.sigma() == pytest.approx(1.0, rel=0.2)
    _brownian(
        rng, vol, sigma=4.0, start_ns=1_000 * SEC, end_ns=1_300 * SEC, price=price
    )  # 10 half-lives later
    assert vol.sigma() == pytest.approx(4.0, rel=0.2)


def test_same_timestamp_updates_fold_into_next_increment() -> None:
    halflife = 1.0
    vol = estimator(halflife_s=halflife, floor=0.0)
    vol.update(Nanos(0), 100.0)
    vol.update(Nanos(SEC), 101.0)
    vol.update(Nanos(SEC), 105.0)  # same instant: ignored, move measured from 101
    vol.update(Nanos(2 * SEC), 106.0)
    alpha = 1 - 0.5  # one second at a one-second half-life
    mean = alpha * (1 - alpha) * 1.0 + alpha * 25.0
    weight = 1 - (1 - alpha) ** 2
    assert vol.sigma() == pytest.approx(math.sqrt(mean / weight))


def test_time_regression_and_bad_inputs() -> None:
    vol = estimator()
    vol.update(Nanos(10), 100.0)
    with pytest.raises(ClockRegressionError):
        vol.update(Nanos(9), 100.0)
    with pytest.raises(ValueError, match="finite"):
        vol.update(Nanos(11), math.nan)
    with pytest.raises(ValueError, match="floor"):
        EwmaVolatility(halflife_ns=1, floor_ticks_sqrt_s=-1.0, sample_interval_ns=1)


def test_coarse_sampling_removes_microstructure_noise() -> None:
    """True sigma 2 ticks/sqrt(s) observed through +/-0.5-tick bid-ask flicker every 10 ms:
    sampling every update inflates the estimate several-fold; 1 s sampling recovers it."""
    rng = random.Random(3)
    fine = estimator(halflife_s=10_000.0, floor=0.0)
    coarse = estimator(halflife_s=10_000.0, floor=0.0, interval_ns=SEC)
    latent = 10_000.0
    for i in range(1, 200_001):
        latent += rng.gauss(0.0, 2.0 * math.sqrt(0.01))
        observed = latent + rng.choice((-0.5, 0.5))
        fine.update(Nanos(i * 10_000_000), observed)
        coarse.update(Nanos(i * 10_000_000), observed)
    assert fine.sigma() > 2.5 * 2.0
    assert coarse.sigma() == pytest.approx(2.0, rel=0.1)
