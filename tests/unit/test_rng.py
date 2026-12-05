"""mm.sim.rng"""

from __future__ import annotations

import math
import statistics

import pytest

from mm.domain.protocols import RandomSource, RngFactory
from mm.sim.rng import SeededRandom, StreamRngFactory


def draws(rng: RandomSource, n: int = 20) -> list[float]:
    return [rng.random() for _ in range(n)]


def test_same_seed_and_name_reproduce_the_stream() -> None:
    assert draws(StreamRngFactory(7).for_component("a")) == draws(
        StreamRngFactory(7).for_component("a")
    )


def test_streams_differ_by_name_and_by_seed() -> None:
    a = draws(StreamRngFactory(7).for_component("a"))
    assert a != draws(StreamRngFactory(7).for_component("b"))
    assert a != draws(StreamRngFactory(8).for_component("a"))


def test_stream_independent_of_creation_order() -> None:
    first = StreamRngFactory(1)
    first.for_component("x")
    late = draws(first.for_component("y"))
    assert late == draws(StreamRngFactory(1).for_component("y"))


def test_names_are_single_use_and_non_empty() -> None:
    factory: RngFactory = StreamRngFactory(1)
    factory.for_component("price")
    with pytest.raises(ValueError, match="already issued"):
        factory.for_component("price")
    with pytest.raises(ValueError, match="non-empty"):
        factory.for_component("")


def test_randint_inclusive_bounds() -> None:
    rng = SeededRandom("t")
    values = {rng.randint(1, 3) for _ in range(500)}
    assert values == {1, 2, 3}


def test_expovariate_rejects_non_positive_rate() -> None:
    with pytest.raises(ValueError, match="rate"):
        SeededRandom("t").expovariate(0.0)


@pytest.mark.parametrize("lam", [-1.0, math.inf, math.nan])
def test_poisson_rejects_bad_lambda(lam: float) -> None:
    with pytest.raises(ValueError, match="lam"):
        SeededRandom("t").poisson(lam)


def test_poisson_zero_is_zero() -> None:
    assert SeededRandom("t").poisson(0.0) == 0


@pytest.mark.parametrize("lam", [0.05, 3.0, 75.0])
def test_poisson_mean_and_variance(lam: float) -> None:
    """Including lam > 30 (chunked path). Seeded, so the tolerance is not flaky."""
    rng = SeededRandom(f"poisson:{lam}")
    sample = [rng.poisson(lam) for _ in range(20_000)]
    mean, var = statistics.fmean(sample), statistics.pvariance(sample)
    standard_error = math.sqrt(lam / len(sample))
    assert abs(mean - lam) < 5 * standard_error
    assert abs(var - lam) < 0.1 * lam + 0.01
