"""Contract every QuotingStrategy must honour (Liskov): one suite, every implementation."""

from __future__ import annotations

import random
from collections.abc import Callable

import pytest

from mm.domain.orders import QuoteIntent
from mm.strategy.avellaneda_stoikov import AvellanedaStoikovQuoter
from mm.strategy.base import QuotingStrategy
from mm.strategy.inventory import capped_sizes
from mm.strategy.naive import NaiveSymmetricQuoter
from mm.strategy.overlay import ToxicityOverlay
from tests.support.contexts import make_ctx

SEC = 1_000_000_000
MAX_INV, QTY = 10, 3

FACTORIES: dict[str, Callable[[], QuotingStrategy]] = {
    "naive": lambda: NaiveSymmetricQuoter(half_spread_ticks=1.5, qty=QTY, max_inventory=MAX_INV),
    "as": lambda: AvellanedaStoikovQuoter(
        gamma=0.1,
        rolling=False,
        horizon_ns=60 * SEC,
        qty=QTY,
        min_half_spread_ticks=0.5,
        max_inventory=MAX_INV,
    ),
    "as-risk-neutral": lambda: AvellanedaStoikovQuoter(
        gamma=1e-9,
        rolling=False,
        horizon_ns=60 * SEC,
        qty=QTY,
        min_half_spread_ticks=0.0,
        max_inventory=MAX_INV,
    ),
    "as+defense": lambda: ToxicityOverlay(
        AvellanedaStoikovQuoter(
            gamma=0.1,
            rolling=False,
            horizon_ns=60 * SEC,
            qty=QTY,
            min_half_spread_ticks=0.5,
            max_inventory=MAX_INV,
        ),
        widen_max_mult=5.0,
        size_shrink_max=0.5,
        skew_per_bias_ticks=5.0,
        pull_level=0.8,
        pull_side_bias=0.5,
        exempt_after_ns=1_000,
    ),
}


def check_intent(intent: QuoteIntent | None, position: int) -> None:
    if intent is None:
        return
    for px, qty in ((intent.bid_px, intent.bid_qty), (intent.ask_px, intent.ask_qty)):
        assert (px is None) == (qty == 0), "a side has a price iff it has a size"
        assert 0 <= qty <= QTY
    assert intent.bid_qty == 0 or position + intent.bid_qty <= MAX_INV
    assert intent.ask_qty == 0 or position - intent.ask_qty >= -MAX_INV
    if position >= MAX_INV:
        assert intent.bid_qty == 0
    if position <= -MAX_INV:
        assert intent.ask_qty == 0


@pytest.mark.parametrize("name", list(FACTORIES))
def test_contract_on_random_contexts(name: str) -> None:
    strategy = FACTORIES[name]()
    rng = random.Random(name)
    for _ in range(3000):
        ctx = make_ctx(
            fair=rng.uniform(50.0, 20_000.0),
            sigma=rng.choice([0.0, rng.uniform(0.0, 10.0)]),
            k=rng.uniform(0.05, 5.0),
            position=rng.randint(-MAX_INV - 3, MAX_INV + 3),
            now=rng.randint(0, 120 * SEC),
            level=rng.choice([0.0, rng.random()]),
            bias=rng.uniform(-1.0, 1.0),
        )
        intent = strategy.target(ctx)
        assert intent == strategy.target(ctx), "strategies must be pure"
        check_intent(intent, ctx.position)


@pytest.mark.parametrize("name", list(FACTORIES))
def test_flat_book_quotes_both_sides(name: str) -> None:
    intent = FACTORIES[name]().target(make_ctx())
    assert intent is not None
    assert intent.bid_qty == intent.ask_qty == QTY


def test_capped_sizes_edges() -> None:
    assert capped_sizes(0, 3, 10) == (3, 3)
    assert capped_sizes(9, 3, 10) == (1, 3)
    assert capped_sizes(10, 3, 10) == (0, 3)
    assert capped_sizes(-10, 3, 10) == (3, 0)
    assert capped_sizes(15, 3, 10) == (0, 3)
    with pytest.raises(ValueError, match="qty"):
        capped_sizes(0, 0, 10)
    with pytest.raises(TypeError):
        capped_sizes(1.5, 3, 10)  # type: ignore[arg-type]


def test_naive_quotes_fixed_symmetric_spread() -> None:
    strategy = NaiveSymmetricQuoter(half_spread_ticks=1.5, qty=QTY, max_inventory=MAX_INV)
    for position in (-5, 0, 5):  # no inventory skew, by design
        intent = strategy.target(make_ctx(fair=100.0, position=position, sigma=9.0))
        assert intent is not None
        assert (intent.bid_px, intent.ask_px) == (98.5, 101.5)
    with pytest.raises(ValueError, match="half_spread"):
        NaiveSymmetricQuoter(half_spread_ticks=0.0, qty=1, max_inventory=1)
