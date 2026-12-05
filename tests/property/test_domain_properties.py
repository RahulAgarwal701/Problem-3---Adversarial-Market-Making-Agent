"""Seeded property tests for domain value objects (stdlib random, fixed seeds => reproducible)."""

from __future__ import annotations

import random

import pytest

from mm.domain.errors import DomainValidationError
from mm.domain.events import BookTop, PriceLevel
from mm.domain.orders import Quote, QuoteIntent
from mm.domain.types import Nanos, Qty, Side, Tick

pytestmark = pytest.mark.property

SEEDS = (1, 2, 3)
CASES = 3000
PX_RANGE = (-5, 200)
QTY_RANGE = (-2, 50)


def _level_or_none(rng: random.Random) -> tuple[int, int, bool]:
    px = rng.randint(*PX_RANGE)
    qty = rng.randint(*QTY_RANGE)
    return px, qty, px >= 1 and qty >= 1


@pytest.mark.parametrize("seed", SEEDS)
def test_price_level_constructs_iff_valid(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(CASES):
        px, qty, valid = _level_or_none(rng)
        if valid:
            assert PriceLevel(Tick(px), Qty(qty)).px == px
        else:
            with pytest.raises(DomainValidationError):
                PriceLevel(Tick(px), Qty(qty))


@pytest.mark.parametrize("seed", SEEDS)
def test_quote_never_crossed_and_book_mark_is_exact(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(CASES):
        bid = PriceLevel(Tick(rng.randint(1, 200)), Qty(rng.randint(1, 9)))
        ask = PriceLevel(Tick(rng.randint(1, 200)), Qty(rng.randint(1, 9)))
        if bid.px < ask.px:
            quote = Quote(bid, ask)
            book = BookTop(Nanos(0), bid, ask)
            assert quote.bid is not None
            assert quote.ask is not None
            assert quote.bid.px < quote.ask.px  # I-2
            assert book.mark_x2 == bid.px + ask.px
            assert isinstance(book.mark_x2, int)
        else:
            with pytest.raises(DomainValidationError):
                Quote(bid, ask)
            with pytest.raises(DomainValidationError):
                BookTop(Nanos(0), bid, ask)


@pytest.mark.parametrize("seed", SEEDS)
def test_quote_intent_rejects_crossing_floats(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(CASES):
        bid = rng.uniform(0.0, 200.0)
        ask = rng.uniform(0.0, 200.0)
        if bid < ask:
            QuoteIntent(bid, ask, Qty(1), Qty(1))
        else:
            with pytest.raises(DomainValidationError):
                QuoteIntent(bid, ask, Qty(1), Qty(1))


@pytest.mark.parametrize("seed", SEEDS)
def test_floats_never_become_prices(seed: int) -> None:
    """I-1 at the type boundary: a float price is always rejected, even if integral."""
    rng = random.Random(seed)
    for _ in range(CASES):
        px = float(rng.randint(1, 200))
        with pytest.raises(DomainValidationError):
            PriceLevel(px, Qty(1))  # type: ignore[arg-type]


def test_side_opposite_is_an_involution() -> None:
    for side in Side:
        assert side.opposite.opposite is side
        assert side.sign == -side.opposite.sign
