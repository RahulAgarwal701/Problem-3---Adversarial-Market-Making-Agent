"""mm.domain.events"""

from __future__ import annotations

import dataclasses

import pytest

from mm.domain.errors import DomainValidationError
from mm.domain.events import BookTop, LabeledTrade, PriceLevel, Trade
from mm.domain.types import FlowLabel, Nanos, Qty, Side, Tick


def lvl(px: int, qty: int) -> PriceLevel:
    return PriceLevel(Tick(px), Qty(qty))


def test_price_level_rejects_non_positive_price_and_qty() -> None:
    with pytest.raises(DomainValidationError):
        lvl(0, 1)
    with pytest.raises(DomainValidationError):
        lvl(1, 0)


def test_price_level_rejects_float_price() -> None:
    with pytest.raises(DomainValidationError, match="must be int"):
        PriceLevel(100.5, Qty(1))  # type: ignore[arg-type]


def test_book_top_mark_x2_and_spread() -> None:
    book = BookTop(Nanos(0), lvl(100, 5), lvl(103, 7))
    assert book.mark_x2 == 203
    assert book.spread == 3


def test_book_top_one_sided_is_allowed_and_has_no_mark() -> None:
    book = BookTop(Nanos(0), None, lvl(103, 7))
    assert book.mark_x2 is None
    assert book.spread is None


@pytest.mark.parametrize(("bid", "ask"), [(101, 100), (100, 100)])
def test_book_top_rejects_crossed_or_locked(bid: int, ask: int) -> None:
    with pytest.raises(DomainValidationError, match="crossed or locked"):
        BookTop(Nanos(0), lvl(bid, 1), lvl(ask, 1))


def test_book_top_rejects_negative_ts() -> None:
    with pytest.raises(DomainValidationError):
        BookTop(Nanos(-1), None, None)


def test_events_are_frozen() -> None:
    book = BookTop(Nanos(0), None, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        book.ts = Nanos(1)  # type: ignore[misc]


def test_trade_validation_and_label_strip() -> None:
    trade = Trade(Nanos(5), Tick(100), Qty(2), Side.BID)
    labeled = LabeledTrade(trade, FlowLabel.INFORMED)
    assert labeled.public() is trade
    with pytest.raises(DomainValidationError):
        Trade(Nanos(5), Tick(100), Qty(0), Side.ASK)
