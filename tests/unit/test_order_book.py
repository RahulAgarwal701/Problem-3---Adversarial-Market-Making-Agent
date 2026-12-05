"""mm.book.order_book.LimitOrderBook (storage only; matching rules are tested in test_matching)."""

from __future__ import annotations

import pytest

from mm.book.order_book import LimitOrderBook
from mm.domain.errors import BookError
from mm.domain.events import PriceLevel
from mm.domain.orders import RestingOrder
from mm.domain.types import AgentId, FlowLabel, Nanos, OrderId, OrderKind, Qty, Side, Tick

_seq = iter(range(10**6))


def ro(oid: int, side: Side, px: int, qty: int, owner: str = "a") -> RestingOrder:
    return RestingOrder(
        OrderId(oid),
        AgentId(owner),
        side,
        Tick(px),
        Qty(qty),
        OrderKind.LIMIT,
        FlowLabel.AGENT,
        Nanos(0),
        next(_seq),
    )


def lvl(px: int, qty: int) -> PriceLevel:
    return PriceLevel(Tick(px), Qty(qty))


@pytest.fixture
def book() -> LimitOrderBook:
    b = LimitOrderBook()
    for order in (
        ro(1, Side.BID, 99, 5),
        ro(2, Side.BID, 99, 3, "b"),
        ro(3, Side.BID, 97, 4),
        ro(4, Side.ASK, 101, 2),
        ro(5, Side.ASK, 103, 6, "b"),
        ro(6, Side.ASK, 101, 1),
    ):
        b.rest(order)
    return b


def test_empty_book() -> None:
    b = LimitOrderBook()
    assert b.best_bid() is None
    assert b.best_ask() is None
    assert b.best_order(Side.BID) is None
    assert b.depth(Side.ASK, 5) == ()
    assert len(b) == 0
    assert b.invariant_violations() == ()


def test_top_of_book_aggregates_level(book: LimitOrderBook) -> None:
    assert book.best_bid() == lvl(99, 8)
    assert book.best_ask() == lvl(101, 3)
    assert len(book) == 6


def test_depth_best_first_and_truncated(book: LimitOrderBook) -> None:
    assert book.depth(Side.BID, 10) == (lvl(99, 8), lvl(97, 4))
    assert book.depth(Side.ASK, 1) == (lvl(101, 3),)


def test_fifo_within_level(book: LimitOrderBook) -> None:
    head = book.best_order(Side.BID)
    assert head is not None
    assert head.order_id == 1
    book.remove(OrderId(1))
    head = book.best_order(Side.BID)
    assert head is not None
    assert head.order_id == 2


def test_removing_last_order_drops_level_and_moves_best(book: LimitOrderBook) -> None:
    book.remove(OrderId(4))
    book.remove(OrderId(6))
    assert book.best_ask() == lvl(103, 6)
    book.remove(OrderId(5))
    assert book.best_ask() is None
    assert book.invariant_violations() == ()


def test_remove_middle_of_queue_and_non_best_level(book: LimitOrderBook) -> None:
    book.rest(ro(7, Side.BID, 99, 2))
    removed = book.remove(OrderId(2))
    assert removed is not None
    assert removed.owner == "b"
    assert [o.order_id for o in book.orders_of(AgentId("a"))] == [1, 3, 4, 6, 7]
    assert book.queue_ahead(OrderId(7)) == 5
    book.remove(OrderId(3))  # non-best level
    assert book.depth(Side.BID, 10) == (lvl(99, 7),)
    assert book.invariant_violations() == ()


def test_remove_unknown_returns_none(book: LimitOrderBook) -> None:
    assert book.remove(OrderId(999)) is None


def test_reduce_to_keeps_priority_and_updates_level(book: LimitOrderBook) -> None:
    updated = book.reduce_to(OrderId(1), Qty(2))
    assert updated.leaves == 2
    head = book.best_order(Side.BID)
    assert head is not None
    assert head.order_id == 1
    assert book.best_bid() == lvl(99, 5)
    assert book.get(OrderId(1)) == updated


@pytest.mark.parametrize("leaves", [0, 5, 6])
def test_reduce_to_bounds(book: LimitOrderBook, leaves: int) -> None:
    with pytest.raises(BookError, match="reduce_to"):
        book.reduce_to(OrderId(1), Qty(leaves))


def test_reduce_unknown_raises(book: LimitOrderBook) -> None:
    with pytest.raises(BookError, match="not resting"):
        book.reduce_to(OrderId(999), Qty(1))


def test_rest_rejects_duplicate_id(book: LimitOrderBook) -> None:
    with pytest.raises(BookError, match="already resting"):
        book.rest(ro(1, Side.BID, 98, 1))


@pytest.mark.parametrize(("side", "px"), [(Side.BID, 101), (Side.BID, 102), (Side.ASK, 99)])
def test_rest_rejects_crossing_or_locking(book: LimitOrderBook, side: Side, px: int) -> None:
    with pytest.raises(BookError, match="would cross"):
        book.rest(ro(50, side, px, 1))


def test_queue_ahead(book: LimitOrderBook) -> None:
    assert book.queue_ahead(OrderId(1)) == 0
    assert book.queue_ahead(OrderId(2)) == 5
    assert book.queue_ahead(OrderId(6)) == 2
    with pytest.raises(BookError):
        book.queue_ahead(OrderId(999))


def test_orders_of_owner(book: LimitOrderBook) -> None:
    assert [o.order_id for o in book.orders_of(AgentId("b"))] == [2, 5]
    assert book.orders_of(AgentId("nobody")) == ()
    book.remove(OrderId(2))
    book.remove(OrderId(5))
    assert book.orders_of(AgentId("b")) == ()


def test_many_levels_stay_sorted() -> None:
    b = LimitOrderBook()
    prices = [90, 95, 91, 99, 93, 97, 92, 98, 94, 96]
    for i, px in enumerate(prices):
        b.rest(ro(i, Side.BID, px, 1))
        b.rest(ro(100 + i, Side.ASK, px + 20, 1))
    assert [lv.px for lv in b.depth(Side.BID, 3)] == [99, 98, 97]
    assert [lv.px for lv in b.depth(Side.ASK, 3)] == [110, 111, 112]
    b.remove(OrderId(prices.index(97)))  # interior level
    assert [lv.px for lv in b.depth(Side.BID, 3)] == [99, 98, 96]
    assert b.invariant_violations() == ()
