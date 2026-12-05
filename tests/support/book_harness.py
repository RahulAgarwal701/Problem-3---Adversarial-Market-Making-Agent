"""Operation model and checking harness for order-book property tests.

The same ``BookOp`` values are produced by two drivers: a seeded stdlib generator
(``random_ops``) and Hypothesis strategies (``tests/property/test_book_hypothesis.py``).
``BookHarness.apply`` runs each op against the real engine *and* the naive reference book, then
checks, after every single step:

1. engine events == reference events (differential test: price-time priority, STP, IOC,
   post-only and modify semantics all agree);
2. the event ledger finds no double fill and quantity is conserved;
3. the book is never crossed or locked;
4. the book's structural self-audit is clean;
5. replaying events reproduces the book's resting state exactly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Final

from mm.book.fees import PerLotFeeSchedule
from mm.book.matching import PriceTimeMatchingEngine, SelfTradePolicy
from mm.book.order_book import LimitOrderBook
from mm.domain.book_events import BookEvent
from mm.domain.orders import Order
from mm.domain.types import AgentId, FlowLabel, Nanos, OrderId, OrderKind, Qty, Side, Tick
from tests.support.book_ledger import EventLedger
from tests.support.reference_book import ReferenceBook

OWNERS: Final = (AgentId("alice"), AgentId("bob"), AgentId("carol"))
LABELS: Final = {
    AgentId("alice"): FlowLabel.NOISE,
    AgentId("bob"): FlowLabel.INFORMED,
    AgentId("carol"): FlowLabel.AGENT,
}
PX_LOW: Final = 95
PX_HIGH: Final = 105
QTY_MAX: Final = 10
MAKER_FEE: Final = -2
TAKER_FEE: Final = 3
UNKNOWN_ID: Final = OrderId(10**12)


@dataclass(frozen=True)
class SubmitOp:
    side: Side
    px: int
    qty: int
    kind: OrderKind
    owner_idx: int


@dataclass(frozen=True)
class ResubmitOp:
    """Submit reusing an id that was already issued (must be rejected)."""

    target_idx: int
    side: Side
    px: int
    qty: int


@dataclass(frozen=True)
class CancelOp:
    target_idx: int


@dataclass(frozen=True)
class ModifyOp:
    target_idx: int
    px: int
    qty: int


BookOp = SubmitOp | ResubmitOp | CancelOp | ModifyOp


class BookHarness:
    def __init__(self, policy: SelfTradePolicy, *, with_reference: bool = True) -> None:
        fees = PerLotFeeSchedule(MAKER_FEE, TAKER_FEE)
        self.book = LimitOrderBook()
        self.engine = PriceTimeMatchingEngine(self.book, fees, policy)
        self.reference = ReferenceBook(fees, policy) if with_reference else None
        self.ledger = EventLedger()
        self.issued: list[OrderId] = []
        self.ts = 0
        self.events_seen = 0

    def _target(self, idx: int) -> OrderId:
        """Two of three targets hit a live order; the rest any issued id (often dead)."""
        live = sorted(self.ledger.live)
        if live and idx % 3:
            return live[(idx // 3) % len(live)]
        return self.issued[idx % len(self.issued)] if self.issued else UNKNOWN_ID

    def apply(self, op: BookOp) -> tuple[BookEvent, ...]:
        self.ts += 1
        ts = Nanos(self.ts)
        if isinstance(op, SubmitOp | ResubmitOp):
            if isinstance(op, SubmitOp):
                order_id = OrderId(len(self.issued))
                self.issued.append(order_id)
                owner, kind = OWNERS[op.owner_idx % len(OWNERS)], op.kind
            else:
                order_id = self._target(op.target_idx)
                owner, kind = OWNERS[0], OrderKind.LIMIT
            order = Order(
                order_id, owner, op.side, Tick(op.px), Qty(op.qty), kind, ts, LABELS[owner]
            )
            events = self.engine.submit(order, ts)
            expected = self.reference.submit(order, ts) if self.reference else events
            self.ledger.on_submit(order, events)
        elif isinstance(op, CancelOp):
            order_id = self._target(op.target_idx)
            events = self.engine.cancel(order_id, ts)
            expected = self.reference.cancel(order_id, ts) if self.reference else events
            self.ledger.on_cancel(order_id, events)
        else:
            order_id = self._target(op.target_idx)
            events = self.engine.modify(order_id, Tick(op.px), Qty(op.qty), ts)
            expected = (
                self.reference.modify(order_id, Tick(op.px), Qty(op.qty), ts)
                if self.reference
                else events
            )
            self.ledger.on_modify(order_id, op.px, op.qty, events)
        assert events == expected, f"engine/reference diverge on {op}:\n{events}\n{expected}"
        self.events_seen += len(events)
        self.check_state()
        return events

    def check_state(self) -> None:
        bid, ask = self.book.best_bid(), self.book.best_ask()
        assert bid is None or ask is None or bid.px < ask.px, f"book crossed: {bid} / {ask}"
        assert self.book.invariant_violations() == ()
        resting = [o for owner in OWNERS for o in self.book.orders_of(owner)]
        assert len(resting) == len(self.book)
        replayed = {
            oid: (live.side, live.px, live.leaves) for oid, live in self.ledger.live.items()
        }
        actual = {o.order_id: (o.side, o.px, o.leaves) for o in resting}
        assert replayed == actual, "event replay does not reproduce the book"
        if self.reference is not None:
            for owner in OWNERS:
                assert self.book.orders_of(owner) == self.reference.orders_of(owner)


def random_op(rng: random.Random) -> BookOp:
    """Seeded generator mirroring the Hypothesis strategies' shape and ranges."""
    roll = rng.random()
    side = rng.choice((Side.BID, Side.ASK))
    px = rng.randint(PX_LOW, PX_HIGH)
    qty = rng.randint(1, QTY_MAX)
    if roll < 0.55:
        kind = rng.choices(
            (OrderKind.LIMIT, OrderKind.IOC, OrderKind.POST_ONLY), weights=(6, 3, 2)
        )[0]
        return SubmitOp(side, px, qty, kind, rng.randrange(len(OWNERS)))
    if roll < 0.58:
        return ResubmitOp(rng.randrange(1000), side, px, qty)
    if roll < 0.78:
        return CancelOp(rng.randrange(1000))
    return ModifyOp(rng.randrange(1000), px, qty)
