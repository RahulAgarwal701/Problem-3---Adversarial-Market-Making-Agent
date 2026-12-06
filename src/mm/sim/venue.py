"""Simulated exchange wrapping the matching engine. Implements ``sim.base.Exchange``.

Responsibilities beyond the engine:
* **Ownership**: a participant can only cancel/modify its own orders (a foreign id is answered
  exactly like an unknown one, so order ids leak nothing). Submitting under another owner's
  name is a programming error and raises.
* **Market data**: one public ``MarketUpdate`` per operation that printed trades or changed the
  top of book (no update for no-ops such as rejects or deep-book changes). Each update carries
  the top ``depth_levels`` levels per side.
* **Private reports**: each owner gets its own fills and order events only. Fill counterparty
  labels are masked (``FlowLabel.EXOGENOUS``) so no participant learns who is informed (I-14).
"""

from __future__ import annotations

from dataclasses import replace

from mm.book.base import MatchingEngine
from mm.domain.book_events import (
    BookEvent,
    Execution,
    OrderAccepted,
    OrderCancelled,
    OrderModified,
    OrderRejected,
    RejectReason,
)
from mm.domain.errors import MMError
from mm.domain.events import BookTop
from mm.domain.orders import Fill
from mm.domain.types import AgentId, FlowLabel, Nanos, Side, require_int
from mm.sim.base import Cancel, ExchangeOutcome, ExecReport, MarketUpdate, Modify, OrderAction


class SimulationError(MMError):
    """A participant broke the simulator's contract (a bug, never market behaviour)."""


def _mask(fill: Fill) -> Fill:
    return replace(fill, counterparty_label=FlowLabel.EXOGENOUS)


class SimulatedExchange:
    def __init__(self, engine: MatchingEngine, *, depth_levels: int) -> None:
        require_int("depth_levels", depth_levels, minimum=1)
        self._engine = engine
        self._depth = depth_levels
        self._last_top: tuple[object, object] = (None, None)

    def apply(self, owner: AgentId, action: OrderAction, ts: Nanos) -> ExchangeOutcome:
        events = self._execute(owner, action, ts)
        reports = tuple(r for event in events for r in self._route(event, owner))
        if not any(recipient == owner for recipient, _ in reports):
            raise SimulationError(f"operation by {owner!r} produced no report for it")
        return ExchangeOutcome(events, self._market_update(events, ts), reports)

    def _execute(self, owner: AgentId, action: OrderAction, ts: Nanos) -> tuple[BookEvent, ...]:
        if isinstance(action, Cancel | Modify):
            resting = self._engine.book.get(action.order_id)
            if resting is not None and resting.owner != owner:
                return (OrderRejected(ts, action.order_id, RejectReason.UNKNOWN_ORDER),)
            if isinstance(action, Cancel):
                return self._engine.cancel(action.order_id, ts)
            return self._engine.modify(action.order_id, action.px, action.qty, ts)
        if action.order.owner != owner:
            raise SimulationError(f"{owner!r} submitted an order owned by {action.order.owner!r}")
        return self._engine.submit(action.order, ts)

    @staticmethod
    def _route(event: BookEvent, requester: AgentId) -> tuple[tuple[AgentId, ExecReport], ...]:
        if isinstance(event, Execution):
            return (
                (event.maker_fill.owner, _mask(event.maker_fill)),
                (event.taker_fill.owner, _mask(event.taker_fill)),
            )
        if isinstance(event, OrderAccepted | OrderCancelled | OrderModified):
            return ((event.owner, event),)
        return ((requester, event),)  # OrderRejected carries no owner: it answers the requester

    def _market_update(self, events: tuple[BookEvent, ...], ts: Nanos) -> MarketUpdate | None:
        book = self._engine.book
        bid, ask = book.best_bid(), book.best_ask()
        trades = tuple(e.public_trade() for e in events if isinstance(e, Execution))
        changed = (bid, ask) != self._last_top
        self._last_top = (bid, ask)
        if not trades and not changed:
            return None
        return MarketUpdate(
            ts,
            BookTop(ts, bid, ask),
            trades,
            book.depth(Side.BID, self._depth),
            book.depth(Side.ASK, self._depth),
        )
