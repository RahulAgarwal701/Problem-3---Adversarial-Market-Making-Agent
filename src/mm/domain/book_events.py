"""Immutable events emitted by the matching engine.

Event-sourcing contract (checked by the test ledger): replaying a stream from an empty book
reconstructs every resting order exactly. An order's resting quantity is the ``leaves`` of its
latest ``OrderAccepted`` / ``OrderModified`` minus every later ``Execution`` it took part in;
``OrderCancelled`` removes it.

Event order within one engine call:
- submit: ``Execution``* then at most one of ``OrderAccepted`` / ``OrderCancelled`` (remainder),
  or a single ``OrderRejected``. Self-trade cancels of resting orders (``OrderCancelled``) may
  interleave with executions.
- modify: ``OrderModified`` alone when priority is kept (same-price size cut). When priority is
  lost, ``OrderModified`` (which takes the order out of the book) followed by the same tail as
  submit: executions if the new price crosses, then ``OrderAccepted`` / ``OrderCancelled`` for
  the remainder. Or a single ``OrderRejected``.
- cancel: one ``OrderCancelled`` or one ``OrderRejected``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, unique

from mm.domain.errors import DomainValidationError
from mm.domain.events import Trade
from mm.domain.orders import Fill
from mm.domain.types import (
    AgentId,
    Liquidity,
    Nanos,
    OrderId,
    Qty,
    Side,
    Tick,
    require_int,
)


@unique
class CancelReason(Enum):
    USER = "user"
    """Explicit cancel request."""
    IOC_EXPIRED = "ioc_expired"
    """Unfilled remainder of an IOC order."""
    SELF_TRADE = "self_trade"
    """Removed by self-trade prevention (resting order, or the aggressor's remainder)."""


@unique
class RejectReason(Enum):
    DUPLICATE_ORDER_ID = "duplicate_order_id"
    POST_ONLY_WOULD_CROSS = "post_only_would_cross"
    UNKNOWN_ORDER = "unknown_order"
    """Cancel/modify of an order that is not resting (never existed, filled, or cancelled)."""
    RISK_LIMIT = "risk_limit"
    """Denied by our own pre-trade risk gate: the order never left the participant."""


@dataclass(frozen=True, slots=True)
class OrderAccepted:
    """The order (or its unfilled remainder) now rests in the book."""

    ts: Nanos
    order_id: OrderId
    owner: AgentId
    side: Side
    px: Tick
    leaves: Qty

    def __post_init__(self) -> None:
        require_int("ts", self.ts, minimum=0)
        require_int("px", self.px, minimum=1)
        require_int("leaves", self.leaves, minimum=1)


@dataclass(frozen=True, slots=True)
class OrderCancelled:
    ts: Nanos
    order_id: OrderId
    owner: AgentId
    side: Side
    px: Tick
    cancelled_qty: Qty
    reason: CancelReason

    def __post_init__(self) -> None:
        require_int("ts", self.ts, minimum=0)
        require_int("px", self.px, minimum=1)
        require_int("cancelled_qty", self.cancelled_qty, minimum=1)


@dataclass(frozen=True, slots=True)
class OrderModified:
    """A resting order was amended. ``priority_kept`` is True only for a same-price size cut."""

    ts: Nanos
    order_id: OrderId
    owner: AgentId
    side: Side
    old_px: Tick
    old_leaves: Qty
    new_px: Tick
    new_leaves: Qty
    priority_kept: bool

    def __post_init__(self) -> None:
        require_int("ts", self.ts, minimum=0)
        for name in ("old_px", "old_leaves", "new_px", "new_leaves"):
            require_int(name, getattr(self, name), minimum=1)
        keeps = self.new_px == self.old_px and self.new_leaves <= self.old_leaves
        if self.priority_kept != keeps:
            raise DomainValidationError(
                "priority is kept exactly when price is unchanged and size does not increase"
            )


@dataclass(frozen=True, slots=True)
class OrderRejected:
    ts: Nanos
    order_id: OrderId
    reason: RejectReason

    def __post_init__(self) -> None:
        require_int("ts", self.ts, minimum=0)


@dataclass(frozen=True, slots=True)
class Execution:
    """One match between a resting (maker) order and an incoming (taker) order.

    Validates invariant I-6 at construction: both fills share timestamp, price and quantity,
    sit on opposite sides, and carry MAKER / TAKER liquidity flags respectively.
    """

    maker_fill: Fill
    taker_fill: Fill

    def __post_init__(self) -> None:
        m, t = self.maker_fill, self.taker_fill
        if m.liquidity is not Liquidity.MAKER or t.liquidity is not Liquidity.TAKER:
            raise DomainValidationError("maker_fill must be MAKER and taker_fill TAKER")
        if m.side is not t.side.opposite:
            raise DomainValidationError("maker and taker must be on opposite sides")
        if (m.ts, m.px, m.qty) != (t.ts, t.px, t.qty):
            raise DomainValidationError("maker and taker fills must share ts, px and qty")
        if m.order_id == t.order_id:
            raise DomainValidationError("an order cannot match itself")

    @property
    def ts(self) -> Nanos:
        return self.taker_fill.ts

    @property
    def px(self) -> Tick:
        return self.taker_fill.px

    @property
    def qty(self) -> Qty:
        return self.taker_fill.qty

    @property
    def aggressor(self) -> Side:
        return self.taker_fill.side

    def public_trade(self) -> Trade:
        return Trade(self.ts, self.px, self.qty, self.aggressor)


BookEvent = OrderAccepted | OrderCancelled | OrderModified | OrderRejected | Execution
