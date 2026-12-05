"""Orders, quotes, fills and the agent's quote actions."""

from __future__ import annotations

from dataclasses import dataclass

from mm.domain.errors import DomainValidationError
from mm.domain.events import PriceLevel
from mm.domain.types import (
    AgentId,
    FlowLabel,
    Liquidity,
    Money,
    Nanos,
    OrderId,
    OrderKind,
    Qty,
    Side,
    Tick,
    require_finite,
    require_int,
)

_FLOAT_LIMIT = float(2**53)  # largest float range that still represents every integer tick


@dataclass(frozen=True, slots=True)
class Order:
    id: OrderId
    owner: AgentId
    side: Side
    px: Tick
    qty: Qty
    kind: OrderKind
    ts_sent: Nanos
    label: FlowLabel

    def __post_init__(self) -> None:
        require_int("id", self.id, minimum=0)
        require_int("px", self.px, minimum=1)
        require_int("qty", self.qty, minimum=1)
        require_int("ts_sent", self.ts_sent, minimum=0)
        if not self.owner:
            raise DomainValidationError("owner must be non-empty")


@dataclass(frozen=True, slots=True)
class RestingOrder:
    """Immutable snapshot of an order resting in the book.

    ``px`` and ``leaves`` are current values (they can differ from the original ``Order`` after
    partial fills or a modify). ``seq`` is the book-wide arrival sequence that defines time
    priority; ``arrival_ts`` is the simulated time it (re)joined the queue.
    """

    order_id: OrderId
    owner: AgentId
    side: Side
    px: Tick
    leaves: Qty
    kind: OrderKind
    label: FlowLabel
    arrival_ts: Nanos
    seq: int

    def __post_init__(self) -> None:
        require_int("order_id", self.order_id, minimum=0)
        require_int("px", self.px, minimum=1)
        require_int("leaves", self.leaves, minimum=1)
        require_int("arrival_ts", self.arrival_ts, minimum=0)
        require_int("seq", self.seq, minimum=0)
        if not self.kind.can_rest:
            raise DomainValidationError(f"{self.kind.value} orders never rest")
        if not self.owner:
            raise DomainValidationError("owner must be non-empty")


@dataclass(frozen=True, slots=True)
class Quote:
    """The agent's desired two-sided (or one-sided) resting state, in integer ticks.

    Invariant I-2: when both sides are present, ``bid.px < ask.px``.
    """

    bid: PriceLevel | None
    ask: PriceLevel | None

    def __post_init__(self) -> None:
        if self.bid is not None and self.ask is not None and self.bid.px >= self.ask.px:
            raise DomainValidationError(
                f"own quote crossed or locked: bid {self.bid.px} >= ask {self.ask.px}"
            )

    @property
    def is_empty(self) -> bool:
        return self.bid is None and self.ask is None

    def level(self, side: Side) -> PriceLevel | None:
        return self.bid if side is Side.BID else self.ask


@dataclass(frozen=True, slots=True)
class QuoteIntent:
    """Strategy output in model space (float ticks), before rounding to the tick grid."""

    bid_px: float | None
    ask_px: float | None
    bid_qty: Qty
    ask_qty: Qty

    def __post_init__(self) -> None:
        for name, px in (("bid_px", self.bid_px), ("ask_px", self.ask_px)):
            if px is not None:
                require_finite(name, px, low=-_FLOAT_LIMIT, high=_FLOAT_LIMIT)
        require_int("bid_qty", self.bid_qty, minimum=0)
        require_int("ask_qty", self.ask_qty, minimum=0)
        if self.bid_px is not None and self.ask_px is not None and self.bid_px >= self.ask_px:
            raise DomainValidationError(f"intent crossed: bid {self.bid_px} >= ask {self.ask_px}")


@dataclass(frozen=True, slots=True)
class Fill:
    ts: Nanos
    order_id: OrderId
    owner: AgentId
    side: Side
    px: Tick
    qty: Qty
    fee: Money
    liquidity: Liquidity
    counterparty_label: FlowLabel

    def __post_init__(self) -> None:
        require_int("ts", self.ts, minimum=0)
        require_int("order_id", self.order_id, minimum=0)
        require_int("px", self.px, minimum=1)
        require_int("qty", self.qty, minimum=1)
        if type(self.fee) is not int:
            raise DomainValidationError("fee must be int Money")


@dataclass(frozen=True, slots=True)
class KeepQuote:
    """Leave the resting quote unchanged."""


@dataclass(frozen=True, slots=True)
class ReplaceQuote:
    quote: Quote


@dataclass(frozen=True, slots=True)
class PullQuote:
    """Cancel both sides."""


QuoteAction = KeepQuote | ReplaceQuote | PullQuote
