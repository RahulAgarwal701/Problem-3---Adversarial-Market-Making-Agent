"""Ports for the order-level pre-trade risk gate and the kill switch.

The gate sits between a trading participant and the venue and sees every order operation
(``Submit`` / ``Modify`` / ``Cancel``). Rules are stateless predicates over a read-only
``ExposureView`` of the risk ledger. The manager owns the ledger and the kill switch, runs the
rules in order and records approved operations atomically (``Approve`` means the caller MUST send
the operation). Cancels are never blocked: they only reduce risk.

Pure domain module: imports only ``mm.domain`` (architecture test).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from mm.domain.book_events import OrderAccepted, OrderCancelled, OrderModified, OrderRejected
from mm.domain.events import BookTop
from mm.domain.orders import Fill, Order
from mm.domain.types import Money, Nanos, OrderId, Qty, Side, Tick

OwnReport = Fill | OrderAccepted | OrderCancelled | OrderModified | OrderRejected
"""A venue report about one of our own orders (same members as ``sim.base.ExecReport``)."""


@dataclass(frozen=True, slots=True)
class Approve:
    pass


@dataclass(frozen=True, slots=True)
class Deny:
    rule: str
    detail: str


Decision = Approve | Deny


@dataclass(frozen=True, slots=True)
class OrderRequest:
    """A risk-adding operation as the rules see it: a new order, or a modify to ``px``/``qty``."""

    order_id: OrderId
    side: Side
    px: Tick
    qty: Qty
    is_modify: bool


class ExposureView(Protocol):
    """Read-only state the rules check a request against (implemented by ``ExposureLedger``)."""

    @property
    def position(self) -> int: ...

    @property
    def mark_x2(self) -> int | None:
        """``bid + ask`` of the last two-sided book (twice the mid, exact in ticks)."""
        ...

    @property
    def last_book_ts(self) -> Nanos | None: ...

    def worst_qty(self, side: Side) -> int:
        """Upper bound on further fills of our open orders on ``side`` (all unacked versions)."""
        ...

    def notional_money(self, side: Side) -> int:
        """``max(0, side.sign * position) * mid + sum(worst qty * px)`` over ``side``, in Money."""
        ...

    def order_notional_money(self, px: Tick, qty: Qty) -> int: ...

    def possible_prices(self, side: Side) -> frozenset[int]:
        """Every price at which one of our orders on ``side`` may currently rest."""
        ...

    def ops_in_window(self, now: Nanos) -> int:
        """Approved submits + modifies sent in the sliding second ending at ``now``."""
        ...


class PreTradeRule(Protocol):
    @property
    def name(self) -> str: ...

    def check(self, request: OrderRequest, view: ExposureView, now: Nanos) -> Deny | None: ...


class KillSwitch(Protocol):
    def update(self, equity: Money, ts: Nanos) -> None:
        """Feed the current equity; trips (absorbing) when the drawdown limit is reached."""
        ...

    def trip(self, reason: str, ts: Nanos) -> None:
        """Absorbing: once tripped, stays tripped for the rest of the run."""
        ...

    @property
    def tripped(self) -> bool: ...

    @property
    def reason(self) -> str | None: ...

    @property
    def tripped_at(self) -> Nanos | None: ...


class PreTradeRisk(Protocol):
    def check_new(self, order: Order, now: Nanos) -> Decision:
        """``Approve`` reserves the order in the ledger: the caller must then send it."""
        ...

    def check_modify(self, order_id: OrderId, px: Tick, qty: Qty, now: Nanos) -> Decision: ...

    def is_open(self, order_id: OrderId) -> bool:
        """The order may still rest or fill at the venue and no cancel has been sent."""
        ...

    def on_cancel_sent(self, order_id: OrderId) -> None: ...

    def on_book(self, book: BookTop) -> None: ...

    def on_report(self, report: OwnReport) -> None: ...

    def open_orders(self) -> Sequence[OrderId]:
        """Orders that may still rest and have no cancel in flight (what a kill must cancel)."""
        ...

    @property
    def tripped(self) -> bool: ...
