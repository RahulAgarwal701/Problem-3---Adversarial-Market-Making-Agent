"""Primitive value types and validation helpers.

Pure module: no I/O, no randomness, no clock, no imports from other ``mm`` packages.
Prices are integer ticks, quantities integer lots, time integer nanoseconds and cash
integer fixed-point ``Money`` (see docs/DESIGN.md, ADR-2).
"""

from __future__ import annotations

import math
from enum import Enum, unique
from typing import Final, NewType

from mm.domain.errors import DomainValidationError

Tick = NewType("Tick", int)
"""Price in ticks. Only ``strategy.rounding`` converts a float into a Tick (invariant I-1)."""

Qty = NewType("Qty", int)
"""Quantity in lots."""

Nanos = NewType("Nanos", int)
"""Simulated time in nanoseconds."""

Money = NewType("Money", int)
"""Cash in fixed-point units: one unit = 1 / cash_scale of one tick times one lot."""

OrderId = NewType("OrderId", int)
AgentId = NewType("AgentId", str)

NANOS_PER_SECOND: Final[int] = 1_000_000_000
NANOS_PER_MILLI: Final[int] = 1_000_000


@unique
class Side(Enum):
    """Order side. The value is the inventory sign of a fill on this side."""

    BID = 1
    ASK = -1

    @property
    def sign(self) -> int:
        return self.value

    @property
    def opposite(self) -> Side:
        return Side.ASK if self is Side.BID else Side.BID


@unique
class FlowLabel(Enum):
    """Ground-truth origin of an order. Simulator-internal; never visible to the agent (I-14)."""

    AGENT = "agent"
    EXOGENOUS = "exogenous"
    NOISE = "noise"
    INFORMED = "informed"
    MOMENTUM = "momentum"
    SNIPER = "sniper"
    SPOOFER = "spoofer"
    PUSHER = "pusher"


@unique
class OrderKind(Enum):
    LIMIT = "limit"
    """Matches what it can, rests the remainder."""
    IOC = "ioc"
    """Immediate-or-cancel: matches what it can, never rests."""
    POST_ONLY = "post_only"
    """Rejected if it would match on arrival; otherwise rests."""

    @property
    def can_rest(self) -> bool:
        return self is not OrderKind.IOC


@unique
class Liquidity(Enum):
    MAKER = "maker"
    TAKER = "taker"


@unique
class LatencyChannel(Enum):
    MARKET_DATA = "market_data"
    ORDER_ENTRY = "order_entry"
    FILL_REPORT = "fill_report"


def require_int(name: str, value: object, *, minimum: int) -> None:
    """Reject non-``int`` values (including ``bool`` and ``float``) and values below ``minimum``."""
    if type(value) is not int:
        raise DomainValidationError(f"{name} must be int, got {type(value).__name__}")
    if value < minimum:
        raise DomainValidationError(f"{name} must be >= {minimum}, got {value}")


def require_finite(name: str, value: object, *, low: float, high: float) -> None:
    """Reject non-numeric, NaN, infinite or out-of-range ``[low, high]`` values."""
    if type(value) not in (int, float):
        raise DomainValidationError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)  # type: ignore[arg-type]  # narrowed to int | float above
    if not math.isfinite(number):
        raise DomainValidationError(f"{name} must be finite, got {number}")
    if not low <= number <= high:
        raise DomainValidationError(f"{name} must be in [{low}, {high}], got {number}")
