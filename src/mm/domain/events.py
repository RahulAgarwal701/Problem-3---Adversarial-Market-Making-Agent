"""Market-data events. Instances are always valid: raw input is validated before construction."""

from __future__ import annotations

from dataclasses import dataclass

from mm.domain.errors import DomainValidationError
from mm.domain.types import FlowLabel, Nanos, Qty, Side, Tick, require_int


@dataclass(frozen=True, slots=True)
class PriceLevel:
    """Displayed quantity at one price."""

    px: Tick
    qty: Qty

    def __post_init__(self) -> None:
        require_int("px", self.px, minimum=1)
        require_int("qty", self.qty, minimum=1)


@dataclass(frozen=True, slots=True)
class BookTop:
    """Best bid and ask. Either side may be absent (one-sided book); never crossed or locked."""

    ts: Nanos
    bid: PriceLevel | None
    ask: PriceLevel | None

    def __post_init__(self) -> None:
        require_int("ts", self.ts, minimum=0)
        if self.bid is not None and self.ask is not None and self.bid.px >= self.ask.px:
            raise DomainValidationError(
                f"book crossed or locked: bid {self.bid.px} >= ask {self.ask.px}"
            )

    @property
    def mark_x2(self) -> int | None:
        """Twice the mid price (bid + ask), an exact integer; None if one-sided."""
        if self.bid is None or self.ask is None:
            return None
        return self.bid.px + self.ask.px

    @property
    def spread(self) -> int | None:
        if self.bid is None or self.ask is None:
            return None
        return self.ask.px - self.bid.px


@dataclass(frozen=True, slots=True)
class Trade:
    """Public trade print, as the agent sees it (no origin label)."""

    ts: Nanos
    px: Tick
    qty: Qty
    aggressor: Side

    def __post_init__(self) -> None:
        require_int("ts", self.ts, minimum=0)
        require_int("px", self.px, minimum=1)
        require_int("qty", self.qty, minimum=1)


@dataclass(frozen=True, slots=True)
class LabeledTrade:
    """Simulator-internal trade with ground-truth origin, used for evaluation only."""

    trade: Trade
    label: FlowLabel

    def public(self) -> Trade:
        return self.trade


MarketEvent = BookTop | Trade
"""What the agent consumes."""
