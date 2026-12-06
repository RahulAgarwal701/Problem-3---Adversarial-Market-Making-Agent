"""Ports for market signals: fair value, volatility, fill intensity and toxicity inputs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from mm.domain.events import BookTop, Trade
from mm.domain.orders import Fill
from mm.domain.state import IntensityParams, Markout, ToxicityScore
from mm.domain.types import Nanos


class FairValueModel(Protocol):
    def on_book(self, book: BookTop) -> None: ...

    def on_trade(self, trade: Trade) -> None: ...

    def value(self) -> float | None:
        """Fair value in ticks, or None until warmed up."""
        ...


class VolatilityEstimator(Protocol):
    def update(self, ts: Nanos, fair: float) -> None: ...

    def sigma(self) -> float:
        """Ticks per sqrt(second), never below the configured floor."""
        ...


class IntensityEstimator(Protocol):
    def on_quote_exposure(self, half_spread_ticks: float, duration_ns: Nanos) -> None: ...

    def on_fill(self, half_spread_ticks: float) -> None: ...

    def params(self) -> IntensityParams:
        """Calibrated (a, k), or the configured priors until enough fills are seen."""
        ...


class FlowSignal(Protocol):
    """An order-flow toxicity signal such as VPIN or OFI."""

    def on_trade(self, trade: Trade) -> None: ...

    def on_book(self, book: BookTop) -> None: ...

    def magnitude(self) -> float:
        """How one-sided recent flow is, in [0, 1] (0 = balanced or no data)."""
        ...

    def direction(self) -> float:
        """Signed imbalance in [-1, 1]; positive = buying pressure."""
        ...


class MarkoutTracker(Protocol):
    def on_fill(self, fill: Fill, fair_at_fill: float) -> None: ...

    def due(self, now: Nanos, fair: float) -> Sequence[Markout]:
        """Markouts whose horizon has elapsed by ``now``, in fill order."""
        ...


class ToxicityModel(Protocol):
    def on_book(self, book: BookTop) -> None: ...

    def on_trade(self, trade: Trade, fair: float) -> None: ...

    def on_fill(self, fill: Fill, fair_at_fill: float) -> None: ...

    def on_markout(self, markout: Markout) -> None: ...

    def score(self) -> ToxicityScore: ...
