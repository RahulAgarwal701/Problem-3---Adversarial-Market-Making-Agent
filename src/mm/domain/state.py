"""Read-only snapshots passed between components."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from mm.domain.errors import DomainValidationError
from mm.domain.events import BookTop
from mm.domain.types import Money, Nanos, OrderId, Qty, Side, require_finite, require_int

_UNBOUNDED = float("inf")


@dataclass(frozen=True, slots=True)
class ToxicityScore:
    """``level`` in [0, 1] is how toxic recent flow is; ``bias`` in [-1, 1] is its direction
    (positive = buy-side aggressors are informed, so our ask is the side at risk)."""

    level: float
    bias: float

    def __post_init__(self) -> None:
        require_finite("level", self.level, low=0.0, high=1.0)
        require_finite("bias", self.bias, low=-1.0, high=1.0)


@dataclass(frozen=True, slots=True)
class IntensityParams:
    """Fill intensity ``lambda(delta) = a * exp(-k * delta)``; delta in ticks, lambda per second."""

    a: float
    k: float

    def __post_init__(self) -> None:
        require_finite("a", self.a, low=0.0, high=_UNBOUNDED)
        require_finite("k", self.k, low=0.0, high=_UNBOUNDED)
        if self.a == 0.0 or self.k == 0.0:
            raise DomainValidationError("a and k must be strictly positive")


@dataclass(frozen=True, slots=True)
class Markout:
    """Post-fill outcome of one of our fills, per lot, in ticks.

    ``value_ticks = side.sign * (fair[t+h] - fair[t])``: the move after the fill (negative =
    adverse selection). ``edge_ticks = side.sign * (fair[t] - px)``: the spread captured at the
    fill. ``net_ticks = edge + value`` is what the fill earned at horizon h."""

    order_id: OrderId
    fill_ts: Nanos
    horizon_ns: Nanos
    value_ticks: float
    side: Side
    qty: Qty
    edge_ticks: float

    def __post_init__(self) -> None:
        require_int("qty", self.qty, minimum=1)
        require_int("fill_ts", self.fill_ts, minimum=0)
        require_int("horizon_ns", self.horizon_ns, minimum=1)
        require_finite("value_ticks", self.value_ticks, low=-_UNBOUNDED, high=_UNBOUNDED)
        require_finite("edge_ticks", self.edge_ticks, low=-_UNBOUNDED, high=_UNBOUNDED)

    @property
    def net_ticks(self) -> float:
        return self.edge_ticks + self.value_ticks


@dataclass(frozen=True, slots=True)
class QuoteContext:
    """Everything a quoting strategy may use. Built by the agent from its own models only."""

    now: Nanos
    fair: float
    sigma: float
    intensity: IntensityParams
    toxicity: ToxicityScore
    position: int
    inventory_age_ns: int
    """How long the position has had its current sign (0 when flat)."""
    book: BookTop | None


@dataclass(frozen=True, slots=True)
class PnLSnapshot:
    """Integer cash identity plus float model-space attribution (see DESIGN section 1.1)."""

    ts: Nanos
    position: int
    cash: Money
    mark_x2: int | None
    realized: Money
    unrealized: Money
    fees: Money
    spread_capture_ticks: float
    adverse_selection_ticks: float


@dataclass(frozen=True, slots=True)
class Violation:
    invariant_id: str
    ts: Nanos
    detail: str


@dataclass(frozen=True, slots=True)
class RunReport:
    config_hash: str
    seed: int
    metrics: Mapping[str, float]
    violations: tuple[Violation, ...]
    determinism_hash: str
    perf: Mapping[str, float] = field(default_factory=dict)
    """Wall-clock measurements. Excluded from ``determinism_hash`` (invariant I-8)."""
