r"""Risk/return and execution-quality metrics computed from fills and the public mid.

* ``equity_curve``: mark-to-market equity ``cash + position * mid`` (integer Money) sampled on a
  fixed grid; the fill-time-exact version is in ``metrics.pnl``.
* ``sharpe``: mean / sample standard deviation of per-bucket PnL changes. Risk-free rate 0.
  **Not annualized**: a few simulated minutes say nothing about a year. ``hourly_sharpe`` scales
  by ``sqrt(3600 / bucket_s)`` for comparison across bucket sizes; it inherits the i.i.d. bucket
  assumption, which inventory autocorrelation violates (stated, not corrected).
* ``max_drawdown``: largest peak-to-trough fall of the equity curve, starting from 0.
* ``fill_ratio``: lots filled / lots posted (every time one of our order versions rests).
* ``markout_curve``: qty-weighted mean of ``s (m_{t+h} - p)`` per lot for each horizon. The value
  at ``h = 0`` is the edge versus the prevailing mid; the decay with ``h`` is adverse selection.
  Fills whose horizon runs past the end of the run are excluded (censored), never truncated.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence

from mm.domain.book_events import BookEvent, OrderAccepted
from mm.domain.types import AgentId, FlowLabel, Money, Nanos
from mm.metrics.adverse_selection import FillRecord
from mm.metrics.pnl import MidPath
from mm.sim.base import MarketUpdate

SECONDS_PER_HOUR = 3600.0


def equity_curve(
    fills: Sequence[FillRecord],
    mids: MidPath,
    *,
    step_ns: int,
    end_ts: int,
    cash_scale: int,
) -> list[Money]:
    """Equity at ``step, 2 step, ...`` up to and including ``end_ts`` (equity at 0 is 0)."""
    if step_ns <= 0:
        raise ValueError("step_ns must be positive")
    half = cash_scale // 2
    times = list(range(step_ns, end_ts + 1, step_ns))
    if not times or times[-1] != end_ts:
        times.append(end_ts)
    out: list[Money] = []
    cash = position = 0
    last_px: int | None = None
    i = 0
    for t in times:
        while i < len(fills) and fills[i].ts <= t:
            f = fills[i]
            cash -= f.side.sign * f.px * f.qty * cash_scale + f.fee
            position += f.side.sign * f.qty
            last_px = f.px
            i += 1
        if position == 0:
            out.append(Money(cash))
            continue
        mark = mids.mid_x2_at(t)
        mark_x2 = mark if mark is not None else 2 * (last_px or 0)
        out.append(Money(cash + position * mark_x2 * half))
    return out


def pnl_changes(equity: Sequence[int]) -> list[int]:
    previous = 0
    out = []
    for value in equity:
        out.append(value - previous)
        previous = value
    return out


def sharpe(changes: Sequence[float], *, min_samples: int = 2) -> float | None:
    """Mean / sample std of PnL changes; None if undefined (too few samples, zero variance)."""
    if len(changes) < max(2, min_samples):
        return None
    sd = statistics.stdev(changes)
    if sd == 0:
        return None
    return statistics.fmean(changes) / sd


def hourly_sharpe(per_bucket: float | None, bucket_s: float) -> float | None:
    if per_bucket is None:
        return None
    return per_bucket * math.sqrt(SECONDS_PER_HOUR / bucket_s)


def max_drawdown(equity: Iterable[int]) -> Money:
    peak = 0
    worst = 0
    for value in equity:
        peak = max(peak, value)
        worst = max(worst, peak - value)
    return Money(worst)


def fill_ratio(filled_lots: int, posted_lots: int) -> float | None:
    return filled_lots / posted_lots if posted_lots else None


def markout_curve(
    fills: Sequence[FillRecord],
    mids: MidPath,
    horizons_ns: Sequence[int],
    *,
    end_ts: int,
    keep: Callable[[FillRecord], bool] = lambda _: True,
) -> dict[int, float | None]:
    """Ticks per lot at each horizon (None where no fill has a complete horizon)."""
    out: dict[int, float | None] = {}
    for h in horizons_ns:
        num = 0
        lots = 0
        for f in fills:
            if not keep(f) or f.ts + h > end_ts:
                continue
            mark = mids.mid_x2_before(f.ts) if h == 0 else mids.mid_x2_at(f.ts + h)
            if mark is None:
                continue
            num += f.side.sign * (mark - 2 * f.px) * f.qty
            lots += f.qty
        out[h] = num / (2 * lots) if lots else None
    return out


def informed(fill: FillRecord) -> bool:
    return fill.counterparty is FlowLabel.INFORMED


def not_informed(fill: FillRecord) -> bool:
    return fill.counterparty is not FlowLabel.INFORMED


class PostedLots:
    """``SimulationObserver`` summing the lots each time one of ``owner``'s order versions rests."""

    def __init__(self, owner: AgentId) -> None:
        self._owner = owner
        self.lots = 0
        self.rests = 0

    def on_latent(self, ts: Nanos, price: float, regime: str) -> None:
        del ts, price, regime

    def on_market_update(self, update: MarketUpdate) -> None:
        del update

    def on_book_events(self, ts: Nanos, events: Sequence[BookEvent]) -> None:
        del ts
        for event in events:
            if isinstance(event, OrderAccepted) and event.owner == self._owner:
                self.lots += event.leaves
                self.rests += 1


def max_abs_position(fills: Sequence[FillRecord]) -> int:
    position = worst = 0
    for f in fills:
        position += f.side.sign * f.qty
        worst = max(worst, abs(position))
    return worst


def counterparty_lots(fills: Sequence[FillRecord]) -> Mapping[FlowLabel, int]:
    out: dict[FlowLabel, int] = {}
    for f in fills:
        out[f.counterparty] = out.get(f.counterparty, 0) + f.qty
    return out
