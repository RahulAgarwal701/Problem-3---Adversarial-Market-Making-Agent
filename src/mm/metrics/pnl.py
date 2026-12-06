r"""Exact PnL decomposition: spread capture, adverse selection, inventory, fees (I-10).

For a fill on side ``s`` (``+1`` buy, ``-1`` sell) of ``q`` lots at price ``p`` and time ``t``,
with ``m`` the venue's public mid, ``h`` the decomposition horizon and ``T`` the end of the run:

    spread capture      = s (m_t^- - p) q          (edge vs the mid just before the fill)
    adverse selection   = s (m_{t+h} - m_t^-) q    (how far the mid moved against us within h)
    inventory           = s (m_T - m_{t+h}) q      (what holding the lots beyond h earned)
    fees                = sum of fees paid         (negative = rebates)

Summed over fills the three terms telescope to ``sum s (m_T - p) q``, which equals
``cash + position * m_T`` with fees added back, so

    total = spread capture + adverse selection + inventory - fees = cash + position * m_T

holds **exactly**. Every term is computed in integer Money from ``mark_x2 = bid + ask`` (twice the
mid) with an even ``cash_scale``, so the identity is tested with ``==``, not a tolerance.
``t + h`` is clipped at ``T``. Where no two-sided book exists yet, the fill price stands in for
the mid (zero edge), and the last fill price stands in for the final mark. Only public data is
used, so this works on replayed tapes too; the ground-truth version against the latent price is
``metrics.adverse_selection`` (evaluation only).
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

from mm.domain.book_events import BookEvent
from mm.domain.types import Money, Nanos
from mm.metrics.adverse_selection import FillRecord
from mm.sim.base import MarketUpdate


class MidPath:
    """``SimulationObserver`` keeping the public mid (as ``bid + ask``) as a step function."""

    def __init__(self) -> None:
        self._ts: list[int] = []
        self._mid_x2: list[int] = []

    def on_latent(self, ts: Nanos, price: float, regime: str) -> None:
        del ts, price, regime

    def on_book_events(self, ts: Nanos, events: Sequence[BookEvent]) -> None:
        del ts, events

    def on_market_update(self, update: MarketUpdate) -> None:
        book = update.book
        if book.bid is not None and book.ask is not None:
            self.record(update.ts, book.bid.px + book.ask.px)

    def record(self, ts: int, mid_x2: int) -> None:
        if self._ts and ts < self._ts[-1]:
            raise ValueError("mid path must be appended in time order")
        if self._mid_x2 and self._mid_x2[-1] == mid_x2:
            return
        self._ts.append(ts)
        self._mid_x2.append(mid_x2)

    def mid_x2_at(self, ts: int) -> int | None:
        """Mid (x2) of the last update at or before ``ts``."""
        index = bisect.bisect_right(self._ts, ts) - 1
        return self._mid_x2[index] if index >= 0 else None

    def mid_x2_before(self, ts: int) -> int | None:
        """Mid (x2) prevailing strictly before ``ts`` (what a fill at ``ts`` traded against)."""
        index = bisect.bisect_left(self._ts, ts) - 1
        return self._mid_x2[index] if index >= 0 else None

    def __len__(self) -> int:
        return len(self._ts)


@dataclass(frozen=True, slots=True)
class PnLDecomposition:
    """All fields in Money (1/cash_scale of a tick x lot)."""

    spread_capture: Money
    adverse_selection: Money
    inventory: Money
    fees: Money
    total: Money
    cash_scale: int

    def ticks_lots(self, money: int) -> float:
        return money / self.cash_scale


def final_mark_x2(fills: Sequence[FillRecord], mids: MidPath, end_ts: int) -> int | None:
    mark = mids.mid_x2_at(end_ts)
    if mark is not None:
        return mark
    return 2 * fills[-1].px if fills else None


def decompose(
    fills: Sequence[FillRecord],
    mids: MidPath,
    *,
    horizon_ns: int,
    end_ts: int,
    cash_scale: int,
) -> PnLDecomposition:
    if cash_scale <= 0 or cash_scale % 2:
        raise ValueError("cash_scale must be positive and even")
    if horizon_ns < 0:
        raise ValueError("horizon_ns must be >= 0")
    half = cash_scale // 2
    m_end = final_mark_x2(fills, mids, end_ts)
    spread = adverse = inventory = fees = cash = position = 0
    for fill in fills:
        s, q, p = fill.side.sign, fill.qty, fill.px
        before = mids.mid_x2_before(fill.ts)
        m_t = before if before is not None else 2 * p
        later = mids.mid_x2_at(min(fill.ts + horizon_ns, end_ts))
        m_h = later if later is not None else m_t
        m_last = m_end if m_end is not None else m_h
        spread += s * (m_t - 2 * p) * q * half
        adverse += s * (m_h - m_t) * q * half
        inventory += s * (m_last - m_h) * q * half
        fees += fill.fee
        cash -= s * p * q * cash_scale + fill.fee
        position += s * q
    total = cash + position * (m_end or 0) * half
    return PnLDecomposition(
        Money(spread), Money(adverse), Money(inventory), Money(fees), Money(total), cash_scale
    )
