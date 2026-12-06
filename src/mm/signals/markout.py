r"""Post-fill markout tracker: how far fair value moved against each of our fills.

For a fill on side ``s`` at price ``p`` and time ``t``, and each configured horizon ``h``,

    markout_h = s.sign * (fair(t + h) - fair(t))      [ticks per lot]   (adverse move)
    edge      = s.sign * (fair(t) - p)                [ticks per lot]   (spread captured)

with ``fair`` the agent's own fair value (public data only, I-14). A buy followed by a falling
price, or a sell followed by a rising one, gives a negative markout: realised adverse selection.

Pending fills sit in one FIFO queue per horizon. Fills arrive in time order and every queue has a
fixed delay, so each queue's due items are always at its head: ``due`` is O(number due), and
memory is O(fills within the longest horizon). A markout is evaluated at the first ``due`` call
at or after ``t + h``, with the fair value at that call (the most recent available).
Implements ``signals.base.MarkoutTracker``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from mm.domain.errors import ClockRegressionError
from mm.domain.orders import Fill
from mm.domain.state import Markout
from mm.domain.types import Nanos, require_int


class FifoMarkoutTracker:
    def __init__(self, *, horizons_ns: Sequence[int]) -> None:
        if not horizons_ns:
            raise ValueError("at least one horizon is required")
        for h in horizons_ns:
            require_int("horizon_ns", h, minimum=1)
        self._queues: dict[int, deque[tuple[Fill, float]]] = {h: deque() for h in horizons_ns}
        self._last_fill_ts = 0

    @property
    def pending(self) -> int:
        return sum(len(q) for q in self._queues.values())

    def on_fill(self, fill: Fill, fair_at_fill: float) -> None:
        if fill.ts < self._last_fill_ts:
            raise ClockRegressionError(f"fill at {fill.ts} after {self._last_fill_ts}")
        self._last_fill_ts = fill.ts
        for queue in self._queues.values():
            queue.append((fill, fair_at_fill))

    def due(self, now: Nanos, fair: float) -> Sequence[Markout]:
        out: list[Markout] = []
        for horizon, queue in self._queues.items():
            while queue and queue[0][0].ts + horizon <= now:
                fill, fair_then = queue.popleft()
                out.append(
                    Markout(
                        fill.order_id,
                        fill.ts,
                        Nanos(horizon),
                        fill.side.sign * (fair - fair_then),
                        fill.side,
                        fill.qty,
                        fill.side.sign * (fair_then - fill.px),
                    )
                )
        out.sort(key=lambda m: (m.fill_ts, m.horizon_ns))
        return out
