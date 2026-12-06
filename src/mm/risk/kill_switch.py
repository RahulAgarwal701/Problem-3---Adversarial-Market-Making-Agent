"""Absorbing drawdown kill switch (I-9). Implements ``risk.base.KillSwitch``.

Drawdown is ``peak equity - equity`` (both integer Money; the peak starts at the initial equity
of 0). It is evaluated on every fill and every book update. When it reaches
``max_drawdown_money`` the switch trips and never resets; the gate then cancels every open order
and denies all new risk. It cannot undo a loss that has already happened (a gap through the
limit); what it guarantees is that no new risk is sent once the breach has been observed.
"""

from __future__ import annotations

from mm.domain.types import Money, Nanos, require_int


class DrawdownKillSwitch:
    def __init__(self, *, max_drawdown_money: int) -> None:
        require_int("max_drawdown_money", max_drawdown_money, minimum=1)
        self._max = max_drawdown_money
        self._peak = 0
        self._reason: str | None = None
        self._tripped_at: Nanos | None = None

    @property
    def peak(self) -> Money:
        return Money(self._peak)

    def update(self, equity: Money, ts: Nanos) -> None:
        self._peak = max(self._peak, equity)
        drawdown = self._peak - equity
        if drawdown >= self._max:
            self.trip(f"drawdown {drawdown} >= {self._max}", ts)

    def trip(self, reason: str, ts: Nanos) -> None:
        if self._reason is None:
            self._reason = reason
            self._tripped_at = ts

    @property
    def tripped(self) -> bool:
        return self._reason is not None

    @property
    def reason(self) -> str | None:
        return self._reason

    @property
    def tripped_at(self) -> Nanos | None:
        return self._tripped_at
