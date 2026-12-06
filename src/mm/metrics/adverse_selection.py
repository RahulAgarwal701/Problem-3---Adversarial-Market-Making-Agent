r"""Ground-truth adverse-selection accounting for one participant's fills (evaluation only).

For a fill on side ``s`` (sign ``+1`` buy, ``-1`` sell) of ``q`` lots at price ``p`` and time ``t``,
with ``V`` the *latent* (true) price and horizon ``h``:

    spread capture      = s (V_t - p) q          (edge versus true value at the fill)
    adverse selection   = s (V_{t+h} - V_t) q    (how far truth moved against us afterwards)
    markout PnL         = s (V_{t+h} - p) q      = spread capture + adverse selection

All in tick·lots. Adverse selection is negative when the counterparty knew more. Using the
latent price (not a mid) makes this an evaluation-only metric: it needs the simulator's oracle
and true counterparty labels, which no participant ever sees (I-14). ``FillCollector`` gathers
the fills from the labelled engine events as a ``SimulationObserver``; ``evaluate`` does the
accounting, split by counterparty label.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from mm.domain.book_events import BookEvent, Execution
from mm.domain.types import AgentId, FlowLabel, Nanos, Side
from mm.sim.base import LatentPriceOracle, MarketUpdate


@dataclass(frozen=True, slots=True)
class FillRecord:
    ts: Nanos
    side: Side
    px: int
    qty: int
    counterparty: FlowLabel
    fee: int
    """Money paid (negative = rebate), kept so PnL accounting is exact (metrics.pnl)."""


@dataclass(frozen=True, slots=True)
class FlowStats:
    fills: int = 0
    lots: int = 0
    spread_capture: float = 0.0
    adverse_selection: float = 0.0

    @property
    def markout_pnl(self) -> float:
        return self.spread_capture + self.adverse_selection

    @property
    def adverse_per_lot(self) -> float:
        return self.adverse_selection / self.lots if self.lots else 0.0

    def add(self, spread: float, adverse: float, qty: int) -> FlowStats:
        return FlowStats(
            self.fills + 1,
            self.lots + qty,
            self.spread_capture + spread,
            self.adverse_selection + adverse,
        )


@dataclass(frozen=True, slots=True)
class AdverseSelectionReport:
    horizon_ns: int
    total: FlowStats
    by_counterparty: Mapping[FlowLabel, FlowStats] = field(default_factory=dict)

    def against(self, label: FlowLabel) -> FlowStats:
        return self.by_counterparty.get(label, FlowStats())


class FillCollector:
    """``SimulationObserver`` recording every fill of ``owner`` with its true counterparty."""

    def __init__(self, owner: AgentId) -> None:
        self._owner = owner
        self.fills: list[FillRecord] = []

    def on_latent(self, ts: Nanos, price: float, regime: str) -> None:
        del ts, price, regime

    def on_market_update(self, update: MarketUpdate) -> None:
        del update

    def on_book_events(self, ts: Nanos, events: Sequence[BookEvent]) -> None:
        del ts
        for event in events:
            if not isinstance(event, Execution):
                continue
            for fill in (event.maker_fill, event.taker_fill):
                if fill.owner == self._owner:
                    self.fills.append(
                        FillRecord(
                            fill.ts,
                            fill.side,
                            fill.px,
                            fill.qty,
                            fill.counterparty_label,
                            fill.fee,
                        )
                    )


def evaluate(
    fills: Iterable[FillRecord], oracle: LatentPriceOracle, horizon_ns: int
) -> AdverseSelectionReport:
    total = FlowStats()
    by_label: dict[FlowLabel, FlowStats] = {}
    for fill in fills:
        v_now = oracle.latent_fair(fill.ts)
        v_later = oracle.latent_fair(Nanos(fill.ts + horizon_ns))
        spread = fill.side.sign * (v_now - fill.px) * fill.qty
        adverse = fill.side.sign * (v_later - v_now) * fill.qty
        total = total.add(spread, adverse, fill.qty)
        by_label[fill.counterparty] = by_label.get(fill.counterparty, FlowStats()).add(
            spread, adverse, fill.qty
        )
    return AdverseSelectionReport(
        horizon_ns, total, dict(sorted(by_label.items(), key=lambda kv: kv[0].value))
    )
