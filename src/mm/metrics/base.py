"""Ports for accounting and reporting: ledger, metrics collection, report writing."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from mm.domain.orders import Fill
from mm.domain.state import PnLSnapshot, RunReport, ToxicityScore
from mm.domain.types import Money, Nanos


class FillListener(Protocol):
    def on_fill(self, fill: Fill) -> None: ...


class Ledger(FillListener, Protocol):
    """The only component that mutates cash and position (exact integer arithmetic)."""

    def position(self) -> int: ...

    def cash(self) -> Money: ...

    def snapshot(self, ts: Nanos, mark_x2: int | None) -> PnLSnapshot: ...


class MetricsSink(Protocol):
    def on_snapshot(self, snap: PnLSnapshot, toxicity: ToxicityScore) -> None: ...

    def on_decision_latency(self, nanos: int) -> None:
        """Wall-clock decision latency; reported separately from deterministic metrics."""
        ...

    def finalize(self) -> RunReport: ...


class ReportWriter(Protocol):
    def write(self, report: RunReport, out_dir: Path) -> None: ...
