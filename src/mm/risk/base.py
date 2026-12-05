"""Ports for pre-trade risk, the kill switch and runtime invariant monitoring."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from mm.domain.events import BookTop
from mm.domain.orders import Fill, Order, Quote
from mm.domain.state import RiskView, Violation
from mm.domain.types import Nanos


@dataclass(frozen=True, slots=True)
class Allow:
    pass


@dataclass(frozen=True, slots=True)
class Amend:
    quote: Quote
    reason: str


@dataclass(frozen=True, slots=True)
class Reject:
    reason: str


RuleDecision = Allow | Amend | Reject


@dataclass(frozen=True, slots=True)
class GateResult:
    """Final quote after every rule ran (None = pull), with an audit trail of rule outcomes."""

    quote: Quote | None
    audit: tuple[str, ...]


class RiskRule(Protocol):
    @property
    def name(self) -> str: ...

    def check(self, quote: Quote, view: RiskView) -> RuleDecision: ...


class RiskGate(Protocol):
    def filter(self, quote: Quote | None, view: RiskView) -> GateResult:
        """Apply rules in order; a tripped kill switch is checked first (I-9)."""
        ...


class KillSwitch(Protocol):
    def trip(self, reason: str, ts: Nanos) -> None:
        """Absorbing: once tripped, stays tripped for the rest of the run."""
        ...

    @property
    def tripped(self) -> bool: ...


class InvariantMonitor(Protocol):
    def check_quote(self, quote: Quote | None, view: RiskView, book: BookTop | None) -> None: ...

    def check_fill(self, fill: Fill, order: Order, arrival_ts: Nanos) -> None: ...

    def violations(self) -> Sequence[Violation]: ...
