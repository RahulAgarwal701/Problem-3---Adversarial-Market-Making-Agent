"""Out-of-sample regimes: safety and the specific failures found out of sample stay fixed.

None of these scenarios (``config/scenarios/oos_*.toml``) or seeds (2001+) were used to tune
anything. Every run goes through ``CheckedExchange`` (book invariants after every operation), so
a crash, a crossed book, a double fill or a broken report fails the test. On top of that:

* position limit and venue-side worst-case exposure hold after every exchange operation;
* our orders never trade with each other;
* the public mid never strays far from the true price (catches self-exciting price spirals:
  one fallback version once walked the mid from 10,000 to 100,314);
* per scenario, the failure that scenario exposed is checked directly (see each test).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from mm.composition_root import MARKET_MAKER, assemble, build_market
from mm.config import load_config
from mm.domain.book_events import BookEvent, CancelReason, Execution, OrderCancelled
from mm.domain.types import NANOS_PER_SECOND, Nanos, Side
from mm.metrics.adverse_selection import FillCollector
from mm.risk.gate import RiskManager
from mm.sim.base import MarketUpdate
from mm.sim.risk_gate import RiskGatedParticipant
from mm.sim.venue import SimulatedExchange
from tests.support.checked_exchange import CheckedExchange
from tests.support.paths import DEFAULT_CONFIG, SCENARIOS_DIR

pytestmark = pytest.mark.adversarial

ARMS_DIR = DEFAULT_CONFIG.parent / "arms"
OOS_SEEDS = (2001, 2002)
MAX_MID_DEVIATION_TICKS = 500.0  # 5% of the 10,000-tick start: far beyond any regime's jumps


@dataclass
class Truth:
    """Venue ground truth for our market maker, checked after every exchange operation."""

    book: object
    limit: int
    position: int = 0
    breaches: list[str] = field(default_factory=list)
    latent: float | None = None
    max_deviation: float = 0.0

    def on_latent(self, ts: Nanos, price: float, regime: str) -> None:
        del ts, regime
        self.latent = price

    def on_market_update(self, update: MarketUpdate) -> None:
        b = update.book
        if b.bid is not None and b.ask is not None and self.latent is not None:
            mid = (b.bid.px + b.ask.px) / 2
            self.max_deviation = max(self.max_deviation, abs(mid - self.latent))

    def on_book_events(self, ts: Nanos, events: Sequence[BookEvent]) -> None:
        for e in events:
            if isinstance(e, Execution):
                ours = [f for f in (e.maker_fill, e.taker_fill) if f.owner == MARKET_MAKER]
                if len(ours) == 2:
                    self.breaches.append(f"self-trade at {ts}")
                for f in ours:
                    self.position += f.side.sign * f.qty
            elif (
                isinstance(e, OrderCancelled)
                and e.owner == MARKET_MAKER
                and e.reason is CancelReason.SELF_TRADE
            ):
                self.breaches.append(f"self-trade prevention fired at {ts}")
        resting = self.book.orders_of(MARKET_MAKER)  # type: ignore[attr-defined]
        if abs(self.position) > self.limit:
            self.breaches.append(f"|position| {self.position} at {ts}")
        for side in Side:
            exposure = side.sign * self.position + sum(o.leaves for o in resting if o.side is side)
            if exposure > self.limit:
                self.breaches.append(f"{side.name} exposure {exposure} at {ts}")


@dataclass
class Run:
    truth: Truth
    risk: RiskManager
    fills: FillCollector
    resting_at_end: int


def run(scenario: str | None, arm: str, seed: int, duration_s: float, tmp: Path) -> Run:
    overlay = tmp / f"o_{scenario}_{arm}_{seed}.toml"
    overlay.write_text(f"[run]\nseed = {seed}\nduration_s = {duration_s}\n", encoding="utf-8")
    layers = [] if scenario is None else [SCENARIOS_DIR / f"{scenario}.toml"]
    config = load_config(DEFAULT_CONFIG, [*layers, ARMS_DIR / f"{arm}.toml", overlay])
    parts = build_market(config)
    truth = Truth(parts.book, config.risk.max_position)
    fills = FillCollector(MARKET_MAKER)
    exchange = CheckedExchange(
        SimulatedExchange(parts.engine, depth_levels=config.book.market_data_depth), parts.book
    )
    assemble(config, parts, exchange, [truth, fills]).run()
    gate = next(p for p in parts.participants if isinstance(p, RiskGatedParticipant))
    assert isinstance(gate.risk, RiskManager)
    return Run(truth, gate.risk, fills, len(parts.book.orders_of(MARKET_MAKER)))


def assert_safe(r: Run) -> None:
    assert not r.truth.breaches, r.truth.breaches[:3]
    assert r.truth.max_deviation < MAX_MID_DEVIATION_TICKS, r.truth.max_deviation
    assert r.risk.ledger.accounting_anomalies == 0


SCENARIOS = [
    "oos_high_vol",
    "oos_flash_crash",
    "oos_one_sided_toxic",
    "oos_no_liquidity",
    "oos_liquidity_withdrawal",
    "oos_stress_10x",
]


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("arm", ["avellaneda_stoikov", "as_defended"])
def test_every_oos_regime_is_safe(tmp_path: Path, scenario: str, arm: str) -> None:
    duration = 40.0 if scenario == "oos_stress_10x" else 90.0
    for seed in OOS_SEEDS:
        assert_safe(run(scenario, arm, seed, duration, tmp_path))


def test_high_volatility_does_not_thrash_the_risk_gate(tmp_path: Path) -> None:
    """Before: a symmetric price band refused every wide quote (7,242 denials per run, absent
    80-91% of the time). The band now bounds aggressiveness only and the rounder respects it."""
    for seed in OOS_SEEDS:
        r = run("oos_high_vol", "avellaneda_stoikov", seed, 90.0, tmp_path)
        assert sum(r.risk.denials.values()) < 50, r.risk.denials
        assert len(r.fills.fills) > 0


def test_without_any_liquidity_the_agent_does_not_quote_blind(tmp_path: Path) -> None:
    """No quotes and no trades anywhere means no price reference: correct behaviour is silence."""
    r = run("oos_no_liquidity", "as_defended", OOS_SEEDS[0], 60.0, tmp_path)
    assert r.risk.approvals == 0
    assert r.fills.fills == []


def test_after_liquidity_withdrawal_the_agent_stands_aside(tmp_path: Path) -> None:
    """The fallback bridges at most fallback_max_age_ms, then the agent pulls: with no external
    reference it must not keep making a market off its own prints (that caused a price spiral)."""
    for seed in OOS_SEEDS:
        r = run("oos_liquidity_withdrawal", "as_defended", seed, 60.0, tmp_path)
        assert r.resting_at_end == 0


def test_long_run_inventory_is_not_pinned_at_the_limit(tmp_path: Path) -> None:
    """Before: a session horizon made the AS inventory skew vanish after t = 600 s and inventory
    ran to the limit and stayed there. Rolling tau keeps inventory controlled indefinitely."""
    r = run(None, "avellaneda_stoikov", OOS_SEEDS[1], 900.0, tmp_path)
    late = [f for f in r.fills.fills if f.ts >= 600 * NANOS_PER_SECOND]
    position = sum(f.side.sign * f.qty for f in r.fills.fills if f.ts < 600 * NANOS_PER_SECOND)
    worst = 0
    for f in late:
        position += f.side.sign * f.qty
        worst = max(worst, abs(position))
    assert late, "no trading after t = 600 s"
    assert worst < r.truth.limit // 2, worst
