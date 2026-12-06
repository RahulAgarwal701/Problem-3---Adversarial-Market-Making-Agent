"""Thousands of random episodes: no risk limit is ever breached, and denied orders never reach
the book.

Each episode is a real simulation: event loop, latency with jitter, background liquidity and
noise traders. Into it goes a reckless ``ChaoticTrader`` behind the production
``RiskGatedParticipant`` and ``build_risk`` composition. Limits are drawn at random per episode,
from tight to loose. Evidence comes from three independent places:

* **Venue ground truth** (a simulation observer on book events and the book itself):
  ``|position| <= max_position`` and ``side * position + resting on side <= max_position`` after
  every exchange operation (I-4); no self-match and no self-trade-prevention cancel of ours; no
  denied order id ever appears in any book event.
* **The wire** (a spy between the gate and the venue sees every forwarded operation): size,
  price band, data staleness, rate per sliding second, nothing risk-adding after the kill
  switch, and no denied operation forwarded.
* **An independent reference model** (``tests.support.reference_risk``), built from the same
  observable stream: worst-case position and notional at the moment of every send, self-cross
  against every possible price of our opposite orders, and the drawdown at which the kill switch
  must trip.

A coverage test checks that every rule actually denied something and that the kill switch both
tripped and stayed quiet across episodes, so the invariants cannot pass vacuously.
"""

from __future__ import annotations

import dataclasses
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from mm.composition_root import assemble, build_market, build_risk
from mm.config import load_config
from mm.domain.book_events import (
    BookEvent,
    CancelReason,
    Execution,
    OrderAccepted,
    OrderCancelled,
    OrderModified,
    OrderRejected,
    RejectReason,
)
from mm.domain.orders import Fill
from mm.domain.types import NANOS_PER_SECOND, AgentId, FlowLabel, Nanos, OrderId, Side
from mm.risk.base import Approve, Decision
from mm.risk.gate import RiskManager
from mm.sim.base import (
    Action,
    Cancel,
    ExecReport,
    MarketUpdate,
    Modify,
    OrderAction,
    Submit,
)
from mm.sim.ids import SequentialIds
from mm.sim.latency import LatencyProfile
from mm.sim.order_factory import OrderFactory
from mm.sim.risk_gate import RiskGatedParticipant
from mm.sim.rng import StreamRngFactory
from mm.sim.venue import SimulatedExchange
from tests.support.chaos import ChaosProfile, ChaoticTrader
from tests.support.paths import DEFAULT_CONFIG
from tests.support.reference_risk import ReferenceRisk

pytestmark = pytest.mark.invariant

CHAOS = AgentId("chaos")
CHAOS_ID_BASE = 1_000_000_000  # our order ids; the market's own ids start at 0
EPISODES = int(os.environ.get("MM_RISK_EPISODES", "2000"))
DURATION_S = 4.0
LOT_MONEY = 10_000 * 10_000  # one lot at ~10,000 ticks, cash_scale 10,000


@dataclass(frozen=True)
class Limits:
    max_position: int
    max_order_qty: int
    max_notional_money: int
    max_per_s: int
    band_ticks: int
    stale_ns: int
    max_drawdown_money: int


def draw_limits(seed: int) -> Limits:
    rng = StreamRngFactory(seed).for_component("test.limits")
    max_position = rng.randint(1, 12)
    return Limits(
        max_position=max_position,
        max_order_qty=rng.randint(1, max_position),
        max_notional_money=rng.randint(1, 2 * max_position) * LOT_MONEY,
        max_per_s=rng.randint(1, 30),
        band_ticks=rng.randint(2, 20),
        stale_ns=rng.randint(1, 400) * 1_000_000,
        max_drawdown_money=rng.randint(1, 120) * 10_000,  # 1..120 tick-lots
    )


# ---------------------------------------------------------------------- observation


class BreachError(AssertionError):
    """Raised at the first violation: stops the episode immediately with the reason."""


@dataclass
class Breaches:
    items: list[str] = field(default_factory=list)
    fail_fast: bool = True

    def check(self, ok: bool, message: str) -> None:
        if ok:
            return
        if self.fail_fast:
            raise BreachError(message)
        self.items.append(message)


class Audit:
    def __init__(self) -> None:
        self.denied_submit_ids: set[OrderId] = set()
        self.denied_actions: list[OrderAction] = []
        self.approved_actions: list[OrderAction] = []

    def on_decision(self, now: Nanos, action: OrderAction, decision: Decision) -> None:
        del now
        if isinstance(decision, Approve):
            self.approved_actions.append(action)
            return
        self.denied_actions.append(action)
        if isinstance(action, Submit):
            self.denied_submit_ids.add(action.order.id)


class WireSpy:
    """Sits outside the gate: everything it returns is exactly what reaches the venue."""

    def __init__(self, gate: RiskGatedParticipant, limits: Limits, cash_scale: int) -> None:
        self.gate = gate
        self.limits = limits
        self.ref = ReferenceRisk(cash_scale)
        self.breaches = Breaches()
        self.forwarded: list[tuple[Nanos, Action]] = []
        self.op_times: list[int] = []
        self.ref_trip_ts: int | None = None
        self.ref_peak = 0
        self.trip_now: Nanos | None = None

    @property
    def agent_id(self) -> AgentId:
        return self.gate.agent_id

    def on_start(self, now: Nanos) -> Sequence[Action]:
        return self._wire(now, self.gate.on_start(now))

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        self.ref.book(update.book)
        if self.ref.position != 0:
            self._drawdown(update.book.ts)
        return self._wire(now, self.gate.on_market_data(now, update))

    def on_exec_report(self, now: Nanos, report: ExecReport) -> Sequence[Action]:
        self.ref.report(report)
        if isinstance(report, Fill):
            self._drawdown(report.ts)
        return self._wire(now, self.gate.on_exec_report(now, report))

    def on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]:
        return self._wire(now, self.gate.on_wakeup(now, tag))

    def _drawdown(self, ts: int) -> None:
        equity = self.ref.equity()
        self.ref_peak = max(self.ref_peak, equity)
        if self.ref_trip_ts is None and self.ref_peak - equity >= self.limits.max_drawdown_money:
            self.ref_trip_ts = ts

    def _wire(self, now: Nanos, actions: Sequence[Action]) -> Sequence[Action]:
        if self.gate.risk.tripped and self.trip_now is None:
            self.trip_now = now
            cancelled = {a.order_id for a in actions if isinstance(a, Cancel)}
            missing = self.ref.open_ids() - cancelled
            self.breaches.check(not missing, f"kill at {now}: open orders not cancelled {missing}")
        for action in actions:
            self.forwarded.append((now, action))
            if isinstance(action, Submit):
                o = action.order
                self._check_risk_adding(now, o.side, o.px, o.qty)
                self.ref.sent_new(o.id, o.side, o.px, o.qty)
            elif isinstance(action, Modify):
                side = self.ref.orders[action.order_id].side
                self._check_risk_adding(now, side, action.px, action.qty)
                self.ref.sent_modify(action.order_id, action.px, action.qty)
            elif isinstance(action, Cancel):
                self.ref.sent_cancel(action.order_id)
        return actions

    def _check_risk_adding(self, now: Nanos, side: Side, px: int, qty: int) -> None:
        lim, ref, check = self.limits, self.ref, self.breaches.check
        check(self.trip_now is None, f"risk-adding op at {now} after kill switch")
        check(qty <= lim.max_order_qty, f"qty {qty} > {lim.max_order_qty}")
        check(ref.last_book_ts is not None, "op before any market data")
        if ref.last_book_ts is not None:
            check(now - ref.last_book_ts <= lim.stale_ns, f"op on stale data at {now}")
        check(ref.mark_x2 is not None, "op before a two-sided book")
        if ref.mark_x2 is not None:
            through = side.sign * (2 * px - ref.mark_x2)
            check(through <= 2 * lim.band_ticks, f"{side} {px} beyond the aggressiveness band")
        opposite = ref.possible_prices(side.opposite)
        check(all((px - q) * side.sign < 0 for q in opposite), f"{side} {px} self-cross {opposite}")
        worst = side.sign * ref.position + ref.worst(side) + qty
        check(worst <= lim.max_position, f"worst-case {side} {worst} > {lim.max_position}")
        notional = ref.notional(side) + px * qty * ref.cash_scale
        check(notional <= lim.max_notional_money, f"notional {notional} > limit")
        recent = sum(1 for t in self.op_times if t > now - NANOS_PER_SECOND)
        check(recent < lim.max_per_s, f"rate: {recent + 1} ops in 1 s > {lim.max_per_s}")
        self.op_times.append(now)


class VenueTruth:
    """Simulation observer: what actually happened at the exchange."""

    def __init__(self, book: object, limits: Limits) -> None:
        self.book = book
        self.limits = limits
        self.position = 0
        self.ids_seen: set[int] = set()
        self.fills = 0
        self.breaches = Breaches()

    def on_latent(self, ts: Nanos, price: float, regime: str) -> None:
        del ts, price, regime

    def on_market_update(self, update: MarketUpdate) -> None:
        del update

    def on_book_events(self, ts: Nanos, events: Sequence[BookEvent]) -> None:
        for event in events:
            if isinstance(event, Execution):
                maker, taker = event.maker_fill, event.taker_fill
                ours = [f for f in (maker, taker) if f.owner == CHAOS]
                self.breaches.check(len(ours) < 2, f"self-match at {ts}")
                for f in ours:
                    self.position += f.side.sign * f.qty
                    self.ids_seen.add(f.order_id)
                    self.fills += 1
            elif isinstance(event, OrderAccepted | OrderModified | OrderCancelled):
                if event.owner == CHAOS:
                    self.ids_seen.add(event.order_id)
                    if isinstance(event, OrderCancelled):
                        self.breaches.check(
                            event.reason is not CancelReason.SELF_TRADE, f"STP cancel at {ts}"
                        )
            elif (
                isinstance(event, OrderRejected)
                and event.order_id >= CHAOS_ID_BASE
                and event.reason is not RejectReason.UNKNOWN_ORDER
            ):
                # An UNKNOWN_ORDER reject (e.g. a cancel naming a denied id) proves the venue
                # never knew the order; any other reject means the order itself arrived.
                self.ids_seen.add(event.order_id)
        self._exposure(ts)

    def _exposure(self, ts: Nanos) -> None:
        lim = self.limits.max_position
        resting = self.book.orders_of(CHAOS)  # type: ignore[attr-defined]
        self.breaches.check(abs(self.position) <= lim, f"|position| {self.position} > {lim}")
        for side in Side:
            on_side = sum(o.leaves for o in resting if o.side is side)
            exposure = side.sign * self.position + on_side
            self.breaches.check(exposure <= lim, f"venue {side} exposure {exposure} at {ts}")


# ---------------------------------------------------------------------- episode


@dataclass
class Outcome:
    limits: Limits
    breaches: list[str]
    denials: Counter[str]
    approvals: int
    fills: int
    tripped: bool


def run_episode(seed: int, tmp: Path) -> Outcome:
    limits = draw_limits(seed)
    overlay = tmp / f"risk_episode_{seed}.toml"
    overlay.write_text(
        f"[run]\nseed = {seed}\nduration_s = {DURATION_S}\n"
        "[market_maker]\nenabled = false\n"
        "[adversaries.informed]\nenabled = false\n"
        "[adversaries.momentum]\nenabled = false\n"
        "[adversaries.sniper]\nenabled = false\n"
        "[risk]\n"
        f"max_position = {limits.max_position}\nmax_order_qty = {limits.max_order_qty}\n"
        f"max_notional_money = {limits.max_notional_money}\n"
        f"max_quotes_per_s = {limits.max_per_s}\nprice_band_ticks = {limits.band_ticks}\n"
        f"stale_ns = {limits.stale_ns}\nmax_drawdown_money = {limits.max_drawdown_money}\n",
        encoding="utf-8",
    )
    config = load_config(DEFAULT_CONFIG, [overlay])
    parts = build_market(config)
    trader = ChaoticTrader(
        OrderFactory(CHAOS, FlowLabel.AGENT, SequentialIds(CHAOS_ID_BASE)),
        parts.rngs.for_component("test.chaos"),
        ChaosProfile(
            act_on_data=0.6,
            act_on_report=0.4,
            max_burst=4,
            qty_scale=limits.max_order_qty,
            band_ticks=limits.band_ticks,
            anchor_px=round(config.data.s0_ticks),  # type: ignore[union-attr]
        ),
    )
    audit = Audit()
    risk = build_risk(config)
    gate = RiskGatedParticipant(trader, risk, audit=audit)
    spy = WireSpy(gate, limits, config.instrument.cash_scale)
    lat = config.latency
    parts = dataclasses.replace(
        parts,
        participants=(*parts.participants, spy),
        profiles={
            **parts.profiles,
            CHAOS: LatencyProfile(
                lat.agent_market_data_ns, lat.agent_order_entry_ns, lat.agent_fill_report_ns
            ),
        },
    )
    truth = VenueTruth(parts.book, limits)
    exchange = SimulatedExchange(parts.engine, depth_levels=config.book.market_data_depth)
    check = Breaches(fail_fast=False)
    try:
        assemble(config, parts, exchange, [truth]).run()
    except BreachError as breach:
        check.items.append(str(breach))
    leaked = audit.denied_submit_ids & truth.ids_seen
    check.check(not leaked, f"denied orders reached the book: {sorted(leaked)[:5]}")
    forwarded_ids = {id(a) for _, a in spy.forwarded}
    check.check(
        not any(id(a) in forwarded_ids for a in audit.denied_actions), "denied op forwarded"
    )
    risk_adding = [a for _, a in spy.forwarded if isinstance(a, Submit | Modify)]
    check.check(
        {id(a) for a in risk_adding} == {id(a) for a in audit.approved_actions},
        "forwarded risk-adding ops differ from approved ops",
    )
    assert isinstance(risk, RiskManager)
    check.check(risk.ledger.accounting_anomalies == 0, "ledger fill larger than its version")
    kill = risk.kill_switch
    check.check(
        kill.tripped_at == spy.ref_trip_ts,
        f"kill switch at {kill.tripped_at}, reference breach at {spy.ref_trip_ts}",
    )
    end = round(DURATION_S * NANOS_PER_SECOND)
    if spy.trip_now is not None and spy.trip_now < end - NANOS_PER_SECOND:
        left = parts.book.orders_of(CHAOS)
        check.check(not left, f"orders still resting after kill switch: {len(left)}")
    return Outcome(
        limits,
        check.items,
        Counter(risk.denials),
        risk.approvals,
        truth.fills,
        kill.tripped,
    )


# ---------------------------------------------------------------------- tests


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory: pytest.TempPathFactory) -> list[Outcome]:
    tmp = tmp_path_factory.mktemp("risk_episodes")
    return [run_episode(seed, tmp) for seed in range(1, EPISODES + 1)]


def test_no_limit_is_ever_breached_and_denied_orders_never_reach_the_book(
    outcomes: list[Outcome],
) -> None:
    failed = [(i + 1, o.limits, o.breaches) for i, o in enumerate(outcomes) if o.breaches]
    assert not failed, f"{len(failed)} episodes breached; first: {failed[0]}"


def test_episodes_exercise_every_rule_and_the_kill_switch(outcomes: list[Outcome]) -> None:
    denials: Counter[str] = Counter()
    for o in outcomes:
        denials.update(o.denials)
    expected = {
        "kill_switch",
        "stale_data",
        "order_size",
        "price_band",
        "self_cross",
        "position",
        "notional",
        "order_rate",
        "not_open",
    }
    assert expected <= set(denials), f"rules never exercised: {expected - set(denials)}"
    tripped = sum(o.tripped for o in outcomes)
    assert 0.05 * len(outcomes) < tripped < 0.95 * len(outcomes), tripped
    assert sum(o.approvals for o in outcomes) > 10 * len(outcomes)
    assert sum(o.fills for o in outcomes) > 3 * len(outcomes)
    print(f"\n{len(outcomes)} episodes; denials {dict(denials)}; kill switch tripped {tripped}")
