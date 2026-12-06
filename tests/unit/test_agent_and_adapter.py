"""mm.strategy.agent.MarketMakingAgent and mm.sim.market_maker.MarketMakerParticipant"""

from __future__ import annotations

from mm.domain.book_events import OrderModified, OrderRejected, RejectReason
from mm.domain.events import BookTop, PriceLevel, Trade
from mm.domain.orders import Fill, KeepQuote, PullQuote, Quote, QuoteAction, ReplaceQuote
from mm.domain.state import IntensityParams
from mm.domain.types import (
    AgentId,
    FlowLabel,
    Liquidity,
    Money,
    Nanos,
    OrderId,
    Qty,
    Side,
    Tick,
)
from mm.signals.fair_value import MicropriceFairValue
from mm.signals.markout import FifoMarkoutTracker
from mm.signals.ofi import OrderFlowImbalance
from mm.signals.toxicity import CompositeToxicity
from mm.signals.volatility import EwmaVolatility
from mm.signals.vpin import Vpin
from mm.sim.base import Cancel, MarketUpdate, Modify, Submit
from mm.sim.ids import SequentialIds
from mm.sim.market_maker import MarketMakerParticipant
from mm.sim.order_factory import OrderFactory
from mm.strategy.agent import MarketMakingAgent
from mm.strategy.naive import NaiveSymmetricQuoter
from mm.strategy.rounding import ConservativeTickRounder

SEC = 1_000_000_000


def lv(px: int, qty: int) -> PriceLevel:
    return PriceLevel(Tick(px), Qty(qty))


def top(ts: int, bid: int | None, ask: int | None, qty: int = 20) -> BookTop:
    return BookTop(Nanos(ts), lv(bid, qty) if bid else None, lv(ask, qty) if ask else None)


def make_agent(half_spread: float = 1.0) -> MarketMakingAgent:
    return MarketMakingAgent(
        fair=MicropriceFairValue(imbalance_clip=0.0, fallback_max_age_ns=0),
        volatility=EwmaVolatility(
            halflife_ns=30 * SEC, floor_ticks_sqrt_s=0.1, sample_interval_ns=SEC
        ),
        intensity=IntensityParams(a=1.0, k=1.0),
        toxicity=CompositeToxicity(
            vpin=Vpin(bucket_volume=10, window_buckets=5),
            ofi=OrderFlowImbalance(halflife_ns=SEC),
            weight_markout=1.0,
            weight_vpin=0.5,
            weight_ofi=0.5,
            logistic_slope=4.0,
            logistic_midpoint=0.5,
            halflife_ns=30 * SEC,
            markout_prior_lots=4.0,
        ),
        markouts=FifoMarkoutTracker(horizons_ns=[SEC]),
        strategy=NaiveSymmetricQuoter(half_spread_ticks=half_spread, qty=2, max_inventory=3),
        rounder=ConservativeTickRounder(post_only=True, band_ticks=None),
    )


def fill(ts: int, side: Side, px: int, qty: int, oid: int = 0) -> Fill:
    return Fill(
        Nanos(ts),
        OrderId(oid),
        AgentId("mm"),
        side,
        Tick(px),
        Qty(qty),
        Money(0),
        Liquidity.MAKER,
        FlowLabel.EXOGENOUS,
    )


# ---------------------------------------------------------------- agent


def test_agent_quotes_around_fair_and_pulls_without_two_sided_book() -> None:
    agent = make_agent()
    action = agent.on_market_data(top(0, 96, 104), Nanos(0))
    assert action == ReplaceQuote(Quote(lv(99, 2), lv(101, 2)))
    assert agent.on_market_data(top(1, None, 104), Nanos(1)) == PullQuote()
    assert (
        agent.on_market_data(Trade(Nanos(2), Tick(104), Qty(1), Side.BID), Nanos(2)) == KeepQuote()
    )
    assert agent.on_timer(Nanos(3)) == KeepQuote()


def test_agent_tracks_inventory_and_respects_limit() -> None:
    agent = make_agent()
    agent.on_market_data(top(0, 96, 104), Nanos(0))
    agent.on_fill(fill(1, Side.BID, 99, 2), Nanos(1))
    agent.on_fill(fill(2, Side.BID, 99, 1), Nanos(2))
    assert agent.position == 3
    action = agent.on_market_data(top(3, 96, 104), Nanos(3))
    assert isinstance(action, ReplaceQuote)
    assert action.quote.bid is None  # at the limit: no more buying
    assert action.quote.ask == lv(101, 2)


def test_agent_feeds_losing_markouts_into_toxicity() -> None:
    agent = make_agent()
    agent.on_market_data(top(0, 96, 104), Nanos(0))
    agent.on_fill(fill(1, Side.BID, 99, 2), Nanos(1))  # bought at 99, fair 100
    agent.on_market_data(top(2 * SEC, 86, 94), Nanos(2 * SEC))  # fair fell 10: we lost 9/lot
    assert agent.last_toxicity.level > 0.9
    assert agent.last_toxicity.bias < 0  # our buys were picked off: sellers informed


# ---------------------------------------------------------------- adapter


class ScriptedAgent:
    """TradingAgent replaying a list of actions and recording what it was given."""

    def __init__(self, actions: list[QuoteAction]) -> None:
        self.actions = actions
        self.books: list[BookTop] = []
        self.fills: list[Fill] = []

    def on_market_data(self, event: object, now: Nanos) -> QuoteAction:
        if isinstance(event, BookTop):
            self.books.append(event)
            return self.actions.pop(0) if self.actions else KeepQuote()
        return KeepQuote()

    def on_fill(self, fill: Fill, now: Nanos) -> None:
        self.fills.append(fill)

    def on_timer(self, now: Nanos) -> QuoteAction:
        return KeepQuote()


def adapter(
    actions: list[QuoteAction], max_ops: int = 50
) -> tuple[MarketMakerParticipant, ScriptedAgent]:
    agent = ScriptedAgent(actions)
    orders = OrderFactory(AgentId("mm"), FlowLabel.AGENT, SequentialIds(0))
    return MarketMakerParticipant(orders, agent, max_ops_per_s=max_ops), agent


def update(ts: int, bids: list[tuple[int, int]], asks: list[tuple[int, int]]) -> MarketUpdate:
    b = tuple(lv(p, q) for p, q in bids)
    a = tuple(lv(p, q) for p, q in asks)
    return MarketUpdate(
        Nanos(ts), BookTop(Nanos(ts), b[0] if b else None, a[0] if a else None), (), b, a
    )


def test_adapter_submits_then_modifies_in_place_then_keeps() -> None:
    q1 = ReplaceQuote(Quote(lv(99, 2), lv(101, 2)))
    q2 = ReplaceQuote(Quote(lv(98, 2), lv(101, 2)))
    mm, _ = adapter([q1, q2, q2])
    first = list(mm.on_market_data(Nanos(0), update(0, [(97, 20)], [(103, 20)])))
    assert [type(a) for a in first] == [Submit, Submit]
    second = list(mm.on_market_data(Nanos(1), update(1, [(97, 20)], [(103, 20)])))
    assert second == [Modify(first[0].order.id, Tick(98), Qty(2))]  # type: ignore[union-attr]
    assert list(mm.on_market_data(Nanos(2), update(2, [(97, 20)], [(103, 20)]))) == []


def test_adapter_pull_cancels_live_orders() -> None:
    mm, _ = adapter([ReplaceQuote(Quote(lv(99, 2), lv(101, 2))), PullQuote()])
    first = list(mm.on_market_data(Nanos(0), update(0, [(97, 20)], [(103, 20)])))
    pulled = list(mm.on_market_data(Nanos(1), update(1, [(97, 20)], [(103, 20)])))
    assert sorted(a.order_id for a in pulled if isinstance(a, Cancel)) == sorted(
        a.order.id for a in first if isinstance(a, Submit)
    )


def test_agent_sees_book_without_our_own_size() -> None:
    mm, agent = adapter([ReplaceQuote(Quote(lv(99, 2), lv(101, 2)))])
    mm.on_market_data(Nanos(0), update(0, [(97, 20)], [(103, 20)]))
    # our 2-lot quotes are now the touch; the agent must still see the others' book
    mm.on_market_data(Nanos(1), update(1, [(99, 2), (97, 20)], [(101, 2), (103, 20)]))
    assert agent.books[-1].bid == lv(97, 20)
    assert agent.books[-1].ask == lv(103, 20)
    # someone else joins our bid level: only our 2 lots are removed
    mm.on_market_data(Nanos(2), update(2, [(99, 7), (97, 20)], [(101, 2), (103, 20)]))
    assert agent.books[-1].bid == lv(99, 5)


def test_in_flight_modify_is_excluded_at_old_and_new_price_until_acknowledged() -> None:
    q1 = ReplaceQuote(Quote(lv(99, 2), lv(101, 2)))
    q2 = ReplaceQuote(Quote(lv(98, 2), lv(101, 2)))
    mm, agent = adapter([q1, q2])
    sent = list(mm.on_market_data(Nanos(0), update(0, [(97, 20)], [(103, 20)])))
    bid_id = sent[0].order.id  # type: ignore[union-attr]
    mm.on_market_data(Nanos(1), update(1, [(99, 2), (97, 20)], [(101, 2), (103, 20)]))  # -> modify
    # stale snapshot still shows our order at 99: it must not be mistaken for others' size
    mm.on_market_data(Nanos(2), update(2, [(99, 2), (97, 20)], [(101, 2), (103, 20)]))
    assert agent.books[-1].bid == lv(97, 20)
    mm.on_exec_report(
        Nanos(3),
        OrderModified(
            Nanos(3),
            bid_id,
            AgentId("mm"),
            Side.BID,
            Tick(99),
            Qty(2),
            Tick(98),
            Qty(2),
            priority_kept=False,
        ),
    )
    mm.on_market_data(Nanos(4), update(4, [(99, 3), (97, 20)], [(101, 2), (103, 20)]))
    assert agent.books[-1].bid == lv(99, 3)  # acknowledged: 99 is someone else's now


def test_rejected_or_filled_orders_are_replaced_next_update() -> None:
    q = ReplaceQuote(Quote(lv(99, 2), lv(101, 2)))
    mm, agent = adapter([q, q])
    sent = list(mm.on_market_data(Nanos(0), update(0, [(97, 20)], [(103, 20)])))
    bid, ask = (a.order for a in sent if isinstance(a, Submit))
    mm.on_exec_report(Nanos(1), OrderRejected(Nanos(1), bid.id, RejectReason.POST_ONLY_WOULD_CROSS))
    mm.on_exec_report(Nanos(1), fill(1, Side.ASK, 101, 2, oid=ask.id))
    assert agent.fills[-1].qty == 2
    again = list(mm.on_market_data(Nanos(2), update(2, [(97, 20)], [(103, 20)])))
    assert [type(a) for a in again] == [Submit, Submit]


def test_quote_rate_limit_caps_adding_operations() -> None:
    quotes: list[QuoteAction] = [
        ReplaceQuote(Quote(lv(90 + i % 2, 2), lv(110 + i % 2, 2))) for i in range(40)
    ]
    mm, _ = adapter(quotes, max_ops=10)
    sent = 0
    for i in range(40):
        sent += len(mm.on_market_data(Nanos(i * 1000), update(i * 1000, [(80, 9)], [(120, 9)])))
    assert sent == 10  # every update wants to move both sides; the budget stops at 10
    assert mm.ops_in_last_second == 10
    later = mm.on_market_data(Nanos(2 * SEC), update(2 * SEC, [(80, 9)], [(120, 9)]))
    assert len(later) <= 2  # the window has rolled: re-quoting resumes


def test_agent_tracks_how_long_the_position_kept_its_sign() -> None:
    agent = make_agent()
    seen: list[int] = []

    class Spy:
        def target(self, ctx: object) -> None:
            seen.append(ctx.inventory_age_ns)  # type: ignore[attr-defined]

    agent._strategy = Spy()
    agent.on_market_data(top(0, 99, 101), Nanos(0))
    agent.on_fill(fill(10, Side.BID, 99, 1), Nanos(10))  # long since t=10
    agent.on_market_data(top(50, 99, 101), Nanos(50))
    agent.on_fill(fill(60, Side.BID, 99, 1), Nanos(60))  # same sign: age keeps running
    agent.on_market_data(top(80, 99, 101), Nanos(80))
    agent.on_fill(fill(90, Side.ASK, 101, 3), Nanos(90))  # flips short at t=90
    agent.on_market_data(top(100, 99, 101), Nanos(100))
    agent.on_fill(fill(110, Side.BID, 99, 1), Nanos(110))  # flat
    agent.on_market_data(top(120, 99, 101), Nanos(120))
    assert seen == [0, 40, 70, 10, 0]
