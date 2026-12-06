"""Simulated participants: noise, informed, momentum, sniper, background maker."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from mm.domain.book_events import CancelReason, OrderCancelled
from mm.domain.events import BookTop, PriceLevel
from mm.domain.orders import Fill
from mm.domain.types import (
    AgentId,
    FlowLabel,
    Liquidity,
    Money,
    Nanos,
    OrderId,
    OrderKind,
    Qty,
    Side,
    Tick,
)
from mm.sim.adversaries.informed import InformedTrader
from mm.sim.adversaries.momentum import MomentumTrader
from mm.sim.adversaries.noise import NoiseTrader
from mm.sim.adversaries.sniper import QuoteSniper
from mm.sim.base import Action, Cancel, MarketUpdate, Modify, Submit, Wakeup
from mm.sim.ids import SequentialIds
from mm.sim.liquidity import BackgroundMaker
from mm.sim.order_factory import LastBook, OrderFactory, next_poisson_arrival
from mm.sim.rng import SeededRandom
from tests.support.fakes import ScriptedRandom, TableOracle

SEC = 1_000_000_000


def factory(name: str = "agent", label: FlowLabel = FlowLabel.NOISE) -> OrderFactory:
    return OrderFactory(AgentId(name), label, SequentialIds(0))


def update(bid: int | None, ask: int | None, ts: int = 0, qty: int = 10) -> MarketUpdate:
    def level(px: int | None) -> PriceLevel | None:
        return None if px is None else PriceLevel(Tick(px), Qty(qty))

    return MarketUpdate(Nanos(ts), BookTop(Nanos(ts), level(bid), level(ask)), ())


def submits(actions: Sequence[Action]) -> list[Submit]:
    return [a for a in actions if isinstance(a, Submit)]


def wakeups(actions: Sequence[Action]) -> list[Wakeup]:
    return [a for a in actions if isinstance(a, Wakeup)]


# ---------------------------------------------------------------- shared helpers


def test_poisson_arrival_always_advances_time() -> None:
    rng = SeededRandom("t")
    now = Nanos(100)
    for _ in range(1000):
        nxt = next_poisson_arrival(rng, 1e12, now)  # absurd rate: gaps round to 0 ns
        assert nxt > now
        now = nxt


def test_last_book_views() -> None:
    view = LastBook()
    assert view.contra(Side.BID) is None
    assert view.mid() is None
    view.book = update(99, 101).book
    assert view.contra(Side.BID) == PriceLevel(Tick(101), Qty(10))
    assert view.contra(Side.ASK) == PriceLevel(Tick(99), Qty(10))
    assert view.mid() == 100.0


def test_order_factory_stamps_identity_and_floors_price() -> None:
    orders = factory("x", FlowLabel.SNIPER)
    first = orders.make(Side.ASK, -5, 2, OrderKind.IOC, Nanos(3))
    second = orders.make(Side.BID, 50, 1, OrderKind.LIMIT, Nanos(3))
    assert (first.owner, first.label, first.px, first.id) == ("x", FlowLabel.SNIPER, 1, 0)
    assert second.id == 1


# ---------------------------------------------------------------- noise


def test_noise_trader_needs_a_book_but_always_reschedules() -> None:
    trader = NoiseTrader(
        factory(),
        SeededRandom("n"),
        rate_hz=5.0,
        buy_probability=0.5,
        min_qty=1,
        max_qty=3,
        max_slippage_ticks=2,
    )
    start = trader.on_start(Nanos(0))
    assert len(wakeups(list(start))) == 1
    actions = trader.on_wakeup(Nanos(10), "arrival")
    assert submits(actions) == []
    assert len(wakeups(actions)) == 1


def test_noise_trader_prices_through_the_touch() -> None:
    trader = NoiseTrader(
        factory(),
        ScriptedRandom([0.1, 0.5, 0.2]),
        rate_hz=5.0,
        buy_probability=0.5,
        min_qty=1,
        max_qty=3,
        max_slippage_ticks=2,
    )
    trader.on_market_data(Nanos(0), update(99, 101))
    (submit,) = submits(trader.on_wakeup(Nanos(10), "arrival"))
    assert submit.order.side is Side.BID  # random() 0.1 < 0.5 -> buy
    assert submit.order.px == 103  # ask 101 + 2 ticks slippage
    assert submit.order.kind is OrderKind.IOC
    assert 1 <= submit.order.qty <= 3


def test_noise_trader_one_sided_pressure() -> None:
    trader = NoiseTrader(
        factory(),
        ScriptedRandom([0.7, 0.5]),
        rate_hz=5.0,
        buy_probability=0.8,
        min_qty=1,
        max_qty=1,
        max_slippage_ticks=0,
    )
    trader.on_market_data(Nanos(0), update(99, 101))
    (submit,) = submits(trader.on_wakeup(Nanos(10), "arrival"))
    assert submit.order.side is Side.BID  # 0.7 < 0.8: buys with probability 0.8


def test_noise_trader_validates_sizes() -> None:
    with pytest.raises(ValueError, match="buy_probability"):
        NoiseTrader(
            factory(),
            SeededRandom("n"),
            rate_hz=5.0,
            buy_probability=1.5,
            min_qty=1,
            max_qty=1,
            max_slippage_ticks=0,
        )
    with pytest.raises(ValueError, match="min_qty"):
        NoiseTrader(
            factory(),
            SeededRandom("n"),
            rate_hz=5.0,
            buy_probability=0.5,
            min_qty=3,
            max_qty=1,
            max_slippage_ticks=0,
        )


# ---------------------------------------------------------------- informed


def informed(price: float, noise: float = 0.0) -> InformedTrader:
    return InformedTrader(
        factory("inf", FlowLabel.INFORMED),
        SeededRandom("i"),
        TableOracle(price),
        rate_hz=1.0,
        qty=4,
        horizon_ns=5 * SEC,
        signal_noise_ticks=noise,
        threshold_ticks=1.0,
    )


def test_informed_buys_when_future_is_above_ask() -> None:
    trader = informed(105.5)
    trader.on_market_data(Nanos(0), update(99, 101))
    (submit,) = submits(trader.on_wakeup(Nanos(1), "arrival"))
    assert submit.order.side is Side.BID
    assert submit.order.px == 104  # floor(105.5 - 1.0): never pays beyond its edge
    assert submit.order.label is FlowLabel.INFORMED


def test_informed_sells_when_future_is_below_bid() -> None:
    trader = informed(95.2)
    trader.on_market_data(Nanos(0), update(99, 101))
    (submit,) = submits(trader.on_wakeup(Nanos(1), "arrival"))
    assert (submit.order.side, submit.order.px) == (Side.ASK, 97)  # ceil(95.2 + 1.0)


def test_informed_stays_out_inside_threshold() -> None:
    trader = informed(100.5)
    trader.on_market_data(Nanos(0), update(99, 101))
    actions = trader.on_wakeup(Nanos(1), "arrival")
    assert submits(actions) == []
    assert len(wakeups(actions)) == 1


def test_informed_looks_ahead_by_horizon() -> None:
    trader = InformedTrader(
        factory("inf"),
        SeededRandom("i"),
        TableOracle(100.0, slope_per_s=1.0),
        rate_hz=1.0,
        qty=1,
        horizon_ns=5 * SEC,
        signal_noise_ticks=0.0,
        threshold_ticks=1.0,
    )
    trader.on_market_data(Nanos(0), update(99, 101))
    (submit,) = submits(trader.on_wakeup(Nanos(0), "arrival"))  # sees 105 at t+5s
    assert (submit.order.side, submit.order.px) == (Side.BID, 104)


# ---------------------------------------------------------------- momentum


def momentum() -> MomentumTrader:
    return MomentumTrader(
        factory("mom", FlowLabel.MOMENTUM),
        SeededRandom("m"),
        rate_hz=1.0,
        qty=2,
        fast_halflife_ns=1 * SEC,
        slow_halflife_ns=20 * SEC,
        threshold_ticks=1.0,
        cooldown_ns=5 * SEC,
        max_slippage_ticks=1,
    )


def test_momentum_follows_an_uptrend_then_cools_down() -> None:
    assert momentum().trend is None  # no book seen yet
    trader = momentum()
    trader.on_market_data(Nanos(0), update(99, 101, ts=0))
    trader.on_market_data(Nanos(3 * SEC), update(109, 111, ts=3 * SEC))
    trend = trader.trend
    assert trend is not None
    assert trend > 1.0
    (submit,) = submits(trader.on_wakeup(Nanos(3 * SEC), "decide"))
    assert (submit.order.side, submit.order.px) == (Side.BID, 112)
    assert submits(trader.on_wakeup(Nanos(4 * SEC), "decide")) == []  # cooling down
    assert len(submits(trader.on_wakeup(Nanos(9 * SEC), "decide"))) == 1


def test_momentum_sells_a_downtrend_and_ignores_one_sided_books() -> None:
    trader = momentum()
    trader.on_market_data(Nanos(0), update(99, 101))
    trader.on_market_data(Nanos(1), update(None, 101))  # no mid: ignored
    trader.on_market_data(Nanos(3 * SEC), update(89, 91, ts=3 * SEC))
    (submit,) = submits(trader.on_wakeup(Nanos(3 * SEC), "decide"))
    assert (submit.order.side, submit.order.px) == (Side.ASK, 88)


def test_momentum_validates_halflives() -> None:
    with pytest.raises(ValueError, match="halflife"):
        MomentumTrader(
            factory(),
            SeededRandom("m"),
            rate_hz=1.0,
            qty=1,
            fast_halflife_ns=5,
            slow_halflife_ns=5,
            threshold_ticks=1.0,
            cooldown_ns=0,
            max_slippage_ticks=0,
        )


# ---------------------------------------------------------------- sniper


def test_sniper_hits_stale_ask_once_per_update() -> None:
    sniper = QuoteSniper(factory("snp", FlowLabel.SNIPER), qty=5, edge_ticks=1.0)
    assert sniper.on_latent(Nanos(0), 200.0) == ()  # no book seen yet
    sniper.on_market_data(Nanos(0), update(99, 101))
    assert sniper.on_latent(Nanos(1), 101.5) == ()  # edge 0.5 < 1.0
    (submit,) = submits(list(sniper.on_latent(Nanos(2), 102.0)))
    assert (submit.order.side, submit.order.px, submit.order.kind) == (Side.BID, 101, OrderKind.IOC)
    assert sniper.on_latent(Nanos(3), 103.0) == ()  # disarmed until the next update
    sniper.on_market_data(Nanos(4), update(99, 101))
    assert len(submits(list(sniper.on_latent(Nanos(5), 103.0)))) == 1


def test_sniper_hits_stale_bid() -> None:
    sniper = QuoteSniper(factory("snp"), qty=1, edge_ticks=1.0)
    sniper.on_market_data(Nanos(0), update(99, 101))
    (submit,) = submits(list(sniper.on_latent(Nanos(1), 97.9)))
    assert (submit.order.side, submit.order.px) == (Side.ASK, 99)


# ---------------------------------------------------------------- background maker


def maker() -> BackgroundMaker:
    return BackgroundMaker(
        factory("liq", FlowLabel.EXOGENOUS),
        half_spread_ticks=2,
        levels=3,
        level_step_ticks=1,
        qty_per_level=20,
        requote_threshold_ticks=1.0,
        withdraw_after_ns=0,
    )


def test_maker_ladder_is_never_crossed() -> None:
    ladder = maker().ladder(100.4)
    bids = [px for side, _, px in ladder if side is Side.BID]
    asks = [px for side, _, px in ladder if side is Side.ASK]
    assert bids == [98, 97, 96]
    assert asks == [103, 104, 105]
    assert max(bids) < min(asks)
    assert maker().ladder(100.0)[:2] == [(Side.BID, 0, 98), (Side.ASK, 0, 102)]


def test_maker_posts_post_only_ladder_then_requotes_by_modify() -> None:
    liq = maker()
    first = list(liq.on_latent(Nanos(0), 100.4))
    assert len(first) == 6
    assert all(isinstance(a, Submit) and a.order.kind is OrderKind.POST_ONLY for a in first)
    assert liq.on_latent(Nanos(1), 100.9) == ()  # moved 0.5 < threshold
    side_of = {a.order.id: a.order.side for a in first if isinstance(a, Submit)}
    moved = list(liq.on_latent(Nanos(2), 101.6))  # price rose 1.2 ticks
    assert all(isinstance(a, Modify) for a in moved)
    order = [side_of[a.order_id] for a in moved if isinstance(a, Modify)]
    assert order == [Side.ASK] * 3 + [Side.BID] * 3  # asks move away first: no self-cross
    falling = [side_of[a.order_id] for a in liq.on_latent(Nanos(3), 99.0) if isinstance(a, Modify)]
    assert falling == [Side.BID] * 3 + [Side.ASK] * 3


def test_maker_replaces_filled_slots_with_new_orders() -> None:
    liq = maker()
    first = [a for a in liq.on_latent(Nanos(0), 100.0) if isinstance(a, Submit)]
    best_bid = first[0].order
    liq.on_exec_report(
        Nanos(1),
        Fill(
            Nanos(1),
            best_bid.id,
            best_bid.owner,
            Side.BID,
            best_bid.px,
            Qty(20),
            Money(0),
            Liquidity.MAKER,
            FlowLabel.EXOGENOUS,
        ),
    )
    cancelled = first[1].order
    liq.on_exec_report(
        Nanos(1),
        OrderCancelled(
            Nanos(1),
            cancelled.id,
            cancelled.owner,
            cancelled.side,
            cancelled.px,
            Qty(20),
            CancelReason.USER,
        ),
    )
    assert liq.live_orders == 4
    actions = list(liq.on_latent(Nanos(2), 98.0))
    new_ids = {a.order.id for a in actions if isinstance(a, Submit)}
    assert {OrderId(6), OrderId(7)} == new_ids  # two dead slots re-filled with fresh ids
    assert all(not isinstance(a, Cancel) for a in actions)


def test_maker_validation() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        BackgroundMaker(
            factory(),
            half_spread_ticks=0,
            levels=1,
            level_step_ticks=1,
            qty_per_level=1,
            requote_threshold_ticks=1.0,
            withdraw_after_ns=0,
        )


def test_background_maker_withdraws_once_and_for_good() -> None:
    maker = BackgroundMaker(
        factory("liq", FlowLabel.EXOGENOUS),
        half_spread_ticks=2,
        levels=2,
        level_step_ticks=1,
        qty_per_level=5,
        requote_threshold_ticks=1.0,
        withdraw_after_ns=100,
    )
    posted = maker.on_latent(Nanos(10), 1000.0)
    assert len([a for a in posted if isinstance(a, Submit)]) == 4
    gone = maker.on_latent(Nanos(100), 1005.0)
    assert len(gone) == 4
    assert all(isinstance(a, Cancel) for a in gone)
    assert maker.on_latent(Nanos(200), 990.0) == ()
    with pytest.raises(ValueError, match="withdraw"):
        BackgroundMaker(
            factory(),
            half_spread_ticks=1,
            levels=1,
            level_step_ticks=1,
            qty_per_level=1,
            requote_threshold_ticks=1.0,
            withdraw_after_ns=-1,
        )
