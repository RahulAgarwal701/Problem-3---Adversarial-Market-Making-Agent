"""Composition root: the only module that turns configuration into concrete objects.

Everything else depends on Protocols and receives collaborators through constructors. Every
random stream is named here, one per component, which is what makes a run reproducible and
keeps components statistically independent (DESIGN ADR-5).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from mm.book.fees import PerLotFeeSchedule
from mm.book.matching import PriceTimeMatchingEngine, SelfTradePolicy
from mm.book.order_book import LimitOrderBook
from mm.config.schema import (
    AppConfig,
    AvellanedaStoikovConfig,
    NaiveStrategyConfig,
    SyntheticDataConfig,
)
from mm.domain.protocols import IdGenerator, RngFactory
from mm.domain.state import IntensityParams
from mm.domain.types import NANOS_PER_MILLI, NANOS_PER_SECOND, AgentId, FlowLabel, Nanos
from mm.metrics.adverse_selection import FillCollector, evaluate
from mm.metrics.collector import Stopwatch
from mm.metrics.experiment import PerfMeasurement, RunMetrics
from mm.metrics.performance import (
    PostedLots,
    counterparty_lots,
    equity_curve,
    fill_ratio,
    hourly_sharpe,
    informed,
    markout_curve,
    max_abs_position,
    max_drawdown,
    not_informed,
    pnl_changes,
    sharpe,
)
from mm.metrics.pnl import MidPath, decompose
from mm.risk.gate import RiskManager
from mm.risk.kill_switch import DrawdownKillSwitch
from mm.risk.ledger import ExposureLedger
from mm.risk.limits import NotionalLimit, OrderSizeLimit, PositionLimit, PriceBand
from mm.risk.pretrade import OrderRateLimit, SelfCrossPrevention, StaleDataGuard
from mm.signals.base import VolatilityEstimator
from mm.signals.fair_value import MicropriceFairValue
from mm.signals.markout import FifoMarkoutTracker
from mm.signals.ofi import OrderFlowImbalance
from mm.signals.toxicity import CompositeToxicity
from mm.signals.volatility import EwmaVolatility
from mm.signals.vpin import Vpin
from mm.sim.adversaries.informed import InformedTrader
from mm.sim.adversaries.momentum import MomentumTrader
from mm.sim.adversaries.noise import NoiseTrader
from mm.sim.adversaries.sniper import QuoteSniper
from mm.sim.base import EventProfiler, Exchange, Participant, SimulationObserver
from mm.sim.ids import SequentialIds
from mm.sim.latency import FifoLatencyModel, LatencyProfile
from mm.sim.liquidity import BackgroundMaker
from mm.sim.loop import EventLoopSimulator
from mm.sim.market_maker import MarketMakerParticipant
from mm.sim.order_factory import OrderFactory
from mm.sim.risk_gate import RiskGatedParticipant
from mm.sim.rng import StreamRngFactory
from mm.sim.scheduler import HeapScheduler
from mm.sim.sources.synthetic import LatentPath, Regime, RegimeSwitchingJumpGBM
from mm.sim.venue import SimulatedExchange
from mm.strategy.agent import MarketMakingAgent
from mm.strategy.avellaneda_stoikov import AvellanedaStoikovQuoter
from mm.strategy.base import QuotingStrategy
from mm.strategy.naive import NaiveSymmetricQuoter
from mm.strategy.overlay import ToxicityOverlay
from mm.strategy.rounding import ConservativeTickRounder

LIQUIDITY: Final = AgentId("liquidity")
NOISE: Final = AgentId("noise")
INFORMED: Final = AgentId("informed")
MOMENTUM: Final = AgentId("momentum")
SNIPER: Final = AgentId("sniper")
MARKET_MAKER: Final = AgentId("mm")


def _seconds_to_ns(seconds: float) -> int:
    return round(seconds * NANOS_PER_SECOND)


def build_latent_path(data: SyntheticDataConfig, duration_s: float, rngs: RngFactory) -> LatentPath:
    names = [r.name for r in data.regimes]
    regimes = [
        Regime(
            name=r.name,
            drift_per_s=r.drift_per_s,
            vol_per_sqrt_s=r.vol_per_sqrt_s,
            jump_rate_hz=r.jump_rate_hz,
            jump_mean_log=r.jump_mean_log,
            jump_std_log=r.jump_std_log,
            exit_rate_hz=r.exit_rate_hz,
            next_weights=tuple((names.index(n), w) for n, w in sorted(r.next.items())),
        )
        for r in data.regimes
    ]
    step_ns = data.step_ms * NANOS_PER_MILLI
    steps = math.floor(_seconds_to_ns(duration_s) / step_ns) + 1
    process = RegimeSwitchingJumpGBM(
        regimes,
        names.index(data.initial_regime),
        s0=data.s0_ticks,
        step_ns=step_ns,
        diffusion_rng=rngs.for_component("price.diffusion"),
        jump_rng=rngs.for_component("price.jumps"),
        regime_rng=rngs.for_component("price.regime"),
    )
    return process.generate(steps)


def _participants(
    config: AppConfig, rngs: RngFactory, ids: IdGenerator, path: LatentPath
) -> tuple[list[Participant], dict[AgentId, LatencyProfile]]:
    adv = config.adversaries
    participants: list[Participant] = []
    profiles: dict[AgentId, LatencyProfile] = {}

    def add(participant: Participant, latency_ns: int) -> None:
        participants.append(participant)
        profiles[participant.agent_id] = LatencyProfile(latency_ns, latency_ns, latency_ns)

    if config.liquidity.enabled:
        liq = config.liquidity
        add(
            BackgroundMaker(
                OrderFactory(LIQUIDITY, FlowLabel.EXOGENOUS, ids),
                half_spread_ticks=liq.half_spread_ticks,
                levels=liq.levels,
                level_step_ticks=liq.level_step_ticks,
                qty_per_level=liq.qty_per_level,
                requote_threshold_ticks=liq.requote_threshold_ticks,
                withdraw_after_ns=_seconds_to_ns(liq.withdraw_after_s),
            ),
            liq.latency_ns,
        )
    if adv.noise.enabled:
        add(
            NoiseTrader(
                OrderFactory(NOISE, FlowLabel.NOISE, ids),
                rngs.for_component("agent.noise"),
                rate_hz=adv.noise.rate_hz,
                buy_probability=adv.noise.buy_probability,
                min_qty=adv.noise.min_qty,
                max_qty=adv.noise.max_qty,
                max_slippage_ticks=adv.noise.max_slippage_ticks,
            ),
            adv.noise.latency_ns,
        )
    if adv.informed.enabled:
        add(
            InformedTrader(
                OrderFactory(INFORMED, FlowLabel.INFORMED, ids),
                rngs.for_component("agent.informed"),
                path,
                rate_hz=adv.informed.rate_hz,
                qty=adv.informed.qty,
                horizon_ns=_seconds_to_ns(adv.informed.horizon_s),
                signal_noise_ticks=adv.informed.signal_noise_ticks,
                threshold_ticks=adv.informed.threshold_ticks,
            ),
            adv.informed.latency_ns,
        )
    if adv.momentum.enabled:
        mom = adv.momentum
        add(
            MomentumTrader(
                OrderFactory(MOMENTUM, FlowLabel.MOMENTUM, ids),
                rngs.for_component("agent.momentum"),
                rate_hz=mom.rate_hz,
                qty=mom.qty,
                fast_halflife_ns=_seconds_to_ns(mom.fast_halflife_s),
                slow_halflife_ns=_seconds_to_ns(mom.slow_halflife_s),
                threshold_ticks=mom.threshold_ticks,
                cooldown_ns=_seconds_to_ns(mom.cooldown_s),
                max_slippage_ticks=mom.max_slippage_ticks,
            ),
            mom.latency_ns,
        )
    if adv.sniper.enabled:
        add(
            QuoteSniper(
                OrderFactory(SNIPER, FlowLabel.SNIPER, ids),
                qty=adv.sniper.qty,
                edge_ticks=adv.sniper.edge_ticks,
            ),
            adv.sniper.latency_ns,
        )
    if config.market_maker.enabled:
        lat = config.latency
        participants.append(
            RiskGatedParticipant(build_market_maker(config, ids), build_risk(config))
        )
        profiles[MARKET_MAKER] = LatencyProfile(
            lat.agent_market_data_ns, lat.agent_order_entry_ns, lat.agent_fill_report_ns
        )
    return participants, profiles


@dataclass(frozen=True)
class MarketParts:
    """Everything a simulated market is made of, before it is assembled into a loop."""

    book: LimitOrderBook
    engine: PriceTimeMatchingEngine
    path: LatentPath
    participants: tuple[Participant, ...]
    profiles: dict[AgentId, LatencyProfile]
    rngs: StreamRngFactory


def build_market(config: AppConfig) -> MarketParts:
    data = config.data
    if not isinstance(data, SyntheticDataConfig):
        raise NotImplementedError("replay simulation arrives in Phase 2b")
    for name in ("spoofer", "pusher"):
        if getattr(config.adversaries, name).enabled:
            raise NotImplementedError(f"the {name} adversary arrives in Phase 5; disable it")
    rngs = StreamRngFactory(config.run.seed)
    path = build_latent_path(data, config.run.duration_s, rngs)
    book = LimitOrderBook()
    engine = PriceTimeMatchingEngine(
        book,
        PerLotFeeSchedule(config.fees.maker_fee_money, config.fees.taker_fee_money),
        SelfTradePolicy(config.book.self_trade_prevention),
    )
    participants, profiles = _participants(config, rngs, SequentialIds(0), path)
    return MarketParts(book, engine, path, tuple(participants), profiles, rngs)


def assemble(
    config: AppConfig,
    parts: MarketParts,
    exchange: Exchange,
    observers: Sequence[SimulationObserver],
    profiler: EventProfiler | None = None,
) -> EventLoopSimulator:
    return EventLoopSimulator(
        exchange=exchange,
        scheduler=HeapScheduler(),
        latency=FifoLatencyModel(parts.profiles, config.latency.jitter_ns, parts.rngs),
        path=parts.path,
        participants=parts.participants,
        observers=observers,
        end_ts=Nanos(_seconds_to_ns(config.run.duration_s)),
        profiler=profiler,
    )


def build_simulation(
    config: AppConfig, observers: Sequence[SimulationObserver]
) -> EventLoopSimulator:
    parts = build_market(config)
    exchange = SimulatedExchange(parts.engine, depth_levels=config.book.market_data_depth)
    return assemble(config, parts, exchange, observers)


def build_strategy(config: AppConfig) -> QuotingStrategy:
    """The configured quoting strategy. Its inventory limit is the risk limit (the risk gate
    enforces the same bound again, including resting orders)."""
    strategy = config.strategy
    limit = config.risk.max_position
    if isinstance(strategy, NaiveStrategyConfig):
        return NaiveSymmetricQuoter(
            half_spread_ticks=float(strategy.half_spread_ticks),
            qty=strategy.qty,
            max_inventory=limit,
        )
    if isinstance(strategy, AvellanedaStoikovConfig):
        return AvellanedaStoikovQuoter(
            gamma=strategy.gamma,
            horizon_ns=_seconds_to_ns(strategy.horizon_s),
            rolling=strategy.horizon_mode == "rolling",
            qty=strategy.qty,
            min_half_spread_ticks=strategy.min_half_spread_ticks,
            max_inventory=limit,
        )
    raise NotImplementedError("the adaptive strategy (GLFT + toxicity overlay) arrives in Phase 4")


def build_volatility(config: AppConfig) -> VolatilityEstimator:
    vol = config.signals.volatility
    return EwmaVolatility(
        halflife_ns=_seconds_to_ns(vol.halflife_s),
        floor_ticks_sqrt_s=vol.floor_ticks_sqrt_s,
        sample_interval_ns=vol.sample_interval_ms * NANOS_PER_MILLI,
    )


def build_defended_strategy(config: AppConfig) -> QuotingStrategy:
    """The configured strategy, wrapped in the toxicity defense when ``defense.enabled``."""
    strategy = build_strategy(config)
    defense = config.defense
    if not defense.enabled:
        return strategy
    return ToxicityOverlay(
        strategy,
        widen_max_mult=defense.widen_max_mult,
        size_shrink_max=defense.size_shrink_max,
        skew_per_bias_ticks=defense.skew_per_bias_ticks,
        pull_level=defense.pull_level,
        pull_side_bias=defense.pull_side_bias,
        exempt_after_ns=defense.exempt_reducing_after_ms * NANOS_PER_MILLI,
    )


def build_toxicity(config: AppConfig) -> CompositeToxicity:
    sig = config.signals
    tox = sig.toxicity
    return CompositeToxicity(
        vpin=Vpin(bucket_volume=sig.vpin.bucket_volume, window_buckets=sig.vpin.window_buckets),
        ofi=OrderFlowImbalance(halflife_ns=round(sig.ofi.halflife_ms * NANOS_PER_MILLI)),
        weight_markout=tox.weight_markout,
        weight_vpin=tox.weight_vpin,
        weight_ofi=tox.weight_ofi,
        logistic_slope=tox.logistic_slope,
        logistic_midpoint=tox.logistic_midpoint,
        halflife_ns=_seconds_to_ns(tox.halflife_s),
        markout_prior_lots=tox.markout_prior_lots,
    )


def build_agent(config: AppConfig) -> MarketMakingAgent:
    sig = config.signals
    return MarketMakingAgent(
        fair=MicropriceFairValue(
            imbalance_clip=sig.fair_value.imbalance_clip,
            fallback_max_age_ns=sig.fair_value.fallback_max_age_ms * NANOS_PER_MILLI,
        ),
        volatility=build_volatility(config),
        intensity=IntensityParams(a=sig.intensity.prior_a, k=sig.intensity.prior_k),
        toxicity=build_toxicity(config),
        markouts=FifoMarkoutTracker(
            horizons_ns=[h * NANOS_PER_MILLI for h in sig.markout.horizons_ms]
        ),
        strategy=build_defended_strategy(config),
        rounder=ConservativeTickRounder(
            post_only=config.risk.post_only, band_ticks=config.risk.price_band_ticks
        ),
    )


def build_market_maker(config: AppConfig, ids: IdGenerator) -> MarketMakerParticipant:
    return MarketMakerParticipant(
        OrderFactory(MARKET_MAKER, FlowLabel.AGENT, ids),
        build_agent(config),
        max_ops_per_s=config.risk.max_quotes_per_s,
    )


def build_risk(config: AppConfig) -> RiskManager:
    """Pre-trade gate for our orders. Rule order: cheapest and most fundamental first."""
    risk = config.risk
    return RiskManager(
        ExposureLedger(cash_scale=config.instrument.cash_scale),
        [
            StaleDataGuard(stale_ns=risk.stale_ns),
            OrderSizeLimit(max_order_qty=risk.max_order_qty),
            PriceBand(band_ticks=risk.price_band_ticks),
            SelfCrossPrevention(),
            PositionLimit(max_position=risk.max_position),
            NotionalLimit(max_notional_money=risk.max_notional_money),
            OrderRateLimit(max_per_s=risk.max_quotes_per_s),
        ],
        DrawdownKillSwitch(max_drawdown_money=risk.max_drawdown_money),
    )


def measure_run(
    config: AppConfig,
    *,
    scenario: str,
    arm: str,
    profiler: EventProfiler | None,
    observers: Sequence[SimulationObserver] = (),
) -> tuple[RunMetrics, PerfMeasurement]:
    """Run one simulation with every metric observer attached (one benchmark grid cell).

    Money values are reported in tick*lots. With a ``profiler`` every dispatched event is timed
    into it (the caller pools samples across runs); without one the wall time measures
    throughput, which profiling overhead would bias.
    """
    bench = config.bench
    cash_scale = config.instrument.cash_scale
    end_ts = _seconds_to_ns(config.run.duration_s)
    horizon_ns = bench.decomposition_horizon_ms * NANOS_PER_MILLI
    parts = build_market(config)
    fills = FillCollector(MARKET_MAKER)
    mids = MidPath()
    posted = PostedLots(MARKET_MAKER)
    exchange = SimulatedExchange(parts.engine, depth_levels=config.book.market_data_depth)
    simulation = assemble(config, parts, exchange, [fills, mids, posted, *observers], profiler)
    watch = Stopwatch()
    with watch.running():
        result = simulation.run()

    records = fills.fills
    pnl = decompose(records, mids, horizon_ns=horizon_ns, end_ts=end_ts, cash_scale=cash_scale)
    step_ns = config.metrics.snapshot_ms * NANOS_PER_MILLI
    bucket_ns = _seconds_to_ns(config.metrics.sharpe_bucket_s)
    curve_kw = {"step_ns": step_ns, "end_ts": end_ts, "cash_scale": cash_scale}
    equity = equity_curve(records, mids, **curve_kw)
    buckets = equity_curve(records, mids, step_ns=bucket_ns, end_ts=end_ts, cash_scale=cash_scale)
    per_bucket = sharpe(pnl_changes(buckets), min_samples=config.metrics.min_sharpe_buckets)
    truth = evaluate(records, parts.path, horizon_ns)
    lots = sum(f.qty for f in records)
    informed_lots = counterparty_lots(records).get(FlowLabel.INFORMED, 0)
    gate = next((p for p in parts.participants if isinstance(p, RiskGatedParticipant)), None)
    risk = gate.risk if gate is not None else None
    denials = sum(risk.denials.values()) if isinstance(risk, RiskManager) else 0
    minutes = config.run.duration_s / 60.0
    ticks = pnl.ticks_lots
    metrics: dict[str, float | None] = {
        "total_pnl": ticks(pnl.total),
        "spread_capture": ticks(pnl.spread_capture),
        "adverse_selection": ticks(pnl.adverse_selection),
        "inventory_pnl": ticks(pnl.inventory),
        "fees": ticks(pnl.fees),
        "sharpe_hourly": hourly_sharpe(per_bucket, config.metrics.sharpe_bucket_s),
        "max_drawdown": ticks(max_drawdown(equity)),
        "fill_ratio": fill_ratio(lots, posted.lots),
        "fills_per_min": len(records) / minutes,
        "lots": float(lots),
        "max_abs_position": float(max_abs_position(records)),
        "as_vs_informed_true": -truth.against(FlowLabel.INFORMED).adverse_selection,
        "informed_lot_share": informed_lots / lots if lots else None,
        "risk_denials": float(denials),
        "kill_switch": 1.0 if risk is not None and risk.tripped else 0.0,
    }
    horizons = [h * NANOS_PER_MILLI for h in bench.markout_horizons_ms]
    curves = {
        "all": _ms_keys(markout_curve(records, mids, horizons, end_ts=end_ts)),
        "informed": _ms_keys(markout_curve(records, mids, horizons, end_ts=end_ts, keep=informed)),
        "uninformed": _ms_keys(
            markout_curve(records, mids, horizons, end_ts=end_ts, keep=not_informed)
        ),
    }
    seed = config.run.seed
    run = RunMetrics(scenario, arm, seed, metrics, curves)
    perf = PerfMeasurement(
        scenario, arm, seed, result.events_processed, watch.elapsed_ns, profiler is not None
    )
    return run, perf


def _ms_keys(curve: dict[int, float | None]) -> dict[int, float | None]:
    return {h // NANOS_PER_MILLI: v for h, v in curve.items()}
