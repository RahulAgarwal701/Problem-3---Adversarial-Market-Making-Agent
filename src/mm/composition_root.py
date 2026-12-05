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
from mm.domain.types import NANOS_PER_MILLI, NANOS_PER_SECOND, AgentId, FlowLabel, Nanos
from mm.signals.base import VolatilityEstimator
from mm.signals.volatility import EwmaVolatility
from mm.sim.adversaries.informed import InformedTrader
from mm.sim.adversaries.momentum import MomentumTrader
from mm.sim.adversaries.noise import NoiseTrader
from mm.sim.adversaries.sniper import QuoteSniper
from mm.sim.base import Exchange, Participant, SimulationObserver
from mm.sim.ids import SequentialIds
from mm.sim.latency import FifoLatencyModel, LatencyProfile
from mm.sim.liquidity import BackgroundMaker
from mm.sim.loop import EventLoopSimulator
from mm.sim.order_factory import OrderFactory
from mm.sim.rng import StreamRngFactory
from mm.sim.scheduler import HeapScheduler
from mm.sim.sources.synthetic import LatentPath, Regime, RegimeSwitchingJumpGBM
from mm.sim.venue import SimulatedExchange
from mm.strategy.avellaneda_stoikov import AvellanedaStoikovQuoter
from mm.strategy.base import QuotingStrategy
from mm.strategy.naive import NaiveSymmetricQuoter

LIQUIDITY: Final = AgentId("liquidity")
NOISE: Final = AgentId("noise")
INFORMED: Final = AgentId("informed")
MOMENTUM: Final = AgentId("momentum")
SNIPER: Final = AgentId("sniper")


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
            ),
            liq.latency_ns,
        )
    if adv.noise.enabled:
        add(
            NoiseTrader(
                OrderFactory(NOISE, FlowLabel.NOISE, ids),
                rngs.for_component("agent.noise"),
                rate_hz=adv.noise.rate_hz,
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
) -> EventLoopSimulator:
    return EventLoopSimulator(
        exchange=exchange,
        scheduler=HeapScheduler(),
        latency=FifoLatencyModel(parts.profiles, config.latency.jitter_ns, parts.rngs),
        path=parts.path,
        participants=parts.participants,
        observers=observers,
        end_ts=Nanos(_seconds_to_ns(config.run.duration_s)),
    )


def build_simulation(
    config: AppConfig, observers: Sequence[SimulationObserver]
) -> EventLoopSimulator:
    parts = build_market(config)
    return assemble(config, parts, SimulatedExchange(parts.engine), observers)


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
            horizon_end_ns=_seconds_to_ns(strategy.horizon_s),
            qty=strategy.qty,
            min_half_spread_ticks=strategy.min_half_spread_ticks,
            max_inventory=limit,
        )
    raise NotImplementedError("the adaptive strategy (GLFT + toxicity overlay) arrives in Phase 4")


def build_volatility(config: AppConfig) -> VolatilityEstimator:
    vol = config.signals.volatility
    return EwmaVolatility(
        halflife_ns=_seconds_to_ns(vol.halflife_s), floor_ticks_sqrt_s=vol.floor_ticks_sqrt_s
    )
