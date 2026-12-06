"""Typed configuration schema (pydantic v2).

Every tunable lives here and has **no default**: a value missing from the TOML is an error, so
no parameter can silently fall back to a number hidden in code. Models are frozen, reject
unknown keys and use strict typing (a string is never coerced into a number).
"""

from itertools import pairwise
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

PosInt = Annotated[int, Field(gt=0)]
NonNegInt = Annotated[int, Field(ge=0)]
PosFloat = Annotated[float, Field(gt=0)]
NonNegFloat = Annotated[float, Field(ge=0)]
UnitInterval = Annotated[float, Field(ge=0, le=1)]
NonEmptyStr = Annotated[str, Field(min_length=1)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


# ---------------------------------------------------------------- run / instrument / fees


class RunConfig(_Model):
    seed: NonNegInt
    duration_s: PosFloat
    out_dir: NonEmptyStr


class InstrumentConfig(_Model):
    symbol: NonEmptyStr
    tick_size_display: NonEmptyStr
    lot_size: PosInt
    cash_scale: PosInt

    @model_validator(mode="after")
    def _cash_scale_even(self) -> Self:
        # Unrealized PnL uses position * (bid + ask) * cash_scale / 2; even keeps it exact (I-10).
        if self.cash_scale % 2:
            raise ValueError("cash_scale must be even so mid-price PnL stays an exact integer")
        return self


class FeesConfig(_Model):
    """Per-lot fees in Money units. Negative = rebate."""

    maker_fee_money: int
    taker_fee_money: int


class BookConfig(_Model):
    self_trade_prevention: Literal["cancel_resting", "cancel_aggressor"]
    market_data_depth: PosInt
    """Levels per side published in each market-data update."""


# ---------------------------------------------------------------- data


class RegimeConfig(_Model):
    """One regime of the latent price process (log-space GBM + Merton jumps)."""

    name: NonEmptyStr
    drift_per_s: float
    vol_per_sqrt_s: NonNegFloat
    jump_rate_hz: NonNegFloat
    jump_mean_log: float
    jump_std_log: NonNegFloat
    exit_rate_hz: NonNegFloat
    # TOML inline table -> dict; allow non-strict for the container only.
    next: Annotated[dict[str, PosFloat], Field(strict=False)]


class SyntheticDataConfig(_Model):
    kind: Literal["synthetic"]
    s0_ticks: PosFloat
    step_ms: PosInt
    initial_regime: NonEmptyStr
    regimes: Annotated[tuple[RegimeConfig, ...], Field(min_length=1, strict=False)]

    @model_validator(mode="after")
    def _regimes_consistent(self) -> Self:
        names = [r.name for r in self.regimes]
        if len(set(names)) != len(names):
            raise ValueError("regime names must be unique")
        if self.initial_regime not in names:
            raise ValueError(f"initial_regime {self.initial_regime!r} is not a defined regime")
        for regime in self.regimes:
            unknown = set(regime.next) - set(names)
            if unknown:
                raise ValueError(f"regime {regime.name!r}: unknown next regimes {sorted(unknown)}")
            if regime.name in regime.next:
                raise ValueError(f"regime {regime.name!r} cannot transition to itself")
            if regime.exit_rate_hz > 0 and not regime.next:
                raise ValueError(f"regime {regime.name!r} has exit_rate_hz > 0 but no next")
        return self


class ReplayDataConfig(_Model):
    kind: Literal["replay"]
    path: NonEmptyStr
    format: Literal["canonical", "lobster"]
    price_divisor: PosInt
    max_rows: PosInt


DataConfig = Annotated[SyntheticDataConfig | ReplayDataConfig, Field(discriminator="kind")]


class LatencyConfig(_Model):
    agent_market_data_ns: NonNegInt
    agent_order_entry_ns: NonNegInt
    agent_fill_report_ns: NonNegInt
    jitter_ns: NonNegInt


# ---------------------------------------------------------------- adversaries


class LiquidityConfig(_Model):
    """Background maker: passive ladder around the true price, re-quoted on threshold moves."""

    enabled: bool
    latency_ns: NonNegInt
    half_spread_ticks: PosInt
    levels: PosInt
    level_step_ticks: PosInt
    qty_per_level: PosInt
    requote_threshold_ticks: PosFloat
    withdraw_after_s: NonNegFloat
    """0 = never; otherwise the maker cancels everything at this time and leaves (stress test)."""


class NoiseTraderConfig(_Model):
    enabled: bool
    rate_hz: PosFloat
    buy_probability: UnitInterval
    """0.5 = balanced; anything else is one-sided *uninformed* pressure (out-of-sample tests)."""
    min_qty: PosInt
    max_qty: PosInt
    max_slippage_ticks: NonNegInt
    latency_ns: NonNegInt

    @model_validator(mode="after")
    def _qty_range(self) -> Self:
        if self.min_qty > self.max_qty:
            raise ValueError("min_qty must be <= max_qty")
        return self


class InformedTraderConfig(_Model):
    enabled: bool
    rate_hz: PosFloat
    qty: PosInt
    latency_ns: NonNegInt
    horizon_s: PosFloat
    signal_noise_ticks: NonNegFloat
    threshold_ticks: NonNegFloat


class MomentumTraderConfig(_Model):
    enabled: bool
    rate_hz: PosFloat
    qty: PosInt
    latency_ns: NonNegInt
    fast_halflife_s: PosFloat
    slow_halflife_s: PosFloat
    threshold_ticks: PosFloat
    cooldown_s: NonNegFloat
    max_slippage_ticks: NonNegInt

    @model_validator(mode="after")
    def _fast_below_slow(self) -> Self:
        if self.fast_halflife_s >= self.slow_halflife_s:
            raise ValueError("fast_halflife_s must be < slow_halflife_s")
        return self


class SniperConfig(_Model):
    enabled: bool
    qty: PosInt
    latency_ns: NonNegInt
    edge_ticks: PosFloat
    """Fire when the true price is beyond a resting quote by at least this many ticks."""


class SpooferConfig(_Model):
    enabled: bool
    rate_hz: PosFloat
    layers: PosInt
    layer_qty: PosInt
    hold_ns: PosInt
    trade_qty: PosInt
    latency_ns: NonNegInt


class PusherConfig(_Model):
    enabled: bool
    rate_hz: PosFloat
    qty: PosInt
    push_duration_s: PosFloat
    latency_ns: NonNegInt


class AdversariesConfig(_Model):
    noise: NoiseTraderConfig
    informed: InformedTraderConfig
    momentum: MomentumTraderConfig
    sniper: SniperConfig
    spoofer: SpooferConfig
    pusher: PusherConfig

    def any_enabled(self) -> bool:
        return any(
            adv.enabled
            for adv in (
                self.noise,
                self.informed,
                self.momentum,
                self.sniper,
                self.spoofer,
                self.pusher,
            )
        )


# ---------------------------------------------------------------- signals


class FairValueConfig(_Model):
    """Microprice with the book imbalance clipped to [-imbalance_clip, imbalance_clip]
    (0 = plain mid, 1 = raw microprice)."""

    imbalance_clip: UnitInterval
    fallback_max_age_ms: NonNegInt
    """One-sided/empty book: reuse the last reference this long (0 = pull immediately)."""


class VolatilityConfig(_Model):
    halflife_s: PosFloat
    floor_ticks_sqrt_s: PosFloat
    sample_interval_ms: PosInt


class IntensityConfig(_Model):
    prior_a: PosFloat
    prior_k: PosFloat
    min_fills: PosInt
    halflife_s: PosFloat


class VpinConfig(_Model):
    bucket_volume: PosInt
    window_buckets: PosInt


class OfiConfig(_Model):
    halflife_ms: PosFloat


class MarkoutConfig(_Model):
    # TOML arrays arrive as lists; allow list -> tuple for this field only.
    horizons_ms: Annotated[tuple[PosInt, ...], Field(min_length=1, strict=False)]

    @model_validator(mode="after")
    def _strictly_increasing(self) -> Self:
        if any(a >= b for a, b in pairwise(self.horizons_ms)):
            raise ValueError("horizons_ms must be strictly increasing")
        return self


class ToxicityConfig(_Model):
    weight_markout: NonNegFloat
    weight_vpin: NonNegFloat
    weight_ofi: NonNegFloat
    logistic_slope: PosFloat
    logistic_midpoint: float
    halflife_s: PosFloat
    markout_prior_lots: PosFloat


class SignalsConfig(_Model):
    fair_value: FairValueConfig
    volatility: VolatilityConfig
    intensity: IntensityConfig
    vpin: VpinConfig
    ofi: OfiConfig
    markout: MarkoutConfig
    toxicity: ToxicityConfig


# ---------------------------------------------------------------- strategy


class NaiveStrategyConfig(_Model):
    kind: Literal["naive"]
    half_spread_ticks: PosInt
    qty: PosInt


class AvellanedaStoikovConfig(_Model):
    kind: Literal["avellaneda_stoikov"]
    gamma: PosFloat
    horizon_s: PosFloat
    horizon_mode: Literal["rolling", "session"]
    """rolling: tau = horizon_s always; session: tau = horizon_s - t (textbook, finite session)."""
    qty: PosInt
    min_half_spread_ticks: PosFloat


class AdaptiveStrategyConfig(_Model):
    """GLFT quotes with online (sigma, a, k) and a toxicity overlay (DESIGN ADR-3, ADR-4)."""

    kind: Literal["adaptive"]
    gamma: PosFloat
    qty: PosInt
    min_half_spread_ticks: PosFloat


StrategyConfig = Annotated[
    NaiveStrategyConfig | AvellanedaStoikovConfig | AdaptiveStrategyConfig,
    Field(discriminator="kind"),
]


class DefenseConfig(_Model):
    """Toxicity defense applied on top of any strategy (strategy/overlay.py)."""

    enabled: bool
    widen_max_mult: Annotated[float, Field(ge=1)]
    size_shrink_max: UnitInterval
    skew_per_bias_ticks: NonNegFloat
    pull_level: UnitInterval
    pull_side_bias: UnitInterval
    exempt_reducing_after_ms: NonNegInt
    """Position held this long with one sign: its reducing side is not widened/shrunk/pulled
    (0 = never). docs/OOS_AUDIT.md F3."""


class MarketMakerConfig(_Model):
    """Whether our market maker takes part in the simulation (off = market participants only)."""

    enabled: bool


# ---------------------------------------------------------------- risk / metrics / bench


class RiskConfig(_Model):
    max_position: PosInt
    max_order_qty: PosInt
    max_notional_money: PosInt
    max_drawdown_money: PosInt
    max_quotes_per_s: PosInt
    stale_ns: PosInt
    price_band_ticks: PosInt
    post_only: bool

    @model_validator(mode="after")
    def _order_within_position(self) -> Self:
        if self.max_order_qty > self.max_position:
            raise ValueError("max_order_qty must be <= max_position")
        return self


class MetricsConfig(_Model):
    snapshot_ms: PosInt
    sharpe_bucket_s: PosFloat
    min_sharpe_buckets: Annotated[int, Field(ge=2)]
    """Fewer buckets than this and Sharpe is reported as undefined (a 2-point std is noise)."""


class BenchConfig(_Model):
    """Benchmark grid: scenarios x arms x seeds (``mm bench``, metrics.experiment)."""

    seeds: PosInt
    first_seed: NonNegInt
    duration_s: PosFloat
    scenarios: Annotated[list[NonEmptyStr], Field(min_length=1)]
    """Overlay names under ``scenarios/`` next to the base config; "default" = no overlay."""
    arms: Annotated[list[NonEmptyStr], Field(min_length=1, max_length=4)]
    """Overlay names under ``arms/``; at most four (validated categorical colour slots)."""
    baseline_arm: NonEmptyStr
    markout_horizons_ms: Annotated[list[NonNegInt], Field(min_length=1)]
    decomposition_horizon_ms: PosInt
    perf_seeds: PosInt
    workers: NonNegInt
    """Parallel processes for the metrics grid; 0 = one per CPU. Results do not depend on it."""
    bootstrap_samples: Annotated[int, Field(ge=100)]
    ci_level: Annotated[float, Field(gt=0, lt=1)]
    out_dir: NonEmptyStr

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.baseline_arm not in self.arms:
            raise ValueError("baseline_arm must be one of arms")
        for name, values in (("scenarios", self.scenarios), ("arms", self.arms)):
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must be unique")
        if self.markout_horizons_ms != sorted(set(self.markout_horizons_ms)):
            raise ValueError("markout_horizons_ms must be strictly increasing")
        if self.seeds < 2:  # noqa: PLR2004 - a confidence interval needs two seeds
            raise ValueError("seeds must be >= 2 for confidence intervals")
        return self


# ---------------------------------------------------------------- root


class AppConfig(_Model):
    run: RunConfig
    instrument: InstrumentConfig
    fees: FeesConfig
    book: BookConfig
    data: DataConfig
    latency: LatencyConfig
    liquidity: LiquidityConfig
    adversaries: AdversariesConfig
    signals: SignalsConfig
    strategy: StrategyConfig
    defense: DefenseConfig
    market_maker: MarketMakerConfig
    risk: RiskConfig
    metrics: MetricsConfig
    bench: BenchConfig

    @model_validator(mode="after")
    def _adversaries_need_simulated_venue(self) -> Self:
        simulated = self.adversaries.any_enabled() or self.liquidity.enabled
        if isinstance(self.data, ReplayDataConfig) and simulated:
            raise ValueError(
                "adversaries and liquidity require data.kind = 'synthetic' (replay has no venue)"
            )
        return self
