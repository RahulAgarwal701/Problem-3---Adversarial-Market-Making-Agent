"""The toxicity defense loses significantly less to the informed trader than the undefended quoter.

Design (so the result means something):
* **Same strategy both arms**: Avellaneda-Stoikov with identical parameters; the only difference is
  ``defense.enabled``. The effect measured is the defense's, nothing else.
* **Common random numbers**: each evaluation seed drives the same market in both arms, so the
  per-seed difference cancels market noise (paired comparison).
* **No tuning on test data**: defense parameters were chosen on seeds 1000-1009; this test uses
  seeds 1-20, which were never used for tuning (see docs/DESIGN.md section 3.6).
* **Ground truth**: adverse selection is measured against the simulator's *latent* price with the
  *true* counterparty labels (``metrics.adverse_selection``): neither is visible to the agent.
* **Anti-gaming checks**: a defense could "win" by refusing to trade. We also require that the
  defended arm still trades a substantial share of the baseline's volume, that it does not earn
  less, and that it sheds informed flow faster than uninformed flow (the Glosten-Milgrom
  mechanism, not mere withdrawal).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path

import pytest

from mm.composition_root import MARKET_MAKER, assemble, build_market
from mm.config import load_config
from mm.domain.types import NANOS_PER_SECOND, FlowLabel
from mm.metrics.adverse_selection import AdverseSelectionReport, FillCollector, evaluate
from mm.metrics.stats import paired_bootstrap_ci
from mm.sim.rng import StreamRngFactory
from mm.sim.venue import SimulatedExchange
from tests.support.paths import DEFAULT_CONFIG, SCENARIOS_DIR

pytestmark = pytest.mark.adversarial

EVAL_SEEDS = range(1, 21)
DURATION_S = 300.0
HORIZON_S = 5.0  # the informed trader's look-ahead: the move it is betting on
MIN_RELATIVE_REDUCTION = 0.15  # defended informed-AS loss at most 85% of baseline
MIN_WIN_SHARE = 0.7
MIN_VOLUME_SHARE = 0.5


@dataclass(frozen=True)
class Arm:
    reports: list[AdverseSelectionReport]

    def informed_loss(self) -> list[float]:
        return [-r.against(FlowLabel.INFORMED).adverse_selection for r in self.reports]

    def total_adverse_selection(self) -> float:
        return sum(r.total.adverse_selection for r in self.reports)

    def total_markout_pnl(self) -> float:
        return sum(r.total.markout_pnl for r in self.reports)

    def lots(self, label: FlowLabel | None = None) -> int:
        if label is None:
            return sum(r.total.lots for r in self.reports)
        return sum(r.against(label).lots for r in self.reports)


def run_arm(tmp_path: Path, defended: bool) -> Arm:
    reports = []
    for seed in EVAL_SEEDS:
        overlay = tmp_path / f"seed{seed}_{defended}.toml"
        overlay.write_text(
            f"[run]\nseed = {seed}\nduration_s = {DURATION_S}\n"
            f"[defense]\nenabled = {'true' if defended else 'false'}\n",
            encoding="utf-8",
        )
        config = load_config(DEFAULT_CONFIG, [SCENARIOS_DIR / "informed_attack.toml", overlay])
        parts = build_market(config)
        collector = FillCollector(MARKET_MAKER)
        exchange = SimulatedExchange(parts.engine, depth_levels=config.book.market_data_depth)
        assemble(config, parts, exchange, [collector]).run()
        reports.append(evaluate(collector.fills, parts.path, round(HORIZON_S * NANOS_PER_SECOND)))
    return Arm(reports)


@pytest.fixture(scope="module")
def arms(tmp_path_factory: pytest.TempPathFactory) -> tuple[Arm, Arm]:
    tmp = tmp_path_factory.mktemp("defense")
    return run_arm(tmp, defended=False), run_arm(tmp, defended=True)


def test_defense_loses_significantly_less_to_informed_flow(arms: tuple[Arm, Arm]) -> None:
    baseline, defended = arms
    diffs = [d - b for b, d in zip(baseline.informed_loss(), defended.informed_loss(), strict=True)]
    bench = load_config(DEFAULT_CONFIG).bench
    result = paired_bootstrap_ci(
        diffs,
        StreamRngFactory(0).for_component("bootstrap"),
        samples=bench.bootstrap_samples,
        level=bench.ci_level,
    )
    baseline_mean = statistics.fmean(baseline.informed_loss())
    defended_mean = statistics.fmean(defended.informed_loss())
    summary = (
        f"informed AS loss per seed: baseline {baseline_mean:.1f}, defended {defended_mean:.1f}; "
        f"paired diff {result.mean_diff:.1f} [{result.ci_low:.1f}, {result.ci_high:.1f}] "
        f"({result.level:.0%} CI), wins {result.wins}/{result.n}"
    )
    print(summary)
    assert baseline_mean > 0, "the attack must actually hurt the undefended quoter"
    assert result.ci_high < 0, f"not significant: {summary}"
    assert defended_mean <= (1 - MIN_RELATIVE_REDUCTION) * baseline_mean, summary
    assert result.wins >= MIN_WIN_SHARE * result.n, summary


def test_defense_does_not_win_by_refusing_to_trade(arms: tuple[Arm, Arm]) -> None:
    baseline, defended = arms
    assert defended.lots() >= MIN_VOLUME_SHARE * baseline.lots()
    assert defended.total_markout_pnl() >= baseline.total_markout_pnl()
    informed_cut = 1 - defended.lots(FlowLabel.INFORMED) / baseline.lots(FlowLabel.INFORMED)
    other_cut = 1 - (defended.lots() - defended.lots(FlowLabel.INFORMED)) / (
        baseline.lots() - baseline.lots(FlowLabel.INFORMED)
    )
    print(f"informed lots cut {informed_cut:.0%}, uninformed lots cut {other_cut:.0%}")
    assert informed_cut > other_cut, "the defense must shed informed flow faster than noise"


def test_defense_reduces_total_adverse_selection_per_lot(arms: tuple[Arm, Arm]) -> None:
    baseline, defended = arms
    per_lot_b = baseline.total_adverse_selection() / baseline.lots()
    per_lot_d = defended.total_adverse_selection() / defended.lots()
    print(
        f"aggregate adverse selection per lot: baseline {per_lot_b:.3f}, defended {per_lot_d:.3f}"
    )
    assert per_lot_d > per_lot_b  # both negative: closer to zero = less lost per lot
