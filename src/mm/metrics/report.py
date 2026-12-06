"""Writes the benchmark results: CSV data, a Markdown report and SVG charts.

Files (all in ``out_dir``):

* ``runs.csv``: one row per (scenario, arm, seed) with every deterministic metric;
* ``summary.csv``: mean and CI per scenario x arm x metric, plus the paired difference vs the
  baseline arm (CI and seed wins);
* ``markouts.csv``: mean markout curve with CI per flow x scenario x arm x horizon;
* ``perf.csv`` / ``latency.csv``: throughput per run and pooled latency percentiles;
* ``environment.json``: hardware, interpreter, grid definition and the deterministic digest;
* ``results.md``: the tables a reader needs, linking the charts;
* ``markout_curves.svg``, ``pnl_decomposition.svg``, ``vs_baseline_<arm>.svg``, ``latency.svg``.

Deterministic content (runs, summary, markouts) depends only on config and seeds; ``perf``,
``latency`` and ``environment`` are wall-clock and machine dependent, and labelled as such.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from mm.metrics import svg
from mm.metrics.collector import LatencySummary
from mm.metrics.experiment import Estimate, PerfMeasurement, RunMetrics, SummaryRow, median_iqr

NANOS_PER_MICRO = 1_000

DECOMPOSITION = (
    ("spread_capture", "spread capture"),
    ("adverse_selection", "adverse selection"),
    ("inventory_pnl", "inventory"),
    ("fees", "fees"),
)
TABLE_METRICS = (
    ("total_pnl", "Total PnL"),
    ("spread_capture", "Spread capture"),
    ("adverse_selection", "Adverse sel."),
    ("inventory_pnl", "Inventory"),
    ("sharpe_hourly", "Sharpe (1 h)"),
    ("max_drawdown", "Max DD"),
    ("fill_ratio", "Fill ratio"),
    ("fills_per_min", "Fills/min"),
)
PAIRED_METRICS = (
    ("total_pnl", "Δ total PnL"),
    ("sharpe_hourly", "Δ Sharpe (1 h)"),
    ("max_drawdown", "Δ max DD"),
    ("as_vs_informed_true", "Δ loss to informed (true)"),
)
KEY_EVENTS = ("OrderArrival", "MarketDataDelivery:mm", "ExecReportDelivery:mm", "PriceStep")


@dataclass(frozen=True)
class ResultsBundle:
    runs: Sequence[RunMetrics]
    summary: Sequence[SummaryRow]
    curves: Mapping[str, Mapping[tuple[str, str], Mapping[int, Estimate | None]]]
    perf: Sequence[PerfMeasurement]
    latency: Mapping[str, Mapping[str, LatencySummary]]
    environment: Mapping[str, object]
    scenarios: Sequence[str]
    arms: Sequence[str]
    baseline_arm: str
    horizons_ms: Sequence[int]
    ci_level: float


def write_results(bundle: ResultsBundle, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [
        _runs_csv(bundle, out_dir / "runs.csv"),
        _summary_csv(bundle, out_dir / "summary.csv"),
        _markouts_csv(bundle, out_dir / "markouts.csv"),
        _perf_csv(bundle, out_dir / "perf.csv"),
        _latency_csv(bundle, out_dir / "latency.csv"),
    ]
    env_path = out_dir / "environment.json"
    env_path.write_text(json.dumps(bundle.environment, indent=2, sort_keys=True) + "\n", "utf-8")
    written.append(env_path)
    for name, content in charts(bundle).items():
        path = out_dir / name
        path.write_text(content, encoding="utf-8")
        written.append(path)
    md = out_dir / "results.md"
    md.write_text(markdown(bundle), encoding="utf-8")
    written.append(md)
    return written


# ---------------------------------------------------------------------- csv


def _cell(value: float | None) -> str:
    return "" if value is None else repr(round(value, 10))


def _est(e: Estimate | None) -> list[object]:
    return (
        ["", "", "", ""] if e is None else [e.n, _cell(e.mean), _cell(e.ci_low), _cell(e.ci_high)]
    )


def _runs_csv(b: ResultsBundle, path: Path) -> Path:
    names = sorted({k for r in b.runs for k in r.metrics})
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["scenario", "arm", "seed", *names, "digest"])
        for r in sorted(b.runs, key=lambda r: (r.scenario, r.arm, r.seed)):
            values = [_cell(r.metrics.get(n)) for n in names]
            w.writerow([r.scenario, r.arm, r.seed, *values, r.digest()])
    return path


def _summary_csv(b: ResultsBundle, path: Path) -> Path:
    header = ["scenario", "arm", "metric", "n", "mean", "ci_low", "ci_high"]
    header += ["diff_n", "diff_mean", "diff_ci_low", "diff_ci_high", "wins_vs_baseline"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for row in b.summary:
            wins = "" if row.wins is None else row.wins
            w.writerow(
                [
                    row.scenario,
                    row.arm,
                    row.metric,
                    *_est(row.estimate),
                    *_est(row.vs_baseline),
                    wins,
                ]
            )
    return path


def _markouts_csv(b: ResultsBundle, path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["flow", "scenario", "arm", "horizon_ms", "n", "mean", "ci_low", "ci_high"])
        for flow, cells in sorted(b.curves.items()):
            for (scenario, arm), curve in sorted(cells.items()):
                for h, e in sorted(curve.items()):
                    if e is not None:
                        w.writerow([flow, scenario, arm, h, *_est(e)])
    return path


def _perf_csv(b: ResultsBundle, path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["scenario", "arm", "seed", "profiled", "events", "wall_s", "events_per_s"])
        for p in b.perf:
            wall = f"{p.wall_ns / 1e9:.4f}"
            w.writerow(
                [p.scenario, p.arm, p.seed, p.profiled, p.events, wall, f"{p.events_per_s:.0f}"]
            )
    return path


def _latency_csv(b: ResultsBundle, path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(
            ["scenario", "event", "count", "mean_us", "p50_us", "p90_us", "p99_us", "p999_us"]
        )
        for scenario, kinds in b.latency.items():
            for kind, s in sorted(kinds.items()):
                values = (s.mean_ns, s.p50_ns, s.p90_ns, s.p99_ns, s.p999_ns)
                w.writerow(
                    [scenario, kind, s.count, *(f"{v / NANOS_PER_MICRO:.2f}" for v in values)]
                )
    return path


# ---------------------------------------------------------------------- charts


def find(b: ResultsBundle, scenario: str, arm: str, metric: str) -> SummaryRow | None:
    return next(
        (r for r in b.summary if (r.scenario, r.arm, r.metric) == (scenario, arm, metric)), None
    )


def horizon_label(ms: int) -> str:
    if ms == 0:
        return "0"
    return f"{ms / 1000:g}s" if ms >= 1000 else f"{ms}ms"  # noqa: PLR2004 - ms to s


def _markout_chart(b: ResultsBundle, level: str) -> str:
    labels = [horizon_label(h) for h in b.horizons_ms]
    index = {h: i for i, h in enumerate(b.horizons_ms)}
    panels = []
    for scenario in b.scenarios:
        series = []
        for k, arm in enumerate(b.arms):
            curve = b.curves.get("all", {}).get((scenario, arm), {})
            points = [
                svg.Band(index[h], e.mean, e.ci_low, e.ci_high)
                for h, e in sorted(curve.items())
                if e is not None
            ]
            series.append(svg.Series(arm, k, points))
        panels.append((scenario, series))
    return svg.line_panels(
        "Markout curves: what a filled lot is worth h after the fill",
        f"Qty-weighted mean s·(mid(t+h) - price), ticks per lot; band = {level} bootstrap CI "
        "across seeds; shared y-scale",
        labels,
        panels,
        y_label="ticks per lot (h = 0: edge vs the prevailing mid; the decay is adverse selection)",
    )


def _decomposition_chart(b: ResultsBundle) -> str:
    panels = []
    for scenario in b.scenarios:
        bars = []
        for arm in b.arms:
            comps = []
            for slot_index, (metric, name) in enumerate(DECOMPOSITION):
                row = find(b, scenario, arm, metric)
                value = row.estimate.mean if row and row.estimate else 0.0
                comps.append((name, slot_index, -value if metric == "fees" else value))
            total = find(b, scenario, arm, "total_pnl")
            mean = total.estimate.mean if total and total.estimate else 0.0
            bars.append(svg.StackedBar(arm, comps, mean))
        panels.append((scenario, bars))
    return svg.stacked_panels(
        "PnL decomposition per run (mean across seeds)",
        "total = spread capture + adverse selection + inventory - fees (exact identity); "
        "fees drawn as their PnL effect; each panel has its own y-scale",
        panels,
        y_label="tick·lots per run",
    )


def _paired_chart(b: ResultsBundle, level: str, arm: str) -> str:
    """One chart per compared arm, so a noisy arm's wide intervals cannot flatten another's."""
    k = list(b.arms).index(arm)
    panels = []
    for metric, title in PAIRED_METRICS:
        rows = []
        for scenario in b.scenarios:
            row = find(b, scenario, arm, metric)
            d = row.vs_baseline if row else None
            nan = float("nan")  # undefined estimate: keep the row slot so panels stay aligned
            rows.append(
                svg.ForestRow(scenario, arm, k, d.mean, d.ci_low, d.ci_high)
                if d is not None
                else svg.ForestRow(scenario, arm, k, nan, nan, nan)
            )
        panels.append((title, rows))
    return svg.forest(
        f"{arm} minus {b.baseline_arm}, paired on the same seeds (same markets)",
        f"Mean difference across seeds with {level} bootstrap CI; an interval clear of 0 is a "
        "real difference",
        panels,
    )


def paired_chart_name(arm: str) -> str:
    return f"vs_baseline_{arm}.svg"


def _latency_chart(b: ResultsBundle) -> str | None:
    rows = []
    for scenario in b.scenarios:
        for kind in KEY_EVENTS:
            s = b.latency.get(scenario, {}).get(kind)
            if s is not None:
                rows.append(
                    svg.Dumbbell(
                        f"{scenario} · {kind}",
                        s.p50_ns / NANOS_PER_MICRO,
                        s.p99_ns / NANOS_PER_MICRO,
                    )
                )
    if not rows:
        return None
    return svg.dumbbells(
        "Wall-clock processing time per event (pooled across arms and perf seeds)",
        "MarketDataDelivery:mm = our agent's tick-to-decision incl. risk gate; machine-dependent",
        rows,
        low_name="p50",
        high_name="p99",
        unit="µs",
    )


def charts(b: ResultsBundle) -> dict[str, str]:
    level = f"{b.ci_level:.0%}"
    out = {
        "markout_curves.svg": _markout_chart(b, level),
        "pnl_decomposition.svg": _decomposition_chart(b),
    }
    for arm in b.arms:
        if arm != b.baseline_arm:
            out[paired_chart_name(arm)] = _paired_chart(b, level, arm)
    latency = _latency_chart(b)
    if latency is not None:
        out["latency.svg"] = latency
    return out


# ---------------------------------------------------------------------- markdown


def _ci(e: Estimate | None, digits: int = 1) -> str:
    if e is None:
        return "n/a"
    return f"{e.mean:.{digits}f} [{e.ci_low:.{digits}f}, {e.ci_high:.{digits}f}]"


def _digits(metric: str) -> int:
    return {"fill_ratio": 3, "sharpe_hourly": 2}.get(metric, 1)


def markdown(b: ResultsBundle) -> str:
    sections = (_md_header, _md_decomposition, _md_paired, _md_markouts, _md_perf)
    return "\n".join(line for section in sections for line in section(b)) + "\n"


def _md_header(b: ResultsBundle) -> list[str]:
    env = b.environment
    level = f"{b.ci_level:.0%}"
    return [
        "# Benchmark results",
        "",
        f"Generated by `{env.get('command', 'mm bench')}`. Grid: {len(b.scenarios)} scenarios x "
        f"{len(b.arms)} arms x {env.get('seeds')} seeds x {env.get('duration_s')} s simulated "
        f"each (seeds {env.get('first_seed')}-{env.get('last_seed')}, disjoint from the "
        "defense's tuning seeds 1000-1009). Every arm sees the same seeds, so arms are compared "
        "on identical markets (common random numbers).",
        "",
        f"Deterministic digest of all run metrics: `{env.get('grid_digest')}` (config hash "
        f"`{str(env.get('config_hash'))[:16]}`). Re-running reproduces every number except the "
        "wall-clock section 4.",
        "",
        f"Means across seeds with {level} percentile-bootstrap CIs. PnL in tick·lots per run "
        f"({env.get('duration_s')} s). Sharpe uses {env.get('sharpe_bucket_s')} s buckets scaled "
        "to 1 hour and is **not annualized**. Max DD is on the 1 s mark-to-market equity curve.",
        "",
    ]


def _md_decomposition(b: ResultsBundle) -> list[str]:
    lines = [
        "## 1. PnL decomposition and risk/return",
        "",
        "| Scenario | Arm | " + " | ".join(t for _, t in TABLE_METRICS) + " |",
        "|---|---|" + "---|" * len(TABLE_METRICS),
    ]
    for scenario in b.scenarios:
        for arm in b.arms:
            cells = []
            for metric, _ in TABLE_METRICS:
                row = find(b, scenario, arm, metric)
                cells.append(_ci(row.estimate if row else None, _digits(metric)))
            lines.append(f"| {scenario} | {arm} | " + " | ".join(cells) + " |")
    return [*lines, "", "![PnL decomposition](pnl_decomposition.svg)", ""]


def _paired_cell(row: SummaryRow | None, metric: str) -> str:
    text = _ci(row.vs_baseline if row else None, _digits(metric))
    if row and row.wins is not None and row.vs_baseline:
        text += f" ({row.wins}/{row.vs_baseline.n} higher)"
    return text


def _md_paired(b: ResultsBundle) -> list[str]:
    lines = [
        f"## 2. Paired differences vs `{b.baseline_arm}`",
        "",
        "Difference = arm - baseline on the same seed, with the number of seeds where the arm's "
        "value was higher. For max DD and loss to informed, *lower* is better.",
        "",
        "| Scenario | Arm | " + " | ".join(t for _, t in PAIRED_METRICS) + " |",
        "|---|---|" + "---|" * len(PAIRED_METRICS),
    ]
    for scenario in b.scenarios:
        for arm in (a for a in b.arms if a != b.baseline_arm):
            cells = [_paired_cell(find(b, scenario, arm, m), m) for m, _ in PAIRED_METRICS]
            lines.append(f"| {scenario} | {arm} | " + " | ".join(cells) + " |")
    images = [
        f"![{arm} vs {b.baseline_arm}]({paired_chart_name(arm)})"
        for arm in b.arms
        if arm != b.baseline_arm
    ]
    return [*lines, "", *images, ""]


def _md_markouts(b: ResultsBundle) -> list[str]:
    lines = [
        "## 3. Markout curves",
        "",
        "Mean ticks per lot at each horizon, all counterparties (informed vs uninformed split "
        "with CIs: `markouts.csv`).",
        "",
        "| Scenario | Arm | " + " | ".join(horizon_label(h) for h in b.horizons_ms) + " |",
        "|---|---|" + "---|" * len(b.horizons_ms),
    ]
    for scenario in b.scenarios:
        for arm in b.arms:
            curve = b.curves.get("all", {}).get((scenario, arm), {})
            cells = [_mean(curve.get(h)) for h in b.horizons_ms]
            lines.append(f"| {scenario} | {arm} | " + " | ".join(cells) + " |")
    return [*lines, "", "![Markout curves](markout_curves.svg)", ""]


def _mean(e: Estimate | None) -> str:
    return "n/a" if e is None else f"{e.mean:.2f}"


def _md_perf(b: ResultsBundle) -> list[str]:
    env = b.environment
    lines = [
        "## 4. Throughput and latency (wall clock, machine-dependent)",
        "",
        f"Machine: {env.get('machine')}; Python {env.get('python')}. Throughput from unprofiled "
        "serial runs; latency from separate profiled runs (pooled across arms and perf seeds).",
        "",
        "| Scenario | Events/s median [IQR] | Runs |",
        "|---|---|---|",
    ]
    for scenario in b.scenarios:
        rates = [p.events_per_s for p in b.perf if p.scenario == scenario and not p.profiled]
        if rates:
            med, q1, q3 = median_iqr(rates)
            lines.append(f"| {scenario} | {med:,.0f} [{q1:,.0f}, {q3:,.0f}] | {len(rates)} |")
    lines += [
        "",
        "| Scenario | Event | Count | p50 µs | p90 µs | p99 µs | p99.9 µs |",
        "|---|---|---|---|---|---|---|",
    ]
    for scenario in b.scenarios:
        for kind in KEY_EVENTS:
            s = b.latency.get(scenario, {}).get(kind)
            if s is not None:
                pct = (s.p50_ns, s.p90_ns, s.p99_ns, s.p999_ns)
                values = " | ".join(f"{v / NANOS_PER_MICRO:.1f}" for v in pct)
                lines.append(f"| {scenario} | {kind} | {s.count:,} | {values} |")
    return [
        *lines,
        "",
        "![Latency](latency.svg)",
        "",
        "All event types: `latency.csv`; every run: `runs.csv`.",
    ]


# ---------------------------------------------------------------------- one-run console report


@dataclass(frozen=True)
class RunReportText:
    """Everything ``mm report`` prints about one run (assembled by the CLI)."""

    title: str
    digest: str
    expected_digest: str | None
    run: RunMetrics
    events: int
    wall_ns: int
    latency: Mapping[str, LatencySummary]
    headlines: Sequence[tuple[Path, Sequence[SummaryRow]]]
    """(committed summary.csv, its rows for ``arm``) per quoted benchmark."""
    arm: str
    baseline_arm: str


def _num(value: float | None, digits: int = 1, sign: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def format_run_report(r: RunReportText) -> str:
    m = r.run.metrics
    lines = [r.title]
    if r.expected_digest is not None:
        verdict = "MATCHES" if r.digest == r.expected_digest else "DIFFERS FROM"
        lines.append(
            f"  tape digest {r.digest[:16]} {verdict} the committed sample "
            f"({r.expected_digest[:16]})"
        )
    rate = r.events / (r.wall_ns / 1e9) if r.wall_ns else 0.0
    lines += [
        f"  {r.events:,} events in {r.wall_ns / 1e9:.2f} s wall = {rate:,.0f} events/s",
        "",
        "PnL decomposition (tick*lots, exact: total = spread + adverse + inventory - fees)",
        f"  total {_num(m.get('total_pnl'), sign=True)} = spread capture "
        f"{_num(m.get('spread_capture'), sign=True)}  adverse selection "
        f"{_num(m.get('adverse_selection'), sign=True)}  inventory "
        f"{_num(m.get('inventory_pnl'), sign=True)}  fees {_num(m.get('fees'), sign=True)}",
        "Risk / execution",
        f"  max drawdown {_num(m.get('max_drawdown'))}"
        f"  Sharpe(1h) {_num(m.get('sharpe_hourly'), 2)}"
        f"  fills/min {_num(m.get('fills_per_min'))}  fill ratio {_num(m.get('fill_ratio'), 3)}"
        f"  max |position| {_num(m.get('max_abs_position'), 0)}",
        f"  risk-gate denials {_num(m.get('risk_denials'), 0)}  kill switch "
        f"{'TRIPPED' if m.get('kill_switch') else 'not tripped'}",
    ]
    curve = r.run.curves.get("all", {})
    if curve:
        cells = "  ".join(f"{horizon_label(h)}: {_num(v, 2)}" for h, v in sorted(curve.items()))
        lines += ["Markout curve (ticks/lot)", f"  {cells}"]
    lines.append("Latency, wall clock per event (us)")
    for kind in KEY_EVENTS:
        s = r.latency.get(kind)
        if s is not None:
            lines.append(
                f"  {kind:24s} p50 {s.p50_ns / NANOS_PER_MICRO:6.1f}  p99 "
                f"{s.p99_ns / NANOS_PER_MICRO:6.1f}  p99.9 {s.p999_ns / NANOS_PER_MICRO:6.1f}"
                f"  (n={s.count:,})"
            )
    for path, rows in r.headlines:
        lines += [
            "",
            f"Committed benchmark {path} (not re-run here): {r.arm} minus {r.baseline_arm}, "
            "total PnL per run, paired by seed:",
        ]
        for row in rows:
            d = row.vs_baseline
            if d is not None:
                lines.append(
                    f"  {row.scenario:26s} {d.mean:+8.1f}  95% CI [{d.ci_low:+.1f}, "
                    f"{d.ci_high:+.1f}]  ({row.wins}/{d.n} seeds higher)"
                )
    return "\n".join(lines)


def read_headline(path: Path, arm: str, metric: str) -> list[SummaryRow]:
    """Rows of a committed ``summary.csv`` for one arm and metric (paired estimate only)."""
    rows: list[SummaryRow] = []
    with path.open(encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            if rec["arm"] != arm or rec["metric"] != metric or not rec["diff_n"]:
                continue
            diff = Estimate(
                int(rec["diff_n"]),
                float(rec["diff_mean"]),
                float(rec["diff_ci_low"]),
                float(rec["diff_ci_high"]),
            )
            wins = int(rec["wins_vs_baseline"]) if rec["wins_vs_baseline"] else None
            rows.append(SummaryRow(rec["scenario"], arm, metric, None, diff, wins))
    return rows
