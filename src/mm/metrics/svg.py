"""Dependency-free SVG charts for the benchmark report.

Why not matplotlib: it is not available in the build environment, and four static charts do not
justify a heavyweight dependency, a lockfile change and a larger image. SVG output is
deterministic and renders on GitHub.

Design rules applied (validated palette, light + dark):
* categorical hues in fixed slot order (blue, orange, aqua, yellow), never cycled; the four slots
  pass the colour-vision-deficiency checks in both modes;
* one y-axis per panel; small multiples instead of dual axes;
* 2px lines, >= 8px markers, 2px surface gaps between stacked segments, recessive grid;
* every mark carries a ``<title>`` (hover tooltip) and series are direct-labelled or legended,
  so identity is never colour alone; the light-mode contrast warning is covered by visible
  labels and the tables in ``results.md``;
* dark mode via ``prefers-color-scheme`` with its own validated steps.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

# Role -> (light, dark). Light values are the plain rules (any renderer); dark values apply under
# prefers-color-scheme. No CSS custom properties: librsvg and many viewers do not support var().
PALETTE: dict[str, tuple[str, str]] = {
    "surface": ("#ffffff", "#191919"),
    "text": ("#191919", "#efefef"),
    "text2": ("#666666", "#9c9c9c"),
    "grid": ("#e6e6e6", "#2e2e2e"),
    "axis": ("#bdbdbd", "#555555"),
    "s1": ("#257de0", "#338ced"),
    "s2": ("#f47230", "#e76624"),
    "s3": ("#00b894", "#00a888"),
    "s4": ("#f2a600", "#d28e05"),
}


def _style() -> str:
    light, dark = [], []
    for role, (lo, hi) in PALETTE.items():
        light.append(f".f-{role}{{fill:{lo}}} .k-{role}{{stroke:{lo}}}")
        dark.append(f".f-{role}{{fill:{hi}}} .k-{role}{{stroke:{hi}}}")
    t1, t2, g, a = (PALETTE[r] for r in ("text", "text2", "grid", "axis"))
    base = (
        f"text{{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;fill:{t1[0]}}} "
        f".t2{{fill:{t2[0]}}} .title{{font-size:15px;font-weight:600}} .sub{{font-size:12px}} "
        f".tick{{font-size:11px}} .lab{{font-size:11px}} "
        f".grid{{stroke:{g[0]};stroke-width:1}} .axis{{stroke:{a[0]};stroke-width:1}} "
        f".zero{{stroke:{t2[0]};stroke-width:1}} "
    )
    night = (
        f"text{{fill:{t1[1]}}} .t2{{fill:{t2[1]}}} .grid{{stroke:{g[1]}}} .axis{{stroke:{a[1]}}} "
        f".zero{{stroke:{t2[1]}}} "
    )
    return (
        "<style>"
        + base
        + " ".join(light)
        + " @media (prefers-color-scheme: dark) {"
        + night
        + " ".join(dark)
        + "}</style>"
    )


_VAR = re.compile(r'\s(fill|stroke)="var\(--([a-z0-9]+)\)"')
_TAG = re.compile(r"<[a-z]+\b[^<>]*>")


def _classify(tag: str) -> str:
    """Turn ``fill="var(--role)"`` / ``stroke=...`` into ``f-role`` / ``k-role`` classes."""
    found = _VAR.findall(tag)
    if not found:
        return tag
    classes = " ".join(("f-" if prop == "fill" else "k-") + role for prop, role in found)
    tag = _VAR.sub("", tag)
    if ' class="' in tag:
        return tag.replace(' class="', f' class="{classes} ', 1)
    end = -2 if tag.endswith("/>") else -1
    return f'{tag[:end]} class="{classes}"{tag[end:]}'


SLOTS = ("var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)")


def slot(index: int) -> str:
    if not 0 <= index < len(SLOTS):
        raise ValueError("only four validated categorical slots; fold extra series or facet")
    return SLOTS[index]


def nice_ticks(low: float, high: float, target: int = 5) -> list[float]:
    """Round tick values covering [low, high] (steps of 1, 2 or 5 x 10^k)."""
    if high < low:
        low, high = high, low
    if high == low:
        pad = abs(high) * 0.1 or 1.0
        low, high = low - pad, high + pad
    raw = (high - low) / max(1, target)
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw)
    start = math.floor(low / step) * step
    ticks = []
    value = start
    while value <= high + step * 1e-9:
        ticks.append(round(value, 12))
        value += step
    if ticks[-1] < high:
        ticks.append(round(value, 12))
    return ticks


def fmt(value: float) -> str:
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1e4:  # noqa: PLR2004 - thousands separators beat scientific notation here
        return f"{value:,.0f}"
    if magnitude < 1e-3:  # noqa: PLR2004
        return f"{value:.1e}"
    if magnitude >= 100:  # noqa: PLR2004
        return f"{value:.0f}"
    if magnitude >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _line(x1: float, y1: float, x2: float, y2: float, attrs: str) -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {attrs}/>'


def _rule(value: float) -> str:
    return 'class="zero"' if value == 0 else 'class="grid"'


def _dot(cx: float, cy: float, fill: str, tip: str, r: int = 5) -> str:
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="var(--surface)" '
        f'stroke-width="2"><title>{escape(tip)}</title></circle>'
    )


@dataclass
class Canvas:
    width: int
    height: int
    title: str
    subtitle: str = ""

    def __post_init__(self) -> None:
        self.parts: list[str] = []

    def add(self, element: str) -> None:
        self.parts.append(element)

    def text(self, x: float, y: float, s: str, *, cls: str = "lab", anchor: str = "start") -> None:
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def render(self) -> str:
        label = escape(self.title, {'"': "&quot;"})
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" role="img" aria-label="{label}">'
        )
        body = [
            _style(),
            f'<rect width="{self.width}" height="{self.height}" fill="var(--surface)"/>',
            f'<text x="16" y="24" class="title">{escape(self.title)}</text>',
        ]
        if self.subtitle:
            body.append(f'<text x="16" y="42" class="sub t2">{escape(self.subtitle)}</text>')
        svg = head + "".join(body) + "".join(self.parts) + "</svg>\n"
        return _TAG.sub(lambda m: _classify(m.group(0)), svg)


@dataclass(frozen=True)
class Band:
    """One x position of a line series: mean with a confidence interval."""

    x: int
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Series:
    name: str
    slot: int
    points: Sequence[Band]


def _scale(lo: float, hi: float, a: float, b: float) -> Callable[[float], float]:
    span = (hi - lo) or 1.0
    return lambda v: a + (v - lo) / span * (b - a)


def line_panels(
    title: str,
    subtitle: str,
    x_labels: Sequence[str],
    panels: Sequence[tuple[str, Sequence[Series]]],
    *,
    y_label: str,
    columns: int = 3,
) -> str:
    """Small multiples of line series with CI bands; one shared y-scale for comparability."""
    pw, ph, gap_x, gap_y, top = 300, 210, 34, 62, 112
    rows = math.ceil(len(panels) / columns)
    canvas = Canvas(columns * (pw + gap_x) + 70, top + rows * (ph + gap_y) + 30, title, subtitle)
    values = [v for _, ss in panels for s in ss for p in s.points for v in (p.low, p.high)]
    ticks = nice_ticks(min([0.0, *values]), max([0.0, *values]))
    names = sorted({(s.slot, s.name) for _, ss in panels for s in ss})
    lx = 16.0
    for index, name in names:
        canvas.add(_line(lx, 64, lx + 18, 64, f'stroke="{slot(index)}" stroke-width="2"'))
        canvas.text(lx + 24, 68, name, cls="lab")
        lx += 30 + 7.2 * len(name)
    for i, (panel_title, series) in enumerate(panels):
        ox = 60 + (i % columns) * (pw + gap_x)
        oy = top + (i // columns) * (ph + gap_y)
        sy = _scale(ticks[0], ticks[-1], oy + ph, oy)
        sx = _scale(0, max(1, len(x_labels) - 1), ox, ox + pw)
        canvas.text(ox, oy - 10, panel_title, cls="sub")
        for t in ticks:
            y = sy(t)
            canvas.add(_line(ox, y, ox + pw, y, _rule(t)))
            if i % columns == 0:
                canvas.text(ox - 6, y + 4, fmt(t), cls="tick t2", anchor="end")
        for j, label in enumerate(x_labels):
            canvas.text(sx(j), oy + ph + 16, label, cls="tick t2", anchor="middle")
        for s in series:
            color = slot(s.slot)
            if not s.points:
                continue
            upper = " ".join(f"{sx(p.x):.1f},{sy(p.high):.1f}" for p in s.points)
            lower = " ".join(f"{sx(p.x):.1f},{sy(p.low):.1f}" for p in reversed(s.points))
            canvas.add(f'<polygon points="{upper} {lower}" fill="{color}" fill-opacity="0.14"/>')
            line = " ".join(f"{sx(p.x):.1f},{sy(p.mean):.1f}" for p in s.points)
            canvas.add(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"/>')
            for p in s.points:
                tip = f"{s.name}, {x_labels[p.x]}: {p.mean:.3f} [{p.low:.3f}, {p.high:.3f}]"
                canvas.add(_dot(sx(p.x), sy(p.mean), color, tip, r=4))
    canvas.text(16, top + rows * (ph + gap_y) + 12, y_label, cls="tick t2")
    return canvas.render()


@dataclass(frozen=True)
class StackedBar:
    label: str
    components: Sequence[tuple[str, int, float]]  # (name, slot, value)
    total: float


def stacked_panels(
    title: str,
    subtitle: str,
    panels: Sequence[tuple[str, Sequence[StackedBar]]],
    *,
    y_label: str,
    columns: int = 3,
) -> str:
    """Bars stacked up (positive parts) and down (negative parts) from zero; total as a marker.

    Each panel has its own y-scale (compare arms within a panel; magnitudes across panels differ
    by orders of magnitude, so a shared scale would flatten all but the largest)."""
    pw, ph, gap_x, gap_y, top = 300, 220, 34, 70, 112
    rows = math.ceil(len(panels) / columns)
    canvas = Canvas(columns * (pw + gap_x) + 70, top + rows * (ph + gap_y) + 30, title, subtitle)
    legend = sorted({(i, n) for _, bars in panels for b in bars for n, i, _ in b.components})
    lx = 16.0
    for index, name in legend:
        canvas.add(f'<rect x="{lx}" y="57" width="12" height="12" rx="2" fill="{slot(index)}"/>')
        canvas.text(lx + 18, 68, name)
        lx += 28 + 7.2 * len(name)
    canvas.add(f'<circle cx="{lx + 6}" cy="63" r="4" fill="var(--text)"/>')
    canvas.text(lx + 16, 68, "total")
    for i, (panel_title, bars) in enumerate(panels):
        ox = 60 + (i % columns) * (pw + gap_x)
        oy = top + (i // columns) * (ph + gap_y)
        extremes = [0.0]
        for bar in bars:
            extremes.append(sum(v for _, _, v in bar.components if v > 0))
            extremes.append(sum(v for _, _, v in bar.components if v < 0))
            extremes.append(bar.total)
        ticks = nice_ticks(min(extremes), max(extremes))
        sy = _scale(ticks[0], ticks[-1], oy + ph, oy)
        canvas.text(ox, oy - 10, panel_title, cls="sub")
        for t in ticks:
            y = sy(t)
            canvas.add(_line(ox, y, ox + pw, y, _rule(t)))
            canvas.text(ox - 6, y + 4, fmt(t), cls="tick t2", anchor="end")
        slot_w = pw / max(1, len(bars))
        bw = min(46.0, slot_w * 0.5)
        for j, bar in enumerate(bars):
            cx = ox + slot_w * (j + 0.5)
            up = down = 0.0
            for name, index, value in bar.components:
                if value == 0:
                    continue
                base = up if value > 0 else down
                y0, y1 = sy(base), sy(base + value)
                top_y, height = min(y0, y1), abs(y1 - y0)
                gap = 1.0 if height > 3 else 0.0  # noqa: PLR2004 - 2px surface gap between segments
                canvas.add(
                    f'<rect x="{cx - bw / 2:.1f}" y="{top_y + gap:.1f}" width="{bw:.1f}" '
                    f'height="{max(0.0, height - 2 * gap):.1f}" rx="2" fill="{slot(index)}">'
                    f"<title>{escape(f'{bar.label}: {name} {value:.1f}')}</title></rect>"
                )
                if value > 0:
                    up += value
                else:
                    down += value
            ty = sy(bar.total)
            canvas.add(_dot(cx, ty, "var(--text)", f"{bar.label}: total {bar.total:.1f}"))
            canvas.text(cx + bw / 2 + 4, ty + 4, fmt(bar.total), cls="tick")
            canvas.text(cx, oy + ph + 16, bar.label, cls="tick t2", anchor="middle")
    canvas.text(16, top + rows * (ph + gap_y) + 12, y_label, cls="tick t2")
    return canvas.render()


@dataclass(frozen=True)
class ForestRow:
    group: str
    label: str
    slot: int
    mean: float
    low: float
    high: float


def forest(title: str, subtitle: str, panels: Sequence[tuple[str, Sequence[ForestRow]]]) -> str:
    """Point estimates with CIs against a zero line; one panel (own x-scale) per measure.

    Every panel must list the same rows in the same order (row i is drawn at height i). A
    non-finite estimate keeps its slot and shows "n/a": dropping it once shifted every later
    row of that panel under the wrong label."""
    row_h, top, label_w, pw, gap = 22, 70, 230, 260, 40
    n_rows = max(len(rows) for _, rows in panels)
    canvas = Canvas(
        label_w + len(panels) * (pw + gap) + 20, top + (n_rows + 2) * row_h + 30, title, subtitle
    )
    for k, (measure, rows) in enumerate(panels):
        ox = label_w + k * (pw + gap)
        values = [0.0, *(v for r in rows for v in (r.low, r.high) if math.isfinite(v))]
        ticks = nice_ticks(min(values), max(values), target=4)
        sx = _scale(ticks[0], ticks[-1], ox, ox + pw)
        canvas.text(ox, top - 8, measure, cls="sub")
        bottom = top + len(rows) * row_h
        for t in ticks:
            x = sx(t)
            canvas.add(_line(x, top, x, bottom, _rule(t)))
            canvas.text(x, bottom + 14, fmt(t), cls="tick t2", anchor="middle")
        group = None
        for i, r in enumerate(rows):
            y = top + i * row_h + row_h / 2
            if k == 0:
                if r.group != group:
                    canvas.text(16, y + 4, r.group, cls="lab")
                canvas.text(label_w - 10, y + 4, r.label, cls="tick t2", anchor="end")
            group = r.group
            if not math.isfinite(r.mean):
                canvas.text(ox + 4, y + 4, "n/a", cls="tick t2")
                continue
            color = slot(r.slot)
            canvas.add(_line(sx(r.low), y, sx(r.high), y, f'stroke="{color}" stroke-width="2"'))
            tip = f"{r.group} / {r.label}: {r.mean:.3g} [{r.low:.3g}, {r.high:.3g}]"
            canvas.add(_dot(sx(r.mean), y, color, tip))
    return canvas.render()


@dataclass(frozen=True)
class Dumbbell:
    label: str
    low: float  # e.g. p50
    high: float  # e.g. p99


def dumbbells(
    title: str, subtitle: str, rows: Sequence[Dumbbell], *, low_name: str, high_name: str, unit: str
) -> str:
    """Two percentiles per row on a log scale, joined by a line."""
    row_h, top, label_w, pw = 24, 84, 260, 520
    canvas = Canvas(label_w + pw + 60, top + len(rows) * row_h + 50, title, subtitle)
    positive = [v for r in rows for v in (r.low, r.high) if v > 0]
    lo = 10 ** math.floor(math.log10(min(positive)))
    hi = 10 ** math.ceil(math.log10(max(positive)))
    sx = _scale(math.log10(lo), math.log10(hi), label_w, label_w + pw)
    for name, index, x in ((low_name, 0, 16), (high_name, 1, 16 + 30 + 7.2 * len(low_name))):
        canvas.add(f'<circle cx="{x + 5}" cy="63" r="5" fill="{slot(index)}"/>')
        canvas.text(x + 15, 67, name)
    bottom = top + len(rows) * row_h
    decade = lo
    while decade <= hi * 1.0001:
        x = sx(math.log10(decade))
        canvas.add(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" class="grid"/>')
        canvas.text(x, bottom + 16, f"{fmt(decade)} {unit}", cls="tick t2", anchor="middle")
        decade *= 10
    for i, r in enumerate(rows):
        y = top + i * row_h + row_h / 2
        canvas.text(label_w - 10, y + 4, r.label, cls="tick", anchor="end")
        x1, x2 = sx(math.log10(max(r.low, lo))), sx(math.log10(max(r.high, lo)))
        canvas.add(_line(x1, y, x2, y, 'class="axis" stroke-width="2"'))
        for x, value, index, name in ((x1, r.low, 0, low_name), (x2, r.high, 1, high_name)):
            canvas.add(_dot(x, y, slot(index), f"{r.label} {name}: {value:.3g} {unit}"))
        canvas.text(x2 + 9, y + 4, f"{fmt(r.high)}", cls="tick t2")
    return canvas.render()
