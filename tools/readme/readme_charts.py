#!/usr/bin/env python3
"""The line charts of the README, as SVG text. Standard library only, no clock, no random number: the same rows give the
same bytes.

Each chart has a light and a dark file (the README picks one with <picture> and prefers-color-scheme). The title, the
release, the date and the number of runs are inside the image, so a chart that is copied to a chat keeps its facts.
The drawing is 480 units wide with text of 15 units or more: at the 334 px of the GitHub mobile page the text is 10 px.

Use:  python3 tools/readme/readme_charts.py --version X [--data FILE] [--out DIR] [--check]
(tools/readme/readme_results.py writes the charts too; this is the charts alone.)
"""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import readme_results as rr  # noqa: E402  (the rows, the chart list and the words)

W, H = 480, 286
LEFT, RIGHT, TOP, BOTTOM = 52, 78, 74, 48
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
THEMES = {
    "light": {"bg": "#ffffff", "border": "#d1d9e0", "text": "#1f2328", "muted": "#59636e", "grid": "#e6eaef",
              "s0": "#c45a2d", "s1": "#44576b", "s2": "#2a7b6f"},
    "dark": {"bg": "#0d1117", "border": "#30363d", "text": "#e6edf3", "muted": "#9198a1", "grid": "#21262d",
             "s0": "#f0875a", "s1": "#a5b8cb", "s2": "#5ec2b0"},
}


LABEL_ROOM = 1.05  # the last tick is at least 5% above the largest value: room for the value label above the line


def zero_axis(hi):
    """(0, last tick, step): 3 to 5 steps of 1, 2 or 5 times a power of ten.

    The axis starts at zero so that the height of a line shows the size of a change.
    A zoomed axis made a drop of 11% look like a fall to the floor.
    """
    best = None
    for exp in range(-2, 5):
        for m in (1, 2, 5):
            step = m * 10.0 ** exp
            b = -int(-(hi * LABEL_ROOM) // step) * step
            n = round(b / step)
            if 3 <= n <= 5 and (best is None or step < best[2]):
                best = (0.0, b, step)
    return best


from decimal import Decimal, ROUND_HALF_UP


def fmt(v, digits):
    q = Decimal(1) if digits == 0 else Decimal(10) ** (-digits)
    d = Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP)
    return f"{d:,.{digits}f}"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _spread_ys(items, min_gap, lo, hi):
    """Adjust [(key, y)] sorted by y ascending so adjacent items stay at least min_gap apart inside [lo, hi]."""
    ordered = sorted(items, key=lambda pair: pair[1])
    ys = [y for _, y in ordered]
    for _ in range(12):
        changed = False
        for idx in range(len(ys) - 1):
            gap = ys[idx + 1] - ys[idx]
            if gap < min_gap:
                shift = (min_gap - gap) / 2.0
                ys[idx] -= shift
                ys[idx + 1] += shift
                changed = True
        if ys and ys[0] < lo:
            delta = lo - ys[0]
            ys = [y + delta for y in ys]
        if ys and ys[-1] > hi:
            delta = ys[-1] - hi
            ys = [y - delta for y in ys]
        if not changed:
            break
    # Final top-down clamp to guarantee non-overlap inside [lo, hi].
    for idx in range(len(ys) - 1):
        if ys[idx + 1] < ys[idx] + min_gap:
            ys[idx + 1] = ys[idx] + min_gap
    if ys and ys[-1] > hi:
        shift = ys[-1] - hi
        ys = [max(lo, y - shift) for y in ys]
    return {key: y for (key, _), y in zip(ordered, ys)}


def _marker_svg(series_idx, cx, cy, col, bg):
    if series_idx == 0:
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{col}"/>'
    if series_idx == 1:
        return (f'<rect x="{cx - 3.5:.1f}" y="{cy - 3.5:.1f}" width="7" height="7" '
                f'fill="{bg}" stroke="{col}" stroke-width="2"/>')
    pts = f"{cx:.1f},{cy - 4.5:.1f} {cx + 4.5:.1f},{cy:.1f} {cx:.1f},{cy + 4.5:.1f} {cx - 4.5:.1f},{cy:.1f}"
    return f'<polygon points="{pts}" fill="{bg}" stroke="{col}" stroke-width="2"/>'


def _series_dash(series_idx):
    if series_idx == 0:
        return ""
    if series_idx == 1:
        return ' stroke-dasharray="7 4"'
    return ' stroke-dasharray="2.5 3.5"'


def chart_svg(spec, theme):
    """spec: title, subtitle, unit, x_title, xs (numbers), x_labels, series [(name, values)], digits.
    Optional: x_scale ('linear' default, or 'log2'). Supports 1 to 3 series."""
    c = THEMES[theme]
    xs, series, digits = spec["xs"], spec["series"], spec["digits"]
    if not 1 <= len(series) <= 3:
        raise ValueError(f"chart_svg supports 1 to 3 series, got {len(series)}")
    x_scale = spec.get("x_scale", "linear")
    if x_scale not in ("linear", "log2"):
        raise ValueError(f"x_scale must be 'linear' or 'log2', got {x_scale!r}")
    values = [v for _, vals in series for v in vals]
    y0, y1, step = zero_axis(max(values))
    extended = x_scale == "log2" or len(series) >= 3
    ch = H + 8 if extended else H
    bottom = BOTTOM + 8 if extended else BOTTOM
    right = 104 if extended else RIGHT
    pw, ph = W - LEFT - right, ch - TOP - bottom
    pad = 14 if x_scale == "log2" else 30

    if x_scale == "log2":
        lx0, lx1 = math.log2(xs[0]), math.log2(xs[-1])

        def px(x):
            return LEFT + pad + (math.log2(x) - lx0) / (lx1 - lx0) * (pw - 2 * pad)
    else:
        def px(x):
            return LEFT + pad + (x - xs[0]) / (xs[-1] - xs[0]) * (pw - 2 * pad)

    def py(v):
        return TOP + ph - (v - y0) / (y1 - y0) * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {ch}" width="{W}" height="{ch}" role="img" '
           f'aria-label="{esc(spec["alt"])}" font-family="{FONT}">',
           f'<title>{esc(spec["alt"])}</title>',
           f'<rect x="0.5" y="0.5" width="{W - 1}" height="{ch - 1}" rx="6" fill="{c["bg"]}" stroke="{c["border"]}"/>',
           f'<text x="16" y="29" font-size="17" font-weight="600" fill="{c["text"]}">{esc(spec["title"])}</text>',
           f'<text x="16" y="50" font-size="15" fill="{c["muted"]}">{esc(spec["subtitle"])}</text>']
    ticks = round((y1 - y0) / step)
    tick_digits = 0 if step >= 1 else 1
    for i in range(ticks + 1):
        v = y0 + i * step
        y = py(v)
        out.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{W - right}" y2="{y:.1f}" stroke="{c["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{LEFT - 8}" y="{y + 5:.1f}" font-size="15" text-anchor="end" fill="{c["muted"]}">'
                   f'{fmt(v, tick_digits)}</text>')
    # the unit is on the title line: above the plot, a rising line puts its last value label in the same place
    out.append(f'<text x="{W - 16}" y="29" font-size="15" text-anchor="end" fill="{c["muted"]}">{esc(spec["unit"])}</text>')
    for x, label in zip(xs, spec["x_labels"]):
        out.append(f'<text x="{px(x):.1f}" y="{TOP + ph + 20}" font-size="15" text-anchor="middle" fill="{c["muted"]}">'
                   f'{esc(label)}</text>')
    out.append(f'<text x="{LEFT + pw / 2:.1f}" y="{ch - 10}" font-size="15" text-anchor="middle" fill="{c["muted"]}">'
               f'{esc(spec["x_title"])}</text>')

    order = sorted(range(len(series)), key=lambda i: -series[i][1][-1])
    if len(series) <= 2 and x_scale == "linear":
        ends = {i: py(series[i][1][-1]) for i in order}
        if len(order) == 2 and ends[order[1]] - ends[order[0]] < 20:
            mid = (ends[order[0]] + ends[order[1]]) / 2
            ends[order[0]], ends[order[1]] = mid - 10, mid + 10
        start_ys = None
    elif len(series) <= 2:
        # 2-series log2: stack series name and end value cleanly in the right margin so neither overlaps 512K/1M markers.
        ends = _spread_ys([(i, py(series[i][1][-1])) for i in range(len(series))], 44.0, TOP + 16.0, TOP + ph - 16.0)
        start_ys = None
    else:
        # 3-series: place "<name> <end_value>" cleanly in the right margin and lift the middle start label above its line.
        ends = _spread_ys([(i, py(series[i][1][-1])) for i in range(len(series))], 22.0, TOP + 10.0, TOP + ph - 6.0)
        start_order = sorted(range(len(series)), key=lambda i: py(series[i][1][0]))
        start_raw = [
            (i, py(series[i][1][0]) + (-12.0 if rank == 0 else 22.0 if rank == len(series) - 1 else -10.0))
            for rank, i in enumerate(start_order)
        ]
        start_ys = _spread_ys(start_raw, 20.0, TOP + 14.0, TOP + ph - 6.0)

    for i, (name, vals) in enumerate(series):
        col = c[f"s{i}"]
        above = i == order[0]
        pts = " ".join(f"{px(x):.1f},{py(v):.1f}" for x, v in zip(xs, vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round" '
                   f'stroke-linecap="round"{_series_dash(i)}/>')
        for x, v in zip(xs, vals):
            out.append(_marker_svg(i, px(x), py(v), col, c["bg"]))
        if len(series) <= 2 and x_scale == "linear":
            for k in (0, len(xs) - 1):  # the first and the last value as text; the last one starts left of its point
                dy = -12 if above else 23
                x, anchor = (px(xs[k]), "middle") if k == 0 else (px(xs[k]) - 12, "start")
                out.append(f'<text x="{x:.1f}" y="{py(vals[k]) + dy:.1f}" font-size="15" font-weight="600" '
                           f'text-anchor="{anchor}" fill="{c["text"]}">{fmt(vals[k], digits)}</text>')
            out.append(f'<text x="{W - right + 9}" y="{ends[i] + 5:.1f}" font-size="15" font-weight="600" fill="{col}">'
                       f'{esc(name)}</text>')
        elif len(series) <= 2:
            dy = -12 if above else 23
            out.append(f'<text x="{px(xs[0]) + 6:.1f}" y="{py(vals[0]) + dy:.1f}" font-size="15" font-weight="600" '
                       f'text-anchor="start" fill="{c["text"]}">{fmt(vals[0], digits)}</text>')
            out.append(f'<text x="{W - right + 8}" y="{ends[i] - 5:.1f}" font-size="15" font-weight="600" fill="{col}">'
                       f'{esc(name)}</text>')
            out.append(f'<text x="{W - right + 8}" y="{ends[i] + 16:.1f}" font-size="15" font-weight="600" fill="{c["text"]}">'
                       f'{fmt(vals[-1], digits)}</text>')
        else:
            out.append(f'<text x="{px(xs[0]) + 8:.1f}" y="{start_ys[i]:.1f}" font-size="15" font-weight="600" '
                       f'text-anchor="start" fill="{c["text"]}">{fmt(vals[0], digits)}</text>')
            out.append(f'<text x="{W - right + 8}" y="{ends[i] + 5:.1f}" font-size="15" font-weight="600" fill="{col}">'
                       f'{esc(name)} {fmt(vals[-1], digits)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _sweep_date_words(iso_day):
    y, m, d = (int(x) for x in iso_day.split("-"))
    return f"{rr.MONTHS[m - 1]} {d}, {y}"


CANONICAL_SWEEP_ORDER = ("nemochonk", "qwen4", "flashnext", "glm5", "deepseekv41")


def load_sweep(path):
    """Load and validate docs/results.json for the multi-family greedy vs vendor-sampled sweep."""
    import json
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("release", "date", "rocm_runtime", "platform_profile", "families"):
        if key not in data:
            raise rr.DataError(f"{path}: missing required key {key!r}")
    fams = data["families"]
    if not fams:
        raise rr.DataError(f"{path}: families must be non-empty")
    ids = tuple(f.get("id") for f in fams)
    if len(set(ids)) != len(ids):
        raise rr.DataError(f"{path}: duplicate family id in {ids!r}")
    if set(ids) == set(CANONICAL_SWEEP_ORDER) and ids != CANONICAL_SWEEP_ORDER:
        raise rr.DataError(
            f"{path}: families must match canonical 1-5 README order {CANONICAL_SWEEP_ORDER}, got {ids}"
        )
    return data


def _count_word(n):
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}.get(n, str(n))


def sweep_specs(sweep):
    """Chart specs for the unified multi-family greedy vs vendor-sampled sweep in docs/results.json."""
    rel = sweep["release"]
    when = _sweep_date_words(sweep["date"])
    sub = f"{rel} · {when} · ROCm {sweep['rocm_runtime']} · {sweep['platform_profile']}"
    fams = sweep["families"]

    c1_rows = [
        (f["summary_chart"]["c1_label"], [float(f["summary_chart"]["c1_greedy_tok_s"]),
                                          float(f["summary_chart"]["c1_sampled_tok_s"])])
        for f in fams
    ]
    c1_alt = ("Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: "
              + "; ".join(f"{lbl} {fmt(v[0], 1)} greedy / {fmt(v[1], 1)} sampled" for lbl, v in c1_rows)
              + f". {rel}, {when}.")

    batch_rows = [
        (f["summary_chart"]["batch_label"], [float(f["summary_chart"]["batch_greedy_tok_s"]),
                                             float(f["summary_chart"]["batch_sampled_tok_s"])])
        for f in fams
    ]
    batch_alt = ("Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: "
                 + "; ".join(f"{lbl} {fmt(v[0], 1)} greedy / {fmt(v[1], 1)} sampled" for lbl, v in batch_rows)
                 + f". {rel}, {when}.")

    pf_rows = [
        (f["summary_chart"].get("prefill_label") or f"{f['summary_chart']['label']} {f['pack']}",
         [float(f["summary_chart"]["prefill_16k_tok_s"])])
        for f in fams
    ]
    pf_series = ("Cold 16K source prefill (cache=0)" if "corpus" in sweep
                 else "Cold 16K prefill (cache=0)")
    pf_alt = (f"Bar chart: Cold 16K prefill throughput across {_count_word(len(fams))} model families, "
              f"in tokens per second: "
              + "; ".join(f"{lbl} {fmt(v[0], 0)}" for lbl, v in pf_rows)
              + f". {rel}, {when}.")

    return [
        {
            "file": "sweep-decode-c1",
            "title": "Single-stream decode: greedy vs sampled",
            "subtitle": sub,
            "unit": "tok/s",
            "series_names": ["Greedy (T=0)", "Vendor-sampled"],
            "rows": c1_rows,
            "digits": 1,
            "alt": c1_alt,
        },
        {
            "file": "sweep-decode-batch",
            "title": "Multi-stream decode: greedy vs sampled",
            "subtitle": sub,
            "unit": "tok/s",
            "series_names": ["Greedy (T=0)", "Vendor-sampled"],
            "rows": batch_rows,
            "digits": 1,
            "alt": batch_alt,
        },
        {
            "file": "sweep-prefill-16k",
            "title": "Cold 16K prefill by model family",
            "subtitle": sub,
            "unit": "tok/s",
            "series_names": [pf_series],
            "rows": pf_rows,
            "digits": 0,
            "alt": pf_alt,
        },
    ]


def grouped_bar_svg(spec, theme):
    """Horizontal grouped bar chart (1 or 2 series), zero-based axis, deterministic SVG."""
    c = THEMES[theme]
    rows = spec["rows"]
    series_names = spec["series_names"]
    digits = spec["digits"]
    n_series = len(series_names)
    if n_series not in (1, 2):
        raise ValueError(f"grouped_bar_svg supports 1 or 2 series, got {n_series}")

    left = 166
    right = 60
    top = 82
    bottom = 34
    ch = max(H, top + bottom + len(rows) * 44)
    pw = W - left - right
    ph = ch - top - bottom

    max_val = max(v for _, vals in rows for v in vals)
    _, x1, step = zero_axis(max_val)

    def px(v):
        return left + (v / x1) * pw

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {ch}" width="{W}" height="{ch}" role="img" '
        f'aria-label="{esc(spec["alt"])}" font-family="{FONT}">',
        f'<title>{esc(spec["alt"])}</title>',
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{ch - 1}" rx="6" fill="{c["bg"]}" stroke="{c["border"]}"/>',
        f'<text x="16" y="27" font-size="16" font-weight="600" fill="{c["text"]}">{esc(spec["title"])}</text>',
        f'<text x="{W - 16}" y="27" font-size="14" text-anchor="end" fill="{c["muted"]}">{esc(spec["unit"])}</text>',
        f'<text x="16" y="46" font-size="13.5" fill="{c["muted"]}">{esc(spec["subtitle"])}</text>',
    ]

    # Legend row below subtitle
    lx = 16.0
    for si, sname in enumerate(series_names):
        col = c[f"s{si}"]
        out.append(f'<rect x="{lx:.1f}" y="57" width="11" height="11" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx + 16:.1f}" y="67" font-size="13" fill="{c["text"]}">{esc(sname)}</text>')
        lx += 16 + len(sname) * 7.6 + 18

    # Vertical grid lines and bottom x-axis ticks
    ticks = round(x1 / step)
    tick_digits = 0 if step >= 1 else 1
    for i in range(ticks + 1):
        v = i * step
        x = px(v)
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + ph}" stroke="{c["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{top + ph + 19}" font-size="13" text-anchor="middle" fill="{c["muted"]}">'
                   f'{fmt(v, tick_digits)}</text>')

    # Horizontal bars per category
    row_h = ph / len(rows)
    bar_h = 13.0 if n_series == 2 else 20.0
    bar_gap = 3.0
    group_h = n_series * bar_h + (n_series - 1) * bar_gap
    for ridx, (label, vals) in enumerate(rows):
        gy = top + ridx * row_h + (row_h - group_h) / 2.0
        cy = gy + group_h / 2.0 + 4.5
        out.append(f'<text x="{left - 10}" y="{cy:.1f}" font-size="13" font-weight="600" text-anchor="end" '
                   f'fill="{c["text"]}">{esc(label)}</text>')
        for si, val in enumerate(vals):
            by = gy + si * (bar_h + bar_gap)
            bw = max(2.0, px(val) - left)
            col = c[f"s{si}"]
            out.append(f'<rect x="{left}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="2" fill="{col}"/>')
            out.append(f'<text x="{left + bw + 6:.1f}" y="{by + bar_h / 2.0 + 4.3:.1f}" font-size="12.5" font-weight="600" '
                       f'fill="{c["text"]}">{fmt(val, digits)}</text>')

    out.append("</svg>")
    return "\n".join(out) + "\n"


def files(rows, version, sweep_path=None):
    """{file name: SVG text} for every chart of the README, light and dark."""
    out = {}
    for spec in rr.chart_specs(rows, version):
        for theme in THEMES:
            out[f'{spec["file"]}-{theme}.svg'] = chart_svg(spec, theme)
    sp = Path(sweep_path) if sweep_path is not None else (ROOT / "docs/results.json")
    if sp.is_file():
        for spec in sweep_specs(load_sweep(sp)):
            for theme in THEMES:
                out[f'{spec["file"]}-{theme}.svg'] = grouped_bar_svg(spec, theme)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(ROOT / "docs/results.tsv"))
    ap.add_argument("--sweep", default=None, help="optional JSON sweep file (default: sibling results.json if present)")
    ap.add_argument("--out", default=str(ROOT / "docs/img"))
    ap.add_argument("--version", default=None, help="the release, for example 0.37.0 (default: VERSION)")
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 when a committed chart differs")
    args = ap.parse_args(argv)
    rows = rr.load(args.data)
    sweep_path = Path(args.sweep) if args.sweep else (Path(args.data).resolve().parent / "results.json")
    raw_ver = args.version
    if raw_ver is None:
        vfile = ROOT / "VERSION"
        if not vfile.is_file():
            ap.error("--version is required when VERSION file is absent")
        raw_ver = vfile.read_text(encoding="utf-8")
    version = raw_ver.strip().removeprefix("v")
    stale = []
    for name, text in files(rows, version, sweep_path=sweep_path).items():
        path = Path(args.out) / name
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(str(path))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    for path in stale:
        print(f"stale chart: {path} (run tools/readme/readme_results.py)", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
