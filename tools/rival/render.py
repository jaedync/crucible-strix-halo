"""Deterministic Markdown and SVG with one scale per metric and a common radar scale."""
from __future__ import annotations

import math
from html import escape

COLORS = {"PASS": "#00735a", "WARN": "#8d5500", "FAIL": "#ad3041"}
NAVY = "#1d344c"


def fmt(value, signed=False):
    if value is None:
        return "n/a"
    return format(value, "+.6f" if signed else ".6f").rstrip("0").rstrip(".")


def name(key):
    return key.replace("fork_bot05_kl_mean", "bottom 5%").replace("_", " ")


def markdown(result):
    lines = [f"# NemoChonk Nano: {result['status']}", "",
             f"Radeon 8060S reference measurements: {result['date']}.", "",
             "A positive margin means the candidate performs better. Margins use the units in each row.",
             "A percentage margin uses percentage points. Use a loss below 7% for cold prefill.", "",
             "PASS meets the limits. WARN identifies a missed target or an unmeasured arm with only a target.",
             "FAIL identifies a loss to a rival or a missing measurement with a reference.", "",
             "C4 identical sampled uses the C4 sampled target only. Each copy hit matches the first line.", "",
             "[Comparison bars](bars.svg) · [Cell radar](radar.svg) · [All values](scoreboard.json)"]
    for cell in result["cells"]:
        lines.extend(["", f"## {cell['id']}. {cell['name']}: {cell['status']}", "",
                      "| Metric | Unit | Candidate | Best rival | Best | Margin | Target | Margin | Grade |",
                      "|---|---|---:|---|---:|---:|---:|---:|---|"])
        for key in cell["metrics"]:
            row = result["metrics"][key]
            limit = "≤" if row["lower"] else "≥"
            if key == "cold_loss_pct":
                limit = "<"
            target = limit + fmt(row["target"]) if row["target"] is not None else "n/a"
            cols = [name(key), row["unit"], fmt(row["value"]), row["leader"] or "n/a", fmt(row["best"]),
                    fmt(row["vs_best"], True), target, fmt(row["vs_target"], True), row["status"]]
            lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines) + "\n"


def text(x, y, label, color=NAVY, anchor="start"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{color}">'
            f'{escape(str(label))}</text>')


def svg(width, height, title, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'font-family="system-ui,sans-serif" font-size="14" role="img"><title>{escape(title)}</title>'
            '<rect width="100%" height="100%" fill="white"/>' + "\n".join(parts) + '</svg>\n')


def bars(result):
    parts = [text(20, 25, "NemoChonk Nano   /   Candidate in grade color. Best rival in gray. Each row has its own scale."),
             text(636, 55, "Candidate"), text(745, 55, "Rival"), text(860, 55, "Grade")]
    y = 80
    for cell in result["cells"]:
        parts.append(text(20, y, f"{cell['id']}. {cell['name']}"))
        y += 29
        for key in cell["metrics"]:
            row = result["metrics"][key]
            color = COLORS[row["status"]]
            values = [row["value"], row["best"]]
            lo = min(0, *(v or 0 for v in values))
            span = max(0, *(v or 0 for v in values)) - lo or 1
            parts.append(text(28, y, f"{name(key)} ({row['unit']})"))
            for i, val in enumerate(values):
                if val is not None:
                    x = 286 + 326 * (min(val, 0) - lo) / span
                    fill = color if i == 0 else "#8693a1"
                    parts.append(f'<rect x="{x:.2f}" y="{y-13+i*10}" width="{326*abs(val)/span:.2f}" height="8" fill="{fill}"/>')
                parts.append(text(636 + 109 * i, y, fmt(val)))
            parts.append(text(860, y, row["status"], color))
            y += 34
        y += 8
    return svg(940, y, "Candidate and best rival", parts)


def ratio(row):
    # Use a bounded scale. Zero is a real target for thinking tokens.
    a, b = row["value"], row["best"]
    if a is None or b is None:
        return None
    if a == b:
        return 1
    good, bad = (b, a) if row["lower"] else (a, b)
    if good <= 0 or bad <= 0:
        return 1.25 if good > bad else 0
    return min(1.25, good / bad)


def radar(result):
    cells = result["cells"]
    parts = [text(20, 27, "NemoChonk Nano   /   Lowest measured ratio to a rival in each cell. The dark ring marks parity."),
             text(20, 50, "Higher is better. The outer ring marks 125%. Grades include targets and missing data.")]

    def point(i, radius):
        angle = math.tau * i / len(cells)
        return 440 + radius * math.sin(angle), 355 - radius * math.cos(angle)

    for r in (50, 100, 150, 200, 250):
        color = NAVY if r == 200 else "#d1dbe3"
        parts.append(f'<circle cx="440" cy="355" r="{r}" stroke="{color}" fill="none"/>')
    vertices = []
    for i, cell in enumerate(cells):
        ratios = [ratio(result["metrics"][key]) for key in cell["metrics"]]
        score = min((v for v in ratios if v is not None), default=0)
        x, y = point(i, 200 * score)
        vertices.append(f"{x:.2f},{y:.2f}")
        x, y = point(i, 270)
        anchor = "middle" if i in (0, 6) else "start" if i < 6 else "end"
        parts.append(text(x, y, cell["name"], anchor=anchor))
        parts.append(text(x, y + 18, cell["status"], COLORS[cell["status"]], anchor))
    parts.append(f'<polygon points="{" ".join(vertices)}" fill="#127565" fill-opacity="0.15" stroke="#127565" stroke-width="2"/>')
    return svg(880, 675, "Twelve cells relative to the best rival", parts)


def write(directory, result):
    for filename, make in (("scoreboard.md", markdown), ("bars.svg", bars), ("radar.svg", radar)):
        (directory / filename).write_text(make(result), encoding="utf-8")
