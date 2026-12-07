#!/usr/bin/env python3
"""Render reproducible log2 multi-series benchmark charts from measured JSONL files.

Uses tools/readme/readme_charts.py so every SVG shares the exact README theme,
zero-anchored y-axis, mobile-readable 480px viewBox, and deterministic bytes.
Explicitly separates whole-prompt average prefill from depth-segment prefill
(N1-N0)/(T1-T0), labels decode as 'at this context depth', and names the
drafter file used for every curve.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import readme_charts as rc  # noqa: E402

TIER_K: dict[str, tuple[int, str]] = {
    "4k": (4, "4K"),
    "32k": (32, "32K"),
    "128k": (128, "128K"),
    "256k": (256, "256K"),
    "512k": (512, "512K"),
    "1m": (1024, "1M"),
}

WORKLOAD_ORDER = ("copy", "code", "prose")


def load_jsonl_files(paths: list[Path]) -> list[dict[str, object]]:
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _dedup_latest(rows: list[dict[str, object]]) -> dict[tuple[str, str, str, str, str], dict[str, object]]:
    out: dict[tuple[str, str, str, str, str], dict[str, object]] = {}
    for r in rows:
        key = (str(r["model"]), str(r["quant"]), str(r["spec_mode"]), str(r["tier"]), str(r["workload"]))
        out[key] = r
    return out


def compute_segment_prefill(
    latest: dict[tuple[str, str, str, str, str], dict[str, object]],
    model: str,
    quant: str,
    spec_mode: str,
    tiers: list[str],
) -> list[float]:
    """Compute prefill tok/s at each tier: 4K whole-prompt median, then (N1-N0)/(T1-T0) between consecutive tiers."""
    medians: list[tuple[float, float]] = []
    first_tps: list[float] = []
    for idx, t in enumerate(tiers):
        pts = [
            (int(r["prefill_tokens"]), float(r["prefill_s"]), r.get("prefill_tok_s"))
            for k, r in latest.items()
            if k[0] == model and k[1] == quant and k[2] == spec_mode and k[3] == t
        ]
        if not pts:
            return []
        medians.append((statistics.median(p[0] for p in pts), statistics.median(p[1] for p in pts)))
        if idx == 0 and all(p[2] is not None for p in pts):
            first_tps = [float(p[2]) for p in pts]
    out = [round(statistics.median(first_tps), 1) if first_tps else round(medians[0][0] / medians[0][1], 1)]
    for i in range(1, len(medians)):
        dn = medians[i][0] - medians[i - 1][0]
        dt = medians[i][1] - medians[i - 1][1]
        out.append(round(dn / dt, 1) if dt > 0 else 0.0)
    return out


def build_specs(
    rows: list[dict[str, object]],
    *,
    release: str,
    date_label: str,
) -> list[dict[str, object]]:
    """Build chart specs from measured benchmark rows."""
    latest = _dedup_latest(rows)
    specs: list[dict[str, object]] = []

    q4_tiers = [t for t in ("4k", "32k", "128k", "256k", "512k", "1m")
                if any((k[0] == "qwen4" and k[1] in ("4.08bpw-bf16mtp", "5.05bpw", "fp8") and k[3] == t) for k in latest)]
    if len(q4_tiers) >= 2:
        xs = [TIER_K[t][0] for t in q4_tiers]
        x_labels = [TIER_K[t][1] for t in q4_tiers]

        # 1. Whole-prompt average prefill across 4.08 bpw (BF16 mtp_fc), 5.05 bpw (K8 MTP), FP8 (BF16 MTP).
        avg_series = []
        seg_series = []
        for quant, label in (("4.08bpw-bf16mtp", "4.08 bpw"), ("5.05bpw", "5.05 bpw"), ("fp8", "FP8")):
            vals = []
            for t in q4_tiers:
                pts = [
                    float(r["prefill_tok_s"])
                    for k, r in latest.items()
                    if k[0] == "qwen4" and k[1] == quant and k[2] == "mtp+lookup" and k[3] == t
                ]
                if pts:
                    vals.append(round(statistics.median(pts), 1))
            if len(vals) == len(q4_tiers):
                avg_series.append((label, vals))
                seg = compute_segment_prefill(latest, "qwen4", quant, "mtp+lookup", q4_tiers)
                if len(seg) == len(q4_tiers):
                    seg_series.append((label, seg))

        if avg_series:
            title = "Qwen4-35B-A3B: Prefill (whole-prompt avg)"
            parts = [f"{n} from {v[0]:,.0f} at {x_labels[0]} to {v[-1]:,.0f} at {x_labels[-1]}" for n, v in avg_series]
            specs.append({
                "file": "qwen4-prefill-by-context",
                "title": title,
                "subtitle": f"{release} · {date_label} · median of 3 workloads (1 run)",
                "unit": "tok/s",
                "x_title": "context length (log2 scale)",
                "x_scale": "log2",
                "xs": xs,
                "x_labels": x_labels,
                "series": avg_series,
                "digits": 0,
                "alt": f"Line chart: {title}, average over the whole prompt (median of 3 workloads: prose, code, copy; 1 run each; performance profile, ROCm 7.2.4) in tokens per second: "
                       + "; ".join(parts) + f". {release}, {date_label}.",
            })

        if seg_series:
            title = "Qwen4-35B-A3B: Prefill at depth (segment)"
            parts = [f"{n} from {v[0]:,.0f} at {x_labels[0]} to {v[-1]:,.0f} at {x_labels[-1]}" for n, v in seg_series]
            specs.append({
                "file": "qwen4-prefill-depth-by-context",
                "title": title,
                "subtitle": f"{release} · {date_label} · (N1-N0)/(T1-T0) from 2 tiers",
                "unit": "tok/s",
                "x_title": "context depth (log2 scale)",
                "x_scale": "log2",
                "xs": xs,
                "x_labels": x_labels,
                "series": seg_series,
                "digits": 0,
                "alt": f"Line chart: {title}, incremental depth-segment prefill rate (N1-N0)/(T1-T0) derived from the runs at 2 tiers, in tokens per second: "
                       + "; ".join(parts) + f". {release}, {date_label}.",
            })

        # 2. Decode speed at this context depth across 3 workloads (copy, code, prose).
        has_408_bf16 = any(k[0] == "qwen4" and k[1] == "4.08bpw-bf16mtp" for k in latest)
        decode_targets = (
            ("4.08bpw-bf16mtp", "qwen4-decode-by-context", "4.08 bpw · BF16 mtp_fc + lookup"),
            ("5.05bpw", "qwen4-505-decode-by-context" if has_408_bf16 else "qwen4-decode-by-context",
             "5.05 bpw · K8 MTP + lookup"),
            ("fp8", "qwen4-fp8-decode-by-context", "FP8 · BF16 MTP + lookup"),
        )
        for quant, fname, sub_quant in decode_targets:
            series = []
            for wl in WORKLOAD_ORDER:
                vals = []
                for t in q4_tiers:
                    r = latest.get(("qwen4", quant, "mtp+lookup", t, wl))
                    if r is not None:
                        vals.append(round(float(r["decode_tok_s"]), 1))
                if len(vals) == len(q4_tiers):
                    series.append((wl, vals))
            if len(series) == 3:
                title = "Qwen4-35B-A3B: Decode at depth"
                parts = [f"{n} from {v[0]:.1f} at {x_labels[0]} to {v[-1]:.1f} at {x_labels[-1]}" for n, v in series]
                specs.append({
                    "file": fname,
                    "title": title,
                    "subtitle": f"{release} · greedy · {sub_quant}",
                    "unit": "tok/s",
                    "x_title": "context depth (log2 scale)",
                    "x_scale": "log2",
                    "xs": xs,
                    "x_labels": x_labels,
                    "series": series,
                    "digits": 1,
                    "alt": f"Line chart: {title}, greedy decode speed at this context depth ({sub_quant}, --spec 7 --lookup 7), in tokens per second: "
                           + "; ".join(parts) + f". {release}, {date_label}.",
                })

    # 3. Flash-Next 4.05bpw 4K..512K 3-series decode chart.
    fn_tiers = [t for t in ("4k", "32k", "128k", "256k", "512k")
                if any((k[0] == "flashnext" and k[3] == t) for k in latest)]
    if len(fn_tiers) >= 2:
        xs = [TIER_K[t][0] for t in fn_tiers]
        x_labels = [TIER_K[t][1] for t in fn_tiers]
        fn_series = []
        for wl in WORKLOAD_ORDER:
            vals = []
            for t in fn_tiers:
                r = latest.get(("flashnext", "4.05bpw", "mtp+lookup", t, wl))
                if r is not None:
                    vals.append(round(float(r["decode_tok_s"]), 1))
            if len(vals) == len(fn_tiers):
                fn_series.append((wl, vals))
        if len(fn_series) == 3:
            title = "Flash-Next 4.05 bpw: Decode at depth"
            parts = [f"{n} from {v[0]:.1f} at {x_labels[0]} to {v[-1]:.1f} at {x_labels[-1]}" for n, v in fn_series]
            specs.append({
                "file": "flashnext-405-decode-by-workload",
                "title": title,
                "subtitle": f"{release} · greedy · MTP (mtp.fc K5) + lookup · YaRN at 512K only",
                "unit": "tok/s",
                "x_title": "context depth (log2 scale)",
                "x_scale": "log2",
                "xs": xs,
                "x_labels": x_labels,
                "series": fn_series,
                "digits": 1,
                "alt": f"Line chart: {title}, greedy decode speed at this context depth (MTP (mtp.fc K5) + lookup, --spec 7 --lookup 7; 512K yarn:2 test mode), in tokens per second: "
                       + "; ".join(parts) + f". {release}, {date_label}.",
            })

    return specs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render log2 multi-series benchmark charts from JSONL.")
    ap.add_argument("--jsonl", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--release", default="v0.42.5")
    ap.add_argument("--date", default="Dec 4, 2026")
    args = ap.parse_args(argv)

    rows = load_jsonl_files([Path(p) for p in args.jsonl])
    specs = build_specs(rows, release=args.release, date_label=args.date)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        for theme in rc.THEMES:
            svg = rc.chart_svg(spec, theme)
            dest = out_dir / f'{spec["file"]}-{theme}.svg'
            dest.write_text(svg, encoding="utf-8")
            print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
