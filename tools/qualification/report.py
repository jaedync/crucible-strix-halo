"""Stable evidence and comparisons. Never include local command lines or prompt text."""
import json
from decimal import Decimal
from pathlib import Path

from tools.qualification.runtime import PERF
from tools.qualification.wire import require
from tools.release_perf_canary import positive, sanitize_text


def clean(obj):
    if isinstance(obj, dict):
        return {sanitize_text(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    return sanitize_text(obj) if isinstance(obj, str) else obj


def performance(metrics):
    # Several IDs can arrive in one speculative round. Their median gap measures client timing.
    return {k for k in metrics if k.startswith(("cold.", "warm.", "decode.", "vision.", "guard.")) and
            k.endswith(("_tok_s", "_ms", ".acceptance")) and not k.endswith(".spec.itl_p50_ms")}


def fingerprint(row):
    native, = [s for s in row["servers"] if s["phase"] == "native"]
    return tuple(native.get(key) for key in ("manifest", "draft", "vision", "context", "streams", "exact", "effective"))


def compare(run, reference):
    require(reference.get("schema") == 1, "Unknown baseline schema")
    prior = reference["families"][run.family]
    require(reference.get("verdict") == prior.get("verdict") == "PASS", "Incomplete or failed baseline")
    require(prior["model"] == run.row["model"], "The baseline model differs")
    require(prior["config"] == run.row["config"], "Baseline settings differ")
    require(fingerprint(prior)[0], "The baseline has no checkpoint manifest")
    require(fingerprint(prior) == fingerprint(run.row), "The checkpoint or server layout differs")
    require(prior["batteries"][PERF]["verdict"] == "PASS", "Incomplete performance baseline")
    current = run.metrics
    old = prior["metrics"]
    keys = performance(old) | performance(current)
    require(keys, "Empty performance baseline")
    for key in sorted(keys):
        before, after = old.get(key), current.get(key)
        if not positive(before) or not positive(after):
            if key.endswith(".acceptance") and before == after == 0:
                continue
            run.fail(PERF, f"Invalid or missing metric: {key}")
            continue
        initial = Decimal(str(before))
        loss = (Decimal(str(after)) - initial) * (1 if key.endswith("_ms") else -1)
        pct = 100*loss / initial
        run.row["changes_pct"][key] = float(pct)
        if pct > Decimal(str(run.args.max_regression_pct)):
            run.fail(PERF, f"{key}: {pct:.3f}% regression")


def markdown(report):
    lines = [f"# Family qualification: {report['verdict']}", "", f"Mode: {report['mode']}"]
    for family, row in report["families"].items():
        lines += ["", f"## {family}: {row['verdict']}", "", f"Model: {row['model']}", "",
                  "| Battery | Result | Checks |", "| --- | --- | ---: |"]
        for name, result in row["batteries"].items():
            lines.append(f"| {name} | {result['verdict']} | {len(result['checks'])} |")
        if "kld" in row:
            kld = row["kld"]
            lines += ["", "| Independent KLD | Rows | Context |", "| --- | ---: | ---: |"]
            for scope in ("smoke_only", "full"):
                if scope in kld:
                    item = kld[scope]
                    lines.append(f"| {scope} | {item['rows']} | {item['context']} |")
            if "scope" in kld:
                lines.append(f"| {kld['scope']} | {kld['rows']} | {kld['context']} |")
        if row.get("active_check"):
            lines.extend(["", f"Active check: {row['active_check']}"])
        for name, result in row["batteries"].items():
            for message in result["notes"] + result["errors"]:
                lines += ["", f"{name}:", "", "~~~text", message, "~~~"]
        if row["metrics"]:
            lines += ["", "Positive changes indicate a regression.", "",
                      "| Metric | Value | Change (%) |", "| --- | ---: | ---: |"]
            for key, value in sorted(row["metrics"].items()):
                delta = row["changes_pct"].get(key)
                change = "" if delta is None else f"{delta:+.3f}"
                lines.append(f"| {key} | {value:.6g} | {change} |")
        else:
            lines.extend(["", "~~~json", json.dumps(row["config"], indent=2), "~~~"])
    return "\n".join(lines) + "\n"


def save(report, directory):
    sanitized = clean(report)
    data = json.dumps(sanitized, indent=2, allow_nan=False) + "\n"
    if directory:
        for name, content in (("report.json", data), ("report.md", markdown(sanitized))):
            path = Path(directory) / name
            pending = path.with_suffix(".partial")
            pending.write_text(content)
            pending.replace(path)
    return data
