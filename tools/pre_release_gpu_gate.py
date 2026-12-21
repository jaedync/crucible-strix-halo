#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check a release on existing loopback servers. Use --plan for an offline command list.

Select one family per run when models cannot share the GPU. Supply the same
hardware label, run count, decode cap and lengths as the pinned canary baseline.
Other than Nano and Qwen, each family needs a KLD hook that exits nonzero on
failure. Use a quoted command with arguments, not shell operators. Commands
run in the caller's directory. Use a new output directory for each run.
"""
import argparse
import json
import math
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(TOOLS.parent))

from tools import build_nano_kld_corpora as corpora
from tools.release_perf_canary import LENGTHS, MODELS

HOOKS = set(MODELS) - {"nemochonk", "qwen4"}


def threshold(value):
    limit = float(value)
    if not math.isfinite(limit) or limit < 0:
        raise argparse.ArgumentTypeError("Use a finite nonnegative threshold")
    return limit


def mappings(parser, items, allowed):
    result = {}
    for item in items:
        name, _, value = item.partition("=")
        if name not in allowed or name in result or not value.strip():
            parser.error("Use one FAMILY=VALUE for each applicable family")
        result[name] = value
    return result


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", action="store_true", help="print commands with placeholders for missing inputs")
    p.add_argument("--models", nargs="+", default=["all"], help="all or " + ", ".join(MODELS))
    p.add_argument("--build-dir", type=Path, default=Path("build"))
    p.add_argument("--plugins", nargs="+", type=Path, help="additional plugin files from other build trees")
    p.add_argument("--out-dir", type=Path, default=Path("release-gate"))
    p.add_argument("--port", action="append", default=[], help="FAMILY=PORT, once per local server")
    p.add_argument("--hardware")
    p.add_argument("--expect-commit", default="HEAD", help="expected server commit (full SHA or HEAD)")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--lengths", nargs="+", choices=LENGTHS, type=int, default=sorted(LENGTHS))
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--decode-tokens", type=int, default=256)
    p.add_argument("--parity-spec", type=int, choices=range(1, 8), default=3)
    p.add_argument("--max-regression-pct", type=threshold, default=3.0)
    p.add_argument("--nano-checkpoint", type=Path)
    p.add_argument("--corpora-dir", type=Path, default=Path("nano-corpora"))
    p.add_argument("--nano-max-kl", type=threshold)
    p.add_argument("--nano-manifest-sha256", help="trusted SHA-256 from the corpus builder")
    p.add_argument("--dual-oracle", "--vs-bf16", action="store_true")
    p.add_argument("--qwen-bin", type=Path, default=Path("build-qwen4/bin/crucible-qwen4"))
    p.add_argument("--qwen-ref", type=Path)
    p.add_argument("--qwen-cand", type=Path)
    p.add_argument("--qwen-ids", type=Path, help="at least 4096 comma-separated prompt IDs")
    p.add_argument("--qwen-max-kl", type=threshold)
    p.add_argument("--kld-hook", action="append", default=[], help="FAMILY=COMMAND for " + ", ".join(sorted(HOOKS)))
    p.add_argument("--churn-soak", action="store_true")
    p.add_argument("--churn-arg", action="append", default=[], help="repeat with --churn-arg=VALUE")
    a = p.parse_args(argv)
    names = ",".join(a.models).split(",")
    a.models = list(MODELS) if names == ["all"] else names
    if set(a.models) - MODELS.keys() or len(set(a.models)) != len(a.models):
        p.error("Select unique, known families")
    if (len(set(a.lengths)) != len(a.lengths) or a.runs < 1 or a.decode_tokens < 2
            or a.max_regression_pct >= 100):
        p.error("Check lengths, runs, decode tokens and regression threshold")
    a.ports = mappings(p, a.port, a.models)
    for port in a.ports.values():
        if not port.isdecimal() or not 1 <= int(port) <= 65535:
            p.error("Expected a port in 1..65535")
    if len(set(map(int, a.ports.values()))) != len(a.ports):
        p.error("Use distinct server ports")
    a.hooks = mappings(p, a.kld_hook, HOOKS.intersection(a.models))
    return a


def required(a, key):
    value = getattr(a, key)
    if value is not None and str(value).strip():
        return str(value)
    if a.plan:
        return f"<{key}>"
    raise ValueError("Supply --" + key.replace("_", "-"))


def plugins(a):
    files = set(a.plugins or [])
    files.update(p for p in a.build_dir.rglob("libcrucible_*.so") if not p.name.endswith("_host.so"))
    for name in a.models:
        filename = f"libcrucible_{name}.so"
        if not any(p.name == filename for p in files):
            if not a.plan:
                raise ValueError(f"Missing {filename} in --build-dir or --plugins")
            files.add(a.build_dir / "lib" / filename)
    return sorted(files)


def kld(a, name):
    if name == "nemochonk":
        cmd = [a.build_dir / "bin/nemochonk_kld_long_gpu", required(a, "nano_checkpoint")]
        for key in corpora.SIZES:
            cmd.extend(["--corpus", f"{key}:{a.corpora_dir}/{key}.i32"])
        if a.dual_oracle:
            cmd.append("--dual-oracle")
        return cmd + ["--max-kl", required(a, "nano_max_kl"), "--json-out", a.out_dir / "nano-kld.json",
                      "--scratch-dir", a.out_dir]
    if name == "qwen4":
        return [sys.executable, TOOLS / "eval_qwen4_kld.py", "--bin", a.qwen_bin,
                "--ref", required(a, "qwen_ref"), "--cand", required(a, "qwen_cand"),
                "--ids-file", required(a, "qwen_ids"), "--min-prompt", 4096, "--min-scored", 16,
                "--max-kl", required(a, "qwen_max_kl")]
    if name in a.hooks:
        return shlex.split(a.hooks[name])
    if a.plan:
        return [f"<{name}_kld_hook>"]
    raise ValueError(f"Supply --kld-hook {name}=COMMAND")


def canary(a, name, parity):
    if name not in a.ports and not a.plan:
        raise ValueError(f"Supply --port {name}=PORT")
    port = a.ports.get(name, f"<{name}_port>")
    cmd = [sys.executable, TOOLS / "release_perf_canary.py", "--models", name,
           "--port", f"{name}={port}", "--hardware", required(a, "hardware"), "--concurrency", 8,
           "--expect-commit", a.expect_commit]
    if parity:
        return cmd + ["--parity-only", "--parity-spec", a.parity_spec, "--decode-tokens", 128,
                      "--output", a.out_dir / f"{name}-parity.json"]
    return cmd + ["--baseline", required(a, "baseline"), "--lengths", *a.lengths, "--runs", a.runs,
                  "--decode-tokens", a.decode_tokens, "--max-regression-pct", a.max_regression_pct,
                  "--output", a.out_dir / f"{name}-perf.json"]


def steps(a):
    def step(name, cmd):
        return dict(name=name, argv=list(map(str, cmd)), verdict="PLAN" if a.plan else "SKIP")

    yield step("spills", [sys.executable, TOOLS / "kernel_regs.py", "check-spills", "--", *plugins(a)])
    for name in a.models:
        yield step(f"parity:{name}", canary(a, name, True))
    for name in a.models:
        yield step(f"kld:{name}", kld(a, name))
    for name in a.models:
        yield step(f"perf:{name}", canary(a, name, False))
    if a.churn_soak:
        yield step("churn", [sys.executable, TOOLS / "kv_churn_soak.py", *a.churn_arg])


def execute(step):
    try:
        proc = subprocess.run(step["argv"], text=True, capture_output=True, errors="replace", check=False)
        step.update(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
                    verdict="FAIL" if proc.returncode else "PASS")
    except OSError as exc:
        step.update(verdict="FAIL", stderr=str(exc))
    return step["verdict"] == "PASS"


def save(report, dest):
    lines = [f"# Release gate: {report['verdict']}", "", report["date"], "", report.get("error", "")]
    for step in report["steps"]:
        lines += ["", f"## {step['name']}: {step['verdict']}", "", "~~~sh", shlex.join(step["argv"]), "~~~"]
        if step["verdict"] == "FAIL":
            lines += ["", "~~~", step.get("stdout", "")[-2000:], step.get("stderr", "")[-2000:], "~~~"]
    (dest / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (dest / "summary.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    a = parse(argv)
    report = dict(models=a.models, cwd=str(Path.cwd()), date=datetime.now(timezone.utc).isoformat(),
                  verdict="PLAN" if a.plan else "FAIL", steps=[])
    try:
        if not a.plan:
            a.out_dir.mkdir(parents=True, exist_ok=False)
        try:
            report["steps"] = list(steps(a))
            if "nemochonk" in a.models:
                report["nano_manifest_sha256"] = required(a, "nano_manifest_sha256")
            if a.plan:
                print(json.dumps(report, indent=2))
                return 0
            report["baseline_sha256"] = corpora.digest(a.baseline.read_bytes())
            if "nemochonk" in a.models:
                report["nano_manifest"] = corpora.verify(a.corpora_dir, report["nano_manifest_sha256"])
            if a.churn_soak and not (TOOLS / "kv_churn_soak.py").is_file():
                raise ValueError("Requested tools/kv_churn_soak.py is missing")
            if all(execute(step) for step in report["steps"]):
                report["verdict"] = "PASS"
        except (ValueError, OSError, KeyError, TypeError) as exc:
            if a.plan:
                raise
            report["error"] = str(exc)
            print(f"Gate input error: {exc}", file=sys.stderr)
        save(report, a.out_dir)
        print(f"{report['verdict']}: {a.out_dir / 'summary.md'}")
        return int(report["verdict"] != "PASS")
    except (ValueError, OSError) as exc:
        print(f"Release gate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
