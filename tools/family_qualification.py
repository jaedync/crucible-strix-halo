#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Qualify bundled Crucible families on isolated loopback servers. Use plan for an offline preview."""
import argparse
import json
import math
import signal
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.qualification import checks, kld_gt, perf, protocol, report, synthetic, vision
from tools.qualification.runtime import (BATTERIES, CACHE, CLIFF, DEFAULT_BATTERIES, EXACT, GUARD, KLD_GT,
                                         NO_DISK_STATE, PERF, SOAK,
                                         SYNTH, TEXT_ONLY, VISION, Run, spec_limit)
from tools.qualification.wire import WIRE_ERRORS, require
from tools.release_perf_canary import MODELS, sanitize_text


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("plan", "quick", "full", "perf"), default="plan")
    p.add_argument("--family", choices=[*MODELS, "all"], default="all")
    p.add_argument("--batteries", help="Use all or a comma-separated list: " + ", ".join(BATTERIES))
    p.add_argument("--manifest", type=Path, help="Map each family to a checkpoint and an optional drafter.")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--drafter", type=Path)
    p.add_argument("--trunk", type=Path, help="Use this Nano trunk outside the separate exact matrix.")
    p.add_argument("--bin-dir", type=Path, default=Path("build/bin"), help="Use this folder for the crucible server.")
    p.add_argument("--plugin-dir", type=Path, help="Use this folder for the shared libraries.")
    p.add_argument("--build-dir", type=Path, help="Check all plugins for spills and run synthetic tests here.")
    p.add_argument("--out-dir", type=Path, help="Write report.json and report.md to a new folder.")
    p.add_argument("--runs", type=int, help="Use one sample in quick mode and three in other modes by default.")
    p.add_argument("--decode-tokens", type=int, help="Set the number of IDs per decode lane.")
    p.add_argument("--require-vision", action="store_true", help="Fail if the family has no vision support.")
    p.add_argument("--max-images", type=int, default=8, help="Set the server image limit from 4 to 256.")
    p.add_argument("--state-disk-gib", type=int, default=1)
    p.add_argument("--timeout", type=float, default=150, help="Set the socket timeout in seconds.")
    p.add_argument("--startup-timeout", type=float, default=180)
    p.add_argument("--settle-timeout", type=float, default=8)
    p.add_argument("--fair-ms", type=float, default=3000, help="Limit the short request TTFT during cold prefill.")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--baseline", type=Path)
    group.add_argument("--record-baseline", type=Path)
    p.add_argument("--max-regression-pct", type=float, default=3.0)
    kld_gt.arguments(p)
    return p


def options(argv):
    args = parser().parse_args(argv)
    if args.batteries is None and args.mode == "perf":
        args.batteries = [CLIFF, VISION, PERF]
    elif args.batteries is None:
        args.batteries = list(DEFAULT_BATTERIES)
        if args.kld_ground_truth_dir and args.mode in ("quick", "full"):
            args.batteries.append(KLD_GT)
    elif args.batteries == "all":
        args.batteries = list(BATTERIES)
    else:
        args.batteries = args.batteries.split(",")
    require(set(args.batteries) <= set(BATTERIES) and len(set(args.batteries)) == len(args.batteries),
            "Select distinct batteries")
    quick = args.mode in ("plan", "quick")
    if args.runs is None:
        args.runs = 1 if quick else 3
    if args.decode_tokens is None:
        args.decode_tokens = 48 if quick else 256
    if args.mode != "plan":
        runnable = set(args.batteries)
        if not args.build_dir:
            runnable.discard(SYNTH)
        if args.family in TEXT_ONLY and not args.require_vision:
            runnable.discard(VISION)
        require(runnable, "No applicable checks. Supply --build-dir or select another battery")
    require(1 <= args.runs <= 100 and 16 <= args.decode_tokens <= 8192, "Check runs and decode length")
    require(4 <= args.max_images <= 256 and 1 <= args.state_disk_gib <= 65536, "Check image and disk limits")
    require(0 <= args.max_regression_pct < 100, "Use a regression limit in [0, 100)")
    for number in (args.timeout, args.startup_timeout, args.settle_timeout, args.fair_ms):
        require(math.isfinite(number) and number > 0, "Use positive finite time limits")
    if args.baseline or args.record_baseline:
        require(PERF in args.batteries and args.mode != "plan", "Run detailed_perf to use a baseline")
    if args.record_baseline:
        path = args.record_baseline
        folder = args.out_dir or Path("qualification")
        # The exclusive open traverses the supplied path, including directories before '..'.
        require(path.parent.is_dir() or path.parent.absolute() == folder.absolute(),
                "Create the baseline folder before the run")
        out = folder.resolve()
        require(not path.is_symlink() and not path.exists() and
                path.resolve() not in (out, out / "report.md", out / "report.json"), "Choose a new baseline path")
    args.bin_dir = args.bin_dir.expanduser().resolve()
    if not args.plugin_dir:
        args.plugin_dir = args.bin_dir if any(args.bin_dir.glob("libcrucible_*.so")) else args.bin_dir.parent / "lib"
    args.plugin_dir = args.plugin_dir.expanduser().resolve()
    kld_gt.validate(args)
    return args


def packs(args):
    names = list(MODELS) if args.family == "all" else [args.family]
    require(not (args.manifest and (args.checkpoint or args.drafter or args.trunk)), "Use a manifest or direct paths")
    if args.manifest:
        data = json.loads(args.manifest.read_text())
        require(isinstance(data, dict) and set(data) <= MODELS.keys(), "Invalid manifest families")
    else:
        data = {args.family: dict(checkpoint=args.checkpoint, drafter=args.drafter, trunk=args.trunk)}
    result = {}
    for name in names:
        entry = data.get(name, {})
        if isinstance(entry, str):
            entry = dict(checkpoint=entry)
        require(isinstance(entry, dict) and set(entry) <= {"checkpoint", "drafter", "trunk"}, "Invalid manifest entry")
        paths = {k: Path(v).expanduser().resolve() for k, v in entry.items() if v}
        require(name == "nemochonk" or not paths.get("trunk"), "Only Nano accepts --trunk")
        if args.mode != "plan" and args.batteries != [SYNTH]:
            require("checkpoint" in paths and all(p.is_dir() for p in paths.values()),
                    f"Supply a checkpoint for {name}. Use --manifest for all families")
            if args.batteries != [KLD_GT]:
                require((args.plugin_dir / f"libcrucible_{name}.so").is_file(), f"Missing plugin for {name}")
        result[name] = paths
    return result


def template(args, name, pack):
    status = "PLAN" if args.mode == "plan" else "PENDING"
    config = dict(runs=args.runs, lengths=list(perf.lengths(args.mode)), decode_tokens=args.decode_tokens,
                  vision=name not in TEXT_ONLY, max_images=args.max_images, disk=name not in NO_DISK_STATE,
                  spec=spec_limit(name, pack.get("drafter")), concurrency=[1, 4, 8], trunk=bool(pack.get("trunk")),
                  turns=64 if args.mode == "full" else 32, deep_tokens=65536 if args.mode == "full" else 16384)
    row = dict(verdict=status, model=MODELS[name], servers=[], config=config, samples={}, metrics={},
               changes_pct={}, usage={}, batteries={k: dict(verdict=status, checks=[], errors=[], notes=[])
                                                    for k in args.batteries})
    if KLD_GT in args.batteries:
        row["kld"] = kld_gt.plan(name)
    return row


def native(run, keys):
    if CLIFF in keys or PERF in keys:
        perf.cliffs(run)
    if run.selected(EXACT, GUARD, PERF):
        perf.matrix(run)
    if EXACT in keys:
        with run.test("mixed prefill fairness", EXACT):
            checks.fairness(run)
    if GUARD in keys:
        protocol.protocols(run)
    if SOAK in keys:
        checks.soak(run)
    if run.vision and run.selected(VISION, PERF):
        vision.exercise(run)


def native_checks(run):
    keys = run.selected(EXACT, GUARD, CLIFF, SOAK, PERF, VISION)
    image_keys = run.selected(VISION, PERF)
    if run.family in TEXT_ONLY:
        if run.args.require_vision and image_keys:
            run.fail(image_keys[0], "Vision is required for this run")
        elif VISION in keys:
            run.note(VISION, "This family accepts text only.", skip=True)
        keys = [k for k in keys if k != VISION]
    if not keys:
        return
    with run.test("native server", *keys):
        serve_native(run, keys, image_keys)


def serve_native(run, keys, image_keys):
    visual = run.family not in TEXT_ONLY and bool(image_keys)
    slots = 8 if run.selected(EXACT, PERF) else 1
    started = False
    try:
        with run.server("native", slots, vision=visual):
            started = True
            native(run, keys)
    except WIRE_ERRORS as exc:
        # A checkpoint can lack vision weights. Preserve the error and collect the independent text results.
        if started or not visual:
            raise
        for key in image_keys:
            run.fail(key, f"Vision startup: {exc}")
        if any(k != VISION for k in keys):
            with run.server("text", slots):
                native(run, keys)


def exercise(run):
    if SYNTH in run.results:
        synthetic.exercise(run)
    if run.disk:
        with run.test("restart seed", CACHE):
            checks.seed_disk(run)
    solo = run.selected(CACHE, EXACT)
    if solo:
        with run.test("single slot", *solo), run.server("solo", disk=run.disk):
            if CACHE in solo:
                if run.disk and hasattr(run, "restart_fixture"):
                    with run.test("disk restart", CACHE):
                        checks.restart(run)
                with run.test("cache fixture", CACHE):
                    checks.cache(run)
            if EXACT in solo:
                perf.solo(run)
    if run.disk:
        with run.test("disk budget", CACHE):
            run.disk_bytes()
    native_checks(run)
    if run.separate_exact and run.selected(EXACT, GUARD):
        with run.test("exact server", *run.selected(EXACT, GUARD)), run.server("exact", 8, exact=True):
            perf.exact_matrix(run)
    if GUARD in run.results:
        protocol.guard_check(run)
    if CACHE in run.results:
        with run.test("tenant isolation", CACHE):
            checks.tenant(run)
    if KLD_GT in run.results:
        kld_gt.exercise(run)


def qualify(args, targets):
    plan = args.mode == "plan"
    reference = json.loads(args.baseline.read_text()) if args.baseline else None
    rows = {name: template(args, name, pack) for name, pack in targets.items()}
    result = dict(schema=1, mode=args.mode, verdict="PLAN" if plan else "PENDING", families=rows)
    if not args.out_dir and not plan:
        args.out_dir = Path("qualification")
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=False)
    if plan:
        print(report.save(result, args.out_dir), end="")
        return 0
    for name, pack in targets.items():
        row = rows[name]
        with tempfile.TemporaryDirectory(dir=args.out_dir) as folder:
            run = Run(args, name, pack, Path(folder).resolve(), row, lambda: report.save(result, args.out_dir))
            exercise(run)
            if args.baseline:
                with run.test("baseline", PERF):
                    report.compare(run, reference)
        statuses = {r["verdict"] for r in row["batteries"].values()}
        if statuses == {"N/A"}:
            row["verdict"] = "N/A"
        else:
            row["verdict"] = "PASS" if statuses <= {"PASS", "N/A"} else "FAIL"
    verdicts = {r["verdict"] for r in rows.values()}
    result["verdict"] = "PASS" if "PASS" in verdicts and "FAIL" not in verdicts else "FAIL"
    data = report.save(result, args.out_dir)
    if args.record_baseline:
        with args.record_baseline.open("x") as out:
            out.write(data)
    print(sanitize_text(f"{result['verdict']}: {args.out_dir / 'report.md'}"))
    return int(result["verdict"] == "FAIL")


def main(argv=None):
    try:
        args = options(argv)
        return qualify(args, packs(args))
    except WIRE_ERRORS as exc:
        print(f"Qualification failed: {sanitize_text(str(exc))}", file=sys.stderr)
        return 2


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
