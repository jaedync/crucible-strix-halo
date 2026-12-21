#!/usr/bin/env python3
"""Multi-position KL divergence evaluator for Qwen4-35B-A3B checkpoints on Crucible.

Runs `crucible-qwen4 gen --debug-schedule <prefix> --n <steps> --spec 0 --dump-step-logits <bin>` on a
reference checkpoint (for example Qwen4-35B-A3B-FP8) and one or more candidate EXL3 checkpoints, then
computes per-position forward KL(P_ref || P_cand) in FP64 (mean, median, p95) and top-1 token agreement.

Use:
  python3 tools/eval_qwen4_kld.py --bin ./build-qwen4/bin/crucible-qwen4 \\
      --ref ~/models/hf/Qwen4-35B-A3B-FP8 \\
      --cand ~/models/exl3/Qwen4-35B-A3B-EXL3-5.05bpw \\
      --ids-file /tmp/q4_256.ids --steps 64
"""
import argparse
import os
import signal
import subprocess
import tempfile
from pathlib import Path
import numpy as np

VOCAB = 248320
PREFILL_ROWS = 4096
DEFAULT_TIMEOUT_S = 1800.0


def _terminate_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _handle_sigterm(signum, frame):
    raise SystemExit(128 + signum)


def dump_logits(
    binary: str,
    ckpt: str,
    ids_file: str,
    prompt_len: int,
    steps: int,
    out_path: str,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> list[int]:
    env = os.environ.copy()
    env.setdefault("CRUCIBLE_PLE_HOST", "1")
    # A debug schedule is explicit. The engine does not subdivide oversized passes.
    schedule = [min(prompt_len - start, PREFILL_ROWS) for start in range(0, prompt_len, PREFILL_ROWS)]
    cmd = [
        binary, "gen", ckpt,
        "--ids-file", ids_file,
        "--n", str(steps),
        "--spec", "0",
        "--ctx", str(prompt_len + steps), "--prefill", str(PREFILL_ROWS),
        "--debug-schedule", ",".join(map(str, schedule)),
        "--dump-step-logits", out_path,
    ]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except BaseException:
        _terminate_group(proc)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
        raise
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=stdout, stderr=stderr)
    for line in stdout.splitlines():
        if line.startswith("ids:"):
            return [int(x) for x in line.split()[1:]]
    return []


def compute_kld_metrics(ref_logits: np.ndarray, cand_logits: np.ndarray) -> dict:
    """Computes forward KL(P_ref || P_cand) in FP64 for [N, V] float32 logits."""
    n = min(ref_logits.shape[0], cand_logits.shape[0])
    kls = []
    top1_match = 0
    for i in range(n):
        r = ref_logits[i].astype(np.float64)
        c = cand_logits[i].astype(np.float64)
        r -= np.max(r)
        c -= np.max(c)
        log_pr = r - np.log(np.sum(np.exp(r)))
        log_pc = c - np.log(np.sum(np.exp(c)))
        pr = np.exp(log_pr)
        kl = float(np.sum(pr * (log_pr - log_pc)))
        kls.append(max(0.0, kl))
        if int(np.argmax(r)) == int(np.argmax(c)):
            top1_match += 1
    arr = np.array(kls, dtype=np.float64)
    return {
        "positions": n,
        "mean_kl": float(np.mean(arr)),
        "median_kl": float(np.median(arr)),
        "p95_kl": float(np.percentile(arr, 95)),
        "max_kl": float(np.max(arr)),
        "top1_agree": top1_match / max(1, n),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", required=True, help="path to crucible-qwen4 binary")
    ap.add_argument("--ref", required=True, help="reference checkpoint directory (FP8/BF16)")
    ap.add_argument("--cand", required=True, nargs="+", help="candidate checkpoint directories")
    ap.add_argument("--ids-file", required=True, help="comma-separated prompt token IDs file")
    ap.add_argument("--steps", type=int, default=64, help="number of sequential positions to score")
    ap.add_argument("--max-kl", type=float, help="Fail if any shared-prefix mean KL exceeds this limit")
    ap.add_argument("--min-prompt", type=int, default=1)
    ap.add_argument("--min-scored", type=int, help="require this many comparable rows (gate default: up to 16)")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="per-pass subprocess timeout in seconds")
    args = ap.parse_args(argv)
    if args.min_scored is None:
        args.min_scored = min(16, args.steps) if args.max_kl is not None else 1
    if not 1 <= args.min_scored <= args.steps:
        ap.error("--min-scored must be in 1..steps")
    if args.max_kl is not None and (not np.isfinite(args.max_kl) or args.max_kl < 0):
        ap.error("--max-kl must be finite and nonnegative")
    if not np.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be finite and positive")

    ids = [int(x) for x in Path(args.ids_file).read_text().strip().split(",") if x.strip()]
    prompt_len = len(ids)
    if args.steps < 1 or args.min_prompt < 1 or prompt_len < args.min_prompt or any(not 0 <= t < VOCAB for t in ids):
        ap.error("Invalid token IDs, insufficient prompt length or invalid step count")
    failed = False

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        with tempfile.TemporaryDirectory(prefix="qwen4_kld_") as td:
            ref_bin = str(Path(td) / "ref.bin")
            ref_ids = dump_logits(args.bin, args.ref, args.ids_file, prompt_len, args.steps, ref_bin, timeout=args.timeout)
            ref_arr = np.fromfile(ref_bin, dtype=np.float32).reshape(-1, VOCAB)
            print(f"REF  {Path(args.ref).name}: {ref_arr.shape[0]} positions")
            if len(ref_ids) != args.steps or len(ref_arr) != args.steps or not np.isfinite(ref_arr).all():
                print("Invalid reference IDs or logits")
                return 1
            for index, cand in enumerate(args.cand):
                cand_bin = str(Path(td) / f"candidate-{index}.bin")
                cand_ids = dump_logits(args.bin, cand, args.ids_file, prompt_len, args.steps, cand_bin, timeout=args.timeout)
                cand_arr = np.fromfile(cand_bin, dtype=np.float32).reshape(-1, VOCAB)
                if len(cand_ids) != args.steps or len(cand_arr) != args.steps or not np.isfinite(cand_arr).all():
                    print("Invalid candidate IDs or logits")
                    return 1
                # Compare up to the first greedy divergence (exact same prefix context!)
                same = 0
                for a, b in zip(ref_ids, cand_ids):
                    if a == b:
                        same += 1
                    else:
                        break
                matched_pos = min(ref_arr.shape[0], cand_arr.shape[0], same + 1)
                m = compute_kld_metrics(ref_arr[:matched_pos], cand_arr[:matched_pos])
                if matched_pos < args.min_scored:
                    print(f"Need at least {args.min_scored} shared-prefix scores")
                    failed = True
                if args.max_kl is not None and m["mean_kl"] > args.max_kl:
                    failed = True
                print(
                    f"CAND {Path(cand).name}: same_prefix={same}/{len(ref_ids)} "
                    f"scored={m['positions']} mean_kl={m['mean_kl']:.17g} "
                    f"median_kl={m['median_kl']:.5f} p95_kl={m['p95_kl']:.5f} "
                    f"top1={m['top1_agree'] * 100:.1f}%"
                )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
