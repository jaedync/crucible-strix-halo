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
import subprocess
import tempfile
from pathlib import Path
import numpy as np

VOCAB = 248320


def dump_logits(binary: str, ckpt: str, ids_file: str, prompt_len: int, steps: int, out_path: str) -> list[int]:
    env = os.environ.copy()
    env.setdefault("CRUCIBLE_PLE_HOST", "1")
    cmd = [
        binary, "gen", ckpt,
        "--ids-file", ids_file,
        "--n", str(steps),
        "--spec", "0",
        "--debug-schedule", str(prompt_len),
        "--dump-step-logits", out_path,
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines():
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", required=True, help="path to crucible-qwen4 binary")
    ap.add_argument("--ref", required=True, help="reference checkpoint directory (FP8/BF16)")
    ap.add_argument("--cand", required=True, nargs="+", help="candidate checkpoint directories")
    ap.add_argument("--ids-file", required=True, help="comma-separated prompt token IDs file")
    ap.add_argument("--steps", type=int, default=64, help="number of sequential positions to score")
    args = ap.parse_args()

    ids = [int(x) for x in Path(args.ids_file).read_text().strip().split(",") if x.strip()]
    prompt_len = len(ids)

    with tempfile.TemporaryDirectory(prefix="qwen4_kld_") as td:
        ref_bin = str(Path(td) / "ref.bin")
        ref_ids = dump_logits(args.bin, args.ref, args.ids_file, prompt_len, args.steps, ref_bin)
        ref_arr = np.fromfile(ref_bin, dtype=np.float32).reshape(-1, VOCAB)
        print(f"REF  {args.ref}: {ref_arr.shape[0]} positions")
        for cand in args.cand:
            cand_bin = str(Path(td) / (Path(cand).name + ".bin"))
            cand_ids = dump_logits(args.bin, cand, args.ids_file, prompt_len, args.steps, cand_bin)
            cand_arr = np.fromfile(cand_bin, dtype=np.float32).reshape(-1, VOCAB)
            # Compare up to the first greedy divergence (exact same prefix context!)
            same = 0
            for a, b in zip(ref_ids, cand_ids):
                if a == b:
                    same += 1
                else:
                    break
            matched_pos = min(ref_arr.shape[0], cand_arr.shape[0], same + 1)
            m = compute_kld_metrics(ref_arr[:matched_pos], cand_arr[:matched_pos])
            print(
                f"CAND {Path(cand).name}: same_prefix={same}/{len(ref_ids)} "
                f"scored={m['positions']} mean_kl={m['mean_kl']:.5f} "
                f"median_kl={m['median_kl']:.5f} p95_kl={m['p95_kl']:.5f} "
                f"top1={m['top1_agree'] * 100:.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
