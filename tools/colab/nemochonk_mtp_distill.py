# SPDX-License-Identifier: Apache-2.0
"""Distill one NemoChonk Nano draft overlay. Run each stage in its own process."""

import argparse
import json
import math
from pathlib import Path

GIB = 2**30
# Bytes from the four 9cd610c3 shard headers, excluding vision and MTP.
MX4 = 47_915_728_896
BF16 = 9_996_222_910
F32 = 154_198_016
TARGET = MX4 + BF16 + F32
# Packed decoder drops the indexer and discards the remaining MX8 scales
# after rounding the BF16 projections once at load time.
PACKED_RESIDENT = TARGET - 33_329_152 - 152_567_808
MX8_SCALES = (F32 - 28 * 512 * 4) // 4
MX8 = 32 * MX8_SCALES
GDP = 32 * (24 * 64 * 128 * 4 + 3 * (3072 + 9216 + 4608) * 2)


def backend(capability, free_mib, capture=True):
    supported = {(8, 0), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0)}
    if capability < (8, 0) or (capture and capability not in supported):
        raise RuntimeError(f"Unsupported CUDA capability: {capability}")
    minimum = 74 if capture else 24
    if free_mib < minimum * 1024:
        raise RuntimeError(f"Start a fresh GPU runtime with at least {minimum} GiB free.")
    if not capture:
        return "train"
    return "packed" if capability in {(8, 0), (8, 9), (12, 0)} else "vllm"


def check_gpu(capture):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU runtime.")
    return backend(torch.cuda.get_device_capability(), torch.cuda.mem_get_info()[0] // 2**20, capture)


def plan(tokens, trace, train, cu):
    train_hours = tokens / train / 3600
    trace_hours = tokens / trace / 3600 if trace else None
    return {
        "tokens": tokens,
        "train_hours": train_hours,
        "trace_hours": trace_hours,
        "train_cu": train_hours * cu if cu else None,
        "trace_cu": trace_hours * cu if trace and cu else None,
    }


def estimate(args):
    rows = []
    # Eager H100 decode: approximate distinct experts read for a uniform router.
    # The effective bandwidth includes prompt, capture and storage overheads.
    fraction = 1 - (1 - 10 / 512) ** args.batch
    bytes_read = BF16 + F32 + fraction * MX4
    packed_read = BF16 + F32 + (args.batch * 10 / 512) * MX4
    # BF16 GEMMs: forward and input gradients, plus weight gradients only
    # for the 17 tunable tensors. Throughput is per original completion token.
    active = 77_089_536 + 10 * 2 * 768 * 4096 + 3072 * 262144
    # Checkpointing recomputes the full output projection once in backward.
    flops = args.depth * (4 * active + 2 * 77_089_536 + 2 * 3072 * 262144)
    if args.batch > 32 or args.context > 2048:
        raise ValueError("Use batch <=32 and context <=2048 for this model.")
    for gpu, sm, gib, bw, rate, cu, measured in [
        ("H100", 90, 80, 3.35, args.h100_train or 25e12 / flops, args.h100_cu, args.trace_tps),
        ("G4 (RTX PRO 6000)", 120, 96, 1.8, args.rtx_train or 12e12 / flops, args.rtx_cu, args.g4_trace),
        ("A100", 80, 80, 2.0, args.a100_train or 10e12 / flops, args.a100_cu, args.a100_trace),
    ]:
        efficiency, traffic = (0.20, bytes_read) if sm == 90 else (0.05, packed_read)
        gen = measured or round(bw * 1e12 * efficiency * args.batch / traffic, 2)
        kv = 8 * (660 if sm == 90 else 1024) * args.context
        seq = GDP + kv + args.context * 3072 * 2
        reserve = 12 * GIB
        limit = (gib * GIB - TARGET - reserve) // seq
        rows.append(
            {
                "gpu": gpu,
                "sm": sm,
                "tb_s": bw,
                "assumed_bandwidth_fraction": efficiency,
                "gib": gib,
                "context": args.context,
                "target_bytes": TARGET,
                "resident_weight_bytes": PACKED_RESIDENT if sm != 90 else None,
                "dequant_bank_bytes": 0 if sm != 90 else None,
                "mxfp4_with_scales": MX4,
                "bf16_source": BF16,
                "fp32_scales_bias": F32,
                "mx8_projection_elements": MX8,
                "mx8_with_ue8m0_bytes": MX8 + MX8_SCALES,
                "target_if_repacked_bytes": TARGET - MX8 - 3 * MX8_SCALES,
                "kv_bytes_per_seq": kv,
                "gdp_bytes_per_seq": GDP,
                "sequence_bytes": seq,
                "reserve_bytes": reserve,
                "memory_only_batch_limit": limit,
                "capture_bytes_per_seq": args.context * 3072 * 2,
                "modeled_bytes_at_batch": TARGET + reserve + seq * args.batch,
                "frozen_training_bytes": 2 * (2 * 3072 * 262144 + 512 * 2 * 4096 * 768) + 512 * 4,
                "adam_master_grad_bytes": 16 * 77_089_536,
                "total_bytes": TARGET + reserve + seq * limit,
                "trace_batch": args.batch,
                "trace_tps": gen,
                "train_tps": rate,
                "plans": [plan(n * 1_000_000, gen, rate, cu) for n in (5, 20, 50)],
            }
        )
    return rows


def positive(x):
    n = int(x)
    if n <= 0:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return n


def rate(x):
    n = float(x)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("Use a positive rate.")
    return n


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    cost = cmds.add_parser("estimate", help="Planning assumptions, not measurements")
    cost.add_argument("--context", type=positive, default=640)
    for flag in (
        "trace-tps",
        "g4-trace",
        "a100-trace",
        "h100-train",
        "rtx-train",
        "a100-train",
        "h100-cu",
        "rtx-cu",
        "a100-cu",
    ):
        cost.add_argument("--" + flag, type=rate, help="Completion tokens/s or compute units/hour")
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--result", type=Path, help="Write stage metrics as JSON")
    data.add_argument("--base", type=Path, required=True, help="Local Nano Preview snapshot")
    data.add_argument("--run", type=Path, required=True, help="Persistent output directory")
    gen = cmds.add_parser("generate-traces", parents=[data])
    gen.add_argument(
        "--tokens", type=positive, required=True, help="Total completion tokens, including previous sessions"
    )
    gen.add_argument("--max-new", type=positive, default=384)
    gen.add_argument("--min-p", type=float, default=0.005)
    gen.add_argument("--top-p", type=float, default=1.0)
    gen.add_argument(
        "--top-k",
        type=int,
        choices=[0, 16, 32],
        default=16,
        help="Teacher scores to retain, not a sampler cutoff",
    )
    gen.add_argument("--mix", action="store_true", help="80/10/10 percent at T=1/.7/0")
    train = cmds.add_parser("train-overlay", parents=[data])
    train.add_argument(
        "--pilot-check", action="store_true", help="Compare first-trace loss before and after training"
    )
    train.add_argument("--lr", type=rate, default=1e-5)
    train.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    train.add_argument("--steps", type=positive, help="Absolute step limit, default: one pass")
    train.add_argument("--save-every", type=positive, default=500)
    for p in (cost, train):
        p.add_argument("--depth", type=int, choices=[1, 2, 3], default=3)
    for p in (cost, gen):
        p.add_argument("--batch", type=positive, default=16)
    for name in ("export-overlay", "verify-overlay"):
        cmds.add_parser(name, parents=[data])
    return parser.parse_args(argv)


def main(argv=None, *, config=None):
    return execute(parse(argv), config)


def execute(args, config=None):
    if args.cmd == "estimate":
        return estimate(args)
    from nano_overlay import Shape, export, verify
    from nano_traces import check_base, generate_traces
    from nano_train import train

    if config is None:
        check_base(args.base)
        config = Shape()
    args.run.mkdir(exist_ok=True, parents=True)
    if args.cmd == "generate-traces":
        return generate_traces(args)
    if args.cmd == "train-overlay":
        return train(args, config)
    if args.cmd == "export-overlay":
        return export(args.base, args.run, config)
    return verify(args.base, args.run, config)


if __name__ == "__main__":
    args = parse(None)
    result = execute(args)
    if isinstance(result, dict):
        result.pop("parts", None)
    output = json.dumps(result, indent=2, allow_nan=False)
    if getattr(args, "result", None):
        args.result.write_text(output)
    print(output)
