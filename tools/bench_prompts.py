#!/usr/bin/env python3
"""Deterministic, license-clean benchmark prompt generator for Crucible.

Generates reproducible prompts across three distinct workloads that exercise
speculative decoding differently:
  - prose: technical systems engineering narrative (low-to-moderate acceptance)
  - code: C++20/Python multi-module repository + new module task (medium-high acceptance)
  - copy: long service archive with a mid-context target spec for verbatim edit (peak acceptance)

Standard library only for text generation. Optional --checkpoint uses Crucible's
server tokenizer to emit exact token ID files for `crucible gen --ids-file`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Callable

TIERS: dict[str, int] = {
    "4k": 4096,
    "32k": 32768,
    "128k": 131072,
    "256k": 262144,
    "512k": 524288,
    "1m": 1048576,
}

WORKLOADS: tuple[str, ...] = ("prose", "code", "copy")
CHAT_FORMATS: tuple[str, ...] = ("none", "qwen4", "flashnext")

SEEDS: dict[str, int] = {
    "prose": 202612041,
    "code": 202612042,
    "copy": 202612043,
}

CHARS_PER_TOKEN: dict[str, float] = {
    "prose": 4.2,
    "code": 3.4,
    "copy": 3.5,
}

MIN_TARGET_TOKENS = 256

_SUBSYSTEMS = (
    "nvme-journal", "thermal-governor", "packet-pacer", "ring-telemetry",
    "slab-reclaimer", "writeback-mux", "lease-arbiter", "frame-scheduler",
    "checkpoint-store", "watchdog-mesh", "page-compactor", "crc-verifier",
    "quota-enforcer", "prefetch-window", "clock-sync", "queue-fairness",
)
_REGIONS = (
    "north-bay", "west-shelf", "east-bank", "south-rack",
    "core-ring", "edge-pod", "mesh-alpha", "mesh-beta",
)
_FAILURE_MODES = (
    "tail-latency spike under burst flush",
    "thermal throttle during sustained writeback",
    "queue starvation after priority inversion",
    "metadata fragmentation across small extents",
    "credit exhaustion on slow consumer drain",
    "clock skew between telemetry collectors",
    "cache thrashing from sequential scan",
    "retry amplification during brief link drop",
)
_MITIGATIONS = (
    "bounded token-bucket pacing with explicit backpressure",
    "separate metadata and bulk I/O priority lanes",
    "adaptive watermark tuning based on p99 service time",
    "fixed-capacity slab recycling with deterministic eviction",
    "incremental checksum scrubbing during idle windows",
    "monotonic sequence fences with bounded replay windows",
    "per-tenant write quotas enforced before buffer allocation",
    "two-tier warm ring with non-blocking cold spill",
)
_CPP_TYPES = ("uint32_t", "uint64_t", "int64_t", "size_t")
_CPP_POLICIES = ("Strict", "Bounded", "Relaxed", "Checked", "Aligned", "Packed")
_SVC_ENVS = ("prod-a", "prod-b", "stage-a", "canary-a", "canary-b", "verify-a")

TARGET_SPEC_BLOCK = """BEGIN TARGET SPEC: cluster-ledger-v2
[service]
name = "cluster-ledger"
schema_version = 2
owner_team = "storage-core"
tier = "critical"
bind_address = "127.0.0.1:9420"
max_connections = 256
read_timeout_ms = 4500
write_timeout_ms = 6000

[storage]
engine = "wal-segmented-v4"
segment_size_mib = 128
sync_policy = "fdatasync-batch"
batch_window_us = 750
checksum_algo = "crc32c"
retention_days = 14
compaction_threads = 4
max_open_segments = 64

[replication]
quorum_size = 3
heartbeat_ms = 250
election_timeout_ms = 1800
snapshot_chunk_kib = 512
compress_snapshots = true
verify_peer_digest = true

[limits]
max_request_kib = 4096
max_inflight_ops = 1024
rate_limit_qps = 12500
burst_allowance = 500
memory_ceiling_mib = 2048
spill_dir_quota_gib = 40

[telemetry]
metrics_interval_s = 10
histogram_buckets_ms = [1, 2, 5, 10, 25, 50, 100, 250, 500]
trace_sample_rate = 0.05
log_level = "info"
structured_json = true

[security]
tls_mode = "mutual-strict"
min_tls_version = "1.3"
cert_reload_interval_s = 300
cipher_suite = "TLS_AES_256_GCM_SHA384"
audit_log_path = "/var/log/cluster-ledger/audit.jsonl"
allowed_client_roles = ["writer", "reader", "compactor", "verifier"]

[failover]
auto_promote = true
fence_token_required = true
drain_grace_ms = 3500
max_catchup_lag_mib = 256
read_only_on_split_brain = true
recovery_parallelism = 4
END TARGET SPEC: cluster-ledger-v2"""

HEADERS: dict[str, str] = {
    "prose": "# Distributed Systems Engineering Field Notes\n\n"
             "The chapters below record controlled experiments and incident reviews from a shared storage and compute cluster.\n\n",
    "code": "// Reference C++20 Infrastructure Modules\n"
            "// Conventions: C++20, no exceptions in hot paths, explicit bounds, std::optional results.\n\n",
    "copy": "# Service Configuration Registry Archive\n\n"
            "Each entry defines a service manifest. Locate the target specification block requested at the end.\n\n",
}

TASKS: dict[str, str] = {
    "prose": (
        "\n\nTask: Write a thoughtful, original essay in plain narrative prose explaining how operational "
        "incentives, gradual workload drift, and engineering culture interact with storage durability and "
        "thermal margins in long-lived clusters. Use fresh analogies and varied phrasing; do not quote "
        "numbers, formulas, or headings from the notes above, and do not use bullet lists or code blocks."
    ),
    "code": (
        "\n\nTask: Implement a self-contained C++20 header `bounded_slab_cache.hpp` following the style "
        "and conventions of the modules above. Start immediately on line 1 with `#pragma once` and "
        "`#include` directives (no markdown fences and no banner comments). Include a fixed-capacity "
        "slab pool, an intrusive LRU eviction list, `find`, `insert`, and `erase` methods using "
        "`std::optional`, explicit bounds checks without exceptions, and a `main()` with 5 assertions."
    ),
    "copy": (
        "\n\nTask: Locate the exact block marked `BEGIN TARGET SPEC: cluster-ledger-v2` in the archive "
        "above. Reproduce the entire block verbatim from `BEGIN TARGET SPEC: cluster-ledger-v2` through "
        "`END TARGET SPEC: cluster-ledger-v2`, changing ONLY `schema_version = 2` to `schema_version = 3` "
        "and `retention_days = 14` to `retention_days = 30`. Keep every other line identical and output "
        "nothing else."
    ),
}


def _prose_section(idx: int, rng: random.Random) -> str:
    sub = _SUBSYSTEMS[idx % len(_SUBSYSTEMS)]
    reg = _REGIONS[(idx // len(_SUBSYSTEMS) + rng.randrange(len(_REGIONS))) % len(_REGIONS)]
    fail = _FAILURE_MODES[rng.randrange(len(_FAILURE_MODES))]
    mit = _MITIGATIONS[rng.randrange(len(_MITIGATIONS))]
    p50 = round(rng.uniform(0.8, 9.5), 2)
    p99 = round(p50 * rng.uniform(2.8, 7.4), 2)
    temp_c = rng.randint(58, 87)
    watt = rng.randint(62, 138)
    bw = rng.randint(420, 3850)
    queue_d = rng.randint(4, 96)
    return (
        f"## Note {idx + 1:05d}: {sub} in {reg}\n"
        f"During soak run {idx + 101}, the {sub} unit in {reg} experienced a {fail}. "
        f"Measured service time moved from {p50:.2f} ms median to {p99:.2f} ms at p99 when queue depth "
        f"reached {queue_d} active operations at {bw} MB/s sustained throughput. Package sensors logged "
        f"{temp_c} C at {watt} W before the control loop intervened. Applying {mit} lowered variance by "
        f"{rng.randint(14, 62)} percent while preserving strict write ordering across restart boundaries. "
        f"Operators observed that tighter batching reduced device amplification at the cost of extra "
        f"head-of-line delay for small interactive probes.\n\n"
    )


def _code_section(idx: int, rng: random.Random) -> str:
    pol = _CPP_POLICIES[idx % len(_CPP_POLICIES)]
    t_val = _CPP_TYPES[rng.randrange(len(_CPP_TYPES))]
    cap = rng.choice((32, 64, 128, 256, 512, 1024))
    mask_hex = f"0x{rng.randrange(0x1000, 0xFFFF):04x}u"
    shift = rng.randint(3, 13)
    mod_name = f"Mod{idx + 1:05d}{pol}"
    return (
        f"// file: include/infra/mod_{idx + 1:05d}.hpp\n"
        f"namespace infra::m{idx + 1:05d} {{\n"
        f"struct {mod_name}Entry {{ {t_val} key = 0; {t_val} value = 0; uint32_t epoch = 0; bool live = false; }};\n"
        f"class {mod_name}Ring {{\n"
        f" public:\n"
        f"  static constexpr size_t kCap = {cap};\n"
        f"  static constexpr uint32_t kMask = {mask_hex};\n"
        f"  bool push({t_val} k, {t_val} v, uint32_t ep) noexcept {{\n"
        f"    if (count_ >= kCap) return false;\n"
        f"    const size_t slot = (head_ + count_) % kCap;\n"
        f"    slots_[slot] = {{k, v ^ ({t_val}(ep) << {shift}), ep, true}};\n"
        f"    ++count_;\n"
        f"    return true;\n"
        f"  }}\n"
        f"  size_t size() const noexcept {{ return count_; }}\n"
        f" private:\n"
        f"  size_t head_ = 0, count_ = 0;\n"
        f"  {mod_name}Entry slots_[kCap]{{}};\n"
        f"}};\n"
        f"}}  // namespace infra::m{idx + 1:05d}\n\n"
    )


def _copy_section(idx: int, rng: random.Random) -> str:
    sub = _SUBSYSTEMS[idx % len(_SUBSYSTEMS)]
    env = _SVC_ENVS[rng.randrange(len(_SVC_ENVS))]
    port = 10000 + ((idx * 37 + rng.randrange(19)) % 50000)
    seg = rng.choice((32, 64, 128, 256))
    ret = rng.choice((7, 14, 21, 30, 45))
    qps = rng.randint(1500, 24000)
    mem = rng.choice((512, 1024, 2048, 4096))
    return (
        f"[entry.svc_{idx + 1:05d}]\n"
        f'name = "{sub}-{idx + 1:05d}"\n'
        f'environment = "{env}"\n'
        f"schema_version = {rng.randint(1, 5)}\n"
        f'bind = "127.0.0.1:{port}"\n'
        f"segment_size_mib = {seg}\n"
        f"retention_days = {ret}\n"
        f"rate_limit_qps = {qps}\n"
        f"memory_ceiling_mib = {mem}\n"
        f"checksum = \"{hashlib.sha256(f'{sub}:{idx}:{port}'.encode()).hexdigest()[:16]}\"\n\n"
    )


def _section_builder(workload: str) -> Callable[[int, random.Random], str]:
    if workload == "prose":
        return _prose_section
    if workload == "code":
        return _code_section
    if workload == "copy":
        return _copy_section
    raise ValueError(f"unknown workload: {workload!r}; expected one of {WORKLOADS}")


def iter_sections(workload: str, count: int) -> list[str]:
    """Generate `count` deterministic, unique filler sections for `workload`."""
    builder = _section_builder(workload)
    rng = random.Random(SEEDS[workload])
    return [builder(i, rng) for i in range(count)]


def _validate_target(workload: str, target_tokens: int) -> None:
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload: {workload!r}; expected one of {WORKLOADS}")
    if target_tokens < MIN_TARGET_TOKENS:
        raise ValueError(f"target_tokens must be >= {MIN_TARGET_TOKENS}, got {target_tokens}")


def wrap_chat_text(user_text: str, chat_format: str) -> str:
    """Wrap raw user text in a non-thinking chat turn for the target family."""
    if chat_format == "none":
        return user_text
    if chat_format == "qwen4":
        return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    if chat_format == "flashnext":
        return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    raise ValueError(f"unknown chat_format: {chat_format!r}; expected one of {CHAT_FORMATS}")


def _assemble_text(workload: str, sections: list[str]) -> str:
    header = HEADERS[workload]
    task = TASKS[workload]
    if workload != "copy":
        return header + "".join(sections) + task
    mid = len(sections) // 2
    before = "".join(sections[:mid])
    after = "".join(sections[mid:])
    return header + before + TARGET_SPEC_BLOCK + "\n\n" + after + task


def build_prompt_text(workload: str, target_tokens: int) -> str:
    """Build deterministic prompt text targeting roughly `target_tokens` tokens (stdlib only)."""
    _validate_target(workload, target_tokens)
    target_chars = int(target_tokens * CHARS_PER_TOKEN[workload])
    fixed_chars = len(HEADERS[workload]) + len(TASKS[workload]) + (len(TARGET_SPEC_BLOCK) + 2 if workload == "copy" else 0)
    need_chars = max(0, target_chars - fixed_chars)

    builder = _section_builder(workload)
    rng = random.Random(SEEDS[workload])
    sample = [builder(i, rng) for i in range(16)]
    avg_chars = sum(len(s) for s in sample) / len(sample)
    est_count = max(2, int(round(need_chars / avg_chars)))

    sections = iter_sections(workload, est_count)
    return _assemble_text(workload, sections)


def _encode_chat_wrapper_ids(
    chat_format: str,
    encode_special: Callable[[str], list[int]] | None,
) -> tuple[list[int], list[int]]:
    if chat_format == "none":
        return [], []
    if encode_special is None:
        raise ValueError("encode_special is required when chat_format != 'none'")
    prefix = "<|im_start|>user\n"
    suffix = (
        "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        if chat_format == "qwen4"
        else "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return encode_special(prefix), encode_special(suffix)


def _trim_filler_ids(
    before_ids: list[int],
    middle_ids: list[int],
    after_ids: list[int],
    filler_budget: int,
) -> list[int]:
    """Keep `middle_ids` intact and trim `before_ids` / `after_ids` symmetrically to `filler_budget`."""
    if not middle_ids:
        return (before_ids + after_ids)[:filler_budget]
    half_before = min(len(before_ids), filler_budget // 2)
    half_after = min(len(after_ids), filler_budget - half_before)
    if half_before + half_after < filler_budget:
        extra = filler_budget - (half_before + half_after)
        half_before = min(len(before_ids), half_before + extra)
        half_after = min(len(after_ids), filler_budget - half_before)
    return before_ids[:half_before] + middle_ids + after_ids[:half_after]


def build_prompt_ids(
    workload: str,
    target_tokens: int,
    encode_text: Callable[[str], list[int]],
    chat_format: str = "none",
    encode_special: Callable[[str], list[int]] | None = None,
) -> tuple[list[int], dict[str, object]]:
    """Build exact-length token IDs for `workload` while preserving header, mid target block, and task."""
    _validate_target(workload, target_tokens)
    wrap_pre, wrap_suf = _encode_chat_wrapper_ids(chat_format, encode_special)
    head_ids = encode_text(HEADERS[workload])
    task_ids = encode_text(TASKS[workload])
    mid_ids = encode_text(TARGET_SPEC_BLOCK + "\n\n") if workload == "copy" else []

    fixed_len = len(wrap_pre) + len(head_ids) + len(mid_ids) + len(task_ids) + len(wrap_suf)
    filler_budget = target_tokens - fixed_len
    if filler_budget < 0:
        raise ValueError(f"target_tokens={target_tokens} smaller than fixed overhead {fixed_len}")

    # Measure tokens per section on a 32-section calibration slice, then over-generate by 15% and trim cleanly.
    sample = iter_sections(workload, 32)
    sample_tokens = max(1, len(encode_text("".join(sample))))
    toks_per_sec = sample_tokens / len(sample)
    need_secs = max(4, int((filler_budget / toks_per_sec) * 1.15) + 8)
    if need_secs % 2 == 1:
        need_secs += 1

    while True:
        sections = iter_sections(workload, need_secs)
        half = len(sections) // 2
        before_ids = encode_text("".join(sections[:half]))
        after_ids = encode_text("".join(sections[half:]))
        if len(before_ids) + len(after_ids) >= filler_budget:
            break
        need_secs = int(need_secs * 1.35) + 8
        if need_secs % 2 == 1:
            need_secs += 1

    filler_ids = _trim_filler_ids(before_ids, mid_ids, after_ids, filler_budget)
    full_ids = wrap_pre + head_ids + filler_ids + task_ids + wrap_suf
    assert len(full_ids) == target_tokens, f"expected {target_tokens} tokens, got {len(full_ids)}"

    ids_csv = ",".join(str(x) for x in full_ids)
    meta: dict[str, object] = {
        "workload": workload,
        "chat_format": chat_format,
        "prompt_tokens": len(full_ids),
        "ids_sha256": hashlib.sha256(ids_csv.encode("ascii")).hexdigest(),
    }
    if workload == "copy":
        target_start = len(wrap_pre) + len(head_ids) + (len(filler_ids) - len(mid_ids)) // 2
        meta["target_block_approx_offset_tokens"] = target_start
    return full_ids, meta


def load_checkpoint_encoders(
    checkpoint: str | Path,
) -> tuple[str, Callable[[str], list[int]], Callable[[str], list[int]]]:
    """Load Crucible's ModelTokenizer and return (chat_format, encode_plain, encode_special)."""
    repo = Path(__file__).resolve().parents[1]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from server.tokenization import ModelTokenizer  # noqa: E402

    mt = ModelTokenizer(Path(checkpoint))
    if mt.qwen4:
        qtok = mt.qwen4_tokenizer

        def encode_plain(text: str) -> list[int]:
            return qtok.tokenize_segment(text, allow_special=False)

        def encode_special(text: str) -> list[int]:
            return qtok.tokenize_segment(text, allow_special=True)

        return "qwen4", encode_plain, encode_special

    tok = mt.tokenizer
    specials = {
        s: tok.token_to_id(s)
        for s in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
        if tok.token_to_id(s) is not None
    }

    def encode_plain_fn(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False).ids)

    def encode_special_fn(text: str) -> list[int]:
        return _encode_control_sequence(text, specials, encode_plain_fn)

    return "flashnext", encode_plain_fn, encode_special_fn


def _encode_control_sequence(
    text: str,
    specials: dict[str, int],
    encode_plain: Callable[[str], list[int]],
) -> list[int]:
    """Encode short wrapper strings containing explicit control tokens."""
    out: list[int] = []
    pos = 0
    tags = sorted(specials.keys(), key=len, reverse=True)
    while pos < len(text):
        hit = None
        hit_idx = len(text)
        for tag in tags:
            idx = text.find(tag, pos)
            if idx != -1 and idx < hit_idx:
                hit_idx = idx
                hit = tag
        if hit is None:
            out.extend(encode_plain(text[pos:]))
            break
        if hit_idx > pos:
            out.extend(encode_plain(text[pos:hit_idx]))
        out.append(int(specials[hit]))
        pos = hit_idx + len(hit)
    return out


def resolve_target_tokens(tier: str | None, tokens: int | None, reserve: int) -> tuple[str, int]:
    if tokens is not None:
        return f"{tokens}t", tokens
    if tier is None:
        raise ValueError("either --tier or --tokens is required")
    key = tier.lower()
    if key not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {tuple(TIERS)}")
    return key, TIERS[key] - reserve


def _write_single(args: argparse.Namespace) -> int:
    tier_label, target_tokens = resolve_target_tokens(args.tier, args.tokens, args.reserve)
    if args.checkpoint:
        detected_fmt, enc_plain, enc_special = load_checkpoint_encoders(args.checkpoint)
        chat_fmt = detected_fmt if args.chat_format == "auto" else args.chat_format
        ids, meta = build_prompt_ids(args.workload, target_tokens, enc_plain, chat_fmt, enc_special)
        meta["tier"] = tier_label
        meta["reserve"] = args.reserve
        meta["target_tokens"] = target_tokens
        ids_csv = ",".join(str(x) for x in ids)
        if args.out_ids:
            Path(args.out_ids).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_ids).write_text(ids_csv + "\n", encoding="ascii")
        if args.manifest:
            Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
            Path(args.manifest).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"{args.workload} {tier_label}: {len(ids)} tokens (chat={chat_fmt}, sha256={meta['ids_sha256'][:12]})")
        return 0

    chat_fmt = "none" if args.chat_format == "auto" else args.chat_format
    text = wrap_chat_text(build_prompt_text(args.workload, target_tokens), chat_fmt)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    meta = {
        "workload": args.workload,
        "tier": tier_label,
        "target_tokens": target_tokens,
        "reserve": args.reserve,
        "chat_format": chat_fmt,
        "chars": len(text),
        "text_sha256": digest,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    if args.manifest:
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(args.manifest).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{args.workload} {tier_label}: {len(text)} chars (target={target_tokens} tok, sha256={digest[:12]})")
    return 0


def _write_suite(args: argparse.Namespace) -> int:
    suite_dir = Path(args.suite_dir)
    suite_dir.mkdir(parents=True, exist_ok=True)
    tiers = [t.strip().lower() for t in args.tiers.split(",") if t.strip()]
    workloads = [w.strip().lower() for w in args.workloads.split(",") if w.strip()]
    entries: list[dict[str, object]] = []

    if args.checkpoint:
        detected_fmt, enc_plain, enc_special = load_checkpoint_encoders(args.checkpoint)
        chat_fmt = detected_fmt if args.chat_format == "auto" else args.chat_format
        for tier in tiers:
            tier_label, target_tokens = resolve_target_tokens(tier, None, args.reserve)
            for wl in workloads:
                ids, meta = build_prompt_ids(wl, target_tokens, enc_plain, chat_fmt, enc_special)
                fname = f"{wl}_{tier_label}.ids"
                (suite_dir / fname).write_text(",".join(str(x) for x in ids) + "\n", encoding="ascii")
                meta["tier"] = tier_label
                meta["reserve"] = args.reserve
                meta["file"] = fname
                entries.append(meta)
                print(f"wrote {fname}: {len(ids)} tokens (sha256={meta['ids_sha256'][:12]})")
    else:
        chat_fmt = "none" if args.chat_format == "auto" else args.chat_format
        for tier in tiers:
            tier_label, target_tokens = resolve_target_tokens(tier, None, args.reserve)
            for wl in workloads:
                text = wrap_chat_text(build_prompt_text(wl, target_tokens), chat_fmt)
                fname = f"{wl}_{tier_label}.txt"
                (suite_dir / fname).write_text(text, encoding="utf-8")
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                entries.append({
                    "workload": wl,
                    "tier": tier_label,
                    "target_tokens": target_tokens,
                    "reserve": args.reserve,
                    "chat_format": chat_fmt,
                    "file": fname,
                    "chars": len(text),
                    "text_sha256": digest,
                })
                print(f"wrote {fname}: {len(text)} chars (sha256={digest[:12]})")

    manifest_path = suite_dir / "suite_manifest.json"
    manifest_path.write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {manifest_path} ({len(entries)} prompts)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate reproducible Crucible benchmark prompts.")
    ap.add_argument("--workload", choices=WORKLOADS, default="prose")
    ap.add_argument("--tier", choices=tuple(TIERS), default=None)
    ap.add_argument("--tokens", type=int, default=None, help="exact target token count (overrides --tier)")
    ap.add_argument("--reserve", type=int, default=512, help="tokens reserved for generation below tier ceiling")
    ap.add_argument("--chat-format", choices=("auto",) + CHAT_FORMATS, default="auto")
    ap.add_argument("--checkpoint", default=None, help="checkpoint dir for exact tokenization into --out-ids")
    ap.add_argument("--out", default=None, help="output text file")
    ap.add_argument("--out-ids", default=None, help="output comma-separated token IDs file")
    ap.add_argument("--manifest", default=None, help="output JSON metadata file")
    ap.add_argument("--suite-dir", default=None, help="generate a full grid of prompts into DIR")
    ap.add_argument("--tiers", default="4k,32k,128k,256k,512k,1m", help="comma-separated tiers for --suite-dir")
    ap.add_argument("--workloads", default="prose,code,copy", help="comma-separated workloads for --suite-dir")
    args = ap.parse_args(argv)
    if args.suite_dir:
        return _write_suite(args)
    return _write_single(args)


if __name__ == "__main__":
    sys.exit(main())
