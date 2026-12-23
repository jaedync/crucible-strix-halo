#!/usr/bin/env python3
"""Offline overthinking-expert discovery and router bias sidecar generator for NemoChonk.

Reads CRUCIBLE_ROUTE_DUMP (CRTD v1) binary traces, aligns thinking tokens with pluggable
overthinking vs productive segment classifiers, excludes super experts (arXiv 2507.23279),
and emits validated crucible.router_bias.1 safetensors sidecars:
  - candidate suppression bias sidecar (top-M overthinking experts with -alpha)
  - deterministic seeded random-expert control matched by layer and firing-rate bucket
  - optional zero-delta sidecar (--emit-zero) for bit-exactness verification

Pure Python standard library (zero required third-party dependencies).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
from typing import Callable, Iterable, Sequence

# Canonical NemoChonk geometry and format constants (must match router_bias.h / route_dump.h).
NUM_LAYERS = 28
NUM_EXPERTS = 512
MAX_ROUTE_K = 32
ROUTER_BIAS_FORMAT = "crucible.router_bias.1"
ROUTER_BIAS_FAMILY = "nemochonk"
ROUTER_BIAS_TENSOR = "router_bias_delta"
ROUTER_BIAS_FLOATS = NUM_LAYERS * NUM_EXPERTS
ROUTER_BIAS_PAYLOAD_BYTES = ROUTER_BIAS_FLOATS * 4
ROUTER_BIAS_MAX_BYTES = 256 * 1024
ROUTER_BIAS_MAX_HEADER_BYTES = 16384
ROUTER_BIAS_MAX_ABS = 1000.0

ROUTE_DUMP_MAGIC = b"CRTD"
ROUTE_DUMP_VERSION = 1
ROUTE_RECORD_MAGIC = 0x52434431

PASS_FLAG_PREFILL = 1 << 0
PASS_FLAG_EXACT = 1 << 1
PASS_FLAG_BATCHED = 1 << 2
PASS_FLAG_BIAS_LOADED = 1 << 3

ROW_FLAG_ROUTED = 1 << 0
ROW_FLAG_ALPHA_NORM = 1 << 1
ROW_FLAG_BIAS_APPLIED = 1 << 2
ROW_FLAG_THINKING = 1 << 3

FILE_HDR_STRUCT = struct.Struct("<4sIII")
REC_HDR_STRUCT = struct.Struct("<IHHII")
ROW_META_STRUCT = struct.Struct("<BBHi")

DOUBT_CUES = (
    "wait",
    "actually",
    "hold on",
    "let me double check",
    "let me re-check",
    "let me recheck",
    "let me check again",
    "let me verify again",
    "hmm",
    "alternatively",
    "on second thought",
    "wait a second",
    "double-check",
)
DOUBT_RE = re.compile(
    r"(?:^|[\s\.\!\?\n,;:])(" + "|".join(re.escape(c) for c in DOUBT_CUES) + r")(?=$|[\s\.\!\?\n,;:])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RowMeta:
    top_k: int
    flags: int
    slot_id: int
    token_id: int

    @property
    def routed(self) -> bool:
        return bool(self.flags & ROW_FLAG_ROUTED)

    @property
    def alpha_norm(self) -> bool:
        return bool(self.flags & ROW_FLAG_ALPHA_NORM)

    @property
    def bias_applied(self) -> bool:
        return bool(self.flags & ROW_FLAG_BIAS_APPLIED)

    @property
    def thinking(self) -> bool:
        return bool(self.flags & ROW_FLAG_THINKING)


@dataclass(frozen=True)
class RouteRecord:
    moe_layer: int
    pass_flags: int
    rows: tuple[RowMeta, ...]
    expert_ids: tuple[tuple[int, ...], ...]

    @property
    def prefill(self) -> bool:
        return bool(self.pass_flags & PASS_FLAG_PREFILL)

    @property
    def exact(self) -> bool:
        return bool(self.pass_flags & PASS_FLAG_EXACT)

    @property
    def batched(self) -> bool:
        return bool(self.pass_flags & PASS_FLAG_BATCHED)


@dataclass(frozen=True)
class TokenRoute:
    index: int
    token_id: int
    slot_id: int
    thinking: bool
    prefill: bool
    layers: tuple[tuple[int, ...], ...]  # length NUM_LAYERS
    text: str = ""
    session_id: int = 0


SegmentClassifier = Callable[[Sequence[TokenRoute]], list[str]]


# ---- CRTD v1 dump reader / writer ----

def read_route_dump(path: str | Path) -> list[RouteRecord]:
    """Reads and validates all records from a CRTD v1 binary route dump."""
    data = Path(path).read_bytes()
    if len(data) < FILE_HDR_STRUCT.size:
        raise ValueError(f"{path}: file too short for CRTD header")
    magic, version, num_layers, num_experts = FILE_HDR_STRUCT.unpack_from(data, 0)
    if magic != ROUTE_DUMP_MAGIC or version != ROUTE_DUMP_VERSION:
        raise ValueError(f"{path}: invalid CRTD magic/version ({magic!r}, v{version})")
    if num_layers != NUM_LAYERS or num_experts != NUM_EXPERTS:
        raise ValueError(f"{path}: geometry mismatch ({num_layers}x{num_experts}, expected {NUM_LAYERS}x{NUM_EXPERTS})")

    records: list[RouteRecord] = []
    pos = FILE_HDR_STRUCT.size
    n = len(data)
    while pos < n:
        if pos + REC_HDR_STRUCT.size > n:
            raise ValueError(f"{path}: truncated record header at offset {pos}")
        rec_magic, layer, nrows, pass_flags, total_slots = REC_HDR_STRUCT.unpack_from(data, pos)
        pos += REC_HDR_STRUCT.size
        if rec_magic != ROUTE_RECORD_MAGIC:
            raise ValueError(f"{path}: bad record magic 0x{rec_magic:08x} at offset {pos - REC_HDR_STRUCT.size}")
        if layer >= NUM_LAYERS or nrows == 0:
            raise ValueError(f"{path}: invalid layer={layer} or rows={nrows}")
        meta_bytes = nrows * ROW_META_STRUCT.size
        if pos + meta_bytes > n:
            raise ValueError(f"{path}: truncated row metadata at offset {pos}")
        rows: list[RowMeta] = []
        expected_slots = 0
        for _ in range(nrows):
            top_k, flags, slot_id, tok_id = ROW_META_STRUCT.unpack_from(data, pos)
            pos += ROW_META_STRUCT.size
            if top_k < 1 or top_k > MAX_ROUTE_K:
                raise ValueError(f"{path}: invalid top_k={top_k}")
            rows.append(RowMeta(top_k=top_k, flags=flags, slot_id=slot_id, token_id=tok_id))
            expected_slots += top_k
        if expected_slots != total_slots:
            raise ValueError(f"{path}: total_slots mismatch ({total_slots} != {expected_slots})")
        ids_bytes = total_slots * 4
        if pos + ids_bytes > n:
            raise ValueError(f"{path}: truncated expert IDs at offset {pos}")
        flat_ids = struct.unpack_from(f"<{total_slots}i", data, pos)
        pos += ids_bytes
        per_row: list[tuple[int, ...]] = []
        off = 0
        for rm in rows:
            chunk = flat_ids[off:off + rm.top_k]
            for eid in chunk:
                if eid < 0 or eid >= NUM_EXPERTS:
                    raise ValueError(f"{path}: expert ID {eid} out of [0, {NUM_EXPERTS})")
            per_row.append(tuple(chunk))
            off += rm.top_k
        records.append(RouteRecord(moe_layer=layer, pass_flags=pass_flags, rows=tuple(rows), expert_ids=tuple(per_row)))
    return records


def write_route_dump(path: str | Path, records: Sequence[RouteRecord]) -> None:
    """Writes a validated CRTD v1 binary route dump (primarily for testing and synthesis)."""
    chunks = [FILE_HDR_STRUCT.pack(ROUTE_DUMP_MAGIC, ROUTE_DUMP_VERSION, NUM_LAYERS, NUM_EXPERTS)]
    for rec in records:
        if not (0 <= rec.moe_layer < NUM_LAYERS):
            raise ValueError(f"invalid moe_layer {rec.moe_layer}")
        if len(rec.rows) != len(rec.expert_ids) or not rec.rows:
            raise ValueError("record rows and expert_ids must be non-empty and equal length")
        total_slots = sum(len(x) for x in rec.expert_ids)
        chunks.append(REC_HDR_STRUCT.pack(ROUTE_RECORD_MAGIC, rec.moe_layer, len(rec.rows), rec.pass_flags, total_slots))
        for rm, ids in zip(rec.rows, rec.expert_ids):
            if rm.top_k != len(ids):
                raise ValueError("row meta top_k does not match expert_ids length")
            chunks.append(ROW_META_STRUCT.pack(rm.top_k, rm.flags, rm.slot_id, rm.token_id))
        flat = [eid for ids in rec.expert_ids for eid in ids]
        chunks.append(struct.pack(f"<{total_slots}i", *flat))
    Path(path).write_bytes(b"".join(chunks))


def reconstruct_tokens(
    records: Sequence[RouteRecord],
    *,
    thinking_only: bool = True,
    exclude_prefill: bool = True,
    token_texts: Sequence[str] | None = None,
) -> list[TokenRoute]:
    """Groups per-layer records (0..27) of each forward pass into aligned TokenRoute items.

    Keeps separate pending assembly state for prefill vs decode passes so layer-interleaved
    prefill (RunLayerPause) never desynchronizes subsequent decode passes, and tracks
    per-slot session turns across prefill reuse and thinking/output boundaries.
    """
    out: list[TokenRoute] = []
    pending_by_kind: dict[bool, dict[int, RouteRecord]] = {False: {}, True: {}}
    slot_turn: dict[int, int] = defaultdict(int)
    slot_saw_decode: dict[int, bool] = defaultdict(bool)
    slot_saw_non_thinking: dict[int, bool] = defaultdict(bool)
    token_idx = 0

    def flush_pass(pending: dict[int, RouteRecord]) -> None:
        nonlocal token_idx
        try:
            if len(pending) != NUM_LAYERS:
                return
            r0 = pending[0]
            nrows = len(r0.rows)
            for l in range(1, NUM_LAYERS):
                if len(pending[l].rows) != nrows:
                    return
            is_prefill = r0.prefill
            for row_i in range(nrows):
                meta = r0.rows[row_i]
                sid = meta.slot_id
                if is_prefill:
                    if slot_saw_decode[sid]:
                        slot_turn[sid] += 1
                        slot_saw_decode[sid] = False
                        slot_saw_non_thinking[sid] = False
                else:
                    if meta.thinking and slot_saw_non_thinking[sid]:
                        slot_turn[sid] += 1
                        slot_saw_non_thinking[sid] = False
                    slot_saw_decode[sid] = True
                    if not meta.thinking:
                        slot_saw_non_thinking[sid] = True
                if exclude_prefill and is_prefill:
                    continue
                if thinking_only and not meta.thinking:
                    continue
                layers = tuple(pending[l].expert_ids[row_i] for l in range(NUM_LAYERS))
                txt = token_texts[token_idx] if token_texts is not None and token_idx < len(token_texts) else ""
                out.append(
                    TokenRoute(
                        index=token_idx,
                        token_id=meta.token_id,
                        slot_id=sid,
                        thinking=meta.thinking,
                        prefill=is_prefill,
                        layers=layers,
                        text=txt,
                        session_id=slot_turn[sid],
                    )
                )
                token_idx += 1
        finally:
            pending.clear()

    for rec in records:
        pending = pending_by_kind[rec.prefill]
        if rec.moe_layer == 0 or rec.moe_layer in pending:
            pending.clear()
        pending[rec.moe_layer] = rec
        if rec.moe_layer == NUM_LAYERS - 1:
            flush_pass(pending)
    return out


# ---- Pluggable segment classifiers ----

def classify_from_labels(
    tokens: Sequence[TokenRoute],
    label_spec: Sequence[str] | Sequence[dict],
) -> list[str]:
    """Assigns labels from either a per-token list or span list [{start, end, label}]."""
    n = len(tokens)
    if not label_spec:
        return ["productive"] * n
    if isinstance(label_spec[0], str):
        if len(label_spec) < n:
            raise ValueError(f"label list has {len(label_spec)} entries for {n} tokens")
        out = [str(label_spec[i]) for i in range(n)]
    else:
        out = ["productive"] * n
        for span in label_spec:
            start = max(0, int(span["start"]))
            end = min(n, int(span["end"]))
            lbl = str(span["label"])
            if lbl not in ("overthinking", "productive", "ignore"):
                raise ValueError(f"unknown segment label: {lbl}")
            for i in range(start, end):
                out[i] = lbl
    for lbl in out:
        if lbl not in ("overthinking", "productive", "ignore"):
            raise ValueError(f"unknown segment label: {lbl}")
    return out


def _group_by_stream(tokens: Sequence[TokenRoute]) -> list[list[int]]:
    """Groups token indices by independent (slot_id, session_id) stream in chronological order."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, tok in enumerate(tokens):
        groups.setdefault((tok.slot_id, tok.session_id), []).append(i)
    return list(groups.values())


def classify_heuristic(
    tokens: Sequence[TokenRoute],
    *,
    ngram_size: int = 4,
    repeat_window: int = 64,
    cue_radius: int = 8,
    tail_fallback_fraction: float = 0.35,
) -> list[str]:
    """Labels doubt/restart cue windows and repeated token n-gram loops per (slot_id, session_id)."""
    n = len(tokens)
    if n == 0:
        return []
    labels = ["productive"] * n
    streams = _group_by_stream(tokens)

    for idxs in streams:
        stream_toks = [tokens[i] for i in idxs]
        m = len(stream_toks)
        # 1. Text-based doubt/restart cue windows when decoded token text is available.
        if any(t.text for t in stream_toks):
            joined_chunks: list[str] = []
            char_to_local: list[int] = []
            for local_idx, tok in enumerate(stream_toks):
                piece = tok.text
                joined_chunks.append(piece)
                char_to_local.extend([local_idx] * len(piece))
            full_text = "".join(joined_chunks)
            for match in DOUBT_RE.finditer(full_text):
                if match.start() < len(char_to_local):
                    center = char_to_local[match.start()]
                    lo = max(0, center - 1)
                    hi = min(m, center + cue_radius)
                    for local_i in range(lo, hi):
                        labels[idxs[local_i]] = "overthinking"

        # 2. Token-ID n-gram repetition detection (works without tokenizer text).
        if ngram_size >= 2 and m >= ngram_size * 2:
            seen_at: dict[tuple[int, ...], int] = {}
            ids = [t.token_id for t in stream_toks]
            for local_i in range(0, m - ngram_size + 1):
                if ids[local_i] < 0:
                    continue
                gram = tuple(ids[local_i:local_i + ngram_size])
                prev = seen_at.get(gram)
                if prev is not None and (local_i - prev) <= repeat_window:
                    for local_j in range(local_i, min(m, local_i + ngram_size)):
                        labels[idxs[local_j]] = "overthinking"
                seen_at[gram] = local_i

    # 3. Tail fallback only if neither cues nor n-gram repeats triggered on any stream.
    if "overthinking" not in labels and tail_fallback_fraction > 0.0:
        for idxs in streams:
            m = len(idxs)
            if m >= 2:
                split = max(1, int(round(m * (1.0 - tail_fallback_fraction))))
                for local_i in range(split, m):
                    labels[idxs[local_i]] = "overthinking"

    return labels


def classify_position_tail(tokens: Sequence[TokenRoute], *, tail_fraction: float = 0.35) -> list[str]:
    """Simple baseline classifier: final fraction of each (slot_id, session_id) stream is overthinking."""
    n = len(tokens)
    if n == 0:
        return []
    labels = ["productive"] * n
    for idxs in _group_by_stream(tokens):
        m = len(idxs)
        if m < 2:
            continue
        split = max(1, min(m - 1, int(round(m * (1.0 - tail_fraction)))))
        for local_i in range(split, m):
            labels[idxs[local_i]] = "overthinking"
    return labels


CLASSIFIERS: dict[str, SegmentClassifier] = {
    "heuristic": classify_heuristic,
    "position": classify_position_tail,
}


# ---- Expert statistics, super-expert exclusion, and matched random control ----

@dataclass(frozen=True)
class ExpertStat:
    layer: int
    expert: int
    total_fires: int
    over_fires: int
    prod_fires: int
    total_rate: float
    over_rate: float
    prod_rate: float
    score: float
    super_expert: bool
    super_reason: str = ""


@dataclass(frozen=True)
class FitResult:
    selected: list[ExpertStat]
    control: list[ExpertStat]
    excluded_super: list[ExpertStat]
    stats: list[list[ExpertStat]]
    over_tokens: int
    prod_tokens: int
    total_tokens: int
    candidate_delta: list[float]
    control_delta: list[float]


def load_super_expert_blocklist(path: str | Path | None, norm_threshold: float | None = None) -> set[tuple[int, int]]:
    """Loads optional external super-expert blocklist or norm profile JSON.

    Accepts either:
      - {"blocked": [[layer, expert], ...]}
      - {"norms": [[f0, ..., f511], ...]} (28x512 max activation norms; blocked if >= norm_threshold)
      - plain list [[layer, expert], ...]
    """
    blocked: set[tuple[int, int]] = set()
    if path is None:
        return blocked
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, list):
        for pair in obj:
            blocked.add((int(pair[0]), int(pair[1])))
        return blocked
    if isinstance(obj, dict):
        for pair in obj.get("blocked", []):
            blocked.add((int(pair[0]), int(pair[1])))
        norms = obj.get("norms")
        if norms is not None:
            if norm_threshold is None:
                raise ValueError("norm_threshold is required when super-expert JSON supplies 'norms'")
            for l, row in enumerate(norms):
                for e, val in enumerate(row):
                    if float(val) >= norm_threshold:
                        blocked.add((l, e))
    return blocked


def compute_expert_stats(
    tokens: Sequence[TokenRoute],
    labels: Sequence[str],
    *,
    metric: str = "diff",
    max_firing_rate: float = 0.50,
    max_productive_rate: float = 0.40,
    min_over_fires: int = 1,
    super_blocklist: set[tuple[int, int]] | None = None,
    smoothing_eps: float = 1e-4,
) -> tuple[list[list[ExpertStat]], int, int, int]:
    """Computes per-layer, per-expert firing rates, enrichment scores, and super-expert flags."""
    if len(tokens) != len(labels):
        raise ValueError("tokens and labels length mismatch")
    if metric not in ("diff", "log_ratio", "lift"):
        raise ValueError(f"unsupported metric: {metric}")
    blocklist = super_blocklist or set()

    total_counts = [[0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    over_counts = [[0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    prod_counts = [[0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    over_tokens = 0
    prod_tokens = 0
    total_tokens = 0

    for tok, lbl in zip(tokens, labels):
        if lbl == "ignore":
            continue
        total_tokens += 1
        is_over = lbl == "overthinking"
        is_prod = lbl == "productive"
        if is_over:
            over_tokens += 1
        elif is_prod:
            prod_tokens += 1
        for l in range(NUM_LAYERS):
            # Deduplicate within a row defensively.
            for eid in set(tok.layers[l]):
                total_counts[l][eid] += 1
                if is_over:
                    over_counts[l][eid] += 1
                elif is_prod:
                    prod_counts[l][eid] += 1

    if over_tokens == 0 or prod_tokens == 0:
        raise ValueError(f"need both overthinking and productive tokens (got over={over_tokens}, prod={prod_tokens})")

    stats: list[list[ExpertStat]] = []
    for l in range(NUM_LAYERS):
        row: list[ExpertStat] = []
        for e in range(NUM_EXPERTS):
            tf = total_counts[l][e]
            of = over_counts[l][e]
            pf = prod_counts[l][e]
            tr = tf / total_tokens
            or_ = of / over_tokens
            pr = pf / prod_tokens

            reasons: list[str] = []
            if (l, e) in blocklist:
                reasons.append("norm_or_blocklist")
            if tr >= max_firing_rate:
                reasons.append(f"total_rate>={max_firing_rate:.3f}")
            if pr >= max_productive_rate:
                reasons.append(f"prod_rate>={max_productive_rate:.3f}")
            is_super = bool(reasons)

            if of < min_over_fires:
                score = -math.inf
            elif metric == "diff":
                score = or_ - pr
            elif metric == "log_ratio":
                score = math.log((or_ + smoothing_eps) / (pr + smoothing_eps))
            else:
                denom = math.sqrt(tr * (1.0 - tr) + smoothing_eps)
                score = (or_ - pr) / denom

            row.append(
                ExpertStat(
                    layer=l,
                    expert=e,
                    total_fires=tf,
                    over_fires=of,
                    prod_fires=pf,
                    total_rate=tr,
                    over_rate=or_,
                    prod_rate=pr,
                    score=score,
                    super_expert=is_super,
                    super_reason=",".join(reasons),
                )
            )
        stats.append(row)
    return stats, over_tokens, prod_tokens, total_tokens


def _rate_bucket(rate: float, sorted_rates: Sequence[float], num_buckets: int) -> int:
    if num_buckets <= 1 or not sorted_rates:
        return 0
    # Find rank position in sorted_rates using bisect-like scan (512 items -> tiny).
    lo, hi = 0, len(sorted_rates)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_rates[mid] < rate:
            lo = mid + 1
        else:
            hi = mid
    return min(num_buckets - 1, (lo * num_buckets) // len(sorted_rates))


def select_matched_random_control(
    stats: Sequence[Sequence[ExpertStat]],
    selected: Sequence[ExpertStat],
    *,
    seed: int = 42,
    num_buckets: int = 10,
) -> list[ExpertStat]:
    """Samples a deterministic random control matched by layer and firing-rate bucket.

    Never selects any super expert and prefers experts disjoint from `selected` in the same
    layer and firing-rate bucket (expanding to nearest bucket in the same layer if needed).
    """
    if num_buckets < 1:
        raise ValueError(f"num_buckets must be >= 1, got {num_buckets}")
    rng = random.Random(seed)
    by_layer: dict[int, list[ExpertStat]] = defaultdict(list)
    for s in selected:
        by_layer[s.layer].append(s)

    control: list[ExpertStat] = []
    for layer in sorted(by_layer):
        chosen_set = {s.expert for s in by_layer[layer]}
        eligible = [st for st in stats[layer] if not st.super_expert and st.expert not in chosen_set]
        if len(eligible) < len(by_layer[layer]):
            raise ValueError(
                f"layer {layer}: not enough non-super experts ({len(eligible)}) for disjoint random control "
                f"of size {len(by_layer[layer])}"
            )
        all_rates = sorted(st.total_rate for st in stats[layer] if not st.super_expert)
        buckets: dict[int, list[ExpertStat]] = defaultdict(list)
        for st in eligible:
            b = _rate_bucket(st.total_rate, all_rates, num_buckets)
            buckets[b].append(st)
        for b in buckets:
            buckets[b].sort(key=lambda x: x.expert)
            rng.shuffle(buckets[b])

        for target in sorted(by_layer[layer], key=lambda x: (x.expert)):
            tb = _rate_bucket(target.total_rate, all_rates, num_buckets)
            picked: ExpertStat | None = None
            for dist in range(num_buckets):
                for cand_b in (tb - dist, tb + dist) if dist > 0 else (tb,):
                    if 0 <= cand_b < num_buckets and buckets[cand_b]:
                        picked = buckets[cand_b].pop()
                        break
                if picked is not None:
                    break
            if picked is None:
                raise RuntimeError(f"layer {layer}: failed to match control expert")
            control.append(picked)

    control.sort(key=lambda x: (x.layer, x.expert))
    return control


def fit_router_bias(
    tokens: Sequence[TokenRoute],
    labels: Sequence[str],
    *,
    top_m: int = 128,
    alpha: float = 0.5,
    metric: str = "diff",
    max_firing_rate: float = 0.50,
    max_productive_rate: float = 0.40,
    min_over_fires: int = 1,
    min_score: float = 0.0,
    seed: int = 42,
    rate_buckets: int = 10,
    super_blocklist: set[tuple[int, int]] | None = None,
) -> FitResult:
    """Fits candidate overthinking suppression biases and a matched random control."""
    if top_m < 0 or top_m > ROUTER_BIAS_FLOATS:
        raise ValueError(f"top_m must be in [0, {ROUTER_BIAS_FLOATS}]")
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > ROUTER_BIAS_MAX_ABS:
        raise ValueError(f"alpha must be finite and in [0, {ROUTER_BIAS_MAX_ABS}]")
    if rate_buckets < 1:
        raise ValueError(f"rate_buckets must be >= 1, got {rate_buckets}")

    stats, over_tokens, prod_tokens, total_tokens = compute_expert_stats(
        tokens,
        labels,
        metric=metric,
        max_firing_rate=max_firing_rate,
        max_productive_rate=max_productive_rate,
        min_over_fires=min_over_fires,
        super_blocklist=super_blocklist,
    )
    excluded_super = [st for layer_stats in stats for st in layer_stats if st.super_expert]
    candidates = [
        st
        for layer_stats in stats
        for st in layer_stats
        if not st.super_expert and math.isfinite(st.score) and st.score > min_score
    ]
    # Deterministic tie-breaking: highest enrichment score, then highest over_fires, then (layer, expert).
    candidates.sort(key=lambda s: (-s.score, -s.over_fires, s.layer, s.expert))
    selected = candidates[:top_m]
    control = select_matched_random_control(stats, selected, seed=seed, num_buckets=rate_buckets)

    cand_delta = [0.0] * ROUTER_BIAS_FLOATS
    ctrl_delta = [0.0] * ROUTER_BIAS_FLOATS
    bias_val = -float(alpha) if alpha > 0.0 else 0.0
    for s in selected:
        cand_delta[s.layer * NUM_EXPERTS + s.expert] = bias_val
    for s in control:
        ctrl_delta[s.layer * NUM_EXPERTS + s.expert] = bias_val

    return FitResult(
        selected=selected,
        control=control,
        excluded_super=excluded_super,
        stats=stats,
        over_tokens=over_tokens,
        prod_tokens=prod_tokens,
        total_tokens=total_tokens,
        candidate_delta=cand_delta,
        control_delta=ctrl_delta,
    )


# ---- crucible.router_bias.1 safetensors I/O & strict validation ----

def encode_router_bias_sidecar(delta: Sequence[float], metadata: dict[str, str] | None = None) -> bytes:
    """Serializes float32[28, 512] delta into a validated crucible.router_bias.1 safetensors blob."""
    if len(delta) != ROUTER_BIAS_FLOATS:
        raise ValueError(f"delta must have {ROUTER_BIAS_FLOATS} floats, got {len(delta)}")
    for i, v in enumerate(delta):
        if not math.isfinite(v) or abs(v) > ROUTER_BIAS_MAX_ABS:
            raise ValueError(f"invalid delta[{i}]={v}")
    meta = {"format": ROUTER_BIAS_FORMAT, "family": ROUTER_BIAS_FAMILY}
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = str(v)
    meta["format"] = ROUTER_BIAS_FORMAT
    meta["family"] = ROUTER_BIAS_FAMILY
    header_obj = {
        "__metadata__": meta,
        ROUTER_BIAS_TENSOR: {
            "dtype": "F32",
            "shape": [NUM_LAYERS, NUM_EXPERTS],
            "data_offsets": [0, ROUTER_BIAS_PAYLOAD_BYTES],
        },
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(header_bytes) > ROUTER_BIAS_MAX_HEADER_BYTES:
        raise ValueError("safetensors header exceeds maximum allowed size")
    payload = struct.pack(f"<{ROUTER_BIAS_FLOATS}f", *(float(v) for v in delta))
    return struct.pack("<Q", len(header_bytes)) + header_bytes + payload


def write_router_bias_sidecar(path: str | Path, delta: Sequence[float], metadata: dict[str, str] | None = None) -> str:
    """Writes a crucible.router_bias.1 sidecar and returns its SHA-256 hex digest."""
    blob = encode_router_bias_sidecar(delta, metadata)
    Path(path).write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def validate_router_bias_sidecar(path: str | Path) -> dict:
    """Strictly validates a crucible.router_bias.1 file (mirrors C++ ParseNemoRouterBias)."""
    p = Path(path)
    st_info = p.stat()
    if st_info.st_size > ROUTER_BIAS_MAX_BYTES:
        raise ValueError(f"{path}: file exceeds {ROUTER_BIAS_MAX_BYTES} bytes")
    raw = p.read_bytes()
    if len(raw) > ROUTER_BIAS_MAX_BYTES:
        raise ValueError(f"{path}: file exceeds {ROUTER_BIAS_MAX_BYTES} bytes")
    if len(raw) < 8:
        raise ValueError(f"{path}: file shorter than 8 bytes")
    (hlen,) = struct.unpack_from("<Q", raw, 0)
    if hlen < 2 or hlen > ROUTER_BIAS_MAX_HEADER_BYTES or hlen > len(raw) - 8:
        raise ValueError(f"{path}: invalid safetensors header length {hlen}")
    payload = raw[8 + hlen:]
    if len(payload) != ROUTER_BIAS_PAYLOAD_BYTES:
        raise ValueError(f"{path}: payload size {len(payload)} != {ROUTER_BIAS_PAYLOAD_BYTES}")
    hdr = json.loads(raw[8:8 + hlen].decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"{path}: header is not a JSON object")
    meta = hdr.get("__metadata__")
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: __metadata__ must be a JSON object")
    fmt = meta.get("format")
    if not isinstance(fmt, str) or fmt != ROUTER_BIAS_FORMAT:
        raise ValueError(f"{path}: __metadata__.format must be {ROUTER_BIAS_FORMAT}")
    if "family" in meta:
        family = meta["family"]
        if not isinstance(family, str) or family != ROUTER_BIAS_FAMILY:
            raise ValueError(f"{path}: __metadata__.family={family!r} != {ROUTER_BIAS_FAMILY!r}")
    tensor_keys = [k for k in hdr if k != "__metadata__"]
    if tensor_keys != [ROUTER_BIAS_TENSOR]:
        raise ValueError(f"{path}: expected single tensor {ROUTER_BIAS_TENSOR!r}, got {tensor_keys!r}")
    t = hdr[ROUTER_BIAS_TENSOR]
    if (
        not isinstance(t, dict)
        or t.get("dtype") != "F32"
        or t.get("shape") != [NUM_LAYERS, NUM_EXPERTS]
        or t.get("data_offsets") != [0, ROUTER_BIAS_PAYLOAD_BYTES]
    ):
        raise ValueError(f"{path}: invalid tensor descriptor {t!r}")
    vals = struct.unpack(f"<{ROUTER_BIAS_FLOATS}f", payload)
    nonzero = 0
    min_v = math.inf
    max_v = -math.inf
    per_layer = [0] * NUM_LAYERS
    for i, v in enumerate(vals):
        if not math.isfinite(v):
            raise ValueError(f"{path}: non-finite value at index {i}")
        if abs(v) > ROUTER_BIAS_MAX_ABS:
            raise ValueError(f"{path}: value {v} exceeds limit at index {i}")
        if v < min_v:
            min_v = v
        if v > max_v:
            max_v = v
        if v != 0.0:
            nonzero += 1
            per_layer[i // NUM_EXPERTS] += 1
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "format": fmt,
        "family": meta.get("family", ""),
        "metadata": meta,
        "nonzero": nonzero,
        "min_delta": min_v,
        "max_delta": max_v,
        "per_layer_nonzero": per_layer,
        "values": vals,
    }


def _load_tekken_vocab(tekken_path: str | Path) -> dict[int, str]:
    """Decodes Mistral Tekken JSON vocab (base64 token_bytes) into {token_id: utf8_str}."""
    import base64

    obj = json.loads(Path(tekken_path).read_text(encoding="utf-8"))
    special = obj.get("special_tokens", [])
    n_special = len(special)
    vocab: dict[int, str] = {}
    for entry in special:
        vocab[int(entry["rank"])] = str(entry.get("token_str", ""))
    for entry in obj.get("vocab", []):
        tid = int(entry["rank"]) + n_special
        raw = base64.b64decode(entry["token_bytes"])
        vocab[tid] = raw.decode("utf-8", errors="replace")
    return vocab


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="*", help="CRUCIBLE_ROUTE_DUMP (CRTD v1) input files")
    ap.add_argument("--out", help="Output path for candidate crucible.router_bias.1 sidecar")
    ap.add_argument("--control-out", help="Output path for firing-rate-matched random control sidecar")
    ap.add_argument("--report-out", help="Optional JSON summary report path")
    ap.add_argument("--emit-zero", help="Write a validated all-zero crucible.router_bias.1 sidecar and exit")
    ap.add_argument("--verify", nargs="+", help="Validate one or more crucible.router_bias.1 sidecars and exit")
    ap.add_argument("--inspect", action="store_true", help="Inspect dump files and print summary stats")
    ap.add_argument("--classifier", choices=sorted(CLASSIFIERS), default="heuristic")
    ap.add_argument("--labels", help="JSON file with explicit per-token labels or [{start, end, label}] spans")
    ap.add_argument("--tokenizer", help="Optional tekken.json to decode token IDs for text cue classification")
    ap.add_argument("--include-non-thinking", action="store_true", help="Include rows without thinking_phase flag")
    ap.add_argument("--include-prefill", action="store_true", help="Include prefill passes")
    ap.add_argument("--top-m", type=int, default=128, help="Number of overthinking experts to suppress (default: 128)")
    ap.add_argument("--alpha", type=float, default=0.5, help="Suppression bias magnitude (writes -alpha; default: 0.5)")
    ap.add_argument("--metric", choices=("diff", "log_ratio", "lift"), default="diff")
    ap.add_argument("--max-firing-rate", type=float, default=0.50, help="Super-expert total firing-rate cutoff")
    ap.add_argument("--max-productive-rate", type=float, default=0.40, help="Super-expert productive-rate cutoff")
    ap.add_argument("--min-over-fires", type=int, default=1, help="Minimum overthinking fires to consider an expert")
    ap.add_argument("--min-score", type=float, default=0.0, help="Minimum enrichment score to select an expert")
    ap.add_argument("--super-experts", help="Optional JSON super-expert blocklist or norm profile")
    ap.add_argument("--norm-threshold", type=float, default=None, help="Activation norm threshold for --super-experts")
    ap.add_argument("--seed", type=int, default=42, help="Seed for matched random control generator")
    ap.add_argument("--rate-buckets", type=int, default=10, help="Firing-rate quantile buckets per layer")
    args = ap.parse_args(argv)
    if args.rate_buckets < 1:
        ap.error("--rate-buckets must be a positive integer (>= 1)")

    if args.emit_zero:
        sha = write_router_bias_sidecar(args.emit_zero, [0.0] * ROUTER_BIAS_FLOATS, {"kind": "zero"})
        info = validate_router_bias_sidecar(args.emit_zero)
        print(f"wrote zero sidecar: {args.emit_zero} ({info['bytes']} bytes, sha256={sha})")
        return 0

    if args.verify:
        for p in args.verify:
            info = validate_router_bias_sidecar(p)
            print(
                f"OK {info['path']}: {info['bytes']} B, format={info['format']}, "
                f"nonzero={info['nonzero']}/{ROUTER_BIAS_FLOATS}, "
                f"range=[{info['min_delta']:.4g}, {info['max_delta']:.4g}], sha256={info['sha256']}"
            )
        return 0

    if not args.dumps:
        ap.error("provide at least one CRTD dump file (or use --verify / --emit-zero)")

    all_records: list[RouteRecord] = []
    for dump_path in args.dumps:
        all_records.extend(read_route_dump(dump_path))

    tokens = reconstruct_tokens(
        all_records,
        thinking_only=not args.include_non_thinking,
        exclude_prefill=not args.include_prefill,
    )
    if args.tokenizer and tokens:
        vocab = _load_tekken_vocab(args.tokenizer)
        tokens = [
            TokenRoute(
                index=t.index,
                token_id=t.token_id,
                slot_id=t.slot_id,
                thinking=t.thinking,
                prefill=t.prefill,
                layers=t.layers,
                text=vocab.get(t.token_id, ""),
                session_id=t.session_id,
            )
            for t in tokens
        ]

    if args.inspect:
        layer_counts = Counter(r.moe_layer for r in all_records)
        top_ks = sorted({rm.top_k for r in all_records for rm in r.rows})
        print(
            json.dumps(
                {
                    "files": args.dumps,
                    "records": len(all_records),
                    "reconstructed_tokens": len(tokens),
                    "top_k_values": top_ks,
                    "layers_present": len(layer_counts),
                },
                indent=2,
            )
        )
        return 0

    if not args.out:
        ap.error("--out is required when fitting a sidecar")

    if args.labels:
        spec = json.loads(Path(args.labels).read_text(encoding="utf-8"))
        labels = classify_from_labels(tokens, spec)
    else:
        labels = CLASSIFIERS[args.classifier](tokens)

    blocklist = load_super_expert_blocklist(args.super_experts, args.norm_threshold)
    result = fit_router_bias(
        tokens,
        labels,
        top_m=args.top_m,
        alpha=args.alpha,
        metric=args.metric,
        max_firing_rate=args.max_firing_rate,
        max_productive_rate=args.max_productive_rate,
        min_over_fires=args.min_over_fires,
        min_score=args.min_score,
        seed=args.seed,
        rate_buckets=args.rate_buckets,
        super_blocklist=blocklist,
    )

    cand_sha = write_router_bias_sidecar(
        args.out,
        result.candidate_delta,
        {
            "kind": "candidate",
            "alpha": f"{args.alpha:.6g}",
            "metric": args.metric,
            "selected_count": str(len(result.selected)),
            "over_tokens": str(result.over_tokens),
            "prod_tokens": str(result.prod_tokens),
        },
    )
    validate_router_bias_sidecar(args.out)
    print(
        f"candidate sidecar: {args.out} (selected={len(result.selected)}, "
        f"excluded_super={len(result.excluded_super)}, alpha={args.alpha}, sha256={cand_sha})"
    )

    ctrl_sha = ""
    if args.control_out:
        ctrl_sha = write_router_bias_sidecar(
            args.control_out,
            result.control_delta,
            {
                "kind": "random_control",
                "alpha": f"{args.alpha:.6g}",
                "seed": str(args.seed),
                "rate_buckets": str(args.rate_buckets),
                "selected_count": str(len(result.control)),
                "matched_to_sha256": cand_sha,
            },
        )
        validate_router_bias_sidecar(args.control_out)
        print(
            f"control sidecar:   {args.control_out} (selected={len(result.control)}, "
            f"seed={args.seed}, sha256={ctrl_sha})"
        )

    if args.report_out:
        summary = {
            "total_tokens": result.total_tokens,
            "over_tokens": result.over_tokens,
            "prod_tokens": result.prod_tokens,
            "alpha": args.alpha,
            "metric": args.metric,
            "candidate_sha256": cand_sha,
            "control_sha256": ctrl_sha,
            "excluded_super_count": len(result.excluded_super),
            "excluded_super_sample": [
                {"layer": s.layer, "expert": s.expert, "total_rate": round(s.total_rate, 4), "reason": s.super_reason}
                for s in result.excluded_super[:32]
            ],
            "selected": [
                {
                    "layer": s.layer,
                    "expert": s.expert,
                    "score": round(s.score, 6),
                    "over_rate": round(s.over_rate, 4),
                    "prod_rate": round(s.prod_rate, 4),
                    "total_rate": round(s.total_rate, 4),
                }
                for s in result.selected
            ],
            "control": [
                {"layer": s.layer, "expert": s.expert, "total_rate": round(s.total_rate, 4)}
                for s in result.control
            ],
        }
        Path(args.report_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
