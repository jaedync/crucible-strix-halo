# SPDX-License-Identifier: Apache-2.0
"""Real producer freeze harness for Crucible Reference (Q10).

Orchestrates categorical corpus capture (6 categories x 3 regimes) with crash-safe
resumable layer-outer streaming, full-anchor extraction, compact public dataset
packaging, external reference.lock.json digest generation, verified or
UNVERIFIED_CALIBRATION provenance, upstream negative fault controls, dry-run
Hugging Face staging, and <= 60 MB/s throttled weight fetch planning.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from . import corpus_fixtures as fixtures
from . import qwen4, stream
from .checkpoint import DEFAULT_HOST_LIMIT_BYTES
from .fault_controls import FAULT_REASONS, run_upstream_fault_controls
from .schema import canonical, contained, digest, file_sha, parse, require, sha
from .staging import (
    DEFAULT_MIN_FREE_BYTES,
    MAX_DOWNLOAD_RATE_BYTES_PER_SEC,
    PUBLIC_COMPACT_FILES,
    UNVERIFIED,
    FetchItem,
    FetchPlan,
    fetch_source_weights,
    plan_weight_fetch,
    render_dataset_card,
    stage_hf_release,
    validate_dataset_id,
    validate_download_rate,
)

_DEFAULT_LIMITS = dict(mean=0.125, top1=0.85, top5=0.95, delta=0.006)
POLICY_DEFAULTS = dict(
    qwen4=dict(_DEFAULT_LIMITS, mean=0.160),
    nemochonk=dict(_DEFAULT_LIMITS, mean=0.080),
)
_ZERO_DIGEST = "0" * 64


def _jsonl_bytes(records: list[dict[str, Any]]) -> bytes:
    return b"".join(canonical(item) + b"\n" for item in records)


def load_encoded_corpus(
    corpus_dir: Path,
    family: str,
    vocab: int,
    *,
    strict_release: bool = True,
) -> tuple[list[dict[str, Any]], bytes, tuple[stream.Case, ...]]:
    """Read an encoded corpus directory and materialize stream.Case objects with verified RGB bytes."""
    root = Path(corpus_dir).resolve(strict=True)
    cases_path = contained(root, "cases.jsonl")
    ids_path = contained(root, "ids.u32")
    raw_cases = cases_path.read_bytes()
    raw_ids = ids_path.read_bytes()
    require(raw_cases.endswith(b"\n"), "cases.jsonl must end with a newline")
    records = [parse(line, strict=True) for line in raw_cases.splitlines()]
    require(bool(records), "empty encoded corpus")
    ids_arr = np.frombuffer(raw_ids, dtype="<u4")
    require(ids_arr.size > 0 and int(ids_arr.max()) < vocab, "token ID outside logical vocabulary")

    if strict_release:
        from tools.qualification import kld_inputs

        kld_inputs.read_cases(root, family, vocab)

    stream_cases: list[stream.Case] = []
    offset = 0
    for rec in records:
        require(rec["family"] == family, "corpus family mismatch")
        count = rec["ids_count"]
        prefix_len = rec["prefix_len"]
        require(rec["ids_offset"] == offset and count == prefix_len + 8, "unaligned encoded case")
        part = ids_arr[offset : offset + count]
        require(len(part) == count, "truncated ids.u32")
        offset += count
        spans = []
        for spec, (start, stop) in zip(rec["image_specs"], rec["expected_spans"], strict=True):
            pixels = fixtures.raster(spec["primitive"])
            require(sha(pixels) == spec["sha256"], "rasterized RGB digest differs from case spec")
            spans.append(stream.Span(int(start), int(stop), pixels))
        axes = None
        if rec["axes"] is not None:
            axes = tuple((int(a), int(b), int(c)) for a, b, c in rec["axes"])
        stream_cases.append(
            stream.Case(
                case_id=str(rec["case_id"]),
                ids=tuple(int(t) for t in part),
                prefix_len=int(prefix_len),
                images=tuple(spans),
                axes=axes,
            )
        )
    require(offset == len(ids_arr), "trailing token IDs in ids.u32")
    return records, raw_ids, tuple(stream_cases)


def summarize_regimes(
    native_logits: np.ndarray,
    categories: list[str] | tuple[str, ...],
    clusters: list[str] | tuple[str, ...],
    boundaries: tuple[stream.Route | None, ...],
    *,
    family: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute FP64 entropy, regime bitmask, and 6-category x 3-regime coverage counts."""
    from tools.qualification import kld_metrics as metrics

    n = len(native_logits)
    require(len(categories) == n and len(clusters) == n and len(boundaries) == n, "mismatched cohort lengths")
    entropy = np.empty(n, dtype=np.float64)
    for start in range(0, n, metrics.BLOCK):
        logp = metrics.log_softmax(native_logits[start : start + metrics.BLOCK])
        entropy[start : start + len(logp)] = -np.sum(np.exp(logp) * logp, axis=1)

    if family == "muse_glimmer":
        gaps = None
    else:
        require(all(b is not None for b in boundaries), "missing MoE routing boundary")
        gaps = np.array([float(b.gap) for b in boundaries], dtype=np.float64)

    flags = metrics.regimes(entropy, categories, gaps)
    bits = np.zeros(n, dtype=np.int64)
    for bit, name in enumerate(("syntax", "fork", "router")):
        if flags[name] is not None:
            bits |= flags[name].astype(np.int64) << bit

    cats_arr = np.asarray(categories)
    clusters_arr = np.asarray(clusters)
    summary: dict[str, Any] = {}
    for cat in dict.fromkeys(categories):
        cat_mask = cats_arr == cat
        entry: dict[str, Any] = dict(
            rows=int(cat_mask.sum()),
            clusters=len(set(clusters_arr[cat_mask].tolist())),
        )
        for name in ("syntax", "fork", "router"):
            mask = flags[name]
            if mask is None:
                entry[name] = None
            else:
                subset = cat_mask & mask
                entry[name] = dict(
                    rows=int(subset.sum()),
                    clusters=len(set(clusters_arr[subset].tolist())),
                )
        summary[str(cat)] = entry
    return entropy, bits, summary


def _verify_pair_alignment(base_positions: list[dict[str, Any]], pair: stream.Pair) -> None:
    expected = len(base_positions)
    require(len(pair.native.keys) == expected and pair.native.keys == pair.fp32.keys,
            "pair keys differ from corpus positions")
    require(pair.native.logits.shape == pair.fp32.logits.shape and len(pair.native.logits) == expected,
            "pair logits shape differs from corpus rows")
    require(len(pair.noise) == expected, "pair noise row count differs from corpus rows")
    for idx, (key, pos) in enumerate(zip(pair.native.keys, base_positions, strict=True)):
        actual_tuple = (key.case_id, key.visible, key.label, key.position_map_sha256)
        expected_tuple = (str(pos["case_id"]), pos["visible"], pos["label"], pos["position_map_sha256"])
        require(actual_tuple == expected_tuple, f"pair key alignment mismatch at row {idx}")
        measured = stream.compare(
            pair.native.logits[idx],
            pair.fp32.logits[idx],
            pair.native.routes[idx],
            pair.fp32.routes[idx],
        )
        recorded = pair.noise[idx]
        require(
            recorded.repeatable is True
            and recorded.native_top1 == measured.native_top1
            and recorded.fp32_top1 == measured.fp32_top1
            and recorded.top1_flip == measured.top1_flip
            and recorded.route_changes == measured.route_changes
            and abs(recorded.kl_native_fp32 - measured.kl_native_fp32) <= 1e-12
            and abs(recorded.kl_fp32_native - measured.kl_fp32_native) <= 1e-12
            and abs(recorded.max_error - measured.max_error) <= 1e-12,
            f"pair noise metrics mismatch at row {idx}",
        )


def build_positions_and_rows(
    case_records: list[dict[str, Any]],
    ids_bytes: bytes,
    pair: stream.Pair,
    family: str,
    *,
    require_full_anchors: bool = True,
) -> tuple[list[dict[str, Any]], tuple, dict[str, Any], np.ndarray]:
    """Build canonical positions.jsonl rows, KLDGT001 Row keys, regime summary, and anchors."""
    from tools.qualification import kld_inputs, kld_rows

    ids_arr = np.frombuffer(ids_bytes, dtype="<u4")
    categories: list[str] = []
    clusters: list[str] = []
    base_positions: list[dict[str, Any]] = []
    case_parts: list[tuple[dict[str, Any], np.ndarray]] = []
    for case in case_records:
        off, cnt = case["ids_offset"], case["ids_count"]
        part = ids_arr[off : off + cnt]
        case_parts.append((case, part))
        for step in range(8):
            base_positions.append(kld_inputs.position(case, part, step))
            categories.append(case["category"])
            clusters.append(case["cluster_id"])

    _verify_pair_alignment(base_positions, pair)
    # BF16 ties can give every row a zero minimum gap. Use the same FP32 boundary for selection and replay.
    boundaries = pair.fp32.boundaries
    entropy, bits, regime_summary = summarize_regimes(
        pair.native.logits, categories, clusters, boundaries, family=family
    )

    if require_full_anchors:
        anchors = kld_rows.anchor_ids(categories)
    else:
        groups = dict.fromkeys(categories)
        anchors = np.concatenate([
            np.flatnonzero(np.asarray(categories) == name)[: min(kld_rows.ANCHORS, sum(c == name for c in categories))]
            for name in groups
        ])
    anchor_set = set(int(i) for i in anchors.tolist())

    positions: list[dict[str, Any]] = []
    ordered_rows = []
    for idx, pos in enumerate(base_positions):
        boundary = boundaries[idx]
        if family == "muse_glimmer":
            route_fields = dict(route_gap=None, route_k=None, route_ids=None, route_visit=None)
        else:
            require(boundary is not None, f"missing route boundary at row {idx}")
            route_fields = dict(
                route_gap=float(boundary.gap),
                route_k=int(boundary.k),
                route_ids=[int(boundary.kth_id), int(boundary.next_id)],
                route_visit=int(boundary.visit),
            )
        rec = dict(
            pos,
            **route_fields,
            H_nats=float(entropy[idx]),
            regime_bits=int(bits[idx]),
            anchor=idx in anchor_set,
        )
        positions.append(rec)
        case, part = case_parts[idx // 8]
        ordered_rows.append(kld_inputs.row(case, part, rec))
    return positions, tuple(ordered_rows), regime_summary, anchors


def build_noise_records(pair: stream.Pair) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(pair.noise):
        require(row.repeatable is True, f"precision row {idx} lacks repeatability proof")
        records.append(
            dict(
                row_id=idx,
                native_top1=int(row.native_top1),
                fp32_top1=int(row.fp32_top1),
                top1_flip=bool(row.top1_flip),
                repeatable=True,
                route_changes=int(row.route_changes),
                kl_native_fp32=float(row.kl_native_fp32),
                kl_fp32_native=float(row.kl_fp32_native),
                max_error=float(row.max_error),
            )
        )
    return records


def build_exclusion_metadata(
    case_records: list[dict[str, Any]],
    ids_bytes: bytes,
    *,
    corpus_id: str,
    tokenizer_sha256: str,
    pack_sha256: str,
    calibration_index: Path | None = None,
    exclusion_signer=None,
) -> dict[str, Any]:
    """Generate signed exclusion receipt when evidence exists, else UNVERIFIED_CALIBRATION (D3)."""
    digest(corpus_id)
    digest(tokenizer_sha256)
    digest(pack_sha256)
    if calibration_index is None or exclusion_signer is None:
        return dict(
            schema=1,
            status=UNVERIFIED,
            corpus_id=corpus_id,
            tokenizer_sha256=tokenizer_sha256,
            pack_sha256=pack_sha256,
            calibration_sha256=None,
            reason="calibration inventory or exclusion signing key not supplied",
        )
    from . import exclude

    ids_arr = np.frombuffer(ids_bytes, dtype="<u4")
    records = []
    sources = []
    for case in case_records:
        part = ids_arr[case["ids_offset"] : case["ids_offset"] + case["ids_count"]]
        records.append(
            dict(
                ids=part.tolist(),
                images=[im["sha256"] for im in case["image_specs"]],
                text=" ".join(str(m["content"]) for m in case["messages"]) + " " + case["continuation"],
            )
        )
        sources.extend(exclude.source_texts(case))
    receipt = exclude.exclude(
        records,
        calibration_index,
        exclusion_signer,
        sources=sources,
        corpus_id=corpus_id,
        tokenizer_sha256=tokenizer_sha256,
        pack_sha256=pack_sha256,
    )
    if receipt.get("status") != "verified":
        return dict(
            schema=1,
            status=UNVERIFIED,
            corpus_id=corpus_id,
            tokenizer_sha256=tokenizer_sha256,
            pack_sha256=pack_sha256,
            calibration_sha256=None,
            reason="calibration inventory failed validation",
        )
    return receipt


def build_lock_entry(
    *,
    dataset_id: str,
    hf_commit: str,
    manifest: dict[str, Any],
    manifest_bytes: bytes,
    calibration_sha256: str,
    exclusion_key_hex: str,
    producer_key_hex: str,
    policy_limits: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Create a validated external reference.lock.json entry bound to manifest_bytes."""
    from tools.qualification import kld_policy

    validate_dataset_id(dataset_id)
    digest(hf_commit, 40)
    digest(calibration_sha256)
    digest(exclusion_key_hex)
    digest(producer_key_hex)
    manifest_sha = sha(manifest_bytes)
    limits = dict(POLICY_DEFAULTS.get(manifest["family"], _DEFAULT_LIMITS))
    if policy_limits is not None:
        limits.update(policy_limits)
    identity = dict(
        manifest_sha256=manifest_sha,
        family=manifest["family"],
        upstream_commit=manifest["source"]["upstream_commit"],
        pack_sha256=manifest["pack_sha256"],
        trunk=manifest["trunk"],
        kv_profile=manifest["kv_profile"],
        tower=manifest["tower"],
        protocol_version="1",
    )
    policy = dict(
        identity=identity,
        sealed=True,
        mean=limits["mean"],
        top1=limits["top1"],
        top5=limits["top5"],
        delta=limits["delta"],
    )
    kld_policy.validate_policy(policy, identity)
    return dict(
        dataset_id=dataset_id,
        hf_commit=hf_commit,
        manifest_sha256=manifest_sha,
        family=manifest["family"],
        upstream_commit=manifest["source"]["upstream_commit"],
        corpus_id=manifest["corpus_id"],
        protocol_version="1",
        pack_sha256=manifest["pack_sha256"],
        policy_sha256=sha(canonical(policy)),
        policy=policy,
        calibration_sha256=calibration_sha256,
        exclusion_key=exclusion_key_hex,
        producer_key=producer_key_hex,
    )


def write_lock(lock_path: Path, entries: list[dict[str, Any]], *, bundle_root: Path | None = None) -> bytes:
    """Write canonical reference.lock.json strictly outside bundle_root."""
    lock = Path(lock_path)
    require(not lock.is_symlink(), "lock path must not be a symlink")
    lock.parent.mkdir(parents=True, exist_ok=True)
    if bundle_root is not None:
        resolved_bundle = Path(bundle_root).resolve(strict=False)
        resolved_lock = lock.resolve(strict=False)
        require(not resolved_lock.is_relative_to(resolved_bundle), "lock must be outside bundle root")
    raw = canonical(dict(schema=1, entries=entries))
    lock.write_bytes(raw)
    return raw


def package_bundle(
    out_dir: Path,
    *,
    family: str,
    vocab: int,
    source: dict[str, Any],
    case_records: list[dict[str, Any]],
    ids_bytes: bytes,
    behavior_records: list[dict[str, Any]],
    behavior_bytes: bytes,
    pair: stream.Pair,
    build_sha256: str,
    pack_sha256: str,
    tower: str | None,
    kv_profile: str,
    trunk: str | None = None,
    exclusion_receipt: dict[str, Any],
    faults_receipt: dict[str, Any] | None = None,
    faults_builder=None,
    baseline_doc: dict[str, Any] | None = None,
    ship_logits: np.ndarray | None = None,
    exact_logits: np.ndarray | None = None,
    behavior_results: list[dict[str, Any]] | None = None,
    receipt_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a canonical, verifiable reference bundle with manifest.json."""
    from tools.qualification import kld_manifest, kld_rows

    out = Path(out_dir)
    require(not out.is_symlink(), "bundle output must not be a symlink")
    require(not (out.exists() and (not out.is_dir() or any(out.iterdir()))), "bundle output must be empty or new")
    out.parent.mkdir(parents=True, exist_ok=True)
    specs = kld_manifest.layout(vocab)
    positions, ordered, regime_summary, anchors = build_positions_and_rows(
        case_records, ids_bytes, pair, family, require_full_anchors=True
    )
    noise_records = build_noise_records(pair)
    behavior_pins = [item["prompt_sha256"] for item in behavior_records]

    with TemporaryDirectory(prefix=".freeze-", dir=out.parent) as staging:
        root = Path(staging)
        files_meta: dict[str, dict[str, Any]] = {}

        def put_bytes(rel: str, raw: bytes) -> str:
            spec = specs[rel]
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            digest_hex = sha(raw)
            files_meta[rel] = dict(
                sha256=digest_hex,
                size=len(raw),
                role=spec.role,
                scope=spec.scope,
                dtype=spec.dtype,
                shape=list(spec.shape),
            )
            return digest_hex

        put_bytes("cases.jsonl", _jsonl_bytes(case_records))
        put_bytes("ids.u32", ids_bytes)
        put_bytes("positions.jsonl", _jsonl_bytes(positions))
        put_bytes("behavior.jsonl", _jsonl_bytes(behavior_records))
        put_bytes("behavior.u32", behavior_bytes)

        cid = kld_manifest.corpus_id(files_meta)
        producer_doc = dict(
            schema=1,
            implementation="upstream",
            source_sha256=sha(canonical(source)),
            corpus_id=cid,
            precision_pair=["native", "fp32"],
            repeatable=True,
            independent=True,
            prefix_parity=True,
            behavior_solvable=True,
            behavior_prompts=behavior_pins,
        )
        producer_sha = put_bytes("controls/producer.json", canonical(producer_doc))
        put_bytes("controls/noise.jsonl", _jsonl_bytes(noise_records))
        put_bytes("controls/exclusion.json", canonical(exclusion_receipt))

        categories = [case["category"] for case in case_records for _ in range(8)]
        kld_rows.write_compact(root, pair.native.logits, pair.fp32.logits, categories)
        for compact_name in ("compact/native.top256", "compact/fp32.top256", "compact/anchors.f32"):
            path = root / compact_name
            spec = specs[compact_name]
            files_meta[compact_name] = dict(
                sha256=file_sha(path),
                size=path.stat().st_size,
                role=spec.role,
                scope=spec.scope,
                dtype=spec.dtype,
                shape=list(spec.shape),
            )

        header_hashes = tuple(
            bytes.fromhex(h)
            for h in (sha(canonical(source)), cid, source["vocabulary_sha256"], producer_sha)
        )
        ref_path = root / "full/reference.kld"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        kld_rows.write_rows(ref_path, kld_rows.NATIVE, header_hashes, ordered, pair.native.logits, vocab=vocab)
        ref_sha = file_sha(ref_path)
        ref_size = ref_path.stat().st_size
        ref_spec = specs["full/reference.kld"]
        files_meta["full/reference.kld"] = dict(
            sha256=ref_sha,
            size=ref_size,
            role=ref_spec.role,
            scope=ref_spec.scope,
            dtype=ref_spec.dtype,
            shape=list(ref_spec.shape),
        )

        if faults_builder is not None:
            params = inspect.signature(faults_builder).parameters
            builder_kwargs: dict[str, Any] = dict(
                corpus_id=cid,
                producer_sha256=producer_sha,
                reference_sha256=ref_sha,
            )
            if "reference_path" in params:
                builder_kwargs["reference_path"] = ref_path
            if "reference_bytes" in params:
                builder_kwargs["reference_bytes"] = ref_path.read_bytes()
            faults_receipt = faults_builder(**builder_kwargs)
        require(faults_receipt is not None, "missing upstream faults receipt")
        put_bytes("controls/faults.json", canonical(faults_receipt))

        if baseline_doc is not None:
            put_bytes("controls/baseline.json", canonical(baseline_doc))
        for rel, role, matrix in (
            ("results/ship.kld", kld_rows.SHIP, ship_logits),
            ("results/exact.kld", kld_rows.EXACT, exact_logits),
        ):
            if matrix is None:
                continue
            role_hashes = tuple(
                bytes.fromhex(h)
                for h in (sha(canonical(source)), cid, source["vocabulary_sha256"], build_sha256)
            )
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            kld_rows.write_rows(dst, role, role_hashes, ordered, matrix, vocab=vocab)
            files_meta[rel] = dict(
                sha256=file_sha(dst),
                size=dst.stat().st_size,
                role=specs[rel].role,
                scope=specs[rel].scope,
                dtype=specs[rel].dtype,
                shape=list(specs[rel].shape),
            )
        if behavior_results is not None:
            put_bytes("results/behavior.json", canonical(behavior_results))
        if receipt_doc is not None:
            put_bytes("results/receipt.json", canonical(receipt_doc))

        # Populate valid manifest metadata for uncaptured downstream scopes (e.g., compact-only stage).
        for rel, spec in specs.items():
            if rel not in files_meta:
                files_meta[rel] = dict(
                    sha256=_ZERO_DIGEST,
                    size=spec.size if spec.size is not None else 2,
                    role=spec.role,
                    scope=spec.scope,
                    dtype=spec.dtype,
                    shape=list(spec.shape),
                )

        manifest = dict(
            schema=1,
            family=family,
            N=kld_manifest.N,
            V=vocab,
            source=source,
            corpus_id=cid,
            files=files_meta,
            build_sha256=build_sha256,
            pack_sha256=pack_sha256,
            trunk=trunk,
            tower=tower,
            kv_profile=kv_profile,
        )
        manifest_bytes = canonical(manifest)
        (root / "manifest.json").write_bytes(manifest_bytes)
        root.rename(out)

    return dict(
        bundle_root=str(out),
        manifest=manifest,
        manifest_bytes=manifest_bytes,
        manifest_sha256=sha(manifest_bytes),
        corpus_id=cid,
        anchor_count=len(anchors),
        regime_summary=regime_summary,
        calibration_status=exclusion_receipt.get("status", UNVERIFIED),
    )


def run_resumable_arm(
    adapter: qwen4.Qwen4,
    cases: tuple[stream.Case, ...],
    *,
    arm: str,
    resume_dir: Path,
    host_limit_bytes: int = DEFAULT_HOST_LIMIT_BYTES,
    block_size: int | None = None,
    on_progress=None,
) -> tuple[stream.Capture, qwen4.MemoryBudget]:
    """Run one resumable arm (`native`, `native-repeat`, or `fp32`) under resume_dir/<arm>."""
    require(arm in ("native", "native-repeat", "fp32"), "arm must be native, native-repeat, or fp32")
    precision = "fp32" if arm == "fp32" else "native"
    budget = adapter.memory_budget(cases, arm=precision, host_limit_bytes=host_limit_bytes)
    arm_dir = Path(resume_dir) / arm.replace("-", "_")
    result = adapter.capture(
        cases,
        arm=precision,
        checkpoint_dir=arm_dir,
        host_limit_bytes=host_limit_bytes,
        block_size=block_size,
        on_progress=on_progress,
    )
    return result, budget


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=("qwen4",), default="qwen4")
    p.add_argument(
        "--arm",
        choices=("native", "native-repeat", "fp32", "pair", "budget", "fetch-plan"),
        required=True,
    )
    p.add_argument("--snapshot", type=Path, help="Local verified official BF16 snapshot directory.")
    p.add_argument("--corpus", type=Path, help="Local encoded corpus directory.")
    p.add_argument("--resume", type=Path, help="Checkpoint directory for resumable layer streaming.")
    p.add_argument("--device", default="cpu", help="PyTorch execution device (default: cpu).")
    p.add_argument("--memory-limit-gib", type=float, default=48.0, help="Host memory limit in GiB.")
    p.add_argument("--tree-json", type=Path, help="Pinned Hugging Face tree JSON for --arm fetch-plan.")
    p.add_argument("--dest", type=Path, help="Destination directory for --arm fetch-plan.")
    p.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--revision", help="Pinned 40-hex Hugging Face commit revision.")
    p.add_argument("--max-rate-mbps", type=float, default=60.0, help="Download rate cap in MB/s (<= 60).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.arm == "fetch-plan":
            require(args.tree_json is not None and args.dest is not None and args.revision is not None,
                    "fetch-plan requires --tree-json, --dest, and --revision")
            rate_bytes = int(round(args.max_rate_mbps * 1_000_000))
            entries = parse(args.tree_json.read_bytes())
            plan = plan_weight_fetch(
                entries,
                args.dest,
                repo=args.repo,
                revision=args.revision,
                max_rate_bytes_per_sec=rate_bytes,
            )
            result = fetch_source_weights(plan, dry_run=True)
            print(json.dumps(result, sort_keys=True, allow_nan=False))
            return 0

        require(args.snapshot is not None and args.corpus is not None,
                "--snapshot and --corpus are required")
        adapter = qwen4.Qwen4.from_snapshot(args.snapshot, device=args.device)
        _, _, cases = load_encoded_corpus(args.corpus, args.family, adapter.vocab_size, strict_release=False)
        limit_bytes = int(args.memory_limit_gib * (1024**3))
        if args.arm == "budget":
            report = dict(
                native=adapter.memory_budget(cases, arm="native", host_limit_bytes=limit_bytes).to_dict(),
                fp32=adapter.memory_budget(cases, arm="fp32", host_limit_bytes=limit_bytes).to_dict(),
            )
            print(json.dumps(report, sort_keys=True, allow_nan=False))
            return 0

        require(args.resume is not None, "--resume is required for resumable capture arms")
        if args.arm == "pair":
            pair = adapter.precision_pair(cases, checkpoint_dir=args.resume, host_limit_bytes=limit_bytes)
            summary = dict(
                arm="pair",
                rows=len(pair.native.keys),
                repeatable=all(r.repeatable for r in pair.noise),
                flips=sum(r.top1_flip for r in pair.noise),
                max_error=max((r.max_error for r in pair.noise), default=0.0),
            )
            print(json.dumps(summary, sort_keys=True, allow_nan=False))
            return 0

        captured, budget = run_resumable_arm(
            adapter,
            cases,
            arm=args.arm,
            resume_dir=args.resume,
            host_limit_bytes=limit_bytes,
        )
        summary = dict(
            arm=args.arm,
            rows=len(captured.keys),
            logits_sha256=sha(captured.logits.astype("<f4", copy=False).tobytes()),
            budget=budget.to_dict(),
        )
        print(json.dumps(summary, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"freeze_real failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


__all__ = [
    "DEFAULT_MIN_FREE_BYTES",
    "MAX_DOWNLOAD_RATE_BYTES_PER_SEC",
    "PUBLIC_COMPACT_FILES",
    "UNVERIFIED",
    "FetchItem",
    "FetchPlan",
    "build_exclusion_metadata",
    "build_lock_entry",
    "build_noise_records",
    "build_positions_and_rows",
    "fetch_source_weights",
    "load_encoded_corpus",
    "package_bundle",
    "plan_weight_fetch",
    "render_dataset_card",
    "run_resumable_arm",
    "run_upstream_fault_controls",
    "stage_hf_release",
    "summarize_regimes",
    "validate_dataset_id",
    "validate_download_rate",
    "write_lock",
]


if __name__ == "__main__":
    raise SystemExit(main())
