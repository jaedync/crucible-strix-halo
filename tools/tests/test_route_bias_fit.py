"""CPU unit and property tests for tools/route_bias_fit.py."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import route_bias_fit as rbf  # noqa: E402


def make_synthetic_records(
    n_tokens: int,
    *,
    over_start: int,
    super_experts: set[tuple[int, int]],
    over_experts: set[tuple[int, int]],
    seed: int = 123,
    top_k_pattern: tuple[int, ...] = (10,),
    include_prefill_rows: int = 0,
) -> list[rbf.RouteRecord]:
    rng = random.Random(seed)
    records: list[rbf.RouteRecord] = []

    if include_prefill_rows > 0:
        for layer in range(rbf.NUM_LAYERS):
            rows = tuple(rbf.RowMeta(top_k=10, flags=0, slot_id=0, token_id=10 + i) for i in range(include_prefill_rows))
            eids = tuple(tuple(range(10)) for _ in range(include_prefill_rows))
            records.append(rbf.RouteRecord(moe_layer=layer, pass_flags=rbf.PASS_FLAG_PREFILL, rows=rows, expert_ids=eids))

    # Emit tokens in mixed batch sizes (1 and 2) to verify multi-row alignment and variable top_k.
    t = 0
    while t < n_tokens:
        batch_n = 2 if (t + 1 < n_tokens and t % 3 == 0) else 1
        batch_rows_meta: list[rbf.RowMeta] = []
        batch_eids_by_layer: list[list[tuple[int, ...]]] = [[] for _ in range(rbf.NUM_LAYERS)]
        for b in range(batch_n):
            idx = t + b
            is_over = idx >= over_start
            k = top_k_pattern[idx % len(top_k_pattern)]
            flags = rbf.ROW_FLAG_THINKING | (rbf.ROW_FLAG_ROUTED if k != 10 else 0)
            # Repeat a 4-token loop in the overthinking tail so heuristic n-gram classifier also sees it.
            tok_id = (900 + (idx % 4)) if is_over else (100 + idx)
            batch_rows_meta.append(rbf.RowMeta(top_k=k, flags=flags, slot_id=b, token_id=tok_id))
            for layer in range(rbf.NUM_LAYERS):
                chosen: list[int] = []
                # Super experts fire on almost every token (both productive and overthinking).
                for sl, se in sorted(super_experts):
                    if sl == layer and len(chosen) < k:
                        chosen.append(se)
                # Overthinking experts fire heavily in overthinking segment, rarely in productive segment.
                for ol, oe in sorted(over_experts):
                    if ol == layer and oe not in chosen and len(chosen) < k:
                        if (is_over and rng.random() < 0.85) or (not is_over and rng.random() < 0.05):
                            chosen.append(oe)
                while len(chosen) < k:
                    cand = rng.randrange(rbf.NUM_EXPERTS)
                    if cand not in chosen and (layer, cand) not in super_experts:
                        chosen.append(cand)
                batch_eids_by_layer[layer].append(tuple(chosen))
        for layer in range(rbf.NUM_LAYERS):
            records.append(
                rbf.RouteRecord(
                    moe_layer=layer,
                    pass_flags=rbf.PASS_FLAG_BATCHED if batch_n > 1 else 0,
                    rows=tuple(batch_rows_meta),
                    expert_ids=tuple(batch_eids_by_layer[layer]),
                )
            )
        t += batch_n
    return records


class RouteBiasFitTests(unittest.TestCase):
    def test_route_dump_round_trip_mixed_top_k_and_prefill_filter(self):
        recs = make_synthetic_records(
            12,
            over_start=7,
            super_experts={(0, 5)},
            over_experts={(0, 42)},
            top_k_pattern=(10, 14),
            include_prefill_rows=4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.routes"
            rbf.write_route_dump(p, recs)
            parsed = rbf.read_route_dump(p)
            self.assertEqual(len(parsed), len(recs))
            toks = rbf.reconstruct_tokens(parsed, thinking_only=True, exclude_prefill=True)
            self.assertEqual(len(toks), 12)
            self.assertEqual([len(t.layers[0]) for t in toks], [10, 14] * 6)
            all_toks = rbf.reconstruct_tokens(parsed, thinking_only=False, exclude_prefill=False)
            self.assertEqual(len(all_toks), 16)

    def test_super_expert_exclusion_and_overthinking_discovery(self):
        super_ex = {(0, 1), (3, 7), (10, 11)}
        over_ex = {(0, 20), (0, 21), (3, 30), (10, 40), (15, 55)}
        recs = make_synthetic_records(120, over_start=70, super_experts=super_ex, over_experts=over_ex, seed=99)
        toks = rbf.reconstruct_tokens(recs)
        labels = ["productive"] * 70 + ["overthinking"] * 50

        # Also block one candidate via external activation-norm profile.
        norms = [[1.0] * rbf.NUM_EXPERTS for _ in range(rbf.NUM_LAYERS)]
        norms[15][55] = 999.0
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "super.json"
            sp.write_text(json.dumps({"norms": norms}), encoding="utf-8")
            blocklist = rbf.load_super_expert_blocklist(sp, norm_threshold=500.0)

        res = rbf.fit_router_bias(
            toks,
            labels,
            top_m=4,
            alpha=0.75,
            metric="lift",
            max_firing_rate=0.50,
            max_productive_rate=0.40,
            super_blocklist=blocklist,
            seed=7,
        )
        selected_pairs = {(s.layer, s.expert) for s in res.selected}
        control_pairs = {(s.layer, s.expert) for s in res.control}
        excluded_pairs = {(s.layer, s.expert) for s in res.excluded_super}

        # Every super expert (by rate AND by external norm threshold) must be excluded.
        for pair in super_ex | {(15, 55)}:
            self.assertIn(pair, excluded_pairs)
            self.assertNotIn(pair, selected_pairs)
            self.assertNotIn(pair, control_pairs)

        # Remaining 4 true overthinking experts must be recovered cleanly.
        self.assertEqual(selected_pairs, {(0, 20), (0, 21), (3, 30), (10, 40)})
        # Control must be disjoint and match per-layer counts exactly.
        self.assertTrue(selected_pairs.isdisjoint(control_pairs))
        self.assertEqual(Counter(s.layer for s in res.selected), Counter(s.layer for s in res.control))
        # Candidate and control sidecar deltas carry exact -alpha on chosen slots and 0 elsewhere.
        self.assertEqual(sum(1 for v in res.candidate_delta if v != 0.0), 4)
        self.assertEqual(sum(1 for v in res.control_delta if v != 0.0), 4)
        for l, e in selected_pairs:
            self.assertEqual(res.candidate_delta[l * rbf.NUM_EXPERTS + e], -0.75)

    def test_matched_random_control_is_deterministic_and_rate_matched(self):
        over_ex = {(l, 100 + l) for l in range(8)}
        super_ex = {(l, 0) for l in range(8)}
        recs = make_synthetic_records(160, over_start=100, super_experts=super_ex, over_experts=over_ex, seed=17)
        toks = rbf.reconstruct_tokens(recs)
        labels = rbf.classify_heuristic(toks)

        r1 = rbf.fit_router_bias(toks, labels, top_m=16, alpha=0.4, seed=1234, rate_buckets=8)
        r2 = rbf.fit_router_bias(toks, labels, top_m=16, alpha=0.4, seed=1234, rate_buckets=8)
        r3 = rbf.fit_router_bias(toks, labels, top_m=16, alpha=0.4, seed=5678, rate_buckets=8)
        self.assertEqual(r1.control_delta, r2.control_delta)
        self.assertNotEqual(r1.control_delta, r3.control_delta)
        self.assertEqual(Counter(s.layer for s in r1.selected), Counter(s.layer for s in r1.control))
        # Mean firing rate of matched control stays close to candidate mean firing rate.
        cand_mean = sum(s.total_rate for s in r1.selected) / len(r1.selected)
        ctrl_mean = sum(s.total_rate for s in r1.control) / len(r1.control)
        self.assertLess(abs(cand_mean - ctrl_mean), 0.25)

    def test_sidecar_validation_and_cli_verify_and_emit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            zero_path = tmp_dir / "zero.safetensors"
            self.assertEqual(rbf.main(["--emit-zero", str(zero_path)]), 0)
            info = rbf.validate_router_bias_sidecar(zero_path)
            self.assertEqual(info["nonzero"], 0)
            self.assertEqual(info["format"], rbf.ROUTER_BIAS_FORMAT)
            self.assertEqual(rbf.main(["--verify", str(zero_path)]), 0)

            # Corrupt a float to NaN and verify rejection.
            bad = bytearray(zero_path.read_bytes())
            bad[-4:] = struct.pack("<f", math.nan)
            bad_path = tmp_dir / "nan.safetensors"
            bad_path.write_bytes(bytes(bad))
            with self.assertRaises(ValueError):
                rbf.validate_router_bias_sidecar(bad_path)

            # Truncated file rejected.
            trunc_path = tmp_dir / "trunc.safetensors"
            trunc_path.write_bytes(zero_path.read_bytes()[:-8])
            with self.assertRaises(ValueError):
                rbf.validate_router_bias_sidecar(trunc_path)

            # Full CLI fit end-to-end.
            recs = make_synthetic_records(60, over_start=35, super_experts={(0, 2)}, over_experts={(0, 99), (4, 88)})
            dump_path = tmp_dir / "live.routes"
            rbf.write_route_dump(dump_path, recs)
            cand_path = tmp_dir / "cand.safetensors"
            ctrl_path = tmp_dir / "ctrl.safetensors"
            rep_path = tmp_dir / "rep.json"
            rc = rbf.main([
                str(dump_path),
                "--out", str(cand_path),
                "--control-out", str(ctrl_path),
                "--report-out", str(rep_path),
                "--top-m", "8",
                "--alpha", "0.5",
                "--seed", "11",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(rbf.main(["--verify", str(cand_path), str(ctrl_path)]), 0)
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertEqual(len(rep["selected"]), len(rep["control"]))
            self.assertEqual(rep["candidate_sha256"], rbf.validate_router_bias_sidecar(cand_path)["sha256"])

    def test_text_cue_heuristic_classifier(self):
        words = ["First", " compute", " x=2.", " Wait,", " let me double check", " x=2", " again.", " Done."]
        toks = [
            rbf.TokenRoute(index=i, token_id=i, slot_id=0, thinking=True, prefill=False, layers=((),) * rbf.NUM_LAYERS, text=w)
            for i, w in enumerate(words)
        ]
        labels = rbf.classify_heuristic(toks, cue_radius=3)
        self.assertEqual(labels[0], "productive")
        self.assertEqual(labels[3], "overthinking")
        self.assertEqual(labels[4], "overthinking")

    def test_property_random_fits_never_pick_super_or_invalid_floats(self):
        for seed in range(5):
            super_ex = {(l, l % rbf.NUM_EXPERTS) for l in range(rbf.NUM_LAYERS)}
            over_ex = {(l, (l * 13 + 7) % rbf.NUM_EXPERTS) for l in range(0, rbf.NUM_LAYERS, 4)}
            recs = make_synthetic_records(40, over_start=22, super_experts=super_ex, over_experts=over_ex, seed=seed + 1)
            toks = rbf.reconstruct_tokens(recs)
            labels = rbf.classify_position_tail(toks, tail_fraction=0.45)
            res = rbf.fit_router_bias(toks, labels, top_m=12, alpha=0.6, seed=seed + 100)
            excluded = {(s.layer, s.expert) for s in res.excluded_super}
            sel = {(s.layer, s.expert) for s in res.selected}
            ctrl = {(s.layer, s.expert) for s in res.control}
            self.assertTrue(sel.isdisjoint(excluded))
            self.assertTrue(ctrl.isdisjoint(excluded))
            self.assertTrue(sel.isdisjoint(ctrl))
            self.assertEqual(Counter(s.layer for s in res.selected), Counter(s.layer for s in res.control))
            blob = rbf.encode_router_bias_sidecar(res.candidate_delta)
            self.assertGreater(len(blob), rbf.ROUTER_BIAS_PAYLOAD_BYTES)


if __name__ == "__main__":
    unittest.main()
