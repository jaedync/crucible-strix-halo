# SPDX-License-Identifier: Apache-2.0
"""Synthetic CPU PyTorch unit tests for the ROCm/CPU NemoChonk reference producer."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from tools.kld_reference import nemochonk, stream
from tools.qualification import kld_capture, kld_inputs, kld_rows


def _require_torch():
    torch = pytest.importorskip("torch")
    safe = pytest.importorskip("safetensors.torch")
    return torch, safe


@pytest.fixture(scope="module", autouse=True)
def single_thread_if_torch():
    try:
        import torch
    except ModuleNotFoundError:
        yield
        return
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def _clean_env(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("CRUCIBLE_"):
            monkeypatch.delenv(name)


def _official_nano_params() -> dict:
    pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    sharing = ",".join("full" if ch == "*" else "off" for ch in pattern)
    return {
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "dsa": {
            "topk": 2048,
            "n_heads": 4,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "routed_scale": 3.16,
            "expert_hidden_dim": 4096,
            "num_shared_experts": 1,
            "expert_latent_dim": 768,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 2048,
            "num_channels": 3,
            "image_size": 1540,
            "max_image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 24,
            "n_v_heads": 24,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 3,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": False,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def _tiny_config(
    *,
    pattern: str = "M-M*EME",
    vocab_size: int = 37,
    index_topk: int = 3,
    with_vision: bool = False,
) -> nemochonk.NemoChonkConfig:
    vision = None
    if with_vision:
        vision = nemochonk.VisionConfig(
            image_token_id=10,
            image_break_token_id=12,
            image_end_token_id=13,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            patch_size=14,
            spatial_merge_size=2,
            max_image_size=1540,
            rope_theta=10000.0,
            norm_eps=1e-5,
        )
    return nemochonk.NemoChonkConfig(
        dim=64,
        vocab_size=vocab_size,
        pattern=pattern,
        n_heads=2,
        head_dim=256,
        dense_dim=128,
        gdp_heads=2,
        gdp_key_dim=16,
        gdp_value_dim=8,
        index_heads=2,
        index_dim=128,
        index_topk=index_topk,
        num_experts=4,
        num_experts_per_tok=2,
        expert_hidden_dim=64,
        latent_dim=32,
        vision=vision,
    )


def _write_synthetic_snapshot(
    root: Path,
    cfg: nemochonk.NemoChonkConfig,
    *,
    seed: int = 915,
    shards: int = 2,
    include_vision: bool = False,
):
    torch, safe = _require_torch()
    from tests.nemochonk import nemochonk_oracle as oracle

    ocfg = oracle.TinyConfig(
        dim=cfg.dim,
        vocab_size=cfg.vocab_size,
        pattern=cfg.pattern,
        gdp_heads=cfg.gdp_heads,
        key_dim=cfg.gdp_key_dim,
        value_dim=cfg.gdp_value_dim,
        n_heads=cfg.n_heads,
        head_dim=cfg.head_dim,
        index_heads=cfg.index_heads,
        index_dim=cfg.index_dim,
        index_topk=cfg.index_topk,
        dense_dim=cfg.dense_dim,
        latent_dim=cfg.latent_dim,
        expert_dim=cfg.expert_hidden_dim,
        experts=cfg.num_experts,
        topk=cfg.num_experts_per_tok,
    )
    tensors = oracle.tiny_weights(ocfg, seed=seed)
    vision_weights = None
    if include_vision:
        assert cfg.vision is not None
        from tests.nemochonk import test_vision_parity as vp

        v = cfg.vision
        vw = vp.make_synthetic_weights(
            seed + 11, v.num_hidden_layers, v.hidden_size, v.intermediate_size, cfg.dim
        )
        vision_weights = vw
        tensors["vision_encoder.patch_conv.weight"] = vw["patch_conv"]
        tensors["vision_encoder.ln_pre.weight"] = vw["ln_pre"]
        tensors["pre_mm_projector_norm.weight"] = vw["pre_mm_projector_norm"]
        tensors["patch_merger.merging_layer.weight"] = vw["patch_merger"]
        tensors["vision_language_adapter.w_in.weight"] = vw["adapter_w_in"]
        tensors["vision_language_adapter.w_out.weight"] = vw["adapter_w_out"]
        for layer_idx in range(v.num_hidden_layers):
            src_prefix = f"layers.{layer_idx}."
            dst_prefix = f"vision_encoder.transformer.layers.{layer_idx}."
            tensors[dst_prefix + "attention_norm.weight"] = vw[src_prefix + "attention_norm"]
            tensors[dst_prefix + "ffn_norm.weight"] = vw[src_prefix + "ffn_norm"]
            for proj in ("wq", "wk", "wv", "wo"):
                tensors[dst_prefix + f"attention.{proj}.weight"] = vw[src_prefix + proj]
            for proj in ("w1", "w2", "w3"):
                tensors[dst_prefix + f"feed_forward.{proj}.weight"] = vw[src_prefix + proj]

    names = sorted(tensors)
    weight_map: dict[str, str] = {}
    for shard_idx in range(shards):
        part = {name: tensors[name] for i, name in enumerate(names) if i % shards == shard_idx}
        shard_name = f"consolidated-{shard_idx + 1:05d}-of-{shards:05d}.safetensors"
        safe.save_file(part, root / shard_name)
        for name in part:
            weight_map[name] = shard_name
    (root / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    (root / "params.json").write_text(json.dumps(cfg.to_params()), encoding="utf-8")
    return ocfg, tensors, vision_weights


def test_official_nano_schema_matches_pinned_checkpoint_digest():
    cfg = nemochonk.NemoChonkConfig.from_params(_official_nano_params())
    assert len(cfg.pattern) == 72
    assert cfg.pattern.count("M") == 32
    assert cfg.pattern.count("*") == 8
    assert cfg.pattern.count("-") == 4
    assert cfg.pattern.count("E") == 28
    assert cfg.num_experts == 512 and cfg.num_experts_per_tok == 10
    assert cfg.vision is not None and cfg.vision.num_hidden_layers == 30

    text_and_mtp = cfg.expected_tensors(include_vision=False, include_mtp=True)
    assert len(text_and_mtp) == 60585
    digest = hashlib.sha256()
    for name, (shape, dtype) in sorted(text_and_mtp.items()):
        row = f"{name} {dtype} {' '.join(map(str, shape))}\n"
        digest.update(row.encode("ascii"))
    assert digest.hexdigest() == "f922bce688124618b59643d4f23762fd63da8889282cf9dfd0000adc5eb152e4"

    full = cfg.expected_tensors(include_vision=True, include_mtp=True)
    assert len(full) == 60861
    assert len(full) - len(text_and_mtp) == 276


def test_config_rejects_invalid_params():
    base = _official_nano_params()
    bad_mutations = [
        lambda d: d.__setitem__("layer_naming_convention", "hf"),
        lambda d: d.__setitem__("ffn_type", "swiglu"),
        lambda d: d.__setitem__("n_kv_heads", 2),
        lambda d: d.__setitem__("tied_embeddings", True),
        lambda d: d.__setitem__("unemb_logits_in_fp32", False),
        lambda d: d.__setitem__("hybrid_layer_pattern", "EM"),
        lambda d: d.__setitem__("hybrid_layer_pattern", "M-E"),
        lambda d: d.__setitem__("hybrid_layer_pattern", "M?"),
        lambda d: d["moe"].__setitem__("experts_fake_quant", "fp8"),
        lambda d: d["moe"].__setitem__("renorm_strategy", "SOFTMAX"),
        lambda d: d["moe"].__setitem__("router_bias_space", "invalid"),
        lambda d: d["dsa"].__setitem__("fp8_kv_cache", False),
        lambda d: d["dsa"].__setitem__("sharing", "off," * 71 + "off"),
        lambda d: d["gdp"].__setitem__("output_gate", "silu"),
        lambda d: d["residual"]["wide_residual"].__setitem__("wide_embedding", True),
        lambda d: d["quantization"].__setitem__("block_size_in", 64),
    ]
    for mutate in bad_mutations:
        doc = json.loads(json.dumps(base))
        mutate(doc)
        if doc["hybrid_layer_pattern"] != base["hybrid_layer_pattern"]:
            doc["n_layers"] = len(doc["hybrid_layer_pattern"])
            doc["dsa"]["sharing"] = ",".join("full" if c == "*" else "off" for c in doc["hybrid_layer_pattern"])
        with pytest.raises(ValueError):
            nemochonk.NemoChonkConfig.from_params(doc)


def test_streamed_matches_eager_oracle_bit_for_bit(tmp_path, monkeypatch):
    torch, _ = _require_torch()
    _clean_env(monkeypatch)
    from tests.nemochonk import nemochonk_oracle as oracle

    cfg = _tiny_config(pattern="M-M*EME", vocab_size=37, index_topk=3)
    ocfg, tensors, _ = _write_synthetic_snapshot(tmp_path, cfg, seed=915, shards=2)
    eager = oracle.TinyModel(ocfg, tensors)
    adapter = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu", head_tile=11)

    case = stream.Case("eager-parity", (2, 13, 5, 11, 29, 7, 19, 3, 21, 14, 6, 8, 17), 5)
    with torch.inference_mode():
        _, eager_logits, _ = eager.forward(torch.tensor(case.ids[:-1], dtype=torch.long))
    expected = eager_logits[case.prefix_len - 1:].numpy()

    actual = stream.capture(adapter, [case], arm="native")
    assert actual.logits.shape == (8, cfg.vocab_size)
    assert actual.logits.dtype == np.float32
    np.testing.assert_array_equal(actual.logits.view(np.uint32), expected.view(np.uint32))

    # Visits 4 and 6 are 'E' (Shortcut MoE); visits 0, 1, 2, 3, 5 are dense/mixers (None).
    for row_decisions in actual.decisions:
        assert len(row_decisions) == len(cfg.pattern)
        for v, decision in enumerate(row_decisions):
            if cfg.pattern[v] == "E":
                assert decision is not None and decision.visit == v and decision.k == cfg.num_experts_per_tok
            else:
                assert decision is None


@pytest.mark.parametrize("arm", ["native", "fp32"])
@pytest.mark.parametrize("block_size", [1, 3, 5])
def test_full_sequence_matches_chunked_stateful_streaming(tmp_path, monkeypatch, arm, block_size):
    _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M-M*EME", vocab_size=37, index_topk=3)
    _write_synthetic_snapshot(tmp_path, cfg, seed=101, shards=2)

    full_adapter = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu", full_sequence=True)
    chunk_adapter = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu", full_sequence=False)

    case = stream.Case("chunk-eq", (4, 9, 1, 22, 15, 3, 8, 27, 19, 11, 6, 30, 2, 14), 6)
    full = stream.capture(full_adapter, [case], arm=arm)
    chunked = stream.capture(chunk_adapter, [case], arm=arm, block_size=block_size)

    assert full.keys == chunked.keys
    assert full.decisions == chunked.decisions
    np.testing.assert_array_equal(full.logits.view(np.uint32), chunked.logits.view(np.uint32))


@pytest.mark.parametrize("arm", ["native", "fp32"])
def test_prefix_parity_every_step_native_and_fp32(tmp_path, monkeypatch, arm):
    _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M-M*EME", vocab_size=37, index_topk=4)
    _write_synthetic_snapshot(tmp_path, cfg, seed=7, shards=2)
    adapter = nemochonk.NemoChonk.from_snapshot(
        tmp_path, device="cpu", index_query_block=3, attn_query_block=2
    )
    case = stream.Case("prefix", (3, 18, 2, 25, 11, 14, 9, 31, 4, 20, 7, 12, 1, 6), 6)
    captured = stream.capture(adapter, [case], arm=arm)
    for row in range(len(captured.keys)):
        stream.verify_prefix(adapter, case, captured, row, arm=arm)


def test_precision_pair_repeatability_and_prompt_batching(tmp_path, monkeypatch):
    _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M-M*EME", vocab_size=37, index_topk=3)
    _write_synthetic_snapshot(tmp_path, cfg, seed=42, shards=2)
    adapter = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu")

    case_a = stream.Case("first", (1, 5, 9, 13, 17, 21, 25, 29, 33, 2, 6, 10, 14), 5)
    case_b = stream.Case("second", (30, 22, 14, 8, 3, 19, 27, 11, 4, 16, 24, 31, 7, 12), 6)
    spill = tmp_path / "spill"
    spill.mkdir()
    pair = stream.precision_pair(adapter, [case_a, case_b], scratch=spill, memory_bytes=1)
    assert len(pair.noise) == 16
    assert all(row.repeatable for row in pair.noise)
    assert any(row.max_error > 0 for row in pair.noise)
    assert not list(spill.iterdir())

    # FP32 arm must also be bitwise repeatable across runs.
    fp32_repeat = stream.capture(adapter, [case_a, case_b], arm="fp32")
    np.testing.assert_array_equal(
        pair.fp32.logits.view(np.uint32), fp32_repeat.logits.view(np.uint32)
    )
    assert pair.fp32.decisions == fp32_repeat.decisions

    # Prompt-batching equivalence: running each case individually matches batched queue bit-for-bit.
    alone_a = stream.capture(adapter, [case_a], arm="native")
    alone_b = stream.capture(adapter, [case_b], arm="native")
    np.testing.assert_array_equal(
        pair.native.logits[:8].view(np.uint32), alone_a.logits.view(np.uint32)
    )
    np.testing.assert_array_equal(
        pair.native.logits[8:].view(np.uint32), alone_b.logits.view(np.uint32)
    )
    assert pair.native.decisions[:8] == alone_a.decisions
    assert pair.native.decisions[8:] == alone_b.decisions


@pytest.mark.parametrize("tied", [False, True])
def test_blocked_dsa_indexer_matches_dense_including_ties(tmp_path, monkeypatch, tied):
    torch, _ = _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="*E", vocab_size=37, index_topk=4)
    _write_synthetic_snapshot(tmp_path, cfg, seed=55, shards=1)
    if tied:
        # Force identical index keys so every causal query hits an exact score tie.
        from safetensors import safe_open
        from safetensors.torch import save_file

        shard = tmp_path / "consolidated-00001-of-00001.safetensors"
        with safe_open(shard, framework="pt", device="cpu") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        tensors["layers.0.attention.indexer.wq_b.weight"].zero_()
        save_file(tensors, shard)

    dense = nemochonk.NemoChonk.from_snapshot(
        tmp_path, device="cpu", index_query_block=64, attn_query_block=64
    )
    blocked = nemochonk.NemoChonk.from_snapshot(
        tmp_path, device="cpu", index_query_block=3, attn_query_block=2
    )
    case = stream.Case("dsa-ties", tuple((i * 7 + 3) % 37 for i in range(19)), 11)
    cap_dense = stream.capture(dense, [case], arm="native")
    cap_blocked = stream.capture(blocked, [case], arm="native")
    np.testing.assert_array_equal(
        cap_dense.logits.view(np.uint32), cap_blocked.logits.view(np.uint32)
    )
    assert cap_dense.decisions == cap_blocked.decisions
    stream.verify_prefix(blocked, case, cap_blocked, 0, arm="native")
    stream.verify_prefix(blocked, case, cap_blocked, 7, arm="native")


def test_router_post_bias_ranking_and_unbiased_normalization():
    torch, _ = _require_torch()
    from tools.kld_reference import nemochonk_ops as ops

    logits = torch.tensor([[1.0, 1.0, 1.0 / 3.0, 3.0]]).log()
    bias = torch.tensor([0.0, 0.0, 0.5, -0.5])
    ids, weights, ranking = ops.route_experts(logits, bias, topk=2, routed_scale=3.16)
    assert ids.tolist() == [[2, 0]]
    torch.testing.assert_close(weights, torch.tensor([[3.16 / 3.0, 6.32 / 3.0]]))
    decision = stream.route(tuple(ids[0].tolist()), ranking[0].numpy())
    assert decision.experts == (2, 0)
    assert decision.kth_id == 0 and decision.next_id == 1

    # Equal post-bias scores break ties by lower expert ID.
    tied_ids, tied_w, tied_rank = ops.route_experts(
        torch.zeros(1, 6), torch.zeros(6), topk=3, routed_scale=3.16
    )
    assert tied_ids.tolist() == [[0, 1, 2]]
    torch.testing.assert_close(tied_w, torch.full((1, 3), 3.16 / 3.0))
    tied_decision = stream.route(tuple(tied_ids[0].tolist()), tied_rank[0].numpy())
    assert (tied_decision.kth_id, tied_decision.next_id, tied_decision.gap) == (2, 3, 0.0)


def test_streaming_pixtral_vision_matches_eager_and_preserves_break_end_tokens(tmp_path, monkeypatch):
    torch, _ = _require_torch()
    _clean_env(monkeypatch)
    from tests.nemochonk import nemochonk_oracle as oracle
    from tests.nemochonk import test_vision_parity as vp

    cfg = _tiny_config(pattern="M*E", vocab_size=37, index_topk=5, with_vision=True)
    ocfg, tensors, vw = _write_synthetic_snapshot(
        tmp_path, cfg, seed=314, shards=2, include_vision=True
    )
    assert vw is not None and cfg.vision is not None

    # Rectangular 56x84 RGB image -> grid 2x3 = 6 [IMG] + 1 [IMG_BREAK] + 1 [IMG_END] = 8 tokens.
    h_px, w_px = 56, 84
    rng = np.random.default_rng(77)
    rgb = rng.integers(0, 256, size=(h_px, w_px, 3), dtype=np.uint8)
    img_tokens = tuple(vp.mistral_image_tokens(3, 2))
    assert img_tokens == (10, 10, 10, 12, 10, 10, 10, 13)

    prefix_ids = (1, 5, *img_tokens, 7, 8)
    labels = (2, 4, 6, 9, 14, 15, 16, 17)
    all_ids = prefix_ids + labels
    span = stream.Span(2, 2 + len(img_tokens), rgb.tobytes())
    axes = tuple((i, i, i) for i in range(len(all_ids) - 1))
    case = stream.Case("vision-rect", all_ids, len(prefix_ids), images=(span,), axes=axes)

    adapter = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu")
    captured = stream.capture(adapter, [case], arm="native")
    stream.verify_prefix(adapter, case, captured, 0, arm="native")
    stream.verify_prefix(adapter, case, captured, 7, arm="native")

    # Verify exact match with eager Pixtral vision + eager text forward.
    with torch.inference_mode():
        v_cfg = cfg.vision
        expected_patches = vp.pytorch_vision_forward(
            rgb, vw, v_cfg.num_hidden_layers, v_cfg.hidden_size, v_cfg.num_attention_heads,
            v_cfg.intermediate_size,
        )
        # Check streaming vision encoder matches eager Pixtral directly.
        with adapter.execution("native"):
            streamed_patches = adapter.encode_vision(span)
        torch.testing.assert_close(streamed_patches.float(), expected_patches, atol=1e-5, rtol=1e-5)

        # Build eager embedding tensor replacing ONLY [IMG] (10), keeping [IMG_BREAK]=12 & [IMG_END]=13.
        eager = oracle.TinyModel(ocfg, tensors)
        ids_t = torch.tensor(all_ids[:-1], dtype=torch.long)
        emb = torch.nn.functional.embedding(ids_t, tensors["tok_embeddings.weight"]).float().clone()
        img_positions = [pos for pos in range(span.start, span.stop) if all_ids[pos] == 10]
        assert len(img_positions) == 6
        for idx, pos in enumerate(img_positions):
            emb[pos] = streamed_patches[idx].bfloat16().float()
        # Verify break/end positions still equal vocabulary embeddings.
        for special_pos in (5, 9):
            assert all_ids[special_pos] in (12, 13)
            torch.testing.assert_close(
                emb[special_pos], tensors["tok_embeddings.weight"][all_ids[special_pos]].float(),
                atol=0, rtol=0,
            )
        # Run eager text forward starting from these streams.
        streams = emb[:, None, :].expand(-1, 3, -1)
        before = streams
        for i, op in enumerate(ocfg.pattern):
            layer = f"layers.{i - 1 if op == 'E' else i}"
            branch = layer + (".attention" if op in "M*" else ".ffn")
            conn = branch + "_connection."
            x = eager._read(streams, conn + "reader", branch + "_norm")
            if op in "M*":
                before = streams
                update, _ = (eager.gdp_layer if op == "M" else eager.attention_layer)(layer, x)
            else:
                shortcut = eager._read(before, layer + ".shortcut_moe_reader", layer + ".shortcut_moe_pre_norm")
                routed, shared = eager.moe(layer, shortcut, x)
                update = routed + shared
            streams = oracle.bf16(
                oracle.wide_write(
                    streams,
                    update,
                    tensors[conn + "writer.write_logit"],
                    tensors[conn + "writer.discount.retention_logit"],
                )
            )
        hidden = eager._read(streams, "wide_residual_readout", "norm")
        expected_logits = eager._project("output", hidden, fp32=True)[case.prefix_len - 1:].numpy()

    np.testing.assert_array_equal(
        captured.logits.view(np.uint32), expected_logits.view(np.uint32)
    )


def test_vision_fail_closed_guards(tmp_path, monkeypatch):
    torch, _ = _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M*E", vocab_size=37, index_topk=4, with_vision=True)
    _write_synthetic_snapshot(tmp_path, cfg, seed=19, shards=1, include_vision=False)
    adapter = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu")

    rgb_1x1 = bytes(28 * 28 * 3)
    good_ids = (1, 10, 13, 4, 5, 6, 7, 8, 9, 14, 15)
    axes = tuple((i, i, i) for i in range(len(good_ids) - 1))
    span = stream.Span(1, 3, rgb_1x1)
    case = stream.Case("v-missing", good_ids, 3, images=(span,), axes=axes)

    # Missing vision weights in snapshot must fail closed.
    with pytest.raises(ValueError, match="vision"):
        stream.capture(adapter, [case])

    # Custom encoder works, but rejects bad shapes, bad token layouts, stray [IMG], and bad axes.
    def good_encoder(sp, dtype):
        return torch.ones(1, cfg.dim, dtype=dtype)

    adapter_custom = nemochonk.NemoChonk.from_snapshot(
        tmp_path, device="cpu", image_encoder=good_encoder
    )
    out = stream.capture(adapter_custom, [case])
    assert out.logits.shape == (8, cfg.vocab_size)

    # Bad token layout inside span (missing IMG_END=13).
    bad_term = replace(case, ids=(1, 10, 12, 4, 5, 6, 7, 8, 9, 14, 15))
    with pytest.raises(ValueError, match="image"):
        stream.capture(adapter_custom, [bad_term])

    # Stray [IMG]=10 outside image span.
    stray = replace(case, ids=(10, 10, 13, 4, 5, 6, 7, 8, 9, 14, 15))
    with pytest.raises(ValueError, match="image"):
        stream.capture(adapter_custom, [stray])

    # Non-sequential axes for NemoChonk.
    bad_axes = replace(case, axes=((0, 0, 1), *axes[1:]))
    with pytest.raises(ValueError, match="position"):
        stream.capture(adapter_custom, [bad_axes])

    # Wrong custom encoder output shape.
    bad_enc = nemochonk.NemoChonk.from_snapshot(
        tmp_path, device="cpu", image_encoder=lambda sp, dt: torch.ones(2, cfg.dim, dtype=dt)
    )
    with pytest.raises(ValueError, match="image"):
        stream.capture(bad_enc, [case])


def test_resumable_capture_interrupt_and_resume_bitwise_identical(tmp_path, monkeypatch):
    _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M-M*EME", vocab_size=37, index_topk=3)
    snap = tmp_path / "snap"
    snap.mkdir()
    _write_synthetic_snapshot(snap, cfg, seed=88, shards=2)

    cases = (
        stream.Case("r1", (2, 8, 14, 20, 26, 32, 1, 7, 13, 19, 25, 31, 4), 5),
        stream.Case("r2", (9, 3, 17, 24, 6, 15, 22, 11, 5, 18, 28, 30, 12, 16), 6),
    )
    baseline_adapter = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    expected = stream.capture(baseline_adapter, cases, arm="native")

    ckpt = tmp_path / "ckpt"
    loaded_first: list[int] = []
    adapter1 = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    orig_layer1 = adapter1.layer

    def interrupt_at_3(index):
        if index == 3:
            raise KeyboardInterrupt("simulated preemption")
        loaded_first.append(index)
        return orig_layer1(index)

    monkeypatch.setattr(adapter1, "layer", interrupt_at_3)
    with pytest.raises(KeyboardInterrupt):
        nemochonk.capture_resumable(adapter1, cases, arm="native", checkpoint_dir=ckpt)
    assert loaded_first == [0, 1, 2]
    state = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))
    assert state["completed_visit"] == 2

    # Resume from visit 3 and interrupt again at visit 5.
    loaded_second: list[int] = []
    adapter2 = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    orig_layer2 = adapter2.layer

    def interrupt_at_5(index):
        if index == 5:
            raise KeyboardInterrupt("second preemption")
        loaded_second.append(index)
        return orig_layer2(index)

    monkeypatch.setattr(adapter2, "layer", interrupt_at_5)
    with pytest.raises(KeyboardInterrupt):
        nemochonk.capture_resumable(adapter2, cases, arm="native", checkpoint_dir=ckpt)
    assert loaded_second == [3, 4]

    # Finish from visit 5 onward.
    loaded_third: list[int] = []
    adapter3 = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    orig_layer3 = adapter3.layer

    def track_finish(index):
        loaded_third.append(index)
        return orig_layer3(index)

    monkeypatch.setattr(adapter3, "layer", track_finish)
    resumed = nemochonk.capture_resumable(adapter3, cases, arm="native", checkpoint_dir=ckpt)
    assert loaded_third == [5, 6]
    assert resumed.keys == expected.keys
    assert resumed.decisions == expected.decisions
    np.testing.assert_array_equal(resumed.logits.view(np.uint32), expected.logits.view(np.uint32))

    # Re-calling on a completed checkpoint skips all layers and still returns exact logits.
    loaded_fourth: list[int] = []
    adapter4 = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    orig_layer4 = adapter4.layer

    def track_done(index):
        loaded_fourth.append(index)
        return orig_layer4(index)

    monkeypatch.setattr(adapter4, "layer", track_done)
    cached = nemochonk.capture_resumable(adapter4, cases, arm="native", checkpoint_dir=ckpt)
    assert loaded_fourth == []
    np.testing.assert_array_equal(cached.logits.view(np.uint32), expected.logits.view(np.uint32))


def test_resumable_checkpoint_rejects_corruption_and_mismatches(tmp_path, monkeypatch):
    _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M*E", vocab_size=37, index_topk=3)
    snap = tmp_path / "snap"
    snap.mkdir()
    _write_synthetic_snapshot(snap, cfg, seed=12, shards=1)
    adapter = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    cases = (stream.Case("c0", (1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16), 4),)

    ckpt = tmp_path / "ckpt"
    nemochonk.capture_resumable(adapter, cases, arm="native", checkpoint_dir=ckpt)

    # Wrong arm must fail closed.
    with pytest.raises(ValueError, match="identity|arm"):
        nemochonk.capture_resumable(adapter, cases, arm="fp32", checkpoint_dir=ckpt)

    # Different cases must fail closed.
    other = (replace(cases[0], case_id="c1"),)
    with pytest.raises(ValueError, match="identity"):
        nemochonk.capture_resumable(adapter, other, arm="native", checkpoint_dir=ckpt)

    # Symlink checkpoint directory must fail closed.
    link = tmp_path / "ckpt-link"
    link.symlink_to(ckpt, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink|checkpoint"):
        nemochonk.capture_resumable(adapter, cases, arm="native", checkpoint_dir=link)

    # Bit-flip in active hidden file must fail digest check.
    state_doc = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))
    hidden_path = ckpt / state_doc["hidden_file"]
    original_hidden = hidden_path.read_bytes()
    corrupted = bytearray(original_hidden)
    corrupted[0] ^= 1
    hidden_path.write_bytes(bytes(corrupted))
    with pytest.raises(ValueError, match="digest|hidden"):
        nemochonk.capture_resumable(adapter, cases, arm="native", checkpoint_dir=ckpt)
    hidden_path.write_bytes(original_hidden)

    # Corrupted active routes file must fail digest check.
    routes_path = ckpt / state_doc["routes_file"]
    original_routes = routes_path.read_bytes()
    routes_path.write_bytes(original_routes + b" ")
    with pytest.raises(ValueError, match="digest|routes"):
        nemochonk.capture_resumable(adapter, cases, arm="native", checkpoint_dir=ckpt)
    routes_path.write_bytes(original_routes)


def test_kldgt001_wire_and_cache_compatibility(tmp_path, monkeypatch):
    _require_torch()
    _clean_env(monkeypatch)
    # Use vocab=270 (> 256) so compact top-256 + anchor validation runs end-to-end too.
    cfg = _tiny_config(pattern="M*E", vocab_size=270, index_topk=3)
    snap = tmp_path / "snap"
    snap.mkdir()
    _write_synthetic_snapshot(snap, cfg, seed=73, shards=2)
    adapter = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")

    # Build 12 sequences across 6 categories (96 rows = 16 anchors per category) for full + compact checks.
    raw_cases = []
    row_keys = []
    categories = []
    for seq in range(12):
        cat = seq % 6
        prefix_len = 5 + (seq % 3)
        ids = tuple((seq * 17 + i * 11 + 3) % cfg.vocab_size for i in range(prefix_len + 8))
        raw_cases.append(stream.Case(f"seq-{seq}", ids, prefix_len))
        ids_arr = np.asarray(ids, dtype="<u4")
        case_doc = dict(
            case_id=seq,
            prefix_len=prefix_len,
            family="nemochonk",
            category=kld_inputs.policy.categories("nemochonk")[cat],
            messages=[dict(role="user", content=f"seq {seq}")],
            tools=[],
            image_specs=[],
            expected_spans=[],
            render_options={"frame": "native"},
        )
        for step in range(8):
            pos = kld_inputs.position(case_doc, ids_arr, step)
            row_keys.append(kld_inputs.row(case_doc, ids_arr, pos))
            categories.append(cat)

    row_keys_t = tuple(row_keys)
    hashes = tuple(bytes([i + 1]) * 32 for i in range(4))
    pair = stream.precision_pair(adapter, raw_cases)

    # 1. Full KLDGT001 matrix write + read verification for both NATIVE and FP32 roles.
    native_path = tmp_path / "reference.kld"
    fp32_path = tmp_path / "fp32.kld"
    nemochonk.write_kld_capture(native_path, kld_rows.NATIVE, hashes, row_keys_t, pair.native)
    nemochonk.write_kld_capture(fp32_path, kld_rows.FP32, hashes, row_keys_t, pair.fp32)
    read_native = kld_rows.read_rows(native_path, kld_rows.NATIVE, hashes, row_keys_t, vocab=cfg.vocab_size)
    read_fp32 = kld_rows.read_rows(fp32_path, kld_rows.FP32, hashes, row_keys_t, vocab=cfg.vocab_size)
    np.testing.assert_array_equal(read_native.view(np.uint32), pair.native.logits.view(np.uint32))
    np.testing.assert_array_equal(read_fp32.view(np.uint32), pair.fp32.logits.view(np.uint32))

    # 2. Per-sequence 8-row KLDGT001 wire encoding + kld_capture.Cache verification.
    seq0_keys = row_keys_t[:8]
    wire_block = nemochonk.encode_kld_sequence(
        kld_rows.NATIVE, hashes, seq0_keys, pair.native.logits[:8], vocab=cfg.vocab_size
    )
    assert len(wire_block) == kld_rows.byte_size(8, cfg.vocab_size)
    assert wire_block[:8] == b"KLDGT001"
    decoded = kld_rows.decode_sequence(wire_block, kld_rows.NATIVE, hashes, seq0_keys, cfg.vocab_size)
    np.testing.assert_array_equal(decoded.view(np.uint32), pair.native.logits[:8].view(np.uint32))

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(mode=0o700)
    cache = kld_capture.Cache(cache_dir, kld_rows.NATIVE, hashes, cfg.vocab_size, identity={"family": "nemochonk"})
    nemochonk.write_kld_sequence_blocks(cache, row_keys_t, pair.native)
    for seq in range(12):
        part = row_keys_t[seq * 8:(seq + 1) * 8]
        cached_block = cache.get(part)
        assert cached_block is not None
        np.testing.assert_array_equal(
            cached_block.view(np.uint32), pair.native.logits[seq * 8:(seq + 1) * 8].view(np.uint32)
        )

    # 3. Compact top-256 + anchor compatibility.
    compact_root = tmp_path / "bundle"
    compact_root.mkdir()
    selected = kld_rows.write_compact(compact_root, pair.native.logits, pair.fp32.logits, categories)
    assert len(selected) == 96
    c_native, c_fp32, c_anchors = kld_rows.read_compact(compact_root, categories, cfg.vocab_size)
    np.testing.assert_array_equal(c_anchors.view(np.uint32), pair.native.logits[selected].view(np.uint32))
    assert len(c_native) == len(c_fp32) == 96

    # 4. Route metadata matches kld_inputs.ROUTE_FIELDS contract.
    routes_meta = nemochonk.route_metadata(pair.native)
    assert len(routes_meta) == 96
    for rec in routes_meta:
        assert set(rec) == set(kld_inputs.ROUTE_FIELDS)
        assert rec["route_k"] == cfg.num_experts_per_tok
        assert rec["route_visit"] == 2
        assert 0.0 <= rec["route_gap"] <= 2.0
        assert len(rec["route_ids"]) == 2 and rec["route_ids"][0] != rec["route_ids"][1]

    # 5. Misaligned keys must fail closed in write_kld_capture.
    bad_keys = (row_keys_t[0]._replace(label=(row_keys_t[0].label + 1) % cfg.vocab_size), *row_keys_t[1:])
    with pytest.raises(ValueError, match="alignment|label"):
        nemochonk.write_kld_capture(tmp_path / "bad.kld", kld_rows.NATIVE, hashes, bad_keys, pair.native)


def test_quantization_formats_and_gemm_mode_consistency(tmp_path, monkeypatch):
    torch, _ = _require_torch()
    _clean_env(monkeypatch)
    from tools.kld_reference import nemochonk_ops as ops

    # UE8M0 scale byte 255 must fail closed.
    packed = torch.zeros((2, 16), dtype=torch.uint8)
    bad_scale = torch.tensor([[255], [127]], dtype=torch.uint8)
    with pytest.raises(ValueError, match="UE8M0"):
        ops.dequant_mxfp4(packed, bad_scale)

    # Non-power-of-two, zero, and negative FP32 qscale_weight must fail closed.
    w = torch.randn((2, 32), dtype=torch.bfloat16)
    for bad in (0.0, -1.0, 0.75, math.inf, math.nan):
        with pytest.raises(ValueError, match="powers of two"):
            ops.quant_mxfp8(w, torch.full((2, 1), bad, dtype=torch.float32))

    # Multi-group fp8_cache handles all-zero groups without NaN and preserves amax_floor.
    x = torch.zeros((2, 256), dtype=torch.float32)
    x[0, 128] = 448.0
    raw, scales = ops.fp8_cache(x, group=128, amax_floor=0.0)
    assert scales[0, 0].item() == 0.0 and scales[0, 1].item() == 1.0
    assert bool(raw[0, :128].eq(0).all()) and raw[0, 128].item() == 126

    # GDP decay lower_bound clamps negative log decays cleanly.
    ld = ops.gdp_log_decay(torch.tensor([[10.0, -1.0]]), torch.tensor([1.0, 1.0]), torch.zeros(2), lower_bound=-5.0)
    assert ld[0, 0].item() == -5.0 and ld[0, 1].item() > -5.0

    # row_wise=False (ROCm/GPU GEMM path) agrees tightly with row_wise=True (CPU GEMV path) and is repeatable.
    cfg = _tiny_config(pattern="M-M*EME", vocab_size=37, index_topk=3)
    _write_synthetic_snapshot(tmp_path, cfg, seed=31, shards=1)
    a_mv = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu", row_wise=True)
    a_mm = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu", row_wise=False)
    case = stream.Case("gemm-eq", (2, 7, 13, 19, 25, 31, 4, 10, 16, 22, 28, 34, 5), 5)
    cap_mv = stream.capture(a_mv, [case], arm="native")
    cap_mm = stream.capture(a_mm, [case], arm="native")
    cap_mm_rep = stream.capture(a_mm, [case], arm="native")
    np.testing.assert_array_equal(cap_mm.logits.view(np.uint32), cap_mm_rep.logits.view(np.uint32))
    np.testing.assert_allclose(cap_mm.logits, cap_mv.logits, rtol=0, atol=1e-4)


def test_resumable_capture_spills_with_bounded_memory(tmp_path, monkeypatch):
    _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M*E", vocab_size=37, index_topk=3)
    snap = tmp_path / "snap"
    snap.mkdir()
    _write_synthetic_snapshot(snap, cfg, seed=17, shards=1)
    adapter = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    case = stream.Case("spill-ckpt", (3, 9, 15, 21, 27, 33, 5, 11, 17, 23, 29, 35, 1), 5)
    ckpt = tmp_path / "ckpt"
    expected = stream.capture(adapter, [case], arm="native")
    actual = nemochonk.capture_resumable(adapter, [case], arm="native", checkpoint_dir=ckpt, memory_bytes=1)
    np.testing.assert_array_equal(actual.logits.view(np.uint32), expected.logits.view(np.uint32))
    state_doc = json.loads((ckpt / "state.json").read_text(encoding="utf-8"))
    assert sorted(p.name for p in ckpt.iterdir()) == sorted([
        state_doc["hidden_file"], state_doc["routes_file"], "state.json"
    ])


def test_isolation_and_schema_guards(tmp_path, monkeypatch):
    _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M-E"[:2], vocab_size=37, index_topk=3)
    snap = tmp_path / "snap"
    snap.mkdir()
    _write_synthetic_snapshot(snap, cfg, seed=5, shards=1)
    adapter = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    case = stream.Case("iso", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), 4)

    # CRUCIBLE_* env override must fail closed.
    with monkeypatch.context() as patch:
        patch.setenv("CRUCIBLE_EXACT", "1")
        with pytest.raises(ValueError, match="environment"):
            stream.capture(adapter, [case])

    # Reduced FP32 matmul precision must fail closed.
    prev_prec = adapter.torch.get_float32_matmul_precision()
    try:
        adapter.torch.set_float32_matmul_precision("high")
        with pytest.raises(ValueError, match="matmul precision"):
            stream.capture(adapter, [case])
    finally:
        adapter.torch.set_float32_matmul_precision(prev_prec)

    # Wrong tensor dtype in shard must fail closed during schema validation.
    from safetensors import safe_open
    from safetensors.torch import save_file

    bad_dtype_snap = tmp_path / "bad_dtype"
    bad_dtype_snap.mkdir()
    _write_synthetic_snapshot(bad_dtype_snap, cfg, seed=5, shards=1)
    shard = bad_dtype_snap / "consolidated-00001-of-00001.safetensors"
    with safe_open(shard, framework="pt", device="cpu") as f:
        tmap = {k: f.get_tensor(k) for k in f.keys()}
    tmap["output.weight"] = tmap["output.weight"].float()
    save_file(tmap, shard)
    with pytest.raises(ValueError, match="metadata mismatch"):
        nemochonk.NemoChonk.from_snapshot(bad_dtype_snap)

    # Duplicate key in params.json must fail closed.
    bad_snap = tmp_path / "dup"
    bad_snap.mkdir()
    (bad_snap / "params.json").write_text('{"dim": 64, "dim": 64}', encoding="utf-8")
    (bad_snap / "consolidated.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate|empty"):
        nemochonk.NemoChonk.from_snapshot(bad_snap)

    # Path traversal in shard weight_map must fail closed.
    trav = tmp_path / "trav"
    trav.mkdir()
    (trav / "params.json").write_text(json.dumps(cfg.to_params()), encoding="utf-8")
    (trav / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"tok_embeddings.weight": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid|outside"):
        nemochonk.NemoChonk.from_snapshot(trav)


def test_kldgt001_sequence_encoder_works_without_torch():
    from tools.qualification import kld_gt

    nano = kld_gt.plan("nemochonk")
    cfg = nemochonk.NemoChonkConfig.from_params(_official_nano_params())
    assert nano["vocabulary"] == cfg.vocab_size == 262144
    assert nano["reference_bytes"] == kld_rows.byte_size(1024, cfg.vocab_size)
    assert len(cfg.pattern) == kld_inputs.ROUTERS["nemochonk"][2] == 72

    vocab = 16
    hashes = tuple(bytes([i + 1]) * 32 for i in range(4))
    keys = tuple(
        kld_rows.Row(i, 0, 10 + i, i % vocab, 0, int(i > 0), 0, i, bytes([i]) * 32)
        for i in range(8)
    )
    logits = np.arange(8 * vocab, dtype="<f4").reshape(8, vocab)
    blob = nemochonk.encode_kld_sequence(kld_rows.NATIVE, hashes, keys, logits, vocab=vocab)
    assert len(blob) == kld_rows.byte_size(8, vocab)
    assert blob[:32] == struct.pack("<8s6I", b"KLDGT001", 1, kld_rows.NATIVE, 8, vocab, 64, 1)
    decoded = kld_rows.decode_sequence(blob, kld_rows.NATIVE, hashes, keys, vocab)
    np.testing.assert_array_equal(decoded, logits)


def test_crucible_ref_plan_matches_nemochonk_config():
    pytest.importorskip("cryptography")
    from tools import crucible_ref

    plan = crucible_ref.dispatch(crucible_ref.parser().parse_args(["plan", "--family", "nemochonk"]))
    nano = plan["families"]["nemochonk"]
    cfg = nemochonk.NemoChonkConfig.from_params(_official_nano_params())
    assert nano["vocabulary"] == cfg.vocab_size == 262144
    assert nano["reference_bytes"] == kld_rows.byte_size(1024, cfg.vocab_size)


def test_h1_interrupt_mid_checkpoint_save_preserves_prior_generation(tmp_path, monkeypatch):
    _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M-M*EME", vocab_size=37, index_topk=3)
    snap = tmp_path / "snap"
    snap.mkdir()
    _write_synthetic_snapshot(snap, cfg, seed=21, shards=1)
    cases = (stream.Case("mid-save", (2, 8, 14, 20, 26, 32, 1, 7, 13, 19, 25, 31, 4), 5),)

    adapter = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    expected = stream.capture(adapter, cases, arm="native")

    ckpt = tmp_path / "ckpt"
    orig_atomic_write = nemochonk._atomic_write
    routes_writes = 0

    def fail_on_third_routes_write(path: Path, data: bytes) -> None:
        nonlocal routes_writes
        if "routes" in path.name:
            routes_writes += 1
            if routes_writes == 3:
                raise KeyboardInterrupt("crash after hidden write, before routes/state commit")
        orig_atomic_write(path, data)

    monkeypatch.setattr(nemochonk, "_atomic_write", fail_on_third_routes_write)
    with pytest.raises(KeyboardInterrupt):
        nemochonk.capture_resumable(adapter, cases, arm="native", checkpoint_dir=ckpt)

    # Prior committed checkpoint must still resume cleanly to bitwise-identical results.
    monkeypatch.setattr(nemochonk, "_atomic_write", orig_atomic_write)
    resumed = nemochonk.capture_resumable(adapter, cases, arm="native", checkpoint_dir=ckpt)
    assert resumed.keys == expected.keys
    assert resumed.decisions == expected.decisions
    np.testing.assert_array_equal(resumed.logits.view(np.uint32), expected.logits.view(np.uint32))
    # Only the latest committed generation files + state.json may remain.
    remaining = sorted(p.name for p in ckpt.iterdir())
    assert len(remaining) == 3 and "state.json" in remaining


def test_h2_default_row_wise_true_and_prefix_parity_repros(tmp_path, monkeypatch):
    torch, _ = _require_torch()
    _clean_env(monkeypatch)

    # Repro 1 (native, 16 experts, prefix_len=24, seed=1) + default row_wise=True even for non-CPU device.
    cfg_native = nemochonk.NemoChonkConfig(
        dim=64, vocab_size=37, pattern="M-M*EME", n_heads=2, head_dim=256, dense_dim=128,
        gdp_heads=2, gdp_key_dim=16, gdp_value_dim=8, index_heads=2, index_dim=128, index_topk=3,
        num_experts=16, num_experts_per_tok=2, expert_hidden_dim=64, latent_dim=32,
    )
    snap1 = tmp_path / "snap1"
    snap1.mkdir()
    _write_synthetic_snapshot(snap1, cfg_native, seed=1, shards=1)
    adapter_native = nemochonk.NemoChonk.from_snapshot(snap1, device="cpu")
    assert adapter_native.row_wise is True
    # Verify non-CPU device object still defaults row_wise=True without touching GPU hardware.
    meta_adapter = nemochonk.NemoChonk(
        cfg_native, nemochonk.Shards(snap1), device=torch.device("meta"), validate_schema=False
    )
    assert meta_adapter.row_wise is True

    case1 = stream.Case("h2-native", tuple((i * 5 + 3) % 37 for i in range(24 + 8)), 24)
    cap1 = stream.capture(adapter_native, [case1], arm="native")
    for row in range(8):
        stream.verify_prefix(adapter_native, case1, cap1, row, arm="native")
    chunked1 = stream.capture(
        nemochonk.NemoChonk.from_snapshot(snap1, device="cpu", full_sequence=False),
        [case1], arm="native", block_size=1,
    )
    np.testing.assert_array_equal(cap1.logits.view(np.uint32), chunked1.logits.view(np.uint32))

    # Repro 2 (fp32, dim=256, prefix_len=64, seed=77).
    cfg_fp32 = nemochonk.NemoChonkConfig(
        dim=256, vocab_size=37, pattern="M*E", n_heads=2, head_dim=256, dense_dim=256,
        gdp_heads=2, gdp_key_dim=16, gdp_value_dim=8, index_heads=2, index_dim=128, index_topk=4,
        num_experts=4, num_experts_per_tok=2, expert_hidden_dim=64, latent_dim=32,
    )
    snap2 = tmp_path / "snap2"
    snap2.mkdir()
    _write_synthetic_snapshot(snap2, cfg_fp32, seed=77, shards=1)
    adapter_fp32 = nemochonk.NemoChonk.from_snapshot(snap2, device="cpu")
    case2 = stream.Case("h2-fp32", tuple((i * 11 + 1) % 37 for i in range(64 + 8)), 64)
    cap2 = stream.capture(adapter_fp32, [case2], arm="fp32")
    for row in range(8):
        stream.verify_prefix(adapter_fp32, case2, cap2, row, arm="fp32")


def test_m1_sparse_mqa_and_dsa_prefix_bitwise_invariant_below_topk(tmp_path, monkeypatch):
    torch, _ = _require_torch()
    _clean_env(monkeypatch)
    from tools.kld_reference import nemochonk_ops as ops

    # Direct sparse_mqa / blocked_dsa_attention check when vis_end <= index_topk.
    gen = torch.Generator().manual_seed(0)
    total_len = 16
    prefix_len = 8
    index_topk = 64  # strictly larger than total_len so vis_end <= index_topk
    q = torch.randn(total_len, 2, 256, generator=gen)
    k = torch.randn(total_len, 256, generator=gen)
    v = torch.randn(total_len, 256, generator=gen)
    iq = torch.randn(total_len, 2, 128, generator=gen)
    ik = torch.randn(total_len, 128, generator=gen)
    iw = torch.randn(total_len, 2, generator=gen)

    # Direct sparse_mqa padding-width invariance check (width 16 vs width 24 with -1 pads).
    idx16 = torch.full((4, 16), -1, dtype=torch.long)
    idx24 = torch.full((4, 24), -1, dtype=torch.long)
    for r in range(4):
        idx16[r, :r + 1] = torch.arange(r + 1)
        idx24[r, :r + 1] = torch.arange(r + 1)
    mqa16 = ops.sparse_mqa(q[:4], k, v, idx16, row_wise=True)
    mqa24 = ops.sparse_mqa(q[:4], k, v, idx24, row_wise=True)
    np.testing.assert_array_equal(mqa16.numpy().view(np.uint32), mqa24.numpy().view(np.uint32))

    full_out = ops.blocked_dsa_attention(
        q, k, v, iq, ik, iw, start_pos=0, index_topk=index_topk,
        index_query_block=32, attn_query_block=16, row_wise=True,
    )
    for p in range(prefix_len, total_len):
        short_out = ops.blocked_dsa_attention(
            q[:p], k[:p], v[:p], iq[:p], ik[:p], iw[:p], start_pos=0, index_topk=index_topk,
            index_query_block=32, attn_query_block=16, row_wise=True,
        )
        np.testing.assert_array_equal(
            full_out[p - 1].numpy().view(np.uint32), short_out[p - 1].numpy().view(np.uint32)
        )

    # Full adapter verify_prefix with index_topk > sequence length in both arms.
    cfg = _tiny_config(pattern="*E", vocab_size=37, index_topk=64)
    _write_synthetic_snapshot(tmp_path, cfg, seed=99, shards=1)
    adapter = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu")
    case = stream.Case("m1-dsa", tuple((i * 3 + 5) % 37 for i in range(16 + 8)), 16)
    for arm in ("native", "fp32"):
        cap = stream.capture(adapter, [case], arm=arm)
        for row in range(8):
            stream.verify_prefix(adapter, case, cap, row, arm=arm)


def test_m2_checkpoint_hardening_guards(tmp_path, monkeypatch):
    _require_torch()
    _clean_env(monkeypatch)
    cfg = _tiny_config(pattern="M*E", vocab_size=37, index_topk=3)
    snap = tmp_path / "snap"
    snap.mkdir()
    _write_synthetic_snapshot(snap, cfg, seed=14, shards=1)
    adapter = nemochonk.NemoChonk.from_snapshot(snap, device="cpu")
    cases = (stream.Case("m2", (1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16), 4),)

    # 1. Invalid memory_bytes (0, -1, True) and invalid adapter dimensions must fail closed.
    for bad_mem in (0, -1, True):
        with pytest.raises(ValueError, match="memory"):
            nemochonk.capture_resumable(adapter, cases, checkpoint_dir=tmp_path / "mem", memory_bytes=bad_mem)
    for bad_attr in ({"visits": ()}, {"width": 0}, {"vocab_size": 0}):
        dummy = type("BadAdapter", (), {"visits": (0,), "width": 64, "vocab_size": 37, **bad_attr})()
        with pytest.raises(ValueError, match="adapter dimensions"):
            nemochonk.capture_resumable(dummy, cases, checkpoint_dir=tmp_path / "dims")

    # 2. Existing checkpoint_dir with open permissions (0o755) must fail closed.
    public_dir = tmp_path / "public_ckpt"
    public_dir.mkdir(mode=0o755)
    os.chmod(public_dir, 0o755)
    with pytest.raises(ValueError, match="private|permission|mode"):
        nemochonk.capture_resumable(adapter, cases, checkpoint_dir=public_dir)

    # 3. Symlink state.json (valid target and dangling) must fail closed.
    ckpt = tmp_path / "ckpt"
    nemochonk.capture_resumable(adapter, cases, checkpoint_dir=ckpt)
    state_path = ckpt / "state.json"
    real_state = tmp_path / "outside_state.json"
    real_state.write_bytes(state_path.read_bytes())
    state_path.unlink()
    state_path.symlink_to(real_state)
    with pytest.raises(ValueError, match="symlink|checkpoint"):
        nemochonk.capture_resumable(adapter, cases, checkpoint_dir=ckpt)
    state_path.unlink()
    state_path.symlink_to(tmp_path / "missing_target.json")
    with pytest.raises(ValueError, match="symlink|checkpoint"):
        nemochonk.capture_resumable(adapter, cases, checkpoint_dir=ckpt)
    state_path.unlink()
    state_path.write_bytes(real_state.read_bytes())

    # 4. Changing row_wise, block_size, or mixing slot pairs must fail closed on resume.
    other_rw = nemochonk.NemoChonk.from_snapshot(snap, device="cpu", row_wise=False)
    with pytest.raises(ValueError, match="identity"):
        nemochonk.capture_resumable(other_rw, cases, checkpoint_dir=ckpt)
    with pytest.raises(ValueError, match="identity"):
        nemochonk.capture_resumable(adapter, cases, checkpoint_dir=ckpt, block_size=4)
    from tools.kld_reference import schema as kld_schema

    tampered = json.loads(state_path.read_text(encoding="utf-8"))
    tampered["routes_file"] = "routes.1.json" if tampered["hidden_file"] == "hidden.0.f32" else "routes.0.json"
    state_path.write_bytes(kld_schema.canonical(tampered))
    with pytest.raises(ValueError, match="slot"):
        nemochonk.capture_resumable(adapter, cases, checkpoint_dir=ckpt)

    # 5. Failing os.replace inside _atomic_write / _atomic_write_stream cleans up temp files.
    replace_dir = tmp_path / "replace_fail"
    replace_dir.mkdir(mode=0o700)
    monkeypatch.setattr(os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("injected replace error")))
    with pytest.raises(OSError, match="injected"):
        nemochonk._atomic_write(replace_dir / "target.json", b"{}")
    assert list(replace_dir.iterdir()) == []
    with pytest.raises(OSError, match="injected"):
        nemochonk._atomic_write_stream(replace_dir / "target.f32", stream.BytesIO(b"1234"))
    assert list(replace_dir.iterdir()) == []


def test_m3_schema_relative_path_roundtrip_and_direct_validation(tmp_path, monkeypatch):
    from tools.kld_reference import nemochonk_schema as nschema

    # 1. to_params round-trips dsa.amax_floor and vision.norm_eps.
    vcfg = nemochonk.VisionConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        norm_eps=2e-5,
    )
    cfg = replace(_tiny_config(with_vision=False), index_amax_floor=1e-10, vision=vcfg)
    params = cfg.to_params()
    assert params["dsa"]["amax_floor"] == pytest.approx(1e-10)
    assert params["vision_encoder"]["norm_eps"] == pytest.approx(2e-5)
    parsed = nemochonk.NemoChonkConfig.from_params(params)
    assert parsed == cfg

    # 2. load_snapshot_config works on a relative Path.
    snap = tmp_path / "rel_snap"
    snap.mkdir()
    (snap / "params.json").write_text(json.dumps(params), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    loaded = nschema.load_snapshot_config(Path("rel_snap"))
    assert loaded == cfg

    # 3. Direct constructor validation rejects invalid floats and negative token IDs.
    with pytest.raises(ValueError):
        nemochonk.VisionConfig(image_token_id=-1)
    with pytest.raises(ValueError):
        nemochonk.VisionConfig(rope_theta=0.0)
    with pytest.raises(ValueError):
        nemochonk.VisionConfig(norm_eps=0.0)
    with pytest.raises(ValueError):
        nemochonk.VisionConfig(norm_eps=-1e-5)
    for bad_kwargs in (
        {"clamp_scale": 0.0},
        {"clamp_scale": -1.0},
        {"norm_eps": 0.0},
        {"index_norm_eps": 0.0},
        {"index_amax_floor": -1e-6},
        {"routed_scale": 0.0},
        {"max_forget": -0.1},
        {"max_forget": 1.5},
        {"gdp_decay_lower_bound": math.nan},
    ):
        with pytest.raises(ValueError):
            replace(cfg, **bad_kwargs)


def test_l1_focused_ops_and_split_vision_span(tmp_path, monkeypatch):
    torch, _ = _require_torch()
    _clean_env(monkeypatch)
    from tools.kld_reference import nemochonk_ops as ops
    from tests.nemochonk import test_vision_parity as vp

    # 1. fp8_cache with amax_floor > 0 produces a positive power-of-two scale on all-zero groups.
    zeros = torch.zeros((2, 128), dtype=torch.float32)
    raw, scales = ops.fp8_cache(zeros, group=128, amax_floor=1e-10)
    assert bool(raw.eq(0).all())
    assert bool((scales > 0.0).all()) and bool(torch.isfinite(scales).all())

    # 2. route_experts with bias_space="logit" ranks by logits + bias before sigmoid.
    logits = torch.tensor([[0.0, 1.0, 2.0, -1.0]])
    bias = torch.tensor([5.0, 0.0, 0.0, 0.0])
    ids, weights, ranking = ops.route_experts(logits, bias, topk=2, routed_scale=3.16, bias_space="logit")
    assert ids.tolist() == [[0, 2]]
    expected_rank = logits + bias
    torch.testing.assert_close(ranking, expected_rank)
    raw_sel = logits.sigmoid().gather(1, ids)
    torch.testing.assert_close(weights, raw_sel / raw_sel.sum(dim=-1, keepdim=True) * 3.16)

    # 3. Vision span split across multiple embedding blocks (block_size=3) matches unsplit capture bit-for-bit.
    cfg = _tiny_config(pattern="M*E", vocab_size=37, index_topk=5, with_vision=True)
    _write_synthetic_snapshot(tmp_path, cfg, seed=315, shards=2, include_vision=True)
    rng = np.random.default_rng(78)
    rgb = rng.integers(0, 256, size=(56, 84, 3), dtype=np.uint8)
    img_tokens = tuple(vp.mistral_image_tokens(3, 2))
    all_ids = (1, 5, *img_tokens, 7, 8, 2, 4, 6, 9, 14, 15, 16, 17)
    span = stream.Span(2, 2 + len(img_tokens), rgb.tobytes())
    axes = tuple((i, i, i) for i in range(len(all_ids) - 1))
    case = stream.Case("vision-split", all_ids, 2 + len(img_tokens) + 2, images=(span,), axes=axes)

    adapter = nemochonk.NemoChonk.from_snapshot(tmp_path, device="cpu")
    unsplit = stream.capture(adapter, [case], arm="native", block_size=32)
    split = stream.capture(adapter, [case], arm="native", block_size=3)
    np.testing.assert_array_equal(unsplit.logits.view(np.uint32), split.logits.view(np.uint32))
    assert unsplit.decisions == split.decisions


def test_vtf05_nemochonk_schema_bounds_mxfp4_columns_nan_and_json_types(tmp_path):
    from tools.kld_reference import nemochonk_schema as nschema

    # 1. int_field enforces sane upper bounds to prevent billion-iteration hangs/OOM.
    with pytest.raises(ValueError):
        nschema.int_field(10**9, "num_experts")

    huge_experts = _official_nano_params()
    huge_experts["moe"]["num_experts"] = 10**9
    with pytest.raises(ValueError):
        nschema.NemoChonkConfig.from_params(huge_experts)

    huge_vis = _official_nano_params()
    huge_vis["vision_encoder"]["num_hidden_layers"] = 10**9
    with pytest.raises(ValueError):
        nschema.NemoChonkConfig.from_params(huge_vis)

    huge_layers = _official_nano_params()
    huge_layers["n_layers"] = 10**9
    with pytest.raises(ValueError):
        nschema.NemoChonkConfig.from_params(huge_layers)

    # 2. expert_hidden_dim must itself be a multiple of 32 (not just shared_dim = expert_hidden_dim * num_shared).
    for bad_expert_dim in (16, 48):
        with pytest.raises(ValueError, match="32|expert_hidden_dim|MX"):
            replace(_tiny_config(), expert_hidden_dim=bad_expert_dim, num_shared_experts=2)

    # 3. Non-finite JSON constants (NaN/Infinity) and non-dict root JSON must raise ValueError cleanly.
    for idx, raw in enumerate((
        '[]', '"hello"', '123', 'null',
        '{"dim": NaN}', '{"dim": Infinity}', '{"dim": -Infinity}',
    )):
        snap = tmp_path / f"bad_json_{idx}"
        snap.mkdir()
        (snap / "params.json").write_text(raw, encoding="utf-8")
        with pytest.raises(ValueError):
            nschema.read_snapshot_metadata(snap, "params.json")

    # Huge int overflow in float_field must raise ValueError, not OverflowError.
    with pytest.raises(ValueError):
        nschema.float_field(10**400, "norm_eps", strict_positive=True)

    # 4. Non-dict/wrong-type sections in from_params and Shards must raise ValueError (never TypeError/AttributeError/KeyError).
    for non_dict in ([], "bad", 123, None):
        with pytest.raises(ValueError):
            nschema.NemoChonkConfig.from_params(non_dict)
        with pytest.raises(ValueError):
            nschema.VisionConfig.from_params(non_dict)
    with pytest.raises(ValueError):
        nschema.VisionConfig.from_params({})

    base = _official_nano_params()
    type_mutations = (
        lambda d: d.__setitem__("dsa", []),
        lambda d: d.__setitem__("moe", "bad"),
        lambda d: d.__setitem__("gdp", 123),
        lambda d: d["gdp"].__setitem__("decay", []),
        lambda d: d.__setitem__("residual", []),
        lambda d: d["residual"].__setitem__("wide_residual", []),
        lambda d: d["residual"]["wide_residual"].__setitem__("retention", []),
        lambda d: d.__setitem__("quantization", []),
        lambda d: d.__setitem__("converted", []),
        lambda d: d.__setitem__("vision_encoder", []),
        lambda d: d.__setitem__("vision_encoder", "bad"),
        lambda d: d["dsa"].__setitem__("sharing", 123),
        lambda d: d["quantization"].__setitem__("block_size_out", True),
        lambda d: d["moe"].__setitem__("router_bias_space", 123),
    )
    for mutate in type_mutations:
        doc = json.loads(json.dumps(base))
        mutate(doc)
        with pytest.raises(ValueError):
            nschema.NemoChonkConfig.from_params(doc)

    # Shards must reject unhashable / non-string weight_map values cleanly with ValueError.
    bad_idx = tmp_path / "bad_idx"
    bad_idx.mkdir()
    (bad_idx / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"tok_embeddings.weight": ["unhashable.safetensors"]}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        nschema.Shards(bad_idx)


def test_r1_h1_nemochonk_read_snapshot_metadata_rejects_fifo(tmp_path, monkeypatch):
    import signal
    from tools.kld_reference import nemochonk_schema as nschema

    class _AlarmExpired(RuntimeError):
        pass

    def _on_alarm(signum, frame):
        raise _AlarmExpired("blocking open(2) deadlock detected")

    fifo_dir = tmp_path / "fifo_meta"
    fifo_dir.mkdir()
    fifo = fifo_dir / "params.json"
    os.mkfifo(fifo)

    # Simulate TOCTOU swap to FIFO right after _local() returns.
    monkeypatch.setattr(nschema, "_local", lambda root, name: fifo)
    prev = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(2)
    try:
        with pytest.raises(ValueError, match="regular"):
            nschema.read_snapshot_metadata(fifo_dir, "params.json")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)
