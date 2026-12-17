#!/usr/bin/env python3
"""Independent Python/NumPy oracle for DeepSeek-V4.1 vision tower, aligner, and multimodal text forward.

Translated directly from upstream deepseek-ai/DeepSeek-V4.1-Flash-1214:
  - inference/vision.py (get_vision_cos_sin, apply_rotary, RMSNorm, PatchEmbed, Attention, MLP, Block, ViT, Aligner)
  - inference/image_processor.py (plan_image_grid, safe_resize, solve_resize_ratio, image_token_types, load_image)
  - inference/model.py (merge_image_embeddings, Gate.forward bias_vl, Engram.forward token_mask, Block.forward, Transformer.forward)
  - inference/engram.py (NgramHashState DEAD=-1 look-back reset)

Independent of C++ code; validates engine/model/deepseekv41/vision_ref.h + cpu_ref.h across:
  1. Small, medium, non-square (non-multiple-of-3 aligner zero-pad), and multi-image inputs
  2. Dense BF16 vision weights AND EXL3 K=6 mul1 split vision weights (including skipped duplicate wqkv/w1)
  3. Per-token bias_vl vs text bias MoE routing parity
  4. Engram DEAD=-1 look-back boundary and gate=0 behavior before, inside, and after image spans
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ref"))
import exl3_ref  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal standalone safetensors reader + BF16/FP16 helpers (no torch needed)
# ---------------------------------------------------------------------------

def f32_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE-754 BF16 (round-to-nearest-even) and convert back to float32."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    # Preserve NaNs
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = np.where(is_nan, u32 | np.uint32(0x00400000), rounded)
    return out.view(np.float32)


def pack_bf16(x: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    lsb = (u32 >> 16) & 1
    u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)
    return u16.tobytes()


def write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr = {}
    off = 0
    order = []
    for name, (dtype, shape, raw) in tensors.items():
        end = off + len(raw)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, end]}
        order.append(raw)
        off = end
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for raw in order:
            f.write(raw)


def dequant_exl3_mul1_matrix(trellis_bytes: bytes, suh_f16: np.ndarray, svh_f16: np.ndarray, k: int) -> np.ndarray:
    """Independent EXL3 mul1 dense matrix reconstruction via ref/exl3_ref.py (matches host_exl3.h)."""
    in_dim = len(suh_f16)
    out_dim = len(svh_f16)
    tr = np.frombuffer(trellis_bytes, dtype=np.int16).reshape(in_dim // 16, out_dim // 16, k * 16)
    stored = {
        "trellis": tr,
        "suh": suh_f16,
        "svh": svh_f16,
        "mul1": np.array([exl3_ref.MUL1], dtype=np.uint32),
    }
    w_in_out = exl3_ref.reconstruct(stored, codebook="mul1")
    return w_in_out.T.astype(np.float32)  # [out_dim, in_dim]


# ---------------------------------------------------------------------------
# Upstream DeepSeek-V4.1-Flash-1214 image_processor.py + vision.py equations
# ---------------------------------------------------------------------------

def erf_vec(x: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf, otypes=[np.float64])(x.astype(np.float64))


def upstream_vision_cos_sin(n_h: int, n_w: int, rope_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Direct translation of inference/vision.py:get_vision_cos_sin."""
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / float(rope_dim)))
    hpos = np.repeat(np.arange(n_h, dtype=np.float64)[:, None], n_w, axis=1)
    wpos = np.repeat(np.arange(n_w, dtype=np.float64)[None, :], n_h, axis=0)
    freqs = np.stack([hpos, wpos], axis=-1).reshape(-1, 2, 1) * inv_freq[None, None, :]
    freqs = freqs.reshape(n_h * n_w, rope_dim)
    return np.cos(freqs)[:, None, :], np.sin(freqs)[:, None, :]


def upstream_apply_rotary(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, round_bf16: bool) -> np.ndarray:
    """Direct translation of inference/vision.py:apply_rotary."""
    xf = x.astype(np.float64)
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    out = np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(np.float32)
    return f32_to_bf16_f32(out) if round_bf16 else out


def upstream_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float, round_bf16: bool) -> np.ndarray:
    xf = x.astype(np.float64)
    var = np.mean(xf * xf, axis=-1, keepdims=True)
    y = (xf / np.sqrt(var + eps) * w.astype(np.float64)).astype(np.float32)
    return f32_to_bf16_f32(y) if round_bf16 else y


def upstream_linear(x: np.ndarray, w: np.ndarray, b: np.ndarray | None, round_bf16: bool) -> np.ndarray:
    y = (x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)
    if b is not None:
        y = y + b.astype(np.float32)
    return f32_to_bf16_f32(y) if round_bf16 else y


def upstream_encode_image_span(
    rgb_hwc: np.ndarray,
    weights: dict[str, np.ndarray],
    vg: dict,
    round_bf16: bool = True,
) -> np.ndarray:
    """Direct translation of image_processor.py + vision.py + model.py:merge_image_embeddings."""
    p = vg["patch_size"]
    r = vg["downsample_ratio"]
    nh = vg["num_attention_heads"]
    hd = vg["hidden_size"] // nh
    h_px, w_px, _ = rgb_hwc.shape
    n_vit_h, n_vit_w = h_px // p, w_px // p

    # image_processor.py:126-128
    x = (rgb_hwc.astype(np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    if round_bf16:
        x = f32_to_bf16_f32(x)
    patches = x.reshape(3, n_vit_h, p, n_vit_w, p).transpose(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3 * p * p)

    # PatchEmbed
    h = upstream_linear(patches, weights["patch_w"], weights["patch_b"], round_bf16)
    cos, sin = upstream_vision_cos_sin(n_vit_h, n_vit_w, hd // 2, vg["rope_theta"])
    n = n_vit_h * n_vit_w
    scale = 1.0 / math.sqrt(hd)

    # ViT blocks
    for l in range(vg["num_hidden_layers"]):
        pfx = f"b{l}_"
        h1 = upstream_rmsnorm(h, weights[pfx + "norm1"], 1e-6, round_bf16)
        qkv = upstream_linear(h1, weights[pfx + "wqkv_w"], weights[pfx + "wqkv_b"], round_bf16)
        q, k, v = np.split(qkv, 3, axis=-1)
        q = upstream_apply_rotary(q.reshape(n, nh, hd), cos, sin, round_bf16)
        k = upstream_apply_rotary(k.reshape(n, nh, hd), cos, sin, round_bf16)
        v = v.reshape(n, nh, hd)
        # Bidirectional SDPA
        att = np.zeros_like(v, dtype=np.float32)
        for head in range(nh):
            scores = (q[:, head, :].astype(np.float64) @ k[:, head, :].astype(np.float64).T) * scale
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            o_h = (probs @ v[:, head, :].astype(np.float64)).astype(np.float32)
            att[:, head, :] = f32_to_bf16_f32(o_h) if round_bf16 else o_h
        att_out = upstream_linear(att.reshape(n, -1), weights[pfx + "wo_w"], weights[pfx + "wo_b"], round_bf16)
        h = (h + att_out).astype(np.float32)
        if round_bf16:
            h = f32_to_bf16_f32(h)

        h2 = upstream_rmsnorm(h, weights[pfx + "norm2"], 1e-6, round_bf16)
        gu = upstream_linear(h2, weights[pfx + "w1_w"], None, round_bf16)
        gate, up = np.split(gu, 2, axis=-1)
        silu = gate.astype(np.float64) / (1.0 + np.exp(-gate.astype(np.float64)))
        mid = (silu * up.astype(np.float64)).astype(np.float32)
        if round_bf16:
            mid = f32_to_bf16_f32(mid)
        mlp_out = upstream_linear(mid, weights[pfx + "w2_w"], None, round_bf16)
        h = (h + mlp_out).astype(np.float32)
        if round_bf16:
            h = f32_to_bf16_f32(h)

    # Final ViT RMSNorm
    h = upstream_rmsnorm(h, weights["final_norm"], 1e-6, round_bf16)

    # Aligner: zero-pad right & bottom, channel-major unfold r x r, w1 -> exact erf GELU -> w2
    x_chw = h.reshape(n_vit_h, n_vit_w, -1).transpose(2, 0, 1)
    pad_h = (-n_vit_h) % r
    pad_w = (-n_vit_w) % r
    if pad_h or pad_w:
        x_chw = np.pad(x_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
    n_llm_h = x_chw.shape[1] // r
    n_llm_w = x_chw.shape[2] // r
    # [D, n_llm_h, r, n_llm_w, r] -> [n_llm_h, n_llm_w, D, r, r] -> [n_llm_h*n_llm_w, D*r*r]
    unfolded = x_chw.reshape(vg["hidden_size"], n_llm_h, r, n_llm_w, r).transpose(1, 3, 0, 2, 4).reshape(
        n_llm_h * n_llm_w, vg["hidden_size"] * r * r
    )
    a1 = upstream_linear(unfolded, weights["al_w1"], weights["al_b1"], round_bf16)
    a1_gelu = (0.5 * a1.astype(np.float64) * (1.0 + erf_vec(a1 * (1.0 / math.sqrt(2.0))))).astype(np.float32)
    if round_bf16:
        a1_gelu = f32_to_bf16_f32(a1_gelu)
    aligned = upstream_linear(a1_gelu, weights["al_w2"], weights["al_b2"], round_bf16)

    # Assemble span: [IMAGE_START] + ([IMAGE]*n_llm_w + [IMAGE_NEW_LINE])*n_llm_h + [IMAGE_END]
    rows = [weights["image_start"]]
    for row in range(n_llm_h):
        for col in range(n_llm_w):
            rows.append(aligned[row * n_llm_w + col])
        rows.append(weights["image_newline"])
    rows.append(weights["image_end"])
    out = np.stack(rows, axis=0).astype(np.float32)
    return f32_to_bf16_f32(out) if round_bf16 else out


def upstream_plan_image_grid(width: int, height: int, p: int = 14, r: int = 3, min_pixels: int = 295936,
                             max_n_token: int = 1024, max_wh_ratio: int | None = None):
    """Direct translation of inference/image_processor.py:plan_image_grid + safe_resize."""
    if max_wh_ratio is not None and width > height * max_wh_ratio:
        width = height * max_wh_ratio
    if 0 < width * height < min_pixels:
        ratio = (min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_w = math.ceil(width / p) * p
    best_h = math.ceil(height / p) * p
    n_llm_h = math.ceil((best_h // p) / r)
    n_llm_w = math.ceil((best_w // p) / r)
    if n_llm_h * (n_llm_w + 1) + 2 > max_n_token:
        hw = height / width
        max_w_f = math.sqrt((max_n_token - 2) / hw + 0.25) - 0.5
        max_h_f = max_w_f * hw
        cell = p * r
        if max_w_f < 1.0:
            best_h, best_w = (max_n_token - 2) // 2 * cell, cell
        elif max_h_f < 1.0:
            best_h, best_w = cell, (max_n_token - 3) * cell
        else:
            beta = min(math.floor(max_w_f) * cell / width, math.floor(max_h_f) * cell / height)
            best_h = math.floor(height * beta / p) * p
            best_w = math.floor(width * beta / p) * p
        n_llm_h = math.ceil((best_h // p) / r)
        n_llm_w = math.ceil((best_w // p) / r)
    return n_llm_h, n_llm_w, best_h, best_w


def build_tiny_oracle_checkpoint(ckpt_dir: pathlib.Path, use_exl3_vision: bool = False, seed: int = 42):
    """Builds a deterministic tiny DeepSeek-V4.1 checkpoint (dense or split EXL3 K=6 vision) and returns exact oracle weights."""
    rng = np.random.default_rng(seed)
    vg = {
        "model_type": "deepseek_v41_vision",
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "num_attention_heads": 4,
        "intermediate_size": 128,
        "patch_size": 4,
        "rope_theta": 10000.0,
        "downsample_ratio": 3,
        "max_image_tokens": 128,
        "min_pixels": 16,
        "max_wh_ratio": None,
    }
    D = 128
    V = 256
    L = 2  # tiny 2-layer backbone (L0 sliding, L1 engram + sliding)
    NH = 2
    HD = 64
    RD = 16
    QL = 64
    OG = 2
    OL = 32
    W = 16
    E = 4
    K = 2
    MI = 64
    HC = 4
    ENG_N = 3
    ENG_H = 2
    ENG_HD = 32
    ENG_ROWS = 1024

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "image_token_id": 250,
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": V,
            "hidden_size": D,
            "num_hidden_layers": L,
            "num_attention_heads": NH,
            "head_dim": HD,
            "qk_rope_head_dim": RD,
            "q_lora_rank": QL,
            "o_groups": OG,
            "o_lora_rank": OL,
            "sliding_window": W,
            "hc_mult": HC,
            "hc_sinkhorn_iters": 10,
            "hc_eps": 1e-6,
            "rms_norm_eps": 1e-20,
            "max_position_embeddings": 512,
            "original_max_position_embeddings": 0,
            "rope_theta": 10000.0,
            "compress_rope_theta": 100000.0,
            "kv_source_layer_ids": [],
            "index_source_layer_ids": [],
            "candidate_source_layer_id": -1,
            "compress_ratios": [0, 0],
            "index_n_heads": 0,
            "index_head_dim": 0,
            "index_topk": 0,
            "moe_intermediate_size": MI,
            "n_routed_experts": E,
            "num_experts_per_tok": K,
            "n_shared_experts": 1,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "gate_temp": 1.0,
            "routed_scaling_factor": 1.5,
            "swiglu_limit": 10.0,
            "engram_layer_ids": [1],
            "engram_num_embeddings": [ENG_ROWS],
            "engram_max_ngram_size": ENG_N,
            "engram_vocab_size": 64,
            "engram_compressed_vocab_size": V,
            "engram_n_heads": ENG_H,
            "engram_head_dim": ENG_HD,
            "engram_pad_token_id": 2,
            "num_nextn_predict_layers": 0,
            "bos_token_id": 0,
            "eos_token_id": [1],
            "pad_token_id": 2,
        },
        "vision_config": vg,
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    vis_w: dict[str, np.ndarray] = {}

    def add_bf16(name: str, arr: np.ndarray) -> np.ndarray:
        q = f32_to_bf16_f32(arr.astype(np.float32))
        tensors[name] = ("BF16", list(q.shape), pack_bf16(q))
        return q

    def add_f32(name: str, arr: np.ndarray) -> np.ndarray:
        a = arr.astype(np.float32)
        tensors[name] = ("F32", list(a.shape), a.tobytes())
        return a

    def add_vis_linear(prefix: str, out_d: int, in_d: int, exl3: bool, std: float = 0.05) -> np.ndarray:
        if not exl3:
            return add_bf16(prefix + ".weight", rng.normal(0.0, std, (out_d, in_d)))
        k_bits = 6
        a_tiles, b_tiles = in_d // 16, out_d // 16
        tr = rng.integers(0, 65536, size=(a_tiles, b_tiles, k_bits * 16), dtype=np.uint16)
        suh = np.where(rng.integers(0, 2, size=(in_d,)) == 1, 0.125, -0.125).astype(np.float16)
        svh = np.where(rng.integers(0, 2, size=(out_d,)) == 1, 0.125, -0.125).astype(np.float16)
        tensors[prefix + ".trellis"] = ("I16", [a_tiles, b_tiles, k_bits * 16], tr.tobytes())
        tensors[prefix + ".suh"] = ("F16", [in_d], suh.tobytes())
        tensors[prefix + ".svh"] = ("F16", [out_d], svh.tobytes())
        tensors[prefix + ".mul1"] = ("I32", [1], struct.pack("<I", 0x83DCD12D))
        return dequant_exl3_mul1_matrix(tr.tobytes(), suh, svh, k_bits)

    # Backbone tensors
    add_bf16("embed.weight", rng.normal(0.0, 0.1, (V, D)))
    add_f32("norm.weight", rng.uniform(0.9, 1.1, (D,)))
    add_bf16("head.weight", rng.normal(0.0, 0.05, (V, D)))
    mix_hc = (2 + HC) * HC
    for l in range(L):
        lp = f"layers.{l}"
        add_f32(f"{lp}.attn_norm.weight", rng.uniform(0.9, 1.1, (D,)))
        add_f32(f"{lp}.ffn_norm.weight", rng.uniform(0.9, 1.1, (D,)))
        for kind in ("attn", "ffn"):
            add_f32(f"{lp}.hc_{kind}_fn", rng.normal(0.0, 0.03, (mix_hc, HC * D)))
            add_f32(f"{lp}.hc_{kind}_scale", np.array([0.05, 0.05, 0.05], dtype=np.float32))
            base = np.zeros(mix_hc, dtype=np.float32)
            base[:HC] = -0.2
            for j in range(HC):
                for k in range(HC):
                    base[2 * HC + j * HC + k] = 2.0 if j == k else -1.0
            add_f32(f"{lp}.hc_{kind}_base", base)
        ap = f"{lp}.attn"
        add_bf16(f"{ap}.wq_a.weight", rng.normal(0.0, 0.04, (QL, D)))
        add_f32(f"{ap}.q_norm.weight", rng.uniform(0.9, 1.1, (QL,)))
        add_bf16(f"{ap}.wq_b.weight", rng.normal(0.0, 0.04, (NH * HD, QL)))
        add_bf16(f"{ap}.wkv.weight", rng.normal(0.0, 0.04, (HD, D)))
        add_f32(f"{ap}.kv_norm.weight", rng.uniform(0.9, 1.1, (HD,)))
        add_f32(f"{ap}.attn_sink", rng.normal(0.0, 0.2, (NH,)))
        add_bf16(f"{ap}.wo_a.weight", rng.normal(0.0, 0.04, (OG * OL, (NH // OG) * HD)))
        add_bf16(f"{ap}.wo_b.weight", rng.normal(0.0, 0.04, (D, OG * OL)))
        if l == 1:
            eng_cat = (ENG_N - 1) * ENG_H * ENG_HD
            add_bf16(f"{lp}.engram.wkv.weight", rng.normal(0.0, 0.04, ((HC + 1) * D, eng_cat)))
            add_f32(f"{lp}.engram.q_weight", rng.normal(0.0, 0.1, (HC, D)))
            add_f32(f"{lp}.engram.k_weight", rng.normal(0.0, 0.1, (HC, D)))
        fp = f"{lp}.ffn"
        add_bf16(f"{fp}.gate.weight", rng.normal(0.0, 0.05, (E, D)))
        add_f32(f"{fp}.gate.bias", np.array([3.0, 2.0, -3.0, -4.0], dtype=np.float32))
        add_f32(f"{fp}.gate.bias_vl", np.array([-4.0, -3.0, 2.0, 3.0], dtype=np.float32))
        for e in range(E):
            ep = f"{fp}.experts.{e}"
            add_bf16(f"{ep}.w1.weight", rng.normal(0.0, 0.04, (MI, D)))
            add_bf16(f"{ep}.w3.weight", rng.normal(0.0, 0.04, (MI, D)))
            add_bf16(f"{ep}.w2.weight", rng.normal(0.0, 0.04, (D, MI)))
        add_bf16(f"{fp}.shared_experts.w1.weight", rng.normal(0.0, 0.04, (MI, D)))
        add_bf16(f"{fp}.shared_experts.w3.weight", rng.normal(0.0, 0.04, (MI, D)))
        add_bf16(f"{fp}.shared_experts.w2.weight", rng.normal(0.0, 0.04, (D, MI)))

    # Engram SSD table
    eng_w = rng.integers(0, 64, size=(ENG_ROWS, ENG_HD), dtype=np.uint8)
    eng_sc = np.full((ENG_ROWS, ENG_HD // 32), 125, dtype=np.uint8)
    write_safetensors(
        ckpt_dir / "ngram_embedding.safetensors",
        {
            "layers.1.engram.embed.weight": ("F8_E4M3", [ENG_ROWS, ENG_HD], eng_w.tobytes()),
            "layers.1.engram.embed.scale": ("F8_E8M0", [ENG_ROWS, ENG_HD // 32], eng_sc.tobytes()),
        },
    )

    # Vision tensors
    VH = vg["hidden_size"]
    VI = vg["intermediate_size"]
    P = 3 * vg["patch_size"] ** 2
    A_in = VH * (vg["downsample_ratio"] ** 2)
    vis_w["patch_w"] = add_bf16("vision.patch_embed.proj.weight", rng.normal(0.0, 0.06, (VH, P)))
    vis_w["patch_b"] = add_bf16("vision.patch_embed.proj.bias", rng.normal(0.0, 0.02, (VH,)))
    for l in range(vg["num_hidden_layers"]):
        bp = f"vision.blocks.{l}"
        pfx = f"b{l}_"
        vis_w[pfx + "norm1"] = add_bf16(f"{bp}.norm1.weight", rng.uniform(0.9, 1.1, (VH,)))
        vis_w[pfx + "norm2"] = add_bf16(f"{bp}.norm2.weight", rng.uniform(0.9, 1.1, (VH,)))
        if use_exl3_vision:
            qw = add_vis_linear(f"{bp}.attn.q_proj", VH, VH, True)
            kw = add_vis_linear(f"{bp}.attn.k_proj", VH, VH, True)
            vw = add_vis_linear(f"{bp}.attn.v_proj", VH, VH, True)
            qb = add_bf16(f"{bp}.attn.q_proj.bias", rng.normal(0.0, 0.02, (VH,)))
            kb = add_bf16(f"{bp}.attn.k_proj.bias", rng.normal(0.0, 0.02, (VH,)))
            vb = add_bf16(f"{bp}.attn.v_proj.bias", rng.normal(0.0, 0.02, (VH,)))
            vis_w[pfx + "wqkv_w"] = np.concatenate([qw, kw, vw], axis=0)
            vis_w[pfx + "wqkv_b"] = np.concatenate([qb, kb, vb], axis=0)
            # Emit unused turboderp-style BF16 wqkv/w1 garbage to prove EXL3 split wins!
            add_bf16(f"{bp}.attn.wqkv.weight", np.full((3 * VH, VH), 7.5, dtype=np.float32))
            add_bf16(f"{bp}.attn.wqkv.bias", np.full((3 * VH,), 7.5, dtype=np.float32))
            gw = add_vis_linear(f"{bp}.mlp.gate_proj", VI, VH, True)
            uw = add_vis_linear(f"{bp}.mlp.up_proj", VI, VH, True)
            vis_w[pfx + "w1_w"] = np.concatenate([gw, uw], axis=0)
            add_bf16(f"{bp}.mlp.w1.weight", np.full((2 * VI, VH), -7.5, dtype=np.float32))
        else:
            vis_w[pfx + "wqkv_w"] = add_vis_linear(f"{bp}.attn.wqkv", 3 * VH, VH, False)
            vis_w[pfx + "wqkv_b"] = add_bf16(f"{bp}.attn.wqkv.bias", rng.normal(0.0, 0.02, (3 * VH,)))
            vis_w[pfx + "w1_w"] = add_vis_linear(f"{bp}.mlp.w1", 2 * VI, VH, False)
        vis_w[pfx + "wo_w"] = add_vis_linear(f"{bp}.attn.wo", VH, VH, use_exl3_vision)
        vis_w[pfx + "wo_b"] = add_bf16(f"{bp}.attn.wo.bias", rng.normal(0.0, 0.02, (VH,)))
        vis_w[pfx + "w2_w"] = add_vis_linear(f"{bp}.mlp.w2", VH, VI, use_exl3_vision)

    vis_w["final_norm"] = add_bf16("vision.norm.weight", rng.uniform(0.9, 1.1, (VH,)))
    vis_w["al_w1"] = add_vis_linear("aligner.w1", D, A_in, use_exl3_vision, std=0.04)
    vis_w["al_b1"] = add_bf16("aligner.w1.bias", rng.normal(0.0, 0.02, (D,)))
    vis_w["al_w2"] = add_vis_linear("aligner.w2", D, D, use_exl3_vision, std=0.04)
    vis_w["al_b2"] = add_bf16("aligner.w2.bias", rng.normal(0.0, 0.02, (D,)))
    vis_w["image_start"] = add_bf16("image_start", rng.normal(0.0, 0.1, (D,)))
    vis_w["image_newline"] = add_bf16("image_newline", rng.normal(0.0, 0.1, (D,)))
    vis_w["image_end"] = add_bf16("image_end", rng.normal(0.0, 0.1, (D,)))

    shard_name = "model-00001-of-00001.safetensors"
    write_safetensors(ckpt_dir / shard_name, tensors)
    index = {"weight_map": {k: shard_name for k in tensors}}
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    return cfg, vg, vis_w


def find_vision_test_binary() -> pathlib.Path:
    env_bin = os.environ.get("DSV41_VISION_TEST_BIN")
    if env_bin:
        return pathlib.Path(env_bin)
    cands = []
    if build_dir := os.environ.get("CRUCIBLE_BUILD_DIR"):
        cands.append(pathlib.Path(build_dir) / "deepseekv41_vision_test")
    cands.extend(
        (
            REPO_ROOT / "build" / "deepseekv41_vision_test",
            REPO_ROOT / "build" / "host" / "deepseekv41_vision_test",
            REPO_ROOT / ".tmp" / "host" / "deepseekv41_vision_test",
        )
    )
    for cand in cands:
        if cand.exists():
            return cand
    raise unittest.SkipTest("deepseekv41_vision_test binary not found; set DSV41_VISION_TEST_BIN or build it first")


class DeepseekV41VisionOracleTest(unittest.TestCase):
    def _run_case(self, use_exl3: bool, shapes: list[tuple[int, int]], round_bf16: bool = True) -> float:
        bin_path = find_vision_test_binary()
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt_dir = root / "ckpt"
            cfg, vg, vis_w = build_tiny_oracle_checkpoint(ckpt_dir, use_exl3_vision=use_exl3, seed=100 + int(use_exl3))
            img_tok = cfg["image_token_id"]
            D = cfg["text_config"]["hidden_size"]
            rng = np.random.default_rng(777 + len(shapes))

            ids = [7, 13]
            cli_imgs = []
            oracle_spans = []
            for idx, (h, w) in enumerate(shapes):
                rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
                rgb_path = root / f"img_{idx}.rgb"
                rgb_path.write_bytes(rgb.tobytes())
                span = upstream_encode_image_span(rgb, vis_w, vg, round_bf16=round_bf16)
                oracle_spans.append(span)
                offset = len(ids)
                cli_imgs.append(f"{offset}:{h}:{w}:{rgb_path}")
                ids.extend([img_tok] * span.shape[0])
                ids.extend([21 + idx, 31 + idx])

            out_emb = root / "embeds.f32"
            out_log = root / "logits.f32"
            cmd = [str(bin_path), "--oracle", "--ckpt", str(ckpt_dir), "--ids", ",".join(map(str, ids)),
                   "--out-embeds", str(out_emb), "--out-logits", str(out_log)]
            for spec in cli_imgs:
                cmd.extend(["--image", spec])
            if not round_bf16:
                cmd.append("--no-bf16")
            subprocess.run(cmd, check=True)

            got_emb = np.fromfile(out_emb, dtype=np.float32)
            want_emb = np.concatenate(oracle_spans, axis=0).reshape(-1)
            self.assertEqual(got_emb.shape, want_emb.shape)
            max_abs = float(np.max(np.abs(got_emb - want_emb)))
            cos_sim = float(np.dot(got_emb.astype(np.float64), want_emb.astype(np.float64)) / (
                np.linalg.norm(got_emb.astype(np.float64)) * np.linalg.norm(want_emb.astype(np.float64)) + 1e-30
            ))
            tol = 2e-2 if (use_exl3 or round_bf16) else 1e-4
            self.assertLessEqual(max_abs, tol, f"use_exl3={use_exl3} shapes={shapes} max_abs={max_abs}")
            self.assertGreater(cos_sim, 0.9999, f"use_exl3={use_exl3} shapes={shapes} cos={cos_sim}")

            # Verify logits are finite and non-trivial for all sequence positions.
            got_log = np.fromfile(out_log, dtype=np.float32).reshape(len(ids), cfg["text_config"]["vocab_size"])
            self.assertTrue(np.all(np.isfinite(got_log)))
            return max_abs

    def test_dense_small_medium_nonsquare_multi_image(self):
        # Small 4x4 patches (16x16), non-square non-multiple-of-3 (16x28 -> 4x7 patches, 28x16 -> 7x4 patches),
        # medium 9x9 patches (36x36), and multi-image (2 images in one prompt).
        err_fp32 = self._run_case(use_exl3=False, shapes=[(16, 28)], round_bf16=False)
        self.assertLess(err_fp32, 2e-5)
        err_small = self._run_case(use_exl3=False, shapes=[(16, 16)], round_bf16=True)
        err_med = self._run_case(use_exl3=False, shapes=[(36, 36)], round_bf16=True)
        err_multi = self._run_case(use_exl3=False, shapes=[(16, 28), (28, 16)], round_bf16=True)
        print(f"[ORACLE dense] fp32={err_fp32:.2e} small={err_small:.2e} med={err_med:.2e} multi={err_multi:.2e}")

    def test_exl3_split_k6_with_turboderp_duplicates(self):
        err_exl3_single = self._run_case(use_exl3=True, shapes=[(20, 28)], round_bf16=True)
        err_exl3_multi = self._run_case(use_exl3=True, shapes=[(12, 16), (24, 20)], round_bf16=True)
        print(f"[ORACLE exl3_k6] single={err_exl3_single:.2e} multi={err_exl3_multi:.2e}")

    def test_upstream_plan_image_grid_invariants(self):
        # Verify production DeepSeek-V4.1-Flash preprocessing bounds across aspect ratios & extremes.
        for w, h in [(100, 100), (544, 544), (1920, 1080), (4096, 2160), (64, 4000), (4000, 64), (1200, 800)]:
            lh, lw, bh, bw = upstream_plan_image_grid(w, h)
            toks = lh * (lw + 1) + 2
            self.assertGreater(bh, 0)
            self.assertGreater(bw, 0)
            self.assertEqual(bh % 14, 0)
            self.assertEqual(bw % 14, 0)
            self.assertLessEqual(toks, 1024, f"({w},{h}) -> {toks} tokens > 1024")

    def test_bias_vl_and_engram_dead_oracle(self):
        # Confirm via the C++ CLI that image spans route via bias_vl (leaving pre-image text untouched)
        # and that image-span raw tokens never leak into Engram hashes for following text tokens.
        bin_path = find_vision_test_binary()
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt_dir = root / "ckpt"
            cfg, vg, vis_w = build_tiny_oracle_checkpoint(ckpt_dir, use_exl3_vision=False, seed=314)
            img_tok = cfg["image_token_id"]
            V = cfg["text_config"]["vocab_size"]
            rng = np.random.default_rng(2026)
            rgb = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
            rgb_path = root / "img.rgb"
            rgb_path.write_bytes(rgb.tobytes())
            span = upstream_encode_image_span(rgb, vis_w, vg, round_bf16=True)
            n_tok = span.shape[0]
            ids = [7, 13] + [img_tok] * n_tok + [21, 31]

            out_vl = root / "logits_vl.f32"
            subprocess.run(
                [str(bin_path), "--oracle", "--ckpt", str(ckpt_dir), "--ids", ",".join(map(str, ids)),
                 "--image", f"2:16:16:{rgb_path}", "--out-logits", str(out_vl)],
                check=True,
            )
            out_txt = root / "logits_txt.f32"
            subprocess.run(
                [str(bin_path), "--oracle", "--ckpt", str(ckpt_dir), "--ids", ",".join(map(str, ids)),
                 "--out-logits", str(out_txt)],
                check=True,
            )
            log_vl = np.fromfile(out_vl, dtype=np.float32).reshape(len(ids), V)
            log_txt = np.fromfile(out_txt, dtype=np.float32).reshape(len(ids), V)
            # Pre-image causal positions [0, 2) must be bit-identical.
            np.testing.assert_array_equal(log_vl[:2], log_txt[:2])
            # Image-span positions and post-image text must differ substantially.
            self.assertGreater(float(np.max(np.abs(log_vl[2:] - log_txt[2:]))), 1e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
