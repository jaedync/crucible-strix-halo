"""Standalone PyTorch reference oracle and C++ parity check for NemoChonk Nano vision.

Verifies exact preprocessing (mistral-common v1.13.1 ImageEncoder grid + RGB normalization +
[IMG]=10 / [IMG_BREAK]=12 / [IMG_END]=13 token layout) and forward pass parity (patch_conv,
ln_pre, 2D interleaved RoPE, bidirectional ViT, pre_mm_projector_norm, channel-major 2x2
patch_merger, and GELU-tanh vision_language_adapter) against engine/model/nemochonk/vision.h.
"""
from __future__ import annotations

import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch" or __name__ == "__main__":
        raise
    raise unittest.SkipTest("The NemoChonk vision parity test needs PyTorch") from exc

REPO = pathlib.Path(__file__).resolve().parents[2]
DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
DATASET_STD = (0.26862954, 0.26130258, 0.27577711)
PATCH_SIZE = 14
SPATIAL_MERGE_SIZE = 2
UNIT = PATCH_SIZE * SPATIAL_MERGE_SIZE  # 28
MAX_IMAGE_SIZE = 1540
IMAGE_TOKEN_ID = 10
IMAGE_BREAK_TOKEN_ID = 12
IMAGE_END_TOKEN_ID = 13


def mistral_image_grid(width: int, height: int, max_image_size: int = MAX_IMAGE_SIZE) -> tuple[int, int]:
    """Exact port of mistral_common.tokens.tokenizers.image.ImageEncoder._image_to_num_tokens."""
    ratio = max(height / max_image_size, width / max_image_size)
    if ratio > 1.0:
        width = max(round(width / ratio), 1)
        height = max(round(height / ratio), 1)
    width_tokens = (width - 1) // UNIT + 1
    height_tokens = (height - 1) // UNIT + 1
    return width_tokens, height_tokens


def mistral_image_tokens(width_tokens: int, height_tokens: int) -> list[int]:
    """Exact port of ImageEncoder.__call__ token sequence."""
    tokens = ([IMAGE_TOKEN_ID] * width_tokens + [IMAGE_BREAK_TOKEN_ID]) * height_tokens
    tokens[-1] = IMAGE_END_TOKEN_ID
    return tokens


def rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(torch.bfloat16)


def precompute_freqs_cis_2d(dim: int, height: int, width: int, theta: float = 10000.0) -> torch.Tensor:
    """Exact port of mistral/Mistral5-NemoChonk-Preview pixtral.py precompute_freqs_cis_2d."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h = torch.arange(height)
    w = torch.arange(width)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat(
        [freqs_h[:, None, :].repeat(1, width, 1), freqs_w[None, :, :].repeat(height, 1, 1)],
        dim=-1,
    )
    return torch.view_as_real(torch.polar(torch.ones_like(freqs_2d), freqs_2d))


def apply_rotary_emb_vit(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact port of pixtral.py _apply_rotary_emb_vit_real (interleaved complex pairs)."""
    cos = freqs_cis[None, :, None, :, 0]
    sin = freqs_cis[None, :, None, :, 1]

    def rotate(x: torch.Tensor) -> torch.Tensor:
        x_ = x.float().reshape(*x.shape[:-1], -1, 2)
        x_re, x_im = x_[..., 0], x_[..., 1]
        out = torch.stack((x_re * cos - x_im * sin, x_re * sin + x_im * cos), dim=-1)
        return out.flatten(3).type_as(x)

    return rotate(xq), rotate(xk)


def pytorch_vision_forward(
    rgb_hwc: np.ndarray,
    weights: dict[str, torch.Tensor],
    num_layers: int,
    hidden: int,
    heads: int,
    inner: int,
) -> torch.Tensor:
    """Reference PyTorch BF16 forward matching MistralLarge5ForConditionalGeneration."""
    h_px, w_px, _ = rgb_hwc.shape
    ph, pw = h_px // PATCH_SIZE, w_px // PATCH_SIZE
    head_dim = hidden // heads

    img = rgb_hwc.astype(np.float32) / np.float32(255.0)
    img = (img - np.asarray(DATASET_MEAN, dtype=np.float32)) / np.asarray(DATASET_STD, dtype=np.float32)
    chw = torch.from_numpy(img.transpose(2, 0, 1)).to(torch.bfloat16)

    # Patch conv [1, 3, H, W] -> [1, D, ph, pw] -> [ph*pw, D]
    x = F.conv2d(chw.unsqueeze(0), weights["patch_conv"], stride=PATCH_SIZE)
    x = x.squeeze(0).flatten(1).transpose(0, 1).contiguous()
    x = rms_norm_bf16(x, weights["ln_pre"])

    freqs = precompute_freqs_cis_2d(head_dim, ph, pw, theta=10000.0).reshape(ph * pw, head_dim // 2, 2)

    for l in range(num_layers):
        p = f"layers.{l}."
        xn = rms_norm_bf16(x, weights[p + "attention_norm"])
        q = F.linear(xn, weights[p + "wq"]).view(1, ph * pw, heads, head_dim)
        k = F.linear(xn, weights[p + "wk"]).view(1, ph * pw, heads, head_dim)
        v = F.linear(xn, weights[p + "wv"]).view(1, ph * pw, heads, head_dim)
        q, k = apply_rotary_emb_vit(q, k, freqs)
        attn = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            is_causal=False,
        ).to(torch.bfloat16)
        attn = attn.transpose(1, 2).contiguous().view(ph * pw, hidden)
        x = (x + F.linear(attn, weights[p + "wo"])).to(torch.bfloat16)

        fn = rms_norm_bf16(x, weights[p + "ffn_norm"])
        g = F.silu(F.linear(fn, weights[p + "w1"]).float()) * F.linear(fn, weights[p + "w3"]).float()
        x = (x + F.linear(g.to(torch.bfloat16), weights[p + "w2"])).to(torch.bfloat16)

    # pre_mm_projector_norm BEFORE patch_merger
    x = rms_norm_bf16(x, weights["pre_mm_projector_norm"])

    # Channel-major F.unfold patch_merger
    grid = x.view(ph, pw, hidden).permute(2, 0, 1).unsqueeze(0)  # [1, D, ph, pw]
    unfolded = F.unfold(grid, kernel_size=SPATIAL_MERGE_SIZE, stride=SPATIAL_MERGE_SIZE)
    unfolded = unfolded.squeeze(0).transpose(0, 1).contiguous()  # [n_merged, D*4]
    merged = F.linear(unfolded, weights["patch_merger"])

    # vision_language_adapter with GELU(approximate='tanh')
    mid = F.gelu(F.linear(merged, weights["adapter_w_in"]).float(), approximate="tanh").to(torch.bfloat16)
    out = F.linear(mid, weights["adapter_w_out"])
    return out.float()


def make_synthetic_weights(
    seed: int, num_layers: int, hidden: int, inner: int, text_dim: int
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def mat(shape: tuple[int, ...], scale: float = 0.04) -> torch.Tensor:
        return (torch.randn(shape, generator=g) * scale).to(torch.bfloat16)

    def norm(dim: int) -> torch.Tensor:
        return (1.0 + 0.1 * torch.randn((dim,), generator=g)).to(torch.bfloat16)

    w: dict[str, torch.Tensor] = {
        "patch_conv": mat((hidden, 3, PATCH_SIZE, PATCH_SIZE), 0.03),
        "ln_pre": norm(hidden),
        "pre_mm_projector_norm": norm(hidden),
        "patch_merger": mat((hidden, hidden * 4), 0.02),
        "adapter_w_in": mat((text_dim, hidden), 0.03),
        "adapter_w_out": mat((text_dim, text_dim), 0.03),
    }
    for l in range(num_layers):
        p = f"layers.{l}."
        w[p + "attention_norm"] = norm(hidden)
        w[p + "ffn_norm"] = norm(hidden)
        for name in ("wq", "wk", "wv", "wo"):
            w[p + name] = mat((hidden, hidden), 0.03)
        w[p + "w1"] = mat((inner, hidden), 0.03)
        w[p + "w2"] = mat((hidden, inner), 0.03)
        w[p + "w3"] = mat((inner, hidden), 0.03)
    return w


def pack_fixture(
    rgb_hwc: np.ndarray,
    weights: dict[str, torch.Tensor],
    num_layers: int,
    hidden: int,
    heads: int,
    inner: int,
    text_dim: int,
) -> bytes:
    h, w, _ = rgb_hwc.shape
    chunks = [struct.pack("<7i", h, w, num_layers, hidden, heads, inner, text_dim)]
    chunks.append(rgb_hwc.astype(np.uint8).tobytes())

    def put(t: torch.Tensor) -> None:
        chunks.append(t.contiguous().view(torch.uint16).numpy().tobytes())

    put(weights["patch_conv"])
    put(weights["ln_pre"])
    put(weights["pre_mm_projector_norm"])
    put(weights["patch_merger"])
    put(weights["adapter_w_in"])
    put(weights["adapter_w_out"])
    for l in range(num_layers):
        p = f"layers.{l}."
        for name in ("attention_norm", "ffn_norm", "wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            put(weights[p + name])
    return b"".join(chunks)


def test_mistral_preprocessing_and_tokens() -> None:
    assert mistral_image_grid(28, 28) == (1, 1)
    assert mistral_image_tokens(1, 1) == [10, 13]
    assert mistral_image_grid(56, 84) == (2, 3)
    assert mistral_image_tokens(2, 3) == [10, 10, 12, 10, 10, 12, 10, 10, 13]
    # Clamped at max_image_size = 1540 -> 55x55 max grid
    assert mistral_image_grid(3080, 1540) == (55, 28)
    assert mistral_image_grid(2000, 2000) == (55, 55)
    assert len(mistral_image_tokens(55, 55)) == 55 * 56


def test_cpu_vision_parity() -> None:
    driver_src = r"""
#include "engine/model/nemochonk/vision.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace crucible::nemochonk;

static void ReadExact(void* dst, size_t n) {
  if (std::fread(dst, 1, n, stdin) != n) std::exit(2);
}

int main() {
  int hdr[7];
  ReadExact(hdr, sizeof(hdr));
  const int height = hdr[0], width = hdr[1], num_layers = hdr[2];
  const int hidden = hdr[3], heads = hdr[4], inner = hdr[5], text_dim = hdr[6];
  std::vector<uint8_t> rgb(size_t(height) * width * 3);
  ReadExact(rgb.data(), rgb.size());

  auto read_bf = [](size_t count) {
    std::vector<uint16_t> buf(count);
    ReadExact(buf.data(), count * 2);
    return buf;
  };
  auto patch_conv = read_bf(size_t(hidden) * 3 * 14 * 14);
  auto ln_pre = read_bf(hidden);
  auto pre_norm = read_bf(hidden);
  auto merger = read_bf(size_t(hidden) * hidden * 4);
  auto w_in = read_bf(size_t(text_dim) * hidden);
  auto w_out = read_bf(size_t(text_dim) * text_dim);

  struct LayerBuf {
    std::vector<uint16_t> an, fn, wq, wk, wv, wo, w1, w2, w3;
  };
  std::vector<LayerBuf> layers(num_layers);
  VisionWeightsPlan plan{};
  plan.loaded = true;
  plan.patch_conv = patch_conv.data();
  plan.ln_pre = ln_pre.data();
  plan.pre_mm_projector_norm = pre_norm.data();
  plan.patch_merger = merger.data();
  plan.adapter_w_in = w_in.data();
  plan.adapter_w_out = w_out.data();
  for (int l = 0; l < num_layers; ++l) {
    auto& lb = layers[l];
    lb.an = read_bf(hidden);
    lb.fn = read_bf(hidden);
    lb.wq = read_bf(size_t(hidden) * hidden);
    lb.wk = read_bf(size_t(hidden) * hidden);
    lb.wv = read_bf(size_t(hidden) * hidden);
    lb.wo = read_bf(size_t(hidden) * hidden);
    lb.w1 = read_bf(size_t(inner) * hidden);
    lb.w2 = read_bf(size_t(hidden) * inner);
    lb.w3 = read_bf(size_t(inner) * hidden);
    plan.layers[l] = {lb.an.data(), lb.fn.data(), lb.wq.data(), lb.wk.data(), lb.wv.data(),
                      lb.wo.data(), lb.w1.data(), lb.w2.data(), lb.w3.data()};
  }
  auto out = CpuEncodeVisionImage(plan, rgb.data(), height, width, num_layers, hidden, heads, inner, text_dim);
  std::fwrite(out.data(), sizeof(float), out.size(), stdout);
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "vision_parity_driver.cc"
        exe = pathlib.Path(tmp) / "vision_parity_driver"
        src.write_text(driver_src)
        subprocess.run(
            ["g++", "-std=c++20", "-O2", f"-I{REPO}", str(src), "-o", str(exe)],
            check=True,
        )
        num_layers, hidden, heads, inner, text_dim = 2, 128, 4, 256, 192
        weights = make_synthetic_weights(42, num_layers, hidden, inner, text_dim)
        rng = np.random.default_rng(123)
        for h, w in [(28, 28), (56, 84), (84, 56)]:
            rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            expected = pytorch_vision_forward(rgb, weights, num_layers, hidden, heads, inner).numpy()
            payload = pack_fixture(rgb, weights, num_layers, hidden, heads, inner, text_dim)
            res = subprocess.run([str(exe)], input=payload, capture_output=True, check=True)
            actual = np.frombuffer(res.stdout, dtype=np.float32).reshape(expected.shape)
            max_abs = float(np.max(np.abs(actual - expected)))
            cos = float(
                np.dot(actual.ravel(), expected.ravel())
                / (np.linalg.norm(actual.ravel()) * np.linalg.norm(expected.ravel()) + 1e-12)
            )
            assert cos > 0.9999, f"{h}x{w}: cosine={cos} max_abs={max_abs}"
            assert max_abs < 2e-2, f"{h}x{w}: max_abs={max_abs} cos={cos}"


if __name__ == "__main__":
    # Emit binary fixture for full-geometry GPU parity test on a Strix Halo GPU when called with --gpu-fixture
    if "--gpu-fixture" in sys.argv:
        # Full NemoChonk vision dimensions (2048/16/6144/3072) with 2 layers for fast GPU check
        num_layers, hidden, heads, inner, text_dim = 2, 2048, 16, 6144, 3072
        # 72 patches exercise a partially masked 16-key sub-tile, a masked second sub-tile, and a partial query wave.
        h, w = (84, 168) if "--wmma" in sys.argv else (56, 84)
        rng = np.random.default_rng(7)
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        weights = make_synthetic_weights(99, num_layers, hidden, inner, text_dim)
        expected = pytorch_vision_forward(rgb, weights, num_layers, hidden, heads, inner).numpy()
        sys.stdout.buffer.write(pack_fixture(rgb, weights, num_layers, hidden, heads, inner, text_dim))
        sys.stdout.buffer.write(expected.astype(np.float32).tobytes())
    else:
        test_mistral_preprocessing_and_tokens()
        test_cpu_vision_parity()
        print("OK: NemoChonk vision preprocessing and PyTorch-vs-C++ parity passed")
