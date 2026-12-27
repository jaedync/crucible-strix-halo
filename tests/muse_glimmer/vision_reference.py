# SPDX-License-Identifier: Apache-2.0
"""Check the Muse image, target, and DFlash2 CPU results against PyTorch.

Run `python vision_reference.py /path/to/muse_glimmer_cpu_test` with CPU torch,
NumPy, and safetensors. Use `--generate DIR` to save the inputs and expected.f32.
The equations follow the Transformers Muse Glimmer model and image processor.
The drafter uses FP32 arithmetic with explicit BF16 storage boundaries.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file


D = 128
FF = 256
VOCAB = 250
IMAGE = 248
MASK = 249
PROMPT = [1, 11, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, 22]
TAPS = [1, 3, 6]
LM = "model.language_model."
VISION = "model.vision_tower."
EPS = 1e-5
THETA = 500000.0
MULTIPLIER = 0.19611613513818404

# kMuseGlimmerTiny and kMuseGlimmerTinyDFlash share the same head dimensions.
COMMON = {
    "hidden_size": D, "intermediate_size": FF, "vocab_size": VOCAB,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": D,
    "max_position_embeddings": 64, "rms_norm_eps": EPS,
    "rope_parameters": {"rope_type": "default", "rope_theta": THETA},
    "attention_bias": False, "tie_word_embeddings": False,
    "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
}
TARGET = {
    "architectures": ["MuseGlimmerForConditionalGeneration"],
    "model_type": "muse_glimmer", "dtype": "float32",
    "image_token_id": IMAGE, "video_token_id": 247,
    "projector_hidden_act": "gelu", "projector_hidden_size": D, "out_hidden_size": 4 * D,
    "vision_config": {
        "model_type": "muse_glimmer_vision", "hidden_size": D, "intermediate_size": FF,
        "num_attention_heads": 4, "num_hidden_layers": 2, "layer_norm_eps": EPS,
        "layer_types": ["window_attention", "full_attention"], "hidden_act": "gelu",
        "patch_size": 14, "patch_temporal": 2, "merge_size": 2,
        "pos_emb_height": 4, "pos_emb_width": 4, "max_position_embeddings": 16,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "use_ij_pos_encoding": True, "video_compression_ratio": 4,
    },
    "text_config": {
        **COMMON, "model_type": "muse_glimmer_text", "hidden_activation": "silu",
        "num_hidden_layers": 8, "sliding_window": 8, "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87, "output_multiplier": MULTIPLIER, "final_logit_softcapping": 20.0,
        "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 2,
        "layer_rope_theta": [THETA, THETA, THETA, 0] * 2,
    },
}
DRAFT = {
    **COMMON, "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "dtype": "bfloat16",
    "num_hidden_layers": 2, "num_target_layers": 8, "is_causal": False, "hidden_act": "silu",
    "use_sliding_window": True, "sliding_window": 16, "layer_types": ["sliding_attention"] * 2,
    "dflash_config": {
        "block_size": 8, "mask_token_id": MASK, "target_layer_ids": TAPS,
        "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 16, "selector_top_k": 4,
    },
}


def weights():
    rng = torch.Generator().manual_seed(1234)

    def sample(*shape, span=0.06, center=0.0):
        return (2 * torch.rand(shape, generator=rng) - 1) * span + center

    def projections(w, p):
        w[p + "self_attn.q_proj.weight"] = sample(2 * D, D)
        w[p + "self_attn.k_proj.weight"] = sample(D, D)
        w[p + "self_attn.v_proj.weight"] = sample(D, D)
        w[p + "self_attn.o_proj.weight"] = sample(D, 2 * D)
        w[p + "mlp.gate_proj.weight"] = sample(FF, D)
        w[p + "mlp.up_proj.weight"] = sample(FF, D)
        w[p + "mlp.down_proj.weight"] = sample(D, FF)

    target = {
        VISION + "patch_embedder.patch_embedding.weight": sample(D, 2 * 3 * 14**2, span=0.02),
        VISION + "patch_embedder.position_embedding_table.weight": sample(16, D, span=0.15),
        "model.vision_adapter.fc1.weight": sample(D, 4 * D),
        "model.vision_adapter.fc2.weight": sample(D, D),
        "model.vision_projection.weight": sample(D, D),
        LM + "embed_tokens.weight": sample(VOCAB, D, span=0.25),
        LM + "norm.weight": sample(D, center=1.0),
        "lm_head.weight": sample(VOCAB, D, span=0.35),
    }
    for name in ("ln_pre", "ln_post", "layers.0.norm1", "layers.0.norm2", "layers.1.norm1", "layers.1.norm2"):
        target[VISION + name + ".weight"] = sample(D, center=1.0)
        target[VISION + name + ".bias"] = sample(D)
    for layer in range(2):
        p = VISION + f"layers.{layer}."
        for name in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2"):
            rows = FF if name == "mlp.fc1" else D
            cols = FF if name == "mlp.fc2" else D
            target[p + name + ".weight"] = sample(rows, cols)
            target[p + name + ".bias"] = sample(rows)
    for layer in range(8):
        p = LM + f"layers.{layer}."
        projections(target, p)
        target[p + "self_attn.gate_proj.weight"] = sample(2 * D, D)
        target[p + "input_layernorm.weight"] = sample(D)
        target[p + "pre_feedforward_layernorm.weight"] = sample(D)
        # Small, nonzero residual gains keep FP32 reduction errors below the test limit.
        for name in ("post_attention_layernorm", "post_feedforward_layernorm"):
            target[p + name + ".weight"] = sample(D, span=0.02, center=-0.94)

    # This seed keeps the tap projection away from BF16 midpoints when the
    # FP32 reductions use a different order. Do not round the target taps.
    rng.manual_seed(1426)
    draft = {
        "fc.weight": sample(D, len(TAPS) * D),
        "hidden_norm.weight": sample(D, center=1.0), "norm.weight": sample(D, center=1.0),
        "candidate_selector.hidden_projection.weight": sample(16, D),
        "candidate_selector.predecessor_codebook": sample(VOCAB, 16),
        "candidate_selector.successor_codebook": sample(VOCAB, 16),
    }
    for layer in range(2):
        p = f"layers.{layer}."
        projections(draft, p)
        for name in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            draft[p + name + ".weight"] = sample(D, center=1.0)
        for conv in ("attention_conv", "mlp_conv"):
            kernel = sample(2, 2, D, span=0.15)
            kernel[:, 0] += 0.85
            draft[p + conv + ".base_kernel"] = kernel
            draft[p + conv + ".kernel_projection.weight"] = sample(32, D, span=0.02)
    return target, {name: t.bfloat16() for name, t in draft.items()}


def linear(x, w, name):
    return F.linear(x, w[name + ".weight"], w.get(name + ".bias"))


def rms(x, scale=1.0, eps=EPS):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * scale


def rotary(x, positions, theta=THETA):
    """Rotate the two halves of each head. Each axis has its own frequency bank."""
    a, b = x.chunk(2, dim=-1)
    n = a.size(-1) // positions.size(-1)
    inv_freq = 1 / (theta ** (torch.arange(n).float() / n))
    angle = (positions[..., None] * inv_freq).flatten(1)[:, None, :]
    c, s = angle.cos(), angle.sin()
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


def attention(q, k, v, mask):
    # Shapes: [rows, heads, channels]. The single KV head broadcasts in both decoders.
    scores = (q.transpose(0, 1) @ k.permute(1, 2, 0)) * q.size(-1) ** -0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    out = scores.softmax(-1) @ v.transpose(0, 1)
    return out.transpose(0, 1).flatten(1)


def perception(rgb, w):
    def norm(x, name):
        return F.layer_norm(x, (D,), w[name + ".weight"], w[name + ".bias"], EPS)

    # This image needs no resize. Each patch stores two copies in T,C,H,W order.
    pixels = (rgb.permute(2, 0, 1).float() - 127.5) / 127.5
    patches = F.unfold(pixels, kernel_size=14, stride=14).T.repeat(1, 2)
    x = linear(patches, w, VISION + "patch_embedder.patch_embedding")

    # HF swaps the grid dimensions before interpolation, then flattens the 6x4
    # result directly. It does not transpose it back to the 4x6 patch grid.
    table = w[VISION + "patch_embedder.position_embedding_table.weight"].T.reshape(1, D, 4, 4)
    axes = [(2 * torch.arange(n) + 1) / n - 1 for n in (4, 6)]
    grid = torch.stack(torch.meshgrid(*axes, indexing="xy"), -1)
    pos = F.grid_sample(table, grid[None], mode="bilinear", padding_mode="zeros", align_corners=False)
    x = norm(x + pos[0].flatten(1).T, VISION + "ln_pre")

    # Keep raster order. A mask selects the 4x4 and 4x2 windows without a permutation.
    y, x_coord = torch.meshgrid(torch.arange(4), torch.arange(6), indexing="ij")
    xy = torch.stack((x_coord, y), dim=-1).reshape(-1, 2)
    windows = xy // 4
    same_window = (windows[:, None] == windows[None, :]).all(-1)
    for layer, mask in enumerate((same_window, None)):
        p = VISION + f"layers.{layer}."
        h = norm(x, p + "norm1")
        q, k, v = [linear(h, w, p + f"attn.{name}_proj").view(-1, 4, 32) for name in "qkv"]
        a = attention(rotary(q, xy + 1, 10000.0), rotary(k, xy + 1, 10000.0), v, mask)
        x = x + linear(a, w, p + "attn.proj")
        h = linear(norm(x, p + "norm2"), w, p + "mlp.fc1")
        x = x + linear(F.gelu(h), w, p + "mlp.fc2")

    # Each output channel group holds the four spatial offsets of one input channel.
    x = norm(x, VISION + "ln_post").T.reshape(1, D, 4, 6)
    x = F.pixel_unshuffle(x, 2)[0].flatten(1).T
    x = F.gelu(linear(x, w, "model.vision_adapter.fc1"))
    x = F.gelu(linear(x, w, "model.vision_adapter.fc2"))
    return rms(linear(x, w, "model.vision_projection"))


def target_forward(image, w):
    ids = torch.tensor(PROMPT)
    x = rms(w[LM + "embed_tokens.weight"][ids])
    x[ids == IMAGE] = image
    pos = torch.arange(len(ids))[:, None]
    distance = pos - pos.T
    taps = []
    for layer in range(8):
        p = LM + f"layers.{layer}."
        h = rms(x, 1 + w[p + "input_layernorm.weight"])
        q, k, v = [linear(h, w, p + f"self_attn.{name}_proj").view(len(ids), -1, D) for name in "qkv"]
        q, k = rms(q) * 3.87, rms(k)
        mask = distance >= 0
        if layer % 4 != 3:
            q, k = rotary(q, pos), rotary(k, pos)
            mask &= distance < 8
        a = attention(q, k, v, mask) * linear(h, w, p + "self_attn.gate_proj").sigmoid()
        h = linear(a, w, p + "self_attn.o_proj")
        x = x + rms(h, 1 + w[p + "post_attention_layernorm.weight"], 1e-8)
        h = rms(x, 1 + w[p + "pre_feedforward_layernorm.weight"])
        h = F.silu(linear(h, w, p + "mlp.gate_proj")) * linear(h, w, p + "mlp.up_proj")
        h = linear(h, w, p + "mlp.down_proj")
        x = x + rms(h, 1 + w[p + "post_feedforward_layernorm.weight"], 1e-8)
        if layer in TAPS:
            taps.append(x)
    logits = linear(rms(x, w[LM + "norm.weight"]), w, "lm_head")
    return 20 * torch.tanh(logits * MULTIPLIER / 20), torch.cat(taps, -1)


def bf(x):
    return x.bfloat16().float()


def kernels(h, w, name):
    # Each token supplies two sides and two taps for each group of 16 channels.
    delta = bf(linear(h, w, name + ".kernel_projection")).view(len(h), 2, 2, D // 16)
    return (w[name + ".base_kernel"] + delta.repeat_interleave(16, dim=-1)).unbind(1)


def convolve(x, kernel):
    previous = F.pad(x[:-1], (0, 0, 1, 0))
    return bf(kernel[:, 0] * x + kernel[:, 1] * previous)


def draft_forward(taps, embeddings, draft):
    w = {name: t.float() for name, t in draft.items()}
    context = bf(rms(bf(linear(taps, w, "fc")), w["hidden_norm.weight"]))
    x = bf(embeddings[[33] + [MASK] * 7])  # The drafter uses raw target embeddings.
    positions = torch.arange(len(context) + len(x))[:, None]
    block = positions[len(context):]
    mask = positions.T > block - 16  # All block keys remain visible, including future keys.
    for layer in range(2):
        p = f"layers.{layer}."
        attn = p + "self_attn."
        h = bf(rms(x, w[p + "input_layernorm.weight"]))
        pre, post = kernels(h, w, p + "attention_conv")
        h = convolve(h, pre)
        # Project the committed context and the block together. Only the block supplies Q.
        kv = torch.cat((context, h))
        q = bf(linear(h, w, attn + "q_proj")).view(-1, 2, D)
        k = bf(linear(kv, w, attn + "k_proj")).view(-1, 1, D)
        v = bf(linear(kv, w, attn + "v_proj")).view(-1, 1, D)
        q = bf(rotary(rms(q, w[attn + "q_norm.weight"]), block))
        k = bf(rotary(rms(k, w[attn + "k_norm.weight"]), positions))
        a = bf(linear(bf(attention(q, k, v, mask)), w, attn + "o_proj"))
        x = bf(x + convolve(a, post))

        h = bf(rms(x, w[p + "post_attention_layernorm.weight"]))
        pre, post = kernels(h, w, p + "mlp_conv")
        h = convolve(h, pre)
        gate = bf(linear(h, w, p + "mlp.gate_proj"))
        up = bf(linear(h, w, p + "mlp.up_proj"))
        h = bf(linear(bf(F.silu(gate) * up), w, p + "mlp.down_proj"))
        x = bf(x + convolve(h, post))
    return bf(rms(x[1:], w["norm.weight"]))


def generate(root: Path) -> dict[str, torch.Tensor]:
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f"Use an empty fixture directory: {root}")
    target, draft = weights()
    for name, config, tensors in (("target", TARGET, target), ("draft", DRAFT, draft)):
        directory = root / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        save_file(tensors, directory / "model.safetensors")
    index = {"weight_map": {name: "model.safetensors" for name in target}}
    (root / "target/model.safetensors.index.json").write_text(json.dumps(index) + "\n")
    rgb = torch.randint(256, (56, 84, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(89))
    rgb.numpy().tofile(root / "image.rgb")

    image = perception(rgb, target)
    logits, taps = target_forward(image, target)
    hidden = draft_forward(taps, target[LM + "embed_tokens.weight"], draft)
    return {"perception": image, "logits": logits, "taps": taps, "DFlash2": hidden}


def compare(path: Path, expected: dict[str, torch.Tensor]) -> None:
    actual = np.frombuffer(path.read_bytes(), dtype="<f4")
    size = sum(t.numel() for t in expected.values())
    if actual.size != size:
        raise AssertionError(f"Expected {size} floats in {path}, got {actual.size}")
    start = 0
    failed = []
    for name, ref in expected.items():
        end = start + ref.numel()
        error = np.abs(actual[start:end].reshape(ref.shape) - ref.numpy())
        maximum = float(error.max())
        print(f"{name} {tuple(ref.shape)}: max absolute error {maximum:.8g}")
        if not maximum <= 1e-5:  # Reject NaN as well as large errors.
            failed.append(name)
        start = end
    if failed:
        raise AssertionError("Max absolute error must be <= 1e-5: " + ", ".join(failed))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("binary", nargs="?", type=Path)
    mode.add_argument("--generate", type=Path, metavar="DIR")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.generate:
        expected = generate(args.generate)
        with (args.generate / "expected.f32").open("wb") as out:
            for tensor in expected.values():
                tensor.numpy().astype("<f4", copy=False).tofile(out)
        return
    with tempfile.TemporaryDirectory(prefix="muse-vision-") as directory:
        root = Path(directory)
        expected = generate(root)
        subprocess.run([args.binary.resolve(), "--vision-reference", root], check=True)
        compare(root / "result.f32", expected)


if __name__ == "__main__":
    main()
