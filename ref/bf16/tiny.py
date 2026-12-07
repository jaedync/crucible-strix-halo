"""A tiny random Qwen3.8-Flash-Next and its files in the real BF16 checkpoint layout (tests only).

The layout copies the real one: fused experts (mlp.experts.gate_up_proj [E, 2I, D], down_proj [E, D, I]), the
n-gram table split into shard_K tensors, BF16 floats, int64 hash buffers, tensors spread over several files in
name order (so one file holds parts of two layers, as in the real index).
"""
import hashlib
import json
import os

import torch
from safetensors.torch import save_file
from transformers import Qwen4ExpConfig
from transformers.models.qwen4_exp import modeling_qwen4_exp as M

EOS = 5
TEXT = dict(hidden_size=64, hc_count=4, hc_lowrank=8, head_dim=16, num_attention_heads=4, num_key_value_heads=2,
            linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=6,
            num_experts=8, num_experts_per_tok=3, moe_intermediate_size=24, shared_expert_intermediate_size=24,
            vocab_size=300, ngram_vocab_size_base=50, split_ngram_parts=4, ple_embed_dim=64, heads_per_ngram=8,
            indexer_budget=16, indexer_compress_ratio=4, indexer_head_dim=16, indexer_n_heads=4, indexer_kv_heads=1,
            layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2, num_hidden_layers=8, ple_layer_ids=[2],
            eos_token_id=EOS, bos_token_id=EOS, max_position_embeddings=4096,
            rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25,
                                 mrope_interleaved=True, mrope_section=[1, 1, 0]))
VISION = dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64)


def config_dict():
    return Qwen4ExpConfig(text_config=dict(TEXT), vision_config=dict(VISION)).to_dict()


def model(seed=0):
    """The official model with random BF16-representable weights (so both sides use the same values)."""
    torch.manual_seed(seed)
    cfg = Qwen4ExpConfig(**config_dict())
    m = M.Qwen4ExpForConditionalGeneration(cfg).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            # Init leaves norms and the PLE conv at zero; noise makes every weight matter.
            p.add_(torch.randn_like(p) * (0.3 if p.ndim == 1 or "conv" in name else 0.05))
            p.copy_(p.to(torch.bfloat16).float())
    m.set_attn_implementation("sdpa")
    m.set_experts_implementation("eager")
    return m


def write_checkpoint(m, folder, files=7):
    os.makedirs(folder, exist_ok=True)
    parts = m.config.text_config.split_ngram_parts
    tensors = {}
    for name, t in m.state_dict().items():
        if name.startswith("model.visual."):
            continue
        if name.endswith("ngram_embedding.weight"):
            for k, piece in enumerate(t.chunk(parts, dim=0)):
                tensors[name.replace("ngram_embedding.weight", f"ngram_embedding.shard_{k}.weight")] = piece
        else:
            tensors[name] = t
    names = sorted(tensors)
    per = -(-len(names) // files)
    weight_map = {}
    for i in range(files):
        fname = f"model-{i + 1:05d}-of-{files:05d}.safetensors"
        group = {n: (tensors[n].to(torch.bfloat16) if tensors[n].is_floating_point() else tensors[n]).contiguous()
                 for n in names[i * per:(i + 1) * per]}
        save_file(group, os.path.join(folder, fname), metadata={"format": "pt"})
        weight_map.update({n: fname for n in group})
    json.dump(dict(metadata={}, weight_map=weight_map), open(os.path.join(folder, "model.safetensors.index.json"), "w"))
    json.dump(config_dict(), open(os.path.join(folder, "config.json"), "w"))
    return weight_map


def texts(path, chunks=3, length=48, seed=1):
    """A texts.json in the harness format, with EOS tokens inside the chunks (they reset the n-gram history)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for c in range(chunks):
        ids = torch.randint(6, 300, (length,), generator=g)
        ids[[7, 19 + c]] = EOS
        ids = ids.tolist()
        out.append(dict(kind="prose" if c % 2 == 0 else "code", source=f"tiny {c}", ids=ids,
                        positions=list(range(8, length, 4)), sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
    body = json.dumps(dict(tokenizer_sha256="none", chunk=length, context=8, stride=4, chunks=out), separators=(",", ":"))
    open(path, "w").write(body)
    return json.loads(body), hashlib.sha256(body.encode()).hexdigest()
