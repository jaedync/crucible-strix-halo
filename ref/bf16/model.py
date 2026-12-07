"""The official Transformers modules for one Qwen3.8-Flash-Next decoder layer, run in fp32 (task 112).

The math comes from transformers.models.qwen4_exp (pinned version in REQUIREMENTS). This file only does three
things that the official model cannot do in 10 GB of RAM:
  1. It builds one decoder layer at a time on the meta device and loads its weights from the BF16 files.
  2. It runs the routed experts one expert at a time over the tokens of all chunks (the official module needs the
     whole [512, 1280, 2560] tensor in memory). The loop copies the official eager expert loop line for line.
  3. It replaces the 320M-row n-gram table with the rows that the text set uses (same values, same lookup).
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen4ExpConfig
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen4_exp import modeling_qwen4_exp as M

PREFIX = "model.language_model."
NGRAM_TABLE = "ple.ple_embedding.ngram_embedding.weight"


def text_config(config_dict):
    """The text config of the checkpoint's config.json, with the reference implementations chosen."""
    cfg = Qwen4ExpConfig(**config_dict).text_config
    # sdpa: the eager path keeps a [24, 4096, 4096] fp32 score tensor (1.6 GB); both are the official math.
    cfg._attn_implementation = "sdpa"
    # eager: the plain per-expert loop that `expert_loop` copies; grouped_mm only changes the sum order.
    cfg._experts_implementation = "eager"
    return cfg


def _skip(name):
    return name.startswith("mlp.experts.") or name == NGRAM_TABLE


def build_layer(cfg, index, store, dtype=torch.float32):
    """Decoder layer `index` with its weights from `store`; the experts and the n-gram table stay on meta."""
    with torch.device("meta"):
        layer = M.Qwen4ExpTextDecoderLayer(cfg, index)
    prefix = f"{PREFIX}layers.{index}."
    names = [n for n, _ in layer.named_parameters()] + [n for n, _ in layer.named_buffers()]
    state = {n: store.get(prefix + n, dtype=dtype) for n in names if not _skip(n)}
    missing, unexpected = layer.load_state_dict(state, strict=False, assign=True)
    left = [n for n in missing if not _skip(n)]
    if left or unexpected:
        raise ValueError(f"layer {index}: missing {left}, unexpected {unexpected}")
    return layer.eval()


def build_mixer(cfg, store, dtype=torch.float32):
    """The final hyper-connection mixer (no injection weight, no write-back)."""
    with torch.device("meta"):
        mixer = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    prefix = PREFIX + "hyper_connection_mixer."
    state = {n: store.get(prefix + n, dtype=dtype) for n, _ in mixer.named_parameters()}
    mixer.load_state_dict(state, strict=True, assign=True)
    return mixer.eval()


class RowTable(nn.Module):
    """nn.Embedding over a subset of rows: `ids` sorted unique global row numbers, `weight` their values."""

    def __init__(self, ids, weight):
        super().__init__()
        self.register_buffer("ids", ids)
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, rows):
        pos = torch.searchsorted(self.ids, rows)
        if bool((pos >= len(self.ids)).any()) or not torch.equal(self.ids[pos.clamp(max=len(self.ids) - 1)], rows):
            raise KeyError("n-gram row outside the gathered set")
        return F.embedding(pos, self.weight)


class _Capture(nn.Module):
    """Stands in for the n-gram table to record the row numbers that the official hash computes."""

    def __init__(self, device="cpu"):
        super().__init__()
        self.weight = torch.empty(0, device=device)
        self.rows = None

    def forward(self, rows):
        self.rows = rows.clone()
        return torch.zeros(*rows.shape, 1)


def ngram_rows(cfg, ids):
    """The global n-gram table rows [T, 16] that the official PLE hash gives for token ids [1, T]."""
    ple_index = cfg.ple_layer_ids.index(min(cfg.ple_layer_ids))
    with torch.device("meta"):
        emb = M.Qwen4ExpTextNGramEmbedding(cfg, cfg.ple_embed_dim, min(cfg.ple_layer_ids) - 1, ple_index)
    # The buffers are built from the config on the real device; the run checks them against the stored ones.
    emb.layer_multipliers = M._build_layer_multipliers(emb.unigram_vocab_size, emb.ngram_size, ple_index, emb.seed)
    emb.ngram_heads_vocab_sizes = torch.tensor(emb.head_vocab_sizes, dtype=torch.long)
    emb.ngram_heads_offsets = torch.tensor(emb.head_offsets, dtype=torch.long)
    cap = _Capture()
    emb.ngram_embedding = cap
    emb(ids, None)
    return cap.rows[0], emb


def set_rows(layer, ids, weight):
    layer.ple.ple_embedding.ngram_embedding = RowTable(ids, weight)


class Prologue:
    """Position embeddings and the causal mask of one T-token chunk, built as Qwen4ExpTextModel.forward does."""

    def __init__(self, cfg, length, dtype=torch.float32):
        with torch.device("cpu"):
            rotary = M.Qwen4ExpTextRotaryEmbedding(config=cfg)
        probe = torch.empty(1, length, cfg.hidden_size, dtype=dtype)
        position_ids = torch.arange(length).view(1, 1, -1).expand(4, 1, -1)
        text_position_ids, position_ids = position_ids[0], position_ids[1:]
        self.mask = create_causal_mask(config=cfg, inputs_embeds=probe, attention_mask=None, past_key_values=None,
                                       position_ids=text_position_ids, allow_is_causal_skip=False)
        self.position_embeddings = rotary(probe, position_ids)


def embed(cfg, store, ids, dtype=torch.float32):
    """inputs_embeds.repeat(1, 1, hc_count) for token ids [B, T]: the stream stack before layer 0."""
    uniq, inverse = torch.unique(ids, return_inverse=True)
    rows = store.rows(PREFIX + "embed_tokens.weight", uniq.numpy(), dtype=dtype)
    return F.embedding(inverse, rows).repeat(1, 1, cfg.hc_count)


def attention_part(layer, hidden, ids, pro):
    """Qwen4ExpTextDecoderLayer.forward up to the MoE input: (moe input x, stream stack, MoE injection weights)."""
    if layer.ple is not None:
        hidden = hidden + layer.ple(hidden, ids, None, conv_mask=None)
    x, hyper, inject = layer.attn_hyper_connection(hidden)
    if layer.layer_type == "linear_attention":
        y = layer.linear_attn(x, cache_params=None, attention_mask=None)
    else:
        y, _ = layer.self_attn(x, pro.position_embeddings, attention_mask=pro.mask, past_key_values=None)
    hidden = hyper + (y.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
    x, hyper, inject = layer.mlp_hyper_connection(hidden)
    return x, hyper, inject


def write_back(hyper, y, inject):
    """The MoE-site write-back of Qwen4ExpTextDecoderLayer.forward."""
    return hyper + (y.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


def expert_loop(layer, x, expert, dtype=torch.float32):
    """Qwen4ExpTextSparseMoeBlock.forward for x [N, D] with expert(e) -> (gate_up [2I, D], down [D, I]).

    The routed sum copies Qwen4ExpTextExperts.forward (eager): experts in id order, the tokens of one expert in
    (top-k slot, token) order, index_add_ into a zero tensor. Only experts with tokens are read.
    """
    mlp = layer.mlp
    shared = mlp.shared_expert(x)
    _, weights, chosen = mlp.gate(x)
    routed = torch.zeros_like(x)
    hit = torch.unique(chosen).tolist()
    for e in hit:
        slot, token = torch.where((chosen == e).T)
        gate_up, down = expert(e)
        gate, up = F.linear(x[token], gate_up.to(dtype)).chunk(2, dim=-1)
        h = mlp.experts.act_fn(gate) * up
        h = F.linear(h, down.to(dtype)) * weights[token, slot, None]
        routed.index_add_(0, token, h.to(routed.dtype))
    shared = F.sigmoid(mlp.shared_expert_gate(x)) * shared
    return routed + shared, chosen


def head_logprobs(mixer, lm_head, hidden, block=256):
    """Yield (row slice, fp32 logits, fp32 log-softmax) for stream stacks hidden [P, W].

    The logits are the fp32 reference. The log-sum-exp is taken in fp64 so that the stored log-probs carry no
    extra rounding beyond the final cast to fp32.
    """
    for s in range(0, hidden.shape[0], block):
        x = mixer(hidden[s:s + block])
        logits = F.linear(x, lm_head)
        lse = torch.logsumexp(logits.double(), dim=-1, keepdim=True)
        yield slice(s, s + x.shape[0]), logits, (logits.double() - lse).float()


def rel_l2(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def top_sorted(logprobs, k):
    """(ids, values) of the k largest per row, ties to the lower id (a stable sort, not topk)."""
    order = torch.sort(logprobs, dim=-1, descending=True, stable=True).indices[:, :k]
    return order, torch.gather(logprobs, -1, order)

