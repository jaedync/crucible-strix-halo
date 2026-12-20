# SPDX-License-Identifier: Apache-2.0
"""Nano text decoder for GPUs outside the fork's attention and MoE dispatch.

Use the short-context equations in tests/nemochonk/nemochonk_oracle.py.
At 640 tokens every causal key fits in DSA's 2,048 slots. No indexer is needed.
"""

import json
import math
from types import SimpleNamespace

import torch
from nano_overlay import Checkpoint, Shape, relu2, unpack
from nano_traces import CONTEXT, messages, stop_requested, temperatures
from torch.nn import functional as F


def rounded(x, group=32, scales=None):
    # Simulate E4M3 even on Ampere. Each power-of-two scale is shared by one block.
    blocks = x.bfloat16().float().unflatten(-1, (-1, group))
    if scales is None:
        peak = blocks.abs().amax(-1) / 448
        mantissa, exponent = torch.frexp(peak)
        scales = torch.exp2((exponent - (mantissa == 0.5).int()).float())
    scale = scales.unsqueeze(-1)
    raw = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (raw.float() * scale).flatten(-2).bfloat16()


def load(base, c, device):
    weights = {}
    with Checkpoint(base) as src:
        for key in src.index:
            if not key.startswith(
                ("layers.", "tok_embeddings.", "output.", "norm.", "wide_residual_readout.")
            ):
                continue
            if ".experts." in key:
                if ".experts.0." in key:
                    bank = torch.empty((c.experts, *src[key].shape), dtype=torch.uint8, device=device)
                    for i in range(c.experts):
                        bank[i].copy_(src[key.replace(".experts.0.", f".experts.{i}.")])
                    if key.endswith("_scale") and bank.amax() == 255:
                        raise ValueError(f"Reserved MXFP4 scale in {key}")
                    weights[key.replace(".experts.0.", ".experts.")] = bank
            elif ".indexer." not in key and not key.endswith(".qscale_weight"):
                weight = src[key].to(device)
                scale = key.removesuffix(".weight") + ".qscale_weight"
                if scale in src.index:
                    factors = src[scale].to(device)
                    mantissa, _ = torch.frexp(factors)
                    if not ((mantissa == 0.5) & (factors >= torch.finfo(torch.float32).tiny)).all():
                        raise ValueError(f"Invalid MXFP8 scale in {key}")
                    weight = rounded(weight, scales=factors)
                    weights[scale] = True
                weights[key] = weight
    return weights


def project_routes(x, ids, w, s, repeat):
    x = rounded(x)
    if x.is_cuda:
        from nano_mx import gemv

        return gemv(x, ids, w, s, repeat)
    # The small CPU oracle tests do not require Triton.
    matrices = unpack(w[ids.flatten()], s[ids.flatten()])
    return torch.bmm(matrices, x.repeat_interleave(repeat, 0).unsqueeze(2)).squeeze(2)


def rms(x, gain):
    return (F.rms_norm(x.float(), (x.size(-1),), eps=1e-5) * gain).bfloat16()


class Decoder:
    def __init__(self, base, c, device):
        self.c, self.device = c, device
        self.w = load(base, c, device)
        self.positions = torch.arange(CONTEXT, device=device)
        self.cache = {}
        self.graph = None

    def reset(self, batch):
        if self.cache and self.batch != batch:
            self.graph = None
            self.cache = {}
        self.batch = batch
        if self.cache:
            for buffers in self.cache.values():
                for buf in buffers:
                    buf.zero_()
            return
        c = self.c
        for i, op in enumerate(c.pattern):
            if op == "M":
                width = c.gdp_heads * (4 * c.key_dim + 3 * c.value_dim)
                self.cache[i] = (
                    torch.zeros(batch, 3, width, device=self.device, dtype=torch.bfloat16),
                    torch.zeros(batch, c.gdp_heads, c.value_dim, c.key_dim, device=self.device),
                )
            elif op == "*":
                self.cache[i] = (
                    torch.zeros(batch, CONTEXT, 2 * c.head_dim, device=self.device, dtype=torch.bfloat16),
                )

    def linear(self, name, x, fp32=False):
        weight = self.w[name + ".weight"]
        x = rounded(x) if name + ".qscale_weight" in self.w else x.bfloat16()
        if not x.is_cuda:
            # Round only after accumulation, including on CPUs with BF16 GEMM.
            result = F.linear(x.float(), weight.float())
            return result if fp32 else result.bfloat16()
        if fp32:
            return torch.mm(x, weight.T, out_dtype=torch.float32)
        return F.linear(x, weight)

    def mix(self, streams, reader, norm):
        gates = self.w[reader + ".read_logit"].float().sigmoid().bfloat16()
        x = (streams.float() * gates[:, None]).sum(1).bfloat16()
        return rms(x, self.w[norm + ".weight"])

    def gdp(self, p, x, history, state):
        c = self.c
        qkv = [self.linear(p + "w" + s, x) for s in "qkv"]
        window = torch.cat((history, torch.cat(qkv, -1).unsqueeze(1)), 1)
        history.copy_(window[:, 1:])
        kernel = torch.cat([self.w[p + s + "_conv1d.weight"] for s in "qkv"])
        conv = F.silu((window.float() * kernel.T).sum(1)).bfloat16().float()
        q, k, v = conv.split([z.size(-1) for z in qkv], -1)

        def unit(y):
            return y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)

        q = unit(q.reshape(-1, c.gdp_heads, c.key_dim)) / math.sqrt(c.key_dim)
        k = unit(k.reshape(-1, c.gdp_heads, 3, c.key_dim))
        v = v.reshape(-1, c.gdp_heads, 3, c.value_dim)
        decay = self.linear(p + "w_decay", x).float() + self.w[p + "decay.dt_bias"]
        log_decay = -self.w[p + "decay.A_log"].float().exp() * F.softplus(decay)
        state.mul_(log_decay.exp()[..., None, None])
        beta = self.linear(p + "w_beta", x).float().sigmoid().view(-1, c.gdp_heads, 3)
        for j in range(3):
            key = k[:, :, j, None, :]
            delta = v[:, :, j] - (state * key).sum(-1)
            state.add_((delta * beta[:, :, j, None]).unsqueeze(-1) * key)
        read = (state * q.unsqueeze(-2)).sum(-1).bfloat16()
        gate = self.linear(p + "wo_gate", x).float().view_as(read)
        gain = self.w[p + "o_norm.weight"].view(c.gdp_heads, c.value_dim)
        return self.linear(p + "wo", rms(read * F.silu(gate), gain).flatten(1))

    def attention(self, p, x, kv, pos):
        q = self.linear(p + "wq", x).view(len(x), self.c.n_heads, self.c.head_dim)
        pair = torch.cat([self.linear(p + "w" + s, x) for s in "kv"], -1)
        kv.index_copy_(1, pos, rounded(pair, 128).unsqueeze(1))
        k, v = kv.float().chunk(2, -1)
        score = q.float() @ k.mT / math.sqrt(self.c.head_dim)
        prob = score.masked_fill(self.positions > pos, -math.inf).softmax(-1)
        return self.linear(p + "wo", (prob @ v).flatten(1))

    def ffn(self, p, x):
        hidden = self.linear(p + ".w1", x).float()
        return self.linear(p + ".w2", relu2(hidden))

    def mixture(self, layer, shortcut, x):
        w = self.w
        score = self.linear(layer + ".gate", shortcut, fp32=True).sigmoid()
        ids = (score + w[layer + ".router_biases"]).argsort(dim=-1, descending=True, stable=True)[
            :, : self.c.topk
        ]
        selected = score.gather(1, ids)
        gates = selected / selected.sum(1, keepdim=True) * 3.16
        latent = self.linear(layer + ".routed_expert_down_proj", shortcut)
        a, b = (layer + ".experts." + name + ".weight" for name in ("w1", "w2"))
        mid = project_routes(latent, ids, w[a], w[a + "_scale"], self.c.topk)
        output = project_routes(relu2(mid), ids, w[b], w[b + "_scale"], 1)
        mixed = (output.view(*ids.shape, -1) * gates.unsqueeze(-1)).sum(1).bfloat16()
        unit = F.rms_norm(mixed.float(), (self.c.latent_dim,), eps=1e-5).bfloat16()
        latent = unit * w[layer + ".routed_expert_norm.weight"]
        routed = self.linear(layer + ".routed_expert_up_proj", latent)
        return routed.float() + self.ffn(layer + ".shared_experts", x)

    def step(self, ids, pos):
        streams = self.w["tok_embeddings.weight"][ids][:, None].expand(-1, 3, -1)
        for i, op in enumerate(self.c.pattern):
            layer = f"layers.{i - (op == 'E')}"
            path = layer + (".attention" if op in "M*" else ".ffn")
            connection = path + "_connection."
            x = self.mix(streams, connection + "reader", path + "_norm")
            if op in "M*":
                shortcut = streams
                if op == "M":
                    update = self.gdp(path + ".", x, *self.cache[i])
                else:
                    update = self.attention(path + ".", x, *self.cache[i], pos)
            elif op == "-":
                update = self.ffn(path + ".ffn", x)
            else:
                pre = self.mix(shortcut, layer + ".shortcut_moe_reader", layer + ".shortcut_moe_pre_norm")
                update = self.mixture(layer, pre, x)
            writer = connection + "writer."
            gain = 2 * self.w[writer + "write_logit"].float().sigmoid()
            retain = 1 - 0.1 * (-self.w[writer + "discount.retention_logit"].float()).sigmoid()
            streams = (streams * retain[:, None] + update[:, None] * gain[:, None]).bfloat16()
        hidden = self.mix(streams, "wide_residual_readout", "norm")
        return hidden, self.linear("output", hidden, fp32=True)

    def prepare(self, batch):
        self.reset(batch)
        if self.device == "cpu" or self.graph is not None:
            return
        # The same fixed batch advances one token per sequence, including prompts.
        self.ids = torch.zeros(batch, device=self.device, dtype=torch.long)
        self.pos = torch.zeros(1, device=self.device, dtype=torch.long)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.step(self.ids, self.pos)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.step(self.ids, self.pos)
        self.reset(batch)

    def decode(self, ids, pos):
        if self.graph is None:
            return self.step(ids, torch.tensor([pos]))
        self.ids.copy_(ids)
        self.pos.fill_(pos)
        self.graph.replay()
        return self.output


def draw(logits, t, args, generators, lengths, position):
    scores = logits / torch.where(t > 0, t, 1.0)
    if args.min_p:
        cutoff = scores.amax(-1, keepdim=True) + math.log(args.min_p)
        scores = scores.masked_fill(scores < cutoff, -math.inf)
    if args.top_p < 1:
        ranked, order = scores.sort(descending=True)
        prob = ranked.softmax(-1)
        ranked.masked_fill_(prob.cumsum(-1) - prob >= args.top_p, -math.inf)
        scores = scores.scatter(1, order, ranked)
    # A request consumes random numbers only for its own completion rows.
    noise = torch.ones_like(scores)
    for i, generator in enumerate(generators):
        if lengths[i] <= position:
            noise[i].exponential_(generator=generator)
    return torch.where(t.flatten() == 0, logits.argmax(-1), (scores - noise.log()).argmax(-1))


@torch.no_grad()
def sample_batch(decoder, prompts, temps, eos, args, start):
    batch, device = len(prompts), decoder.device
    lengths = list(map(len, prompts))
    size = max(lengths) + args.max_new
    if size > CONTEXT or min(lengths) < 2:
        raise ValueError("Check prompt lengths and --max-new against the 640-token context.")
    decoder.prepare(batch)
    generators = [torch.Generator(device=device).manual_seed(start + i) for i in range(batch)]
    valid = torch.ones((), dtype=torch.bool, device=device)
    t = torch.tensor(temps, device=device)[:, None]
    tokens = torch.zeros(batch, size, dtype=torch.long, device=device)
    for i, prompt in enumerate(prompts):
        tokens[i, : len(prompt)] = torch.tensor(prompt, device=device)
    hidden = torch.empty(batch, size - 1, decoder.c.dim, device=device, dtype=torch.bfloat16)
    scores = torch.empty(batch, size - 1, args.top_k, device=device)
    top = torch.empty_like(scores, dtype=torch.int32)
    sampling = torch.tensor(lengths, device=device)
    for pos in range(size - 1):
        if pos % 8 == 0 and stop_requested():
            raise InterruptedError("Resume from the last complete trace shard.")
        h, logits = decoder.decode(tokens[:, pos], pos)
        hidden[:, pos].copy_(h)
        if pos + 1 < min(lengths):
            continue
        if args.top_k:
            values, indices = logits.log_softmax(-1).topk(args.top_k)
            scores[:, pos], top[:, pos] = values, indices
        valid.logical_and_(logits.isfinite().all())
        chosen = draw(logits, t, args, generators, lengths, pos + 1)
        tokens[:, pos + 1] = torch.where(pos + 1 >= sampling, chosen, tokens[:, pos + 1])
    if not valid:
        raise ValueError("Nonfinite teacher logits")
    rows = []
    for i, p in enumerate(lengths):
        ids = tokens[i, : p + args.max_new].int().cpu()
        stops = (ids[p:] == eos).nonzero()
        if len(stops):
            ids = ids[: p + int(stops[0, 0]) + 1]
        end = len(ids) - 1
        row = {
            "ids": ids.contiguous(),
            "prompt": torch.tensor(p),
            "hidden": hidden[i, :end].cpu(),
            "temperature": torch.tensor(temps[i], dtype=torch.float32),
        }
        if args.top_k:
            row.update(top_ids=top[i, p - 1 : end].cpu(), logp=scores[i, p - 1 : end].cpu())
        if not row["hidden"].isfinite().all() or (args.top_k and not row["logp"].isfinite().all()):
            raise ValueError("Nonfinite teacher trace")
        rows.append(row)
    return rows


def memory_guard():
    # Leave two GiB for driver and non-allocator memory. Check the change in
    # device free space as well, since CUDA graphs can allocate outside PyTorch.
    free, total = torch.cuda.mem_get_info()
    ceiling = 90 if free >= 90 * 2**30 else 74
    torch.cuda.set_per_process_memory_fraction((ceiling - 2) * 2**30 / total)

    def check():
        used = free - torch.cuda.mem_get_info()[0]
        if used > ceiling * 2**30:
            raise RuntimeError(f"Capture exceeded the {ceiling} GiB device budget. Reduce --batch.")
        return used

    return check


def portable_teacher(args):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    params = json.loads((args.base / "params.json").read_text())
    c = SimpleNamespace(
        **vars(Shape()), pattern=params["hybrid_layer_pattern"], gdp_heads=24, key_dim=128, value_dim=64
    )
    tokenizer = MistralTokenizer.from_file(str(args.base / "tekken.json"))
    eos = tokenizer.instruct_tokenizer.tokenizer.eos_id
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    check = memory_guard()
    decoder = Decoder(args.base, c, "cuda")

    def generate(args, start):
        indices = range(start, start + args.batch)
        requests = (ChatCompletionRequest.from_openai(messages=messages(i)) for i in indices)
        prompts = [tokenizer.encode_chat_completion(req).tokens for req in requests]
        rows = sample_batch(decoder, prompts, temperatures(args, indices), eos, args, start)
        generate.max_sampled_device_bytes = max(generate.max_sampled_device_bytes, check())
        return rows

    generate.max_sampled_device_bytes = check()

    return generate
