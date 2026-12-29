# SPDX-License-Identifier: Apache-2.0
"""Exercise the real Transformers 5.26.0 decoder on a miniature, local BF16 snapshot."""
from dataclasses import replace
import json
import os

import numpy as np
import pytest

from tools.kld_reference import qwen4, stream


torch = pytest.importorskip('torch')
safe = pytest.importorskip('safetensors.torch')
m = pytest.importorskip('transformers.models.qwen4_moe.modeling_qwen4_moe')


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def snapshot(tmp_path, monkeypatch, request):
    depth, budget = getattr(request, 'param', (4, 16))
    for name in tuple(os.environ):
        if name.startswith('CRUCIBLE_'):
            monkeypatch.delenv(name)
    cfg = m.Qwen4MoeTextConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=depth, hc_count=2, hc_lowrank=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, indexer_n_heads=4,
        indexer_head_dim=8, indexer_budget=budget, indexer_compress_ratio=4,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8, shared_expert_intermediate_size=8,
        eos_token_id=31, ple_layer_ids=[2], heads_per_ngram=2, ngram_vocab_size_base=47, split_ngram_parts=2,
        rope_parameters=dict(rope_type='default', rope_theta=10000., mrope_section=[2, 1, 1]))
    cfg._attn_implementation = cfg._experts_implementation = 'eager'
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = m.Qwen4MoeTextModel(cfg).eval().bfloat16()
        # Only trained weights are BF16. The producer constructs the rotary frequencies in FP32.
        model.rotary_emb = m.Qwen4MoeTextRotaryEmbedding(cfg).eval()
        tensors = {'model.language_model.'+k: t for k, t in model.state_dict().items()}
        tensors['lm_head.weight'] = torch.randn(32, 16).bfloat16()
    name = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.'
    for i, shard in enumerate(tensors.pop(name+'weight').chunk(2)):
        tensors[f'{name}shard_{i}.weight'] = shard.clone()
    safe.save_file(tensors, tmp_path/'model.safetensors')
    index = dict(weight_map=dict.fromkeys(tensors, 'model.safetensors'))
    (tmp_path/'model.safetensors.index.json').write_text(json.dumps(index))
    data = dict(model_type='qwen4_moe', text_config=cfg.to_dict())
    (tmp_path/'config.json').write_text(json.dumps(data))
    return model, qwen4.Shards(tmp_path)


def project_rows(hidden, store):
    head = store.get('lm_head.weight').float()
    return torch.stack([head @ row.float() for row in hidden])


def scores(gate, args, output):
    return output[0].softmax(dim=-1, dtype=torch.float32)


@pytest.mark.parametrize('index', [1, 3])
def test_ple_and_indexed_layer_calls(snapshot, index):
    model, store = snapshot
    adapter = qwen4.Qwen4(model.config, store, route_scores=scores)
    adapter.visits = (index,)
    case = stream.Case('layer', tuple(range(13)), 12)
    with torch.inference_mode():
        ids = torch.tensor([case.ids[:-1]])
        x = model.embed_tokens(ids)
        kwargs = dict(config=model.config, inputs_embeds=x, cache=None, attention_mask=None)
        pos = torch.arange(12).view(1, 1, -1).expand(3, 1, -1)
        h = model.layers[index](x.repeat(1, 1, 2), position_embeddings=model.rotary_emb(x, pos),
                                attention_mask=m.create_compression_mask(**kwargs), cache=None,
                                conv_mask=m.create_recurrent_attention_mask(**kwargs), ple_input_ids=ids)
        expected = project_rows(model.hyper_connection_mixer(h)[0, -1:], store)
    actual = stream.capture(adapter, [case])
    np.testing.assert_array_equal(actual.logits, expected.numpy())


def test_snapshot_uses_top_level_image_token(snapshot):
    _, store = snapshot
    path = store.root / 'config.json'
    config = json.loads(path.read_text())
    config['image_token_id'] = 29
    path.write_text(json.dumps(config))
    adapter = qwen4.Qwen4.from_snapshot(store.root)
    assert adapter.image_token_id == 29
    assert qwen4.Qwen4.from_snapshot(store.root, image_token_id=29).image_token_id == 29
    with pytest.raises(ValueError, match='image token'):
        qwen4.Qwen4.from_snapshot(store.root, image_token_id=28)


def test_local_snapshot_precision_pair_and_spill(snapshot, tmp_path):
    _, store = snapshot
    adapter = qwen4.Qwen4.from_snapshot(store.root, device='cpu')
    first = stream.Case('first', tuple(range(20)), 12)
    other = stream.Case('other', tuple(reversed(first.ids)), 12)
    result = stream.precision_pair(adapter, [first, other], scratch=tmp_path, memory_bytes=1)
    assert len(result.noise) == 16 and all(row.repeatable for row in result.noise)
    assert any(row.max_error > 0 for row in result.noise)
    alone = stream.capture(adapter, [other])
    np.testing.assert_array_equal(result.native.logits[8:], alone.logits)
    assert result.native.decisions[8:] == alone.decisions


def test_default_ranking_uses_fp32_probabilities(snapshot):
    model, store = snapshot
    adapter = qwen4.Qwen4(model.config, store)
    output = (torch.tensor([[1., 2., -3., 4.]], dtype=torch.bfloat16), None, None)
    actual = adapter.route_scores(None, (), output)
    torch.testing.assert_close(actual, scores(None, (), output), rtol=0, atol=0)


def test_device_and_full_precision_head(snapshot):
    model, store = snapshot
    adapter = qwen4.Qwen4(model.config, store, device=torch.device('cpu'), head_tile=8)
    with adapter.execution('native'):
        x = torch.arange(256, dtype=torch.float32).reshape(8, 32) / 21
        actual = adapter.project(x.numpy())
        h = model.hyper_connection_mixer(x.bfloat16()).float()
        expected = project_rows(h, store)
        np.testing.assert_array_equal(actual, expected.numpy())
        assert not np.array_equal(actual, expected.bfloat16().float().numpy())


@pytest.mark.parametrize('snapshot', [(40, 2048)], indirect=True)
def test_official_depth_and_budget_are_prefix_invariant(snapshot):
    model, store = snapshot
    adapter = qwen4.Qwen4(model.config, store)
    case = stream.Case('4k-ties', tuple(i % 29 for i in range(4096+8)), 4096)
    result = stream.capture(adapter, [case])
    stream.verify_prefix(adapter, case, result, 0)


@pytest.mark.parametrize('arm', ['native', 'fp32'])
def test_one_causal_pass_and_eight_prefixes(snapshot, monkeypatch, arm):
    model, store = snapshot
    adapter = qwen4.Qwen4(model.config, store)
    calls = []
    original = m.Qwen4MoeTextDecoderLayer.forward

    def record(self, hidden_states, **kwargs):
        calls.append((hidden_states.shape[1], kwargs.get('cache', 'missing')))
        return original(self, hidden_states, **kwargs)

    monkeypatch.setattr(m.Qwen4MoeTextDecoderLayer, 'forward', record)
    case = stream.Case('4k', tuple(i % 29 for i in range(4096+8)), 4096)
    result = stream.capture(adapter, [case], arm=arm)
    assert calls == [(4103, None)] * 4
    assert len(result.keys) == 8 and all(len(d) == 4 for d in result.decisions)
    for i, key in enumerate(result.keys):
        if arm == 'native':
            stream.verify_prefix(adapter, case, result, i)
        else:
            # The promoted control uses different GEMM shapes in upstream projections.
            # Check its drift separately. Only the native comparison proves bitwise parity.
            prefix = replace(case, ids=case.ids[:key.visible+1], prefix_len=key.visible)
            one = stream.capture(adapter, [prefix], arm=arm)
            assert result.keys[i] == one.keys[0] and result.routes[i] == one.routes[0]
            np.testing.assert_allclose(result.logits[i], one.logits[0], rtol=0, atol=1e-6)
    assert calls[4:] == [(4096+i, None) for i in range(8) for _ in range(4)]


@pytest.mark.parametrize('prefix,total', [(1022, 1029), (990, 997), (124, 131), (4092, 4099),
                                        (1150, 1157), (4096, 4103), (4099, 4103), (1, 3)])
@pytest.mark.parametrize('kv_heads', [1, 2])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_blocked_attention_bounds_every_prefix_tile(snapshot, monkeypatch, kv_heads, dtype, prefix, total):
    from tools.kld_reference import qwen4_attention as qa

    model, _ = snapshot
    cfg = model.config
    cfg.num_key_value_heads = kv_heads
    cfg.indexer_budget = 2048 if prefix <= 1024 else 16
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        layer = m.Qwen4MoeTextAttention(cfg, 3).to(dtype).eval()
        x = torch.randn(1, total, cfg.hidden_size).to(dtype)
    attention = qa.BlockedAttention(layer, m).eval()
    tiles = []
    matmul = torch.matmul

    def record(left, right):
        if left.ndim == 5 and left.shape[-1] == cfg.head_dim:
            tiles.append(tuple(right.shape))
        return matmul(left, right)

    def run(hidden):
        length = hidden.shape[1]
        pos = torch.arange(length).view(1, 1, -1).expand(3, 1, -1)
        return attention(hidden, model.rotary_emb(hidden, pos), torch.arange(length+1)[None])[0]

    monkeypatch.setattr(torch, 'matmul', record)
    short = run(x[:, :prefix])
    extended = run(x)
    # A masked zero times NaN still contaminates a dense value reduction.
    x[:, prefix:] = float('nan')
    poisoned = run(x)
    assert torch.isnan(poisoned[:, prefix:]).all()
    assert torch.isfinite(poisoned[:, :prefix]).all()
    assert torch.equal(short, poisoned[:, :prefix])
    assert torch.equal(short, extended[:, :prefix])
    width = cfg.indexer_budget + cfg.indexer_compress_ratio - 1
    assert set(tiles) == {(1, kv_heads, qa.ATTENTION_QUERIES, cfg.head_dim, width)}


def test_gather_memory_at_64k():
    from tools.kld_reference import qwen4_attention as qa

    # FP32 MHA is the largest gather. GQA must keep its two KV heads unreplicated.
    assert qa.ATTENTION_QUERIES * 16 * 2051 * 256 * 4 < 2**30


@pytest.mark.parametrize('length', [1, 1022, 1029, 4096, 4103])
def test_indexer_bounds_complete_groups(snapshot, monkeypatch, length):
    from tools.kld_reference import qwen4_attention as qa

    model, _ = snapshot
    indexer = model.layers[3].self_attn.indexer
    query = torch.ones(1, length, 4, 8)
    keys = torch.ones(1, 1, 8, (length+3)//4)
    monkeypatch.setattr(qa, '_index_vectors', lambda *args: (query, keys))
    matmul = torch.matmul
    calls = []

    def record(q, k):
        assert q.shape[1] == qa.INDEX_QUERIES
        assert torch.isfinite(k).all()
        calls.append(k.shape[-1])
        return matmul(q, k)

    monkeypatch.setattr(torch, 'matmul', record)
    blocks = qa._selections(m, indexer, query, None, torch.arange(length+1)[None])
    for start in range(0, length, qa.INDEX_QUERIES):
        stop = min(start + qa.INDEX_QUERIES, length)
        keys.fill_(1)
        keys[..., stop//4:] = float('nan')
        ids = next(blocks)
        assert ids.shape == (1, stop-start, indexer.token_budget+3)
        assert (ids < torch.arange(start+1, stop+1)[None, :, None]).all()
        if stop >= 4:
            assert calls[-1] == (start + qa.INDEX_QUERIES)//4


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_prefix_invariant_linear_all_tail_sizes(monkeypatch, dtype):
    # Small integers give an exact, independent dense oracle in both precisions.
    rng = torch.Generator().manual_seed(80)
    x = torch.randint(-2, 3, (515, 17), generator=rng).to(dtype)
    weight = torch.randint(-2, 3, (11, 17), generator=rng).to(dtype)
    linear = torch.nn.functional.linear
    expected = linear(x, weight)
    calls = []

    def record(rows, matrix, bias=None):
        assert rows.shape == (64, 17)
        calls.append(rows)
        return linear(rows, matrix, bias)

    monkeypatch.setattr(torch.nn.functional, 'linear', record)
    for n in range(516):
        calls.clear()
        out = qwen4._prefix_invariant_linear(x[:n], weight)
        assert out.dtype == dtype and out.device == x.device and not out.requires_grad
        assert torch.equal(out, expected[:n])
        assert len(calls) == (n+63)//64
        if n % 64:
            assert not calls[-1][n % 64:].count_nonzero()


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_keyword_linear_with_bias_and_leading_dims(dtype):
    weight = torch.arange(15).reshape(3, 5).to(dtype)
    bias = torch.tensor([3, -2, 1], dtype=dtype)
    for shape in [(5,), (0, 5), (2, 0, 5), (2, 3, 67, 5)]:
        x = (torch.arange(np.prod(shape)).reshape(shape) % 3).to(dtype)
        actual = qwen4._prefix_invariant_linear(input=x, weight=weight, bias=bias)
        assert torch.equal(actual, torch.nn.functional.linear(x, weight, bias))


class ShapeSensitiveLinear(torch.overrides.TorchFunctionMode):
    # Simulate a backend that changes arithmetic at M=384 on a CPU with stable GEMMs.
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.nn.functional.linear:
            x = args[0] if args else kwargs['input']
            self.calls.append(tuple(x.shape))
            if x.numel() // x.shape[-1] >= 384:
                return result + 1
        return result


@pytest.mark.parametrize('arm', ['native', 'fp32'])
@pytest.mark.parametrize('index', [0, 3])
def test_all_decoder_linears_have_fixed_shape(snapshot, arm, index):
    model, store = snapshot
    adapter = qwen4.Qwen4(model.config, store)
    x = np.random.default_rng(43).standard_normal((4103, adapter.width)).astype(np.float32)
    with adapter.execution(arm), adapter.layer(index) as forward:
        for p, n in [(507, 514), (1022, 1029), (383, 386), (4096, 4103)]:
            with ShapeSensitiveLinear() as probe:
                short = forward(stream.Block(0, (1,)*p, None), x[:p], None)
                long = forward(stream.Block(0, (1,)*n, None, n-p+1), x[:n], None)
            assert probe.calls and {shape[:-1] for shape in probe.calls} == {(64,)}
            assert short.routes[0] == long.routes[0]
            np.testing.assert_array_equal(short.hidden, long.hidden[:p])


@pytest.mark.parametrize('arm', ['native', 'fp32'])
def test_routed_expert_prefix_across_reduction_boundary(snapshot, monkeypatch, arm):
    model, store = snapshot
    adapter = qwen4.Qwen4(model.config, store)
    x = np.random.default_rng(155).standard_normal((386, adapter.width)).astype(np.float32)

    def top_two(gate, hidden):
        # Expert 0 processes slot 0 before slot 1. Three new rows shift every earlier row.
        logits = hidden.new_zeros(len(hidden), 4)
        logits[:383, :2] = hidden.new_tensor([1, 2])
        logits[383:, :2] = hidden.new_tensor([2, 1])
        weights, selected = logits.softmax(-1).topk(2)
        return logits, weights, selected

    monkeypatch.setattr(m.Qwen4MoeTextTopKRouter, 'forward', top_two)
    with adapter.execution(arm), adapter.layer(3) as forward, ShapeSensitiveLinear() as probe:
        short = forward(stream.Block(0, (1,)*383, None), x[:383], None)
        long = forward(stream.Block(0, (1,)*386, None, 4), x, None)
    assert short.routes[0].experts == long.routes[0].experts == (1, 0)
    assert long.routes[-1].experts == (0, 1)
    np.testing.assert_array_equal(short.hidden, long.hidden[:383])
    assert probe.calls and all(rows == 64 for rows, width in probe.calls)


@pytest.mark.parametrize('setting', ['_LINEAR_ROWS', 'INDEX_QUERIES', 'ATTENTION_QUERIES'])
def test_tile_change_rejects_stale_checkpoint(snapshot, monkeypatch, tmp_path, setting):
    from tools.kld_reference import qwen4_attention as qa

    model, store = snapshot
    adapter = qwen4.Qwen4(model.config, store)
    case = stream.Case('checkpoint', tuple(range(13)), 12)
    checkpoint = tmp_path / 'capture'
    adapter.capture([case], checkpoint_dir=checkpoint)
    module = qwen4 if setting == '_LINEAR_ROWS' else qa
    monkeypatch.setattr(module, setting, 32, raising=False)
    with pytest.raises(ValueError, match='checkpoint identity mismatch'):
        adapter.capture([case], checkpoint_dir=checkpoint)


@pytest.mark.parametrize('arm,tied', [('native', False), ('fp32', False), ('native', True)])
def test_blocked_indexer_matches_dense_at_partial_group(snapshot, monkeypatch, arm, tied):
    model, store = snapshot
    adapter = qwen4.Qwen4(model.config, store, route_scores=scores)
    adapter.visits = (3,)
    length = 1031
    case = stream.Case('indexed', tuple(i % 29 for i in range(length+1)), length-7)
    selected = []
    select = m.select_compression_indices

    def capture_indices(*args, **kwargs):
        ids = select(*args, **kwargs)
        selected.append(ids)
        return ids

    monkeypatch.setattr(m, 'select_compression_indices', capture_indices)
    if arm == 'fp32':
        model.float()
    topk = m.select_topk_indices
    if tied:
        # Equal scores force a tie at the last available group. Use the upstream
        # deterministic option for the dense oracle only, never for the adapter.
        monkeypatch.setattr(m, 'select_topk_indices', lambda x, k: topk(x, k, deterministic=True))
        with torch.no_grad():
            model.layers[3].self_attn.indexer.index_qk_proj.weight.zero_()
        read = store.get

        def zero_projection(name, selection=None):
            value = read(name, selection)
            return torch.zeros_like(value) if name.endswith('index_qk_proj.weight') else value

        monkeypatch.setattr(store, 'get', zero_projection)
    with torch.inference_mode():
        ids = torch.tensor([case.ids[:-1]])
        x = model.embed_tokens(ids)
        pos = torch.arange(length).view(1, 1, -1).expand(3, 1, -1)
        counts = torch.arange(length+1)[None]
        h = model.layers[3](x.repeat(1, 1, 2), position_embeddings=model.rotary_emb(x, pos),
                            attention_mask=counts, cache=None, ple_input_ids=ids)
        mixed = torch.cat([model.hyper_connection_mixer(row) for row in h[0, -8:].split(1)])
        expected = project_rows(mixed, store)
    monkeypatch.setattr(m, 'select_topk_indices', topk)
    project = adapter.project
    # Keep index selection exact. Eager FP32 reductions can vary with the query tile shape.
    atol = 0 if arm == 'native' else 1e-6

    def compare_inputs(x):
        np.testing.assert_allclose(x, h[0, -8:].float().numpy(), rtol=0, atol=atol)
        return project(x)

    monkeypatch.setattr(adapter, 'project', compare_inputs)
    queries = []
    matmul = torch.matmul

    def record(x, y):
        if x.ndim == 4 and x.shape[-2] == 4:
            queries.append((x.shape[1], y.shape[-1]))
        return matmul(x, y)

    monkeypatch.setattr(torch, 'matmul', record)
    actual = stream.capture(adapter, [case], arm=arm)
    assert queries == [(1024, 256), (1024, 512)]
    assert torch.equal(selected[0], torch.cat(selected[1:], dim=1))
    np.testing.assert_allclose(actual.logits, expected.numpy(), rtol=0, atol=atol)


def test_vtf07_qwen4_snapshot_rejects_bad_tensor_meta_symlink_header_and_reopen_toctou(snapshot, tmp_path, monkeypatch):
    import struct
    from tools.kld_reference.schema import sha

    _, store = snapshot
    # Valid real tensor_meta works on the miniature Qwen4 snapshot.
    dtype_str, shape, nbytes = store.tensor_meta('lm_head.weight')
    assert dtype_str == 'BF16' and shape == (32, 16) and nbytes == 32 * 16 * 2

    # Crafted shard with negative shape / mismatched byte span must fail closed.
    bad_snap = tmp_path / 'bad_qwen4'
    bad_snap.mkdir()
    hdr = json.dumps({'lm_head.weight': {'dtype': 'BF16', 'shape': [-32, 16], 'data_offsets': [0, 1024]}}).encode()
    (bad_snap / 'model.safetensors').write_bytes(struct.pack('<Q', len(hdr)) + hdr + bytes(1024))
    (bad_snap / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {'lm_head.weight': 'model.safetensors'}})
    )
    with pytest.raises(ValueError):
        qwen4.Shards(bad_snap).tensor_meta('lm_head.weight')

    # Non-dict safetensors header and symlink shard must fail closed.
    non_dict = tmp_path / 'non_dict.safetensors'
    non_dict.write_bytes(struct.pack('<Q', 2) + b'[]')
    with pytest.raises(ValueError):
        qwen4._read_safetensors_header(non_dict)
    link_shard = tmp_path / 'link.safetensors'
    link_shard.symlink_to(store.root / 'model.safetensors')
    with pytest.raises(ValueError, match='symlink'):
        qwen4._read_safetensors_header(link_shard)

    # vision_processor_config parses and hashes from one single read.
    proc = store.root / 'preprocessor_config.json'
    first = json.dumps({
        'do_rescale': True, 'rescale_factor': 1.0 / 255.0,
        'do_normalize': True, 'image_mean': [0.5, 0.5, 0.5], 'image_std': [0.5, 0.5, 0.5],
    }).encode()
    second = json.dumps({
        'do_rescale': True, 'rescale_factor': 0.25,
        'do_normalize': True, 'image_mean': [0.5, 0.5, 0.5], 'image_std': [0.5, 0.5, 0.5],
    }).encode()
    proc.write_bytes(first)
    orig_loads = json.loads

    def swap_during_parse(text, *args, **kwargs):
        proc.write_bytes(second)
        return orig_loads(text, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(qwen4, 'file_sha', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('reopened via file_sha')))
        mp.setattr(json, 'loads', swap_during_parse)
        parsed = qwen4.vision_processor_config(store.root)
    assert parsed['rescale_factor'] == pytest.approx(1.0 / 255.0)
    assert parsed['source_sha256'] == sha(first)


def _multi_shard_snapshot(tmp_path, monkeypatch):
    for name in tuple(os.environ):
        if name.startswith('CRUCIBLE_'):
            monkeypatch.delenv(name)
    cfg = m.Qwen4MoeTextConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=4, hc_count=2, hc_lowrank=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, indexer_n_heads=4,
        indexer_head_dim=8, indexer_budget=16, indexer_compress_ratio=4,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8, shared_expert_intermediate_size=8,
        eos_token_id=31, ple_layer_ids=[2], heads_per_ngram=2, ngram_vocab_size_base=47, split_ngram_parts=4,
        rope_parameters=dict(rope_type='default', rope_theta=10000., mrope_section=[2, 1, 1]))
    cfg._attn_implementation = cfg._experts_implementation = 'eager'
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        model = m.Qwen4MoeTextModel(cfg).eval().bfloat16()
        model.rotary_emb = m.Qwen4MoeTextRotaryEmbedding(cfg).eval()
        tensors = {'model.language_model.' + k: t for k, t in model.state_dict().items()}
        tensors['lm_head.weight'] = torch.randn(32, 16).bfloat16()
    ple_prefix = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.'
    ple_chunks = tensors.pop(ple_prefix + 'weight').chunk(4)
    embed_key = 'model.language_model.embed_tokens.weight'
    embed_tensors = {embed_key: tensors.pop(embed_key)}
    ple_0_tensors = {
        f'{ple_prefix}shard_0.weight': ple_chunks[0].clone(),
        f'{ple_prefix}shard_1.weight': ple_chunks[1].clone(),
    }
    ple_1_tensors = {
        f'{ple_prefix}shard_2.weight': ple_chunks[2].clone(),
        f'{ple_prefix}shard_3.weight': ple_chunks[3].clone(),
    }
    snap = tmp_path / 'multi_shard'
    snap.mkdir()
    safe.save_file(embed_tensors, snap / 'embed.safetensors')
    safe.save_file(ple_0_tensors, snap / 'ple_0.safetensors')
    safe.save_file(ple_1_tensors, snap / 'ple_1.safetensors')
    safe.save_file(tensors, snap / 'model.safetensors')
    weight_map = {}
    weight_map.update(dict.fromkeys(embed_tensors, 'embed.safetensors'))
    weight_map.update(dict.fromkeys(ple_0_tensors, 'ple_0.safetensors'))
    weight_map.update(dict.fromkeys(ple_1_tensors, 'ple_1.safetensors'))
    weight_map.update(dict.fromkeys(tensors, 'model.safetensors'))
    (snap / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=weight_map)))
    (snap / 'config.json').write_text(json.dumps(dict(model_type='qwen4_moe', text_config=cfg.to_dict())))
    return model, qwen4.Shards(snap)


def _track_safe_open(monkeypatch):
    import safetensors

    orig_safe_open = safetensors.safe_open
    opened: dict[str, int] = {}
    closed: dict[str, int] = {}
    active: dict[str, int] = {}

    class TrackedOpen:
        def __init__(self, path, *args, **kwargs):
            self._name = os.path.basename(os.fspath(path))
            self._inner = orig_safe_open(path, *args, **kwargs)
            opened[self._name] = opened.get(self._name, 0) + 1

        def __enter__(self):
            entered = self._inner.__enter__()
            active[self._name] = active.get(self._name, 0) + 1
            return entered

        def __exit__(self, exc_type, exc, tb):
            try:
                return self._inner.__exit__(exc_type, exc, tb)
            finally:
                active[self._name] -= 1
                if active[self._name] == 0:
                    del active[self._name]
                closed[self._name] = closed.get(self._name, 0) + 1

    monkeypatch.setattr(safetensors, 'safe_open', TrackedOpen)
    return opened, closed, active


def test_capture_and_precision_pair_use_recommended_block_size_and_reuse_embed_shard(tmp_path, monkeypatch):
    _, store = _multi_shard_snapshot(tmp_path, monkeypatch)
    adapter = qwen4.Qwen4.from_snapshot(store.root, device='cpu')
    cases = (
        stream.Case('emb0', tuple(i % 29 for i in range(136)), 128),
        stream.Case('emb1', tuple((28 - i) % 29 for i in range(136)), 128),
    )

    budget = adapter.memory_budget(cases, arm='native')
    assert budget.spool.recommended_block_size == 1024 > stream.MAX_QUERIES

    baseline = adapter.capture(cases, arm='native', block_size=stream.MAX_QUERIES)

    # Default capture uses budget.spool.recommended_block_size rather than clamping to MAX_QUERIES.
    ckpt_cap = tmp_path / 'ckpt_cap'
    out_default = adapter.capture(cases, arm='native', checkpoint_dir=ckpt_cap)
    cap_state = json.loads((ckpt_cap / 'state.json').read_text())
    assert cap_state['identity']['block_size'] == budget.spool.recommended_block_size
    np.testing.assert_array_equal(out_default.logits.view(np.uint32), baseline.logits.view(np.uint32))
    assert out_default.decisions == baseline.decisions

    # Default precision_pair also uses budget.spool.recommended_block_size rather than clamping to MAX_QUERIES.
    ckpt_pair = tmp_path / 'ckpt_pair'
    fp32_budget = adapter.memory_budget(cases[:1], arm='fp32')
    adapter.precision_pair(cases[:1], checkpoint_dir=ckpt_pair)
    pair_state = json.loads((ckpt_pair / 'native' / 'state.json').read_text())
    assert pair_state['identity']['block_size'] == fp32_budget.spool.recommended_block_size

    # Tight host_limit_bytes still respects the smaller recommended_block_size bound.
    row_bytes = adapter.width * np.dtype(np.float32).itemsize
    tight_limit = max(budget.peak_layer_bytes, budget.vision_tower_bytes) + 16 * 16 * row_bytes
    tight_budget = adapter.memory_budget(cases[:1], arm='native', host_limit_bytes=tight_limit)
    assert 1 <= tight_budget.spool.recommended_block_size < stream.MAX_QUERIES
    ckpt_tight = tmp_path / 'ckpt_tight'
    adapter.capture(cases[:1], arm='native', host_limit_bytes=tight_limit, checkpoint_dir=ckpt_tight)
    tight_state = json.loads((ckpt_tight / 'state.json').read_text())
    assert tight_state['identity']['block_size'] == tight_budget.spool.recommended_block_size

    # Explicit block_size override stays honored verbatim for resumable checkpoint identity.
    ckpt_explicit = tmp_path / 'ckpt_explicit'
    adapter.capture(cases[:1], arm='native', block_size=64, checkpoint_dir=ckpt_explicit)
    explicit_state = json.loads((ckpt_explicit / 'state.json').read_text())
    assert explicit_state['identity']['block_size'] == 64

    # Across many embedding blocks and cases, embed.safetensors opens once and closes before layer 0.
    opened, closed, active = _track_safe_open(monkeypatch)
    embed_open_in_layer: list[bool] = []
    orig_layer = adapter.layer

    def spy_layer(index):
        ctx = orig_layer(index)
        class _Spy:
            def __enter__(self):
                fwd = ctx.__enter__()
                embed_open_in_layer.append('embed.safetensors' in active)
                return fwd
            def __exit__(self, *exc):
                return ctx.__exit__(*exc)
        return _Spy()

    monkeypatch.setattr(adapter, 'layer', spy_layer)
    out_reused = adapter.capture(cases, arm='native', block_size=16)
    assert opened.get('embed.safetensors') == 1
    assert closed.get('embed.safetensors') == 1
    assert active == {}
    assert embed_open_in_layer == [False] * len(adapter.visits)
    np.testing.assert_array_equal(out_reused.logits.view(np.uint32), baseline.logits.view(np.uint32))
    assert out_reused.decisions == baseline.decisions

    # Exception during embedding still closes the cached embedding shard handle unconditionally.
    opened.clear()
    closed.clear()
    with pytest.raises(RuntimeError, match='embed abort'):
        with adapter.execution('native'):
            emb_fn = adapter.embedding(())
            emb_fn(stream.Block(0, cases[0].ids[:16], None, 1))
            assert active.get('embed.safetensors') == 1
            raise RuntimeError('embed abort')
    assert opened.get('embed.safetensors') == 1
    assert closed.get('embed.safetensors') == 1
    assert active == {}


def test_layer1_ple_caches_unique_shard_handles_and_closes_on_exit_and_error(tmp_path, monkeypatch):
    model, store = _multi_shard_snapshot(tmp_path, monkeypatch)
    cases = tuple(
        stream.Case(f'ple{i}', tuple((j * 3 + i) % 29 for j in range(24)), 16)
        for i in range(4)
    )

    # Compute exact upstream layer-1 hidden output oracle from unsharded PLE table.
    expected_hidden_native = []
    with torch.inference_mode():
        for case in cases:
            ids = torch.tensor([case.ids[:-1]])
            x = model.embed_tokens(ids)
            kwargs = dict(config=model.config, inputs_embeds=x, cache=None, attention_mask=None)
            pos = torch.arange(len(case.ids) - 1).view(1, 1, -1).expand(3, 1, -1)
            h = model.layers[1](
                x.repeat(1, 1, 2),
                position_embeddings=model.rotary_emb(x, pos),
                attention_mask=m.create_compression_mask(**kwargs),
                cache=None,
                conv_mask=m.create_recurrent_attention_mask(**kwargs),
                ple_input_ids=ids,
            )
            expected_hidden_native.append(h[0].float())

    adapter = qwen4.Qwen4.from_snapshot(store.root, device='cpu')
    adapter.visits = (1,)
    opened, closed, active = _track_safe_open(monkeypatch)

    # Normal layer-1 pass across 4 cases (4 PLE slices across 2 unique shard files):
    # each unique PLE shard file opens once and closes on layer exit.
    actual_hidden_native = []
    with adapter.execution('native'):
        with adapter.layer(1) as forward:
            assert 'model.safetensors' not in active
            assert active == {'ple_0.safetensors': 1, 'ple_1.safetensors': 1}
            for case in cases:
                with torch.inference_mode():
                    ids = torch.tensor([case.ids[:-1]])
                    h_in = model.embed_tokens(ids).repeat(1, 1, 2)[0].float().numpy()
                blk = stream.Block(0, case.ids[:-1], None, len(case.ids) - case.prefix_len)
                step = forward(blk, h_in, None)
                actual_hidden_native.append(torch.from_numpy(step.hidden))
    assert opened.get('ple_0.safetensors') == 1
    assert opened.get('ple_1.safetensors') == 1
    assert closed.get('ple_0.safetensors') == 1
    assert closed.get('ple_1.safetensors') == 1
    assert active == {}
    for actual_h, expected_h in zip(actual_hidden_native, expected_hidden_native, strict=True):
        assert torch.equal(actual_h, expected_h)

    # Full capture on both native and fp32 opens each unique PLE shard once per arm and closes cleanly.
    for arm in ('native', 'fp32'):
        opened.clear()
        closed.clear()
        cap = adapter.capture(cases, arm=arm)
        assert opened.get('ple_0.safetensors') == 1
        assert opened.get('ple_1.safetensors') == 1
        assert closed.get('ple_0.safetensors') == 1
        assert closed.get('ple_1.safetensors') == 1
        assert active == {}
        assert cap.logits.shape == (len(cases) * 8, 32)

    # Exception inside layer-1 body still closes every cached PLE handle.
    opened.clear()
    closed.clear()
    with pytest.raises(RuntimeError, match='layer 1 boom'):
        with adapter.execution('native'):
            with adapter.layer(1) as forward:
                with torch.inference_mode():
                    h_in = model.embed_tokens(torch.tensor([cases[0].ids[:-1]])).repeat(1, 1, 2)[0].float().numpy()
                forward(stream.Block(0, cases[0].ids[:-1], None, 8), h_in, None)
                assert active == {'ple_0.safetensors': 1, 'ple_1.safetensors': 1}
                raise RuntimeError('layer 1 boom')
    assert opened.get('ple_0.safetensors') == 1
    assert opened.get('ple_1.safetensors') == 1
    assert closed.get('ple_0.safetensors') == 1
    assert closed.get('ple_1.safetensors') == 1
    assert active == {}

    # Exception during layer-1 weight loading after _lookup opened PLE shards still closes every handle.
    opened.clear()
    closed.clear()
    with monkeypatch.context() as mp:
        mp.setattr(adapter, '_load', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('load boom')))
        with pytest.raises(RuntimeError, match='load boom'):
            with adapter.execution('native'):
                with adapter.layer(1):
                    pass
    assert opened.get('ple_0.safetensors') == 1
    assert opened.get('ple_1.safetensors') == 1
    assert closed.get('ple_0.safetensors') == 1
    assert closed.get('ple_1.safetensors') == 1
    assert active == {}
