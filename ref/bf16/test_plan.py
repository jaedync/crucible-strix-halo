"""The file schedule: layer order over a name-ordered index, release after last use, shard order."""
import pytest

from bf16 import plan


def fake_map():
    """Two layers per file in name order (0, 1, 10, 11, 2, ...), like the real index."""
    names = []
    for i in range(12):
        names += [f"model.language_model.layers.{i}.attn_hyper_connection.hc_norm.weight",
                  f"model.language_model.layers.{i}.mlp.gate.weight"]
    names += [f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight" for k in range(12)]
    names += ["model.language_model.embed_tokens.weight", "lm_head.weight",
              "model.language_model.hyper_connection_mixer.hc_norm.weight", "model.visual.x", "mtp.fc_hidden.weight"]
    names.sort()
    return {n: f"f{i // 3:02d}" for i, n in enumerate(names)}


def test_steps_and_uses():
    wm = fake_map()
    uses = plan.file_uses(wm, 12)
    assert list(uses)[:3] == ["embed", "ple", "layer0"] and list(uses)[-1] == "head"
    for s, files in uses.items():
        for f in files:
            assert any(plan.step_of(n) == s for n, g in wm.items() if g == f)
    assert plan.step_of("model.visual.x") is None and plan.step_of("mtp.fc_hidden.weight") is None


def test_schedule_keeps_a_file_until_its_last_step():
    wm = fake_map()
    order, first, last = plan.schedule(wm, 12)
    assert len(order) == len(set(order))
    steps = plan.steps(12)
    for f in order:
        used = [i for i, s in enumerate(steps) if f in plan.file_uses(wm, 12)[s]]
        assert first[f] == used[0] and last[f] == used[-1]
    # The file that holds layer 2 also holds a layer read much later (name order puts 2 after 11).
    assert any(last[f] - first[f] > 3 for f in order)


def test_shards_in_number_order():
    shards = plan.ngram_shards(fake_map())
    # Name order would give 0, 1, 10, 11, 2; HF concatenates in number order.
    assert [k for k, _ in shards] == list(range(12))


def test_shard_gap_is_an_error():
    wm = {f"x.ngram_embedding.shard_{k}.weight": "f" for k in (0, 2)}
    with pytest.raises(ValueError):
        plan.ngram_shards(wm)


def test_peak_disk_counts_overlap():
    wm = fake_map()
    order, _, _ = plan.schedule(wm, 12)
    peak, at = plan.peak_disk(wm, 12, {f: 1 for f in order})
    assert 1 <= peak <= len(order) and 0 <= at < len(plan.steps(12))
