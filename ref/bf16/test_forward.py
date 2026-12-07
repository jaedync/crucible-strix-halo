"""The layer-major loop against the full official model on a tiny random config (CPU, about a minute)."""
import json
import os

import numpy as np
import pytest

# The CPU check (requirements-cpu.txt) has no torch; the full set needs ref/bf16/requirements.txt.
torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen4_exp")

from bf16 import model as Mo  # noqa: E402
from bf16 import run, tiny  # noqa: E402


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("bf16")
    m = tiny.model()
    tiny.write_checkpoint(m, str(root / "ckpt"))
    data, sha = tiny.texts(str(root / "texts.json"))
    ids = torch.tensor([c["ids"] for c in data["chunks"]])
    with torch.no_grad():
        logits = m(input_ids=ids).logits.double()
    ref = torch.log_softmax(logits, -1)
    want = torch.stack([ref[c, p - 1] for c, c_ in enumerate(data["chunks"]) for p in c_["positions"]])
    return root, data, sha, want, m


def args(root, sha, name, *extra):
    return run.parse(["--ckpt", str(root / "ckpt"), "--texts", str(root / "texts.json"), "--texts-sha256", sha,
                      "--work", str(root / name / "work"), "--out", str(root / name / "out"), "--threads", "2",
                      *extra])


def outputs(root, name):
    out = root / name / "out"
    return np.load(out / "logprobs.f32.npy"), dict(np.load(out / "reference.npz"))


def test_matches_official_model(setup):
    root, data, sha, want, _ = setup
    assert run.Run(args(root, sha, "plain")).run()
    lp, ref = outputs(root, "plain")
    got = torch.from_numpy(lp).double()
    assert got.shape == want.shape
    err = (got - want).abs().max().item()
    assert err < 2e-5, err
    assert np.array_equal(ref["argmax_id"], want.argmax(-1).numpy())
    real = np.array([c["ids"][p] for c in data["chunks"] for p in c["positions"]])
    assert np.array_equal(ref["real_id"], real)
    assert np.allclose(ref["real_logprob"], want[np.arange(len(real)), real].numpy(), atol=2e-5)
    assert np.array_equal(ref["top_ids"][:, 0], ref["argmax_id"])
    assert (np.diff(ref["top_logprob"], axis=1) <= 0).all()


def test_fp64_checks_are_small(setup):
    root = setup[0]
    rows = [json.loads(line) for line in open(root / "plain" / "out" / "fp64_checks.jsonl")]
    kinds = {r["check"] for r in rows}
    assert kinds == {"attention", "moe", "head"}
    assert {r["kind"] for r in rows if r["check"] == "attention"} == {"linear_attention", "indexed_attention"}
    assert any("ple_out" in r for r in rows)
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float) and k not in ("max_kl",):
                assert v < 1e-4, (r["check"], k, v)


def test_restart_gives_the_same_bytes(setup):
    root, _, sha, _, _ = setup
    assert run.Run(args(root, sha, "restart", "--stop-after", "layer2")).run() is False
    assert not os.path.exists(root / "restart" / "out" / "logprobs.f32.npy")
    # A crash inside layer 3 leaves a part state; the run must repeat layer 3 from the kept layer-3 input.
    open(root / "restart" / "work" / "h_04.npy.tmp", "wb").write(b"cut")
    assert run.Run(args(root, sha, "restart")).run()
    a, ra = outputs(root, "plain")
    b, rb = outputs(root, "restart")
    assert np.array_equal(a, b)
    assert np.array_equal(ra["top_ids"], rb["top_ids"])


def test_staging_deletes_files_and_gives_the_same_bytes(setup, tmp_path):
    pytest.importorskip("ref.bf16.stage")
    root, _, sha, _, _ = setup
    staged = tmp_path / "staged"
    staged.mkdir()
    a = args(root, sha, "staged", "--remote", "file:" + str(root / "ckpt"), "--cap-gb", "0.0002",
             "--min-free-gb", "0")
    a.ckpt = str(staged)
    a.config = str(root / "ckpt" / "config.json")
    a.index = str(root / "ckpt" / "model.safetensors.index.json")
    assert run.Run(a).run()
    assert not [f for f in os.listdir(staged) if f.endswith(".safetensors")]
    x, _ = outputs(root, "plain")
    y, _ = outputs(root, "staged")
    assert np.array_equal(x, y)


def test_expert_loop_matches_official_moe_block(setup):
    m = setup[4]
    layer = m.model.language_model.layers[2]
    x = torch.randn(50, m.config.text_config.hidden_size)
    with torch.no_grad():
        want = layer.mlp(x[None])[0]
        got, chosen = Mo.expert_loop(layer, x, lambda e: (layer.mlp.experts.gate_up_proj[e],
                                                          layer.mlp.experts.down_proj[e]))
    assert chosen.shape == (50, m.config.text_config.num_experts_per_tok)
    assert torch.equal(got, want)


def test_validate_script_passes_on_the_tiny_run(setup, capsys):
    from bf16 import validate
    root, _, sha, _, _ = setup
    code = validate.main(["--out", str(root / "plain" / "out"), "--texts", str(root / "texts.json"),
                          "--texts-sha256", sha, "--rows", str(len(np.load(root / "plain" / "out" / "reference.npz")["p"])),
                          "--no-bands"])
    text = capsys.readouterr().out
    # The tiny model has fewer than 64 routing tokens or 32 head positions: only the row checks must pass.
    assert "PASS real_id equals ids[p]" in text and "PASS top_ids" in text and "PASS finite" in text, text
