"""Plain-I/O readers and writers: the bytes must equal what numpy and safetensors give."""
import numpy as np
import pytest

from bf16 import st
from bf16.npyfile import NpyFile


def test_npyfile_round_trip(tmp_path):
    want = np.random.default_rng(0).normal(size=(5, 3, 7)).astype(np.float32)
    f = NpyFile(str(tmp_path / "a.npy.tmp"), want.shape, create=True)
    f.write(0, want[:2])
    f.write(2, want[2:])
    f.commit(str(tmp_path / "a.npy"))
    assert not (tmp_path / "a.npy.tmp").exists()
    assert np.array_equal(np.load(tmp_path / "a.npy"), want)
    r = NpyFile(str(tmp_path / "a.npy"))
    assert r.shape == want.shape and r.dtype == np.float32
    assert np.array_equal(r.read(3), want[3:4])
    assert np.array_equal(r.read(1, 3), want[1:4])
    r.close()


def test_npyfile_reads_a_numpy_file(tmp_path):
    want = np.arange(24, dtype=np.float32).reshape(4, 6)
    np.save(tmp_path / "b.npy", want)
    r = NpyFile(str(tmp_path / "b.npy"))
    assert np.array_equal(r.read(0, 4), want)
    r.close()


def test_store_get_matches_safetensors(tmp_path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    g = torch.Generator().manual_seed(0)
    tensors = {"e": torch.randn(6, 4, 5, generator=g).to(torch.bfloat16), "v": torch.randn(9, generator=g),
               "i": torch.arange(7, dtype=torch.int64)}
    save_file(tensors, str(tmp_path / "m.safetensors"))
    s = st.Store(str(tmp_path), {k: "m.safetensors" for k in tensors})
    assert torch.equal(s.get("e"), tensors["e"].float())
    assert torch.equal(s.get("e", 4), tensors["e"][4].float())
    assert torch.equal(s.get("e", slice(1, 3)), tensors["e"][1:3].float())
    assert torch.equal(s.get("e", 2, torch.float64), tensors["e"][2].double())
    assert torch.equal(s.get("v"), tensors["v"])
    assert torch.equal(s.get("i"), tensors["i"])
    with pytest.raises(ValueError):
        s.get("e", slice(0, 4, 2))
