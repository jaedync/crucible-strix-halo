"""The case folder of tests/exl3_mul24_test.hip: EXL3-INT8 mul24 tensors and their ref/exl3_ref.py decode.

  python3 -I ref/exl3_mul24_case.py write <out_dir>
  python3 -I ref/exl3_mul24_case.py moe <out_dir>   (the xmoe cases of ref/hy4_layers/moe_exl3.py with mul24 experts,
                                                    MUL24_CASES, for bench/hy4_moe_exl3.hip check and its HIP-CPU run)

Tensors (a model.safetensors.index.json and one shard, the engine safetensors reader reads them):
  all.trellis   I16 [32, 16, 128]: K8, 512 tiles that hold every one of the 65,536 states. Tile j = 2 h + g
                (pack order) holds the symbols h, 128 g, h, 128 g + 1, ..., h, 128 g + 127: its K8 states are
                h << 8 | k and k << 8 | h for k = 128 g .. 128 g + 127, so tile (h, k / 128) holds h << 8 | k.
  tiles<K>.trellis  I16 [16, 16, 16 K], K 2 .. 8: random bits.
  <t>.inner24   F16 [I, O]: reconstruct_inner, codebook 'mul24' (fp16 value, frag order).
  <t>.q24       I16 [I, O]: the INT8 grid q of each weight ('int8mul24' / S_FIX).
  <t>.inner1    F16 [I, O]: the same bits as a mul1 tensor (standard codebook and order).
  mv<K>.{trellis, suh, svh, mul1}: a 512 x 384 mul24 linear (mul1 = 0x00DCD12D), K 2 .. 8; mv<K>.x F32 [3, 512]
                (fp16 values); mv<K>.y24, .y24i F32 [3, 384]: matvec of each row (float32 out), 'mul24' and
                'int8mul24'. mv1.*: a K4 mul1 linear and its y1, the regression of the standard kernel.
  mv<K>.xh, .xh1 F16 [3, 512] (also mv1): the input transform of each row x. xh: the ref (hadamard_kernel: the fp32
                product v * HAD_SCALE, then fp16); xh1: one rounding of the exact product v * HAD_SCALE to fp16, the
                v_fma_mixlo_f16 that hipcc -O3 makes of LinInKernel's __float2half(v * kHadNorm) on gfx1151. They
                differ only where the fp32 product is an fp16 tie (one ulp; mv8 row 2 input 2 in this case, hy4-k8).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exl3_ref as E  # noqa: E402
from hy4_layers.moe_case import write_case  # noqa: E402

KS = (2, 3, 4, 5, 6, 7, 8)


def pack_tile(symbols, k):
    """256 K-bit symbols of one tile -> 16 K int16 words (MSB-first ring in little-endian uint32 words)."""
    stream = "".join(format(int(s), f"0{k}b") for s in symbols)
    words = np.array([int(stream[i:i + 32], 2) for i in range(0, len(stream), 32)], dtype="<u4")
    return words.view("<i2")


def all_states_trellis():
    tiles = []
    for j in range(512):
        h, g = divmod(j, 2)
        sym = np.empty(256, np.int64)
        sym[0::2] = h
        sym[1::2] = 128 * g + np.arange(128)
        tiles.append(pack_tile(sym, 8))
    tr = np.stack(tiles).reshape(32, 16, 128)
    states = E.decode_tile_symbols(tr.reshape(-1, 128))
    assert len(np.unique(states)) == 65536, "the all-states tiles miss a state"
    return tr


def marker(value):
    return np.array([value], np.uint32).view(np.int32)


def decode_set(name, trellis):
    i, o = trellis.shape[0] * 16, trellis.shape[1] * 16
    t = {"trellis": trellis, "suh": np.ones(i, np.float16), "svh": np.ones(o, np.float16), "mul1": marker(E.MUL24)}
    q = E.reconstruct_inner(t, codebook="int8mul24") / E.S_FIX
    assert np.array_equal(q, np.rint(q))
    t1 = dict(t, mul1=marker(E.MUL1))
    return {f"{name}.trellis": trellis, f"{name}.inner24": E.reconstruct_inner(t),
            f"{name}.q24": q.astype(np.int16), f"{name}.inner1": E.reconstruct_inner(t1)}


def linear(rng, i, o, k, mark):
    return {"trellis": rng.integers(-32768, 32768, size=(i // 16, o // 16, 16 * k), dtype=np.int16),
            "suh": (rng.choice([-1.0, 1.0], i) * rng.uniform(0.5, 1.5, i)).astype(np.float16),
            "svh": (rng.choice([-1.0, 1.0], o) * rng.uniform(0.02, 0.06, o)).astype(np.float16),
            "mul1": marker(mark)}


def one_rounding(v):
    """fp16 of the exact product v * HAD_SCALE (fp32 v): binary64 holds the 24 x 24-bit product exactly."""
    return (np.asarray(v, np.float32).astype(np.float64) * np.float64(E.HAD_SCALE)).astype(np.float16)


def input_transforms(x, suh):
    """(xh, xh1) of one fp16-valued row x: the ref's hadamard_kernel and its one-rounding form (the module text)."""
    scaled = (x.astype(np.float16).astype(np.float32) * suh.astype(np.float32)).astype(np.float16)
    v = scaled.astype(np.float32).reshape(-1, 128)
    for stride in [1, 2, 4, 8, 16, 32, 64]:  # hadamard_kernel's butterfly order
        pair = v.reshape(v.shape[0], -1, 2, stride)
        low, high = pair[..., 0, :], pair[..., 1, :]
        v = np.stack([low + high, low - high], axis=-2).reshape(v.shape)
    xh = E.hadamard_kernel(x.astype(np.float16), pre_scale=suh)
    assert np.array_equal((v * E.HAD_SCALE).astype(np.float16).reshape(-1).view(np.uint16), xh.view(np.uint16))
    return xh, one_rounding(v).reshape(-1)


def matvec_set(name, rng, k, mark, forms):
    t = linear(rng, 512, 384, k, mark)
    x = rng.normal(size=(3, 512)).astype(np.float16).astype(np.float32)
    xh = [input_transforms(r, t["suh"]) for r in x]
    out = {f"{name}.{n}": v for n, v in t.items()} | {f"{name}.x": x, f"{name}.xh": np.stack([a for a, _ in xh]),
                                                     f"{name}.xh1": np.stack([b for _, b in xh])}
    for key, form in forms:
        out[f"{name}.{key}"] = np.stack([E.matvec(r, t, out_dtype=np.float32, codebook=form) for r in x])
    return out


def case_tensors():
    rng = np.random.default_rng(20261119)
    out = decode_set("all", all_states_trellis())
    for k in KS:
        out |= decode_set(f"tiles{k}", rng.integers(-32768, 32768, size=(16, 16, 16 * k), dtype=np.int16))
        out |= matvec_set(f"mv{k}", rng, k, E.MUL24, [("y24", "mul24"), ("y24i", "int8mul24")])
    out |= matvec_set("mv1", rng, 4, E.MUL1, [("y1", "mul1")])
    return out


def main(argv):
    if len(argv) != 2 or argv[0] not in ("write", "moe"):
        sys.exit(__doc__)
    if argv[0] == "moe":
        from hy4_layers.moe_exl3 import MUL24_CASES, exl3_moe_cases
        write_case(argv[1], exl3_moe_cases(cases=MUL24_CASES))
    else:
        write_case(argv[1], case_tensors())
    print(f"wrote {argv[1]}")


if __name__ == "__main__":
    main(sys.argv[1:])
