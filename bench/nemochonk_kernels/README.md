# NemoChonk kernel checks

Standalone `gfx1151` Wave32 probes and correctness checks for the NemoChonk Nano HIP kernels.
Parent: [bench/README.md](../README.md).
Kernel module: [engine/model/nemochonk/kernels/README.md](../../engine/model/nemochonk/kernels/README.md).
Design contract: [docs/NEMOCHONK_DESIGN.md](../../docs/NEMOCHONK_DESIGN.md).

## Target headers and formats

- Model checkpoint: [NemoChonk Nano 95B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
- Reference implementation: [Mistral5 NemoChonk](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia).

All launch functions take caller-owned disjoint device buffers and a HIP stream, and return a `hipError_t`.
Use checkpoint layouts directly, not swizzled CUDA working buffers.

| Header (`engine/model/nemochonk/kernels/`) | Entry points | Key rules |
| --- | --- | --- |
| `tiled.h` | `PrepareDense`, `PrepareInput`, `DenseProject`, `ExpertProject`, `ExpertDecode`, `GroupRoutes` | Clear the device error flag before `PrepareDense`. Use `mx=true` for MXFP8 and routed experts (`K % 256 == 0`). Exact mode keeps decode reduction at all batch sizes; non-exact switches to WMMA tiles at 9 dense rows and coalesced LDS tiles at 17 expert rows. `GroupRoutes` supports up to 4,096 rows (`10 * rows` slots) with no host sync. |
| `mxfp8.h` | `PackMx8`, `Mx8Project` | Replaces `PrepareDense` on the 104 scaled trunk matrices (all in shard 1). Allocates `n*k` E4M3FN bytes and `n*k/32` UE8M0 bytes; check the error flag after `PackMx8`. |
| `huffman_device.h` | `huffman::Pack`, `huffman::Project<K>`, `huffman::ProjectExact`, `huffman::ExpandRows` | Lossless BF16 coding for `K=3072`, `1536`, and `768` (`groups = n*K/3072`). `Project<K>` runs `R=1..8`; `ExpandRows` restores BF16 panels for prefill (54 MiB max for the largest GDP matrix). |
| `panel.h` | `DensePanel`, `ExpertPanel`, `Mx8Panel` | 128-column WMMA prefill variants on BF16-rounded FP32 inputs from `PrepareInput`. Two LDS stages keep ascending K order. |
| `gdp.h`, `dsa.h` | `GdpRows`, `AcceptGdpPrefix`, `LaunchGdpPrefill`, `LaunchWideResidual`, DSA index/MQA | Zero GDP state and three history rows at start; verify snapshots leave live state intact. DSA uses 528-byte target KV rows, 64-position FP8 index pages, top-2048 selection, and split-K MQA. |

## Reproduce the checks

Run from the repository root with ROCm 10.2 Clang, C++20, and Python 3.
Set `MODEL` to the pinned checkpoint directory and `OUT` to an absolute output path.
Run device binaries only under an active GPU lease.

```sh
bash bench/nemochonk_kernels/build.sh "$OUT"
python3 bench/nemochonk_kernels/samples.py "$OUT" --checkpoint "$MODEL"
cd "$OUT"
for mode in 0 1; do
  export CRUCIBLE_EXACT=$mode
  ./linear$mode
  ./linear$mode --native
  ./mx8$mode
  ./gdp$mode
  ./dsa$mode
done
./gdp1 --bench
./dsa1 --bench
./linear_bench "$MODEL" decode
./linear_bench "$MODEL" verify
./linear_bench "$MODEL" panel
./linear_bench "$MODEL" prefill
./linear_bench "$MODEL" paired
./linear_bench "$MODEL" dense
./mx8_bench "$MODEL/consolidated-00001-of-00004.safetensors" verify
./mx8_bench "$MODEL/consolidated-00001-of-00004.safetensors" bench
./huffman_bench "$MODEL/consolidated-00004-of-00004.safetensors" 12849768 262144
./huffman_bench "$MODEL/consolidated-00001-of-00004.safetensors" 288793874 12288
./trunk_bench --self-test
./trunk_bench --exact
./trunk_bench "$MODEL" --prefill
for shard in 1 2 3; do
  ./trunk_bench "$MODEL" "$shard" > "trunk-$shard.log"
done
```

`build.sh` builds host ASan/UBSan tests, compiles `gfx1151` probes in both exactness modes, enforces zero spills (`tools/kernel_regs.py check-spills --strict`), and checks WMMA and `slc dlc` ISA instructions.
Only use the hardcoded `huffman_bench` offsets with the pinned checkpoint.
For full Huffman coverage, run CMake targets `nemochonk_huffman_gpu` and `nemochonk_huffman_test`.
Pass `--full` or `--encode` to test all 201 added matrices.

Summarize trunk shard runs from the repository root:

```sh
python3 bench/nemochonk_kernels/trunk_stats.py "$OUT"/trunk-*.log
```

`trunk_stats.py` requires all 420 unscaled BF16 matrices, zero-ULP parity, and complete ABBA pairs.
Pass `--all-widths` to both `trunk_bench` and `trunk_stats.py` to test all 264 `K=3072` matrices at `R=1..4`.
The candidate rule checks `K=3072` matrices of at least 24 MiB for smaller payloads and at least 7 wins per 8 pairs at every `R`.

## Panel measurements on `gfx1151`

Measured on commit `0d39612` with ROCm 10.2, performance profile, and `CRUCIBLE_EXACT=0`.
`ExpertPanel` and `DensePanel` matched their LDS controls bit for bit, including graph replay, padding, and combined 80-route tiles.
The table reports median TFLOPS across 8 cold pairs with precomputed route plans:

| Tokens | W1 packed | W1 panel | W2 packed | W2 panel |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1.435 | 1.642 | 0.580 | 0.482 |
| 512 | 5.308 | 5.752 | 2.091 | 1.807 |
| 4096 | 11.566 | 14.050 | 7.891 | 9.002 |

W1 panel won 8/8 pairs at every size.
W2 panel won 8/8 at 4,096 tokens (80 routes per expert) and lost 8/8 at 128 and 512.
Use `ExpertPrefillPacked` for W2 at 128 and 512 tokens.
Both remain below the 35 TFLOPS target.

`huffman::ExpandRows` restored every BF16 bit and matched native projections bit for bit (the second arm includes expansion time):

| Shape, 256 tokens | `DensePanel` | `ExpandRows` + `DensePanel` | Faster pairs with expansion |
| --- | ---: | ---: | ---: |
| 9216 x 3072 | 5.824 TFLOPS | 5.636 TFLOPS | 3/8 |
| 4608 x 3072 | 5.881 TFLOPS | 8.439 TFLOPS | 8/8 |

The GPU clock rose from 1,067 to 1,219 MHz across those pairs, so the rates apply to that sequence rather than expansion alone.
The compiler check for `Mx8Panel` showed zero scratch and zero spills.
Use the verified `Mx8Project` LDS path for packed MXFP8 prefill and keep exact projections on GEMV.

## Cold traffic bounds

Single-token cold decode ceilings at 245.5 GB/s (one DRAM read per active weight, excluding KV, state, activation, routing, and compute time):

| Representation | Weight bytes per token | Ceiling at 245.5 GB/s | Notes |
| --- | ---: | ---: | --- |
| Uncompressed BF16 trunk + MXFP4 experts + BF16 head | 9,320,595,456 | 26.34 tok/s | 6,774,128,640 trunk + 935,854,080 experts (28 x 10 x 3,342,336) + 1,610,612,736 head |
| Packed MXFP8 (104 matrices) + compressed head | 7,635,697,524 | 32.15 tok/s | MXFP8 cuts 2,466,250,752 B to 1,271,660,544 B; 420 BF16 matrices keep 4,307,877,888 B; head drops to 1,120,305,012 B |
| Plus 64 lossless Huffman GDP matrices | 6,817,141,620 | 36.01 tok/s | Saves 818,555,904 B net of tables |

At `T >= 52` tokens with 10 balanced routes each, all 512 experts load at `17/32` bytes per weight.
The cold DRAM ceiling is `2 * T * 10 * 245.5 / (512 * (17/32) * 1000)` TFLOPS: 2.31 at `T=128` and 9.24 at `T=512`.

## How to read the timings

HIP events exclude the 64 MiB flush pass before each arm and record clock and package power as operating conditions.
Linear, GDP, and DSA probes alternate AB/BA for 8 pairs; Huffman probes run 8 full ABBA rounds.

| Probe | Comparison and metric |
| --- | --- |
| `mx8_bench` | Verifies all 104 matrices against CPU conversion; benchmarks 6 shapes. Multiply BF16-equivalent GEMV bandwidth by `33/64` for physical bytes/s. |
| `linear_bench` | Compares decode (`slc dlc` ascending W1 vs staggered W2), verify (shared vs separate expert reads), prefill (decode vs LDS at 9 and 16 rows), paired (direct BF16 unpack), panel (64-col vs 128-col), and dense (register vs LDS). |
| `gdp1` / `dsa1` / `huffman_bench` | GDP compares 256 vs 512 threads; DSA labels cache hints or split counts; head reports native effective bandwidth and packed storage bandwidth. |
