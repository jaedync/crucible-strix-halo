// Standalone gfx1151 GPU 0-ULP parity & microbenchmark verification binary for Crucible v0.45.2:
//   Suite 1: Wave32 BF16 Huffman-in-LDS (S1 8 KiB + S2 5 KiB, whole-row + superblock K=256/320/512,
//            R=1..16 row invariance, HALF_X, RESIDUAL, Unpack, DraftLinear, DraftQRescore, cold-DRAM GB/s)
//   Suite 2: Clean 20,736 B LDS XOR-swizzled PrefillMoeTileDownKernel (K=4, partial-row tail, 0-ULP parity)
//   Suite 3: 1:7 LdsStreamRing EXL3 K=4 GEMM (Exl3K4RingGemmKernel<7, 0>, non-multiple tail, TFLOPS)
//   Suite 4: aux=6 (slc dlc) vs aux=4 vs aux=0 streaming bandwidth + exactness probe
//
// Usage on agent server (zero GPU contact):
//   ./test_huffman_silicon_v0452_gpu --dry-run
// Usage on GPU host (live silicon verification):
//   ./test_huffman_silicon_v0452_gpu [--verify] [--bench]
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif
#undef MODULAR_BUILD
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <vector>

#include "../engine/gfx1151/cache_hints.h"
#include "../engine/gfx1151/common.h"
#include "../engine/gfx1151/exl3_k4_ring_gemm.cuh"
#include "../engine/gfx1151/huffman_bf16_codec.h"
#include "../engine/gfx1151/huffman_bf16_gemv.cuh"
#include "../engine/gfx1151/stride_pad.h"
#include "../engine/layers/prefill_moe_tile.h"

namespace {

using namespace crucible;
using namespace crucible::huff_bf16;

#define GPU_CHECK(expr)                                                                         \
  do {                                                                                          \
    hipError_t e_ = (expr);                                                                     \
    if (e_ != hipSuccess) {                                                                     \
      std::fprintf(stderr, "HIP error %s:%d %s: %s\n", __FILE__, __LINE__, #expr,               \
                   hipGetErrorString(e_));                                                      \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

uint64_t SplitMix64(uint64_t& s) noexcept {
  uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

float RandGaussian(uint64_t& rng) noexcept {
  double u1 = (SplitMix64(rng) >> 11) * (1.0 / 9007199254740992.0);
  double u2 = (SplitMix64(rng) >> 11) * (1.0 / 9007199254740992.0);
  if (u1 < 1e-12) u1 = 1e-12;
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}

// Best-effort read of live GPU SCLK (MHz) and PPT (W) from Linux drm/hwmon sysfs.
void ReadGpuTelemetry(double& sclk_mhz, double& ppt_w) {
  sclk_mhz = 0.0;
  ppt_w = 0.0;
  DIR* drm = opendir("/sys/class/drm");
  if (!drm) return;
  while (struct dirent* de = readdir(drm)) {
    if (std::strncmp(de->d_name, "card", 4) != 0 || std::strchr(de->d_name, '-') != nullptr) continue;
    char dpm_path[256];
    std::snprintf(dpm_path, sizeof(dpm_path), "/sys/class/drm/%s/device/pp_dpm_sclk", de->d_name);
    if (FILE* f = std::fopen(dpm_path, "r")) {
      char line[128];
      while (std::fgets(line, sizeof(line), f)) {
        if (std::strchr(line, '*')) {
          int idx = 0;
          double mhz = 0.0;
          if (std::sscanf(line, "%d: %lfMhz", &idx, &mhz) == 2 || std::sscanf(line, "%d: %lfMHz", &idx, &mhz) == 2) {
            sclk_mhz = mhz;
          }
        }
      }
      std::fclose(f);
    }
    char hw_dir[256];
    std::snprintf(hw_dir, sizeof(hw_dir), "/sys/class/drm/%s/device/hwmon", de->d_name);
    if (DIR* hwd = opendir(hw_dir)) {
      while (struct dirent* he = readdir(hwd)) {
        if (std::strncmp(he->d_name, "hwmon", 5) != 0) continue;
        char ppath[320];
        std::snprintf(ppath, sizeof(ppath), "%s/%s/power1_average", hw_dir, he->d_name);
        if (FILE* pf = std::fopen(ppath, "r")) {
          long long uw = 0;
          if (std::fscanf(pf, "%lld", &uw) == 1 && uw > 0) ppt_w = static_cast<double>(uw) * 1e-6;
          std::fclose(pf);
        }
        if (sclk_mhz <= 0.0) {
          char fpath[320];
          std::snprintf(fpath, sizeof(fpath), "%s/%s/freq1_input", hw_dir, he->d_name);
          if (FILE* ff = std::fopen(fpath, "r")) {
            long long hz = 0;
            if (std::fscanf(ff, "%lld", &hz) == 1 && hz > 0) sclk_mhz = static_cast<double>(hz) * 1e-6;
            std::fclose(ff);
          }
        }
      }
      closedir(hwd);
    }
    if (sclk_mhz > 0.0 || ppt_w > 0.0) break;
  }
  closedir(drm);
}

// 128 MiB MALL flush kernel (4x 32 MiB Strix Halo MALL).
__global__ void __launch_bounds__(256) FlushMallKernel(uint4* __restrict__ buf, uint32_t n_vec, uint32_t seed) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t i = tid; i < n_vec; i += stride) {
    uint4 v = buf[i];
    v.x ^= seed;
    v.y ^= seed;
    v.z ^= seed;
    v.w ^= seed;
    buf[i] = v;
  }
}

// Reference BF16 GEMV matching exact Wave32 chunk & lane order (for 0-ULP comparison + raw baseline timing).
template <bool HALF_X, bool RESIDUAL>
__global__ void __launch_bounds__(128) Bf16RefGemvKernel(const uint16_t* __restrict__ W, int M, int K,
                                                         const void* __restrict__ x_ptr, int ldx,
                                                         float* __restrict__ y, int ldy,
                                                         const float* __restrict__ post, int R, int out_hidden,
                                                         int num_streams) {
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int row = blockIdx.x * 4 + wave;
  if (row >= M) return;
  const int n_full = K >> 8;
  const int tail_pl = (K & 255) >> 5;
  const uint16_t* w_row = W + static_cast<size_t>(row) * K;
  for (int r = 0; r < R; ++r) {
    float acc = 0.0f;
    for (int g = 0; g < n_full; ++g) {
      const int k_base = g * 256 + lane * 8;
      const uint4 w4 = LoadNT(w_row + k_base);
      const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
      for (int p = 0; p < 4; ++p) {
        const float2 xp = LoadXPair<HALF_X>(x_ptr, static_cast<size_t>(r) * ldx + k_base + p * 2);
        acc = fmaf(__uint_as_float((wu[p] & 0xFFFFu) << 16), xp.x, acc);
        acc = fmaf(__uint_as_float(wu[p] & 0xFFFF0000u), xp.y, acc);
      }
    }
    if (tail_pl > 0) {
      const int k_base = n_full * 256 + lane * tail_pl;
      for (int p = 0; p < tail_pl; p += 2) {
        const float2 xp = LoadXPair<HALF_X>(x_ptr, static_cast<size_t>(r) * ldx + k_base + p);
        acc = fmaf(__uint_as_float(static_cast<uint32_t>(w_row[k_base + p]) << 16), xp.x, acc);
        acc = fmaf(__uint_as_float(static_cast<uint32_t>(w_row[k_base + p + 1]) << 16), xp.y, acc);
      }
    }
    const float v = WaveSum(acc);
    if (lane == 0) {
      if constexpr (RESIDUAL) {
        const float* pr = post + static_cast<size_t>(r) * num_streams;
        for (int s = 0; s < num_streams; ++s) {
          y[static_cast<size_t>(r) * ldy + static_cast<size_t>(s) * out_hidden + row] += pr[s] * v;
        }
      } else {
        y[static_cast<size_t>(r) * ldy + row] = v;
      }
    }
  }
}

// Production-grade raw BF16 GEMV baseline (matches Bf16GemvKernel: 8 waves/WG, 4-deep LoadNT prefetch, LDS x staging)
// so Suite 1 speedups compare Huffman against the real production raw kernel rather than a 1-load reference loop.
__global__ void __launch_bounds__(256) Bf16ProdGemvR1Kernel(const uint16_t* __restrict__ W, int O, int I,
                                                            const float* __restrict__ x_ptr, float* __restrict__ y) {
  constexpr int kChunk = 2048;  // 8 KiB LDS
  __shared__ uint4 xs[512];
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + wave;
  const bool active = (o < O);
  const uint16_t* w_row = active ? (W + static_cast<size_t>(o) * I + lane * 8) : nullptr;
  float acc = 0.0f;

  auto accum = [&](const uint4 w4, int local_k) {
    const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
    const int idx4 = (local_k >> 2) + lane * 2;
    const float4 xa = *reinterpret_cast<const float4*>(&xs[idx4]);
    const float4 xb = *reinterpret_cast<const float4*>(&xs[idx4 + 1]);
    acc = fmaf(__uint_as_float((wu[0] & 0xFFFFu) << 16), xa.x, acc);
    acc = fmaf(__uint_as_float(wu[0] & 0xFFFF0000u), xa.y, acc);
    acc = fmaf(__uint_as_float((wu[1] & 0xFFFFu) << 16), xa.z, acc);
    acc = fmaf(__uint_as_float(wu[1] & 0xFFFF0000u), xa.w, acc);
    acc = fmaf(__uint_as_float((wu[2] & 0xFFFFu) << 16), xb.x, acc);
    acc = fmaf(__uint_as_float(wu[2] & 0xFFFF0000u), xb.y, acc);
    acc = fmaf(__uint_as_float((wu[3] & 0xFFFFu) << 16), xb.z, acc);
    acc = fmaf(__uint_as_float(wu[3] & 0xFFFF0000u), xb.w, acc);
  };

  for (int k0 = 0; k0 < I; k0 += kChunk) {
    const int tile_len = (I - k0 < kChunk) ? (I - k0) : kChunk;
    const int vecs = tile_len >> 2;
    const uint4* src = reinterpret_cast<const uint4*>(x_ptr + k0);
    for (int i = threadIdx.x; i < vecs; i += 256) xs[i] = src[i];
    __syncthreads();
    if (active) {
      const int steps = tile_len >> 8;
      if ((steps & 3) == 0 && steps >= 4) {
        uint4 r0 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0));
        uint4 r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 256));
        uint4 r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 512));
        uint4 r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + 768));
        for (int s = 0; s < steps - 4; s += 4) {
          const int bk = s * 256;
          const uint4 c0 = r0; r0 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + bk + 1024)); accum(c0, bk);
          const uint4 c1 = r1; r1 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + bk + 1280)); accum(c1, bk + 256);
          const uint4 c2 = r2; r2 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + bk + 1536)); accum(c2, bk + 512);
          const uint4 c3 = r3; r3 = LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + bk + 1792)); accum(c3, bk + 768);
        }
        const int tk = (steps - 4) * 256;
        accum(r0, tk); accum(r1, tk + 256); accum(r2, tk + 512); accum(r3, tk + 768);
      } else {
        for (int s = 0; s < steps; ++s) accum(LoadNT(reinterpret_cast<const uint4*>(w_row + k0 + s * 256)), s * 256);
      }
      const int rem = tile_len & 255;
      if (rem > 0) {
        const int tail_pl = rem >> 5;
        const int k_tail = k0 + (steps << 8) + lane * tail_pl;
        const float* x_lds = reinterpret_cast<const float*>(xs) + (steps << 8) + lane * tail_pl;
        const uint16_t* wt = W + static_cast<size_t>(o) * I + k_tail;
        for (int p = 0; p < tail_pl; ++p) acc = fmaf(__uint_as_float(static_cast<uint32_t>(wt[p]) << 16), x_lds[p], acc);
      }
    }
    if (k0 + kChunk < I) __syncthreads();
  }
  if (!active) return;
  const float v = WaveSum(acc);
  if (lane == 0) y[o] = v;
}

// Production Split-4 raw BF16 GEMV baseline for small-M shapes (matches Bf16OprojSplit4/Bf16SquareSplit4/F16RouterSplit4:
// 4 waves/row, 2 rows/block, upfront LoadNT prefetch, LDS partial reduction).
__global__ void __launch_bounds__(256) Bf16ProdSplit4R1Kernel(const uint16_t* __restrict__ W, int O, int I,
                                                              const float* __restrict__ x_ptr, float* __restrict__ y) {
  __shared__ float partial[2][4];
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = wave >> 2;
  const int q_id = wave & 3;
  const int o = blockIdx.x * 2 + row_in_blk;
  const bool active = (o < O);
  const int q_len = I >> 2;
  const int q_steps = q_len >> 8;
  float acc = 0.0f;
  if (active) {
    const int k_base = q_id * q_len;
    const uint16_t* w_row = W + static_cast<size_t>(o) * I + k_base + lane * 8;
    for (int s = 0; s < q_steps; ++s) {
      const uint4 w4 = LoadNT(reinterpret_cast<const uint4*>(w_row + s * 256));
      const uint32_t wu[4] = {w4.x, w4.y, w4.z, w4.w};
      const float4* xv = reinterpret_cast<const float4*>(x_ptr + k_base + s * 256 + lane * 8);
      const float4 xa = xv[0], xb = xv[1];
      acc = fmaf(__uint_as_float((wu[0] & 0xFFFFu) << 16), xa.x, acc);
      acc = fmaf(__uint_as_float(wu[0] & 0xFFFF0000u), xa.y, acc);
      acc = fmaf(__uint_as_float((wu[1] & 0xFFFFu) << 16), xa.z, acc);
      acc = fmaf(__uint_as_float(wu[1] & 0xFFFF0000u), xa.w, acc);
      acc = fmaf(__uint_as_float((wu[2] & 0xFFFFu) << 16), xb.x, acc);
      acc = fmaf(__uint_as_float(wu[2] & 0xFFFF0000u), xb.y, acc);
      acc = fmaf(__uint_as_float((wu[3] & 0xFFFFu) << 16), xb.z, acc);
      acc = fmaf(__uint_as_float(wu[3] & 0xFFFF0000u), xb.w, acc);
    }
    acc = WaveSum(acc);
    if (lane == 0) partial[row_in_blk][q_id] = acc;
  }
  __syncthreads();
  if (active && q_id == 0 && lane == 0) {
    y[o] = (partial[row_in_blk][0] + partial[row_in_blk][1]) + (partial[row_in_blk][2] + partial[row_in_blk][3]);
  }
}

// Streaming cache hint probe kernel (aux=0 vs aux=4 vs aux=6).
template <int Aux>
__global__ void __launch_bounds__(256) StreamAuxProbeKernel(const uint32_t* __restrict__ src, uint32_t total_bytes,
                                                            uint32_t* __restrict__ dst) {
  const uint32_t n_vec = total_bytes >> 4;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  const auto rs = StreamRsrc(src, total_bytes);
  uint32_t acc = 0u;
  for (uint32_t i = tid; i < n_vec; i += stride) {
    const U32x4 v = LoadB128<Aux>(rs, i * 16u, 0u);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (tid < 256) dst[tid] = acc;
}

// Reference independent EXL3 K=4 GEMM using crucible::DecodeLane<4, kMulTrue16> + WMMA (Suite 3 oracle).
__global__ void __launch_bounds__(32) Exl3K4RefGemmKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ A, float* __restrict__ C, int M, int N, int K) {
  __shared__ uint32_t ws[kGemmWaveWords];
  const int lane = threadIdx.x & 31;
  const int nb = blockIdx.x;
  const int mb = blockIdx.y;
  const int A_blks = K >> 4;
  if (nb * 16 >= N || mb * 16 >= M) return;

  const LaneWindow<4> win(lane);
  const uint32_t* tile_col = tiles + static_cast<size_t>(nb) * A_blks * 32;
  const int row = mb * 16 + (lane & 15);
  GemmF8 acc = {};
  for (int a = 0; a < A_blks; ++a) {
    const uint32_t* t = tile_col + static_cast<size_t>(a) * 32;
    const uint32_t w0 = t[win.d0];
    const uint32_t w1 = t[(win.d0 + 1) & 31];
    __half2 p[4];
    DecodeLane<4, kMulTrue16>(w0, w1, 0u, win.shift, p);
    GemmNativeStore(p, ws, lane);
    GemmWaveSync();
    const GemmH16 bf = GemmStoredFragment(ws, lane);
    GemmH16 af = {};
    if (row < M) af = *reinterpret_cast<const GemmH16*>(A + static_cast<size_t>(row) * K + a * 16);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
    GemmWaveSync();
  }
  const int col = nb * 16 + (lane & 15);
  const int par = lane >> 4;
  if (col < N) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int out_row = mb * 16 + 2 * z + par;
      if (out_row < M) C[static_cast<size_t>(out_row) * N + col] = acc[z];
    }
  }
}

int RunDryRun() {
  uint64_t rng = 0x51C0045200000001ULL;
  struct Shape { int M; int K; };
  const Shape shapes[] = {{257, 2048}, {513, 2560}, {257, 512}, {257, 320}, {257, 256}};
  for (const auto& s : shapes) {
    std::vector<uint16_t> w(static_cast<size_t>(s.M) * s.K);
    for (size_t i = 0; i < w.size(); ++i) w[i] = F32ToBf16RneHost(RandGaussian(rng) * 0.04f);
    EncodedBf16Matrix enc;
    if (!TryEncodeBf16Matrix(w.data(), s.M, s.K, enc, 2, true)) {
      std::fprintf(stderr, "FAIL dry-run encode %dx%d\n", s.M, s.K);
      return 1;
    }
    if (!SelfCheckBf16Huffman(enc, w.data())) {
      std::fprintf(stderr, "FAIL dry-run self-check %dx%d\n", s.M, s.K);
      return 1;
    }
    std::printf("  dry-run codec %dx%d: rps=%d %.2f b/w (%.1f%% of raw) 0-ULP OK\n",
                s.M, s.K, enc.rows_per_sb, enc.bits_per_weight,
                100.0 * static_cast<double>(enc.comp_bytes) / static_cast<double>(enc.raw_bytes));
  }
  // Verify stride padding + MALL band planner + cache hint mapping + live-silicon Huffman shape gate on host.
  if (PadLpddr5xFloatStride(8192) != 8256 || PadLpddr5xFloatStride(2560) != 2560 ||
      DecodeStreamCacheHint(kCacheDlc) != kCacheSlcDlc || DecodeStreamCacheHint(kCacheDefault) != kCacheDefault ||
      ChooseFp8MoeMallBands(65536, 256) != 16 || ChooseFp8MoeMallBands(2048, 256) != 1 ||
      IsValidBf16ResidualLayout(4096, 1024, 4, 4096, true) || !IsValidBf16ResidualLayout(2048, 2048, 4, 8192, true) ||
      ShouldCompressBf16Matrix(2048, 512) || ShouldCompressBf16Matrix(8192, 256) ||
      ShouldCompressBf16Matrix(10240, 320) || ShouldCompressBf16Matrix(2048, 4096) ||
      ShouldCompressBf16Matrix(257, 2048) || ShouldCompressBf16Matrix(513, 2560) ||
      ShouldCompressBf16Matrix(2048, 2048) || ShouldCompressBf16Matrix(10240, 2560) ||
      ShouldCompressBf16Matrix(4096, 2048) || ShouldCompressBf16Matrix(8192, 2048) ||
      !ShouldCompressBf16Matrix(32768, 2048) || !ShouldCompressBf16Matrix(248320, 2048) ||
      !ShouldCompressBf16Matrix(2560, 6144)) {
    std::fprintf(stderr, "FAIL dry-run host invariants\n");
    return 1;
  }
  std::printf("PASS: test_huffman_silicon_v0452_gpu --dry-run (0 GPU calls)\n");
  return 0;
}

int RunGpuVerifyAndBench(bool run_bench) {
  int dev_count = 0;
  GPU_CHECK(hipGetDeviceCount(&dev_count));
  if (dev_count < 1) {
    std::fprintf(stderr, "No HIP GPU detected\n");
    return 1;
  }
  hipDeviceProp_t prop{};
  GPU_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s (%s, %d CUs)\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);

  // Allocate 128 MiB MALL flush buffer for cold-DRAM timing.
  constexpr size_t kFlushBytes = size_t(128) << 20;
  uint4* d_flush = nullptr;
  GPU_CHECK(hipMalloc(&d_flush, kFlushBytes));
  GPU_CHECK(hipMemset(d_flush, 0x5A, kFlushBytes));
  auto flush_mall = [&](uint32_t seed) {
    FlushMallKernel<<<512, 256>>>(d_flush, static_cast<uint32_t>(kFlushBytes / sizeof(uint4)), seed);
  };

  hipEvent_t ev0, ev1;
  GPU_CHECK(hipEventCreate(&ev0));
  GPU_CHECK(hipEventCreate(&ev1));
  uint64_t rng = 0x51C0045299990001ULL;

  // ---- Suite 1: Wave32 BF16 Huffman-in-LDS 0-ULP Parity + Cold-DRAM Throughput ----
  std::printf("\n=== Suite 1: Wave32 BF16 Huffman-in-LDS (0-ULP + Cold DRAM) ===\n");
  struct HuffCase {
    const char* name;
    int M;
    int K;
    bool bench;
    bool prod_split4;
  };
  const HuffCase cases[] = {
      {"qwen4_router", 257, 2048, true, true},
      {"flashnext_router", 513, 2560, true, false},
      {"qwen4_moe_sg", 512, 2048, true, true},
      {"qwen4_qsa_idx", 640, 2048, true, true},
      {"qwen4_hc_fn", 1040, 2048, true, false},
      {"flashnext_hc_fn", 1296, 2560, true, false},
      {"qwen4_mtp_fc", 2048, 2048, true, true},
      {"qwen4_moe_sd_sb8", 2048, 512, true, false},
      {"qwen4_hc_up_sb16", 8192, 256, true, false},
      {"flashnext_hc_up_k320_sb16", 10240, 320, true, false},
      {"qwen4_gdn_out", 2048, 4096, true, true},
      {"qwen4_gdn_z", 4096, 2048, true, false},
      {"qwen4_gdn_qkv", 8192, 2048, true, false},
      {"qwen4_head_slice", 32768, 2048, true, false},
      {"qwen4_lm_head_half", 124160, 2048, true, false},
      {"flashnext_gdn_out", 2560, 6144, true, false},
      {"flashnext_gdn_z", 6144, 2560, true, false},
      {"flashnext_gdn_qkv", 10240, 2560, true, false},
  };

  if (run_bench) {
    // Ramp GPU DPM clocks out of 600 MHz idle before cold-DRAM timing so ratios reflect sustained decode clocks.
    for (int w = 0; w < 24; ++w) flush_mall(static_cast<uint32_t>(w + 900));
    GPU_CHECK(hipDeviceSynchronize());
    double sclk = 0.0, ppt = 0.0;
    ReadGpuTelemetry(sclk, ppt);
    std::printf("  Warmup telemetry: sclk=%.0f MHz, PPT=%.1f W\n", sclk, ppt);
  }

  for (const auto& tc : cases) {
    std::vector<uint16_t> h_w(static_cast<size_t>(tc.M) * tc.K);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = F32ToBf16RneHost(RandGaussian(rng) * 0.035f);
    EncodedBf16Matrix enc;
    if (!TryEncodeBf16Matrix(h_w.data(), tc.M, tc.K, enc, 8, true)) {
      std::fprintf(stderr, "FAIL encode %s\n", tc.name);
      return 1;
    }

    uint16_t* d_w_raw = nullptr;
    uint16_t* d_w_unpacked = nullptr;
    uint8_t* d_blob = nullptr;
    GPU_CHECK(hipMalloc(&d_w_raw, enc.raw_bytes));
    GPU_CHECK(hipMalloc(&d_w_unpacked, enc.raw_bytes));
    GPU_CHECK(hipMalloc(&d_blob, enc.comp_bytes));
    GPU_CHECK(hipMemcpy(d_w_raw, h_w.data(), enc.raw_bytes, hipMemcpyHostToDevice));

    std::vector<uint8_t> h_blob(enc.comp_bytes);
    const Bf16HuffmanDeviceView view = PackDeviceBlob(enc, h_blob.data(), d_blob);
    GPU_CHECK(hipMemcpy(d_blob, h_blob.data(), enc.comp_bytes, hipMemcpyHostToDevice));

    // Verify GPU unpack 0-bit-diff.
    LaunchBf16HuffmanUnpack(view, d_w_unpacked);
    GPU_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> h_unpacked(h_w.size());
    GPU_CHECK(hipMemcpy(h_unpacked.data(), d_w_unpacked, enc.raw_bytes, hipMemcpyDeviceToHost));
    if (h_unpacked != h_w) {
      std::fprintf(stderr, "FAIL GPU unpack mismatch on %s\n", tc.name);
      return 1;
    }

    // Verify 0-ULP GEMV parity across R = 1, 2, 4, 8, 16 for BOTH S1 and S2!
    constexpr int kMaxR = 16;
    std::vector<float> h_x(static_cast<size_t>(kMaxR) * tc.K);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = RandGaussian(rng);
    float* d_x = nullptr;
    float* d_y_ref = nullptr;
    float* d_y_huff = nullptr;
    GPU_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    GPU_CHECK(hipMalloc(&d_y_ref, static_cast<size_t>(kMaxR) * tc.M * sizeof(float)));
    GPU_CHECK(hipMalloc(&d_y_huff, static_cast<size_t>(kMaxR) * tc.M * sizeof(float)));
    GPU_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));

    std::vector<float> y_r1_ref(tc.M), y_ref(static_cast<size_t>(kMaxR) * tc.M),
        y_huff(static_cast<size_t>(kMaxR) * tc.M);
    for (int R : {1, 4, 8, 16}) {
      Bf16RefGemvKernel<false, false><<<(tc.M + 3) / 4, 128>>>(
          d_w_raw, tc.M, tc.K, d_x, tc.K, d_y_ref, tc.M, nullptr, R, tc.M, 4);
      GPU_CHECK(hipMemcpy(y_ref.data(), d_y_ref, static_cast<size_t>(R) * tc.M * sizeof(float),
                          hipMemcpyDeviceToHost));
      if (R == 1) std::memcpy(y_r1_ref.data(), y_ref.data(), static_cast<size_t>(tc.M) * sizeof(float));

      for (bool use_s2 : {false, true}) {
        GPU_CHECK(hipMemset(d_y_huff, 0, static_cast<size_t>(R) * tc.M * sizeof(float)));
        LaunchBf16HuffmanGemv(view, d_x, tc.K, d_y_huff, tc.M, nullptr, R, false, false, tc.M, 4, use_s2);
        GPU_CHECK(hipMemcpy(y_huff.data(), d_y_huff, static_cast<size_t>(R) * tc.M * sizeof(float),
                            hipMemcpyDeviceToHost));
        if (std::memcmp(y_huff.data(), y_ref.data(), static_cast<size_t>(R) * tc.M * sizeof(float)) != 0) {
          std::fprintf(stderr, "FAIL 0-ULP mismatch on %s R=%d S%d\n", tc.name, R, use_s2 ? 2 : 1);
          return 1;
        }
        // Check R=1 vs row 0 of R=16 bit-exact row invariance.
        if (std::memcmp(y_huff.data(), y_r1_ref.data(), static_cast<size_t>(tc.M) * sizeof(float)) != 0) {
          std::fprintf(stderr, "FAIL row-0 invariance on %s R=%d S%d\n", tc.name, R, use_s2 ? 2 : 1);
          return 1;
        }
      }
    }

    if (run_bench && tc.bench) {
      const int kIters = (enc.raw_bytes >= (size_t(256) << 20)) ? 6 : 10;
      float raw_ms = 0.0f, prod_ms = 0.0f, s1_ms = 0.0f, s2_ms = 0.0f;
      // Keep GPU clock sustained across iterations.
      double sclk = 0.0, ppt = 0.0;
      for (int it = 0; it < kIters; ++it) {
        flush_mall(static_cast<uint32_t>(it + 1));
        GPU_CHECK(hipEventRecord(ev0));
        Bf16RefGemvKernel<false, false><<<(tc.M + 3) / 4, 128>>>(
            d_w_raw, tc.M, tc.K, d_x, tc.K, d_y_ref, tc.M, nullptr, 1, tc.M, 4);
        GPU_CHECK(hipEventRecord(ev1));
        GPU_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        GPU_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        raw_ms += ms;

        flush_mall(static_cast<uint32_t>(it + 51));
        GPU_CHECK(hipEventRecord(ev0));
        if (tc.prod_split4 && (tc.K % 1024) == 0) {
          Bf16ProdSplit4R1Kernel<<<(tc.M + 1) / 2, 256>>>(d_w_raw, tc.M, tc.K, d_x, d_y_ref);
        } else {
          Bf16ProdGemvR1Kernel<<<(tc.M + 7) / 8, 256>>>(d_w_raw, tc.M, tc.K, d_x, d_y_ref);
        }
        GPU_CHECK(hipEventRecord(ev1));
        GPU_CHECK(hipEventSynchronize(ev1));
        GPU_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        prod_ms += ms;

        flush_mall(static_cast<uint32_t>(it + 101));
        GPU_CHECK(hipEventRecord(ev0));
        LaunchBf16HuffmanGemv(view, d_x, tc.K, d_y_huff, tc.M, nullptr, 1, false, false, tc.M, 4, false);
        GPU_CHECK(hipEventRecord(ev1));
        GPU_CHECK(hipEventSynchronize(ev1));
        GPU_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        s1_ms += ms;

        flush_mall(static_cast<uint32_t>(it + 201));
        GPU_CHECK(hipEventRecord(ev0));
        LaunchBf16HuffmanGemv(view, d_x, tc.K, d_y_huff, tc.M, nullptr, 1, false, false, tc.M, 4, true);
        GPU_CHECK(hipEventRecord(ev1));
        GPU_CHECK(hipEventSynchronize(ev1));
        GPU_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        s2_ms += ms;
      }
      ReadGpuTelemetry(sclk, ppt);
      raw_ms /= kIters;
      prod_ms /= kIters;
      s1_ms /= kIters;
      s2_ms /= kIters;
      const double prod_gbs = (static_cast<double>(enc.raw_bytes) / 1e9) / (prod_ms / 1e3);
      const double s1_eff_gbs = (static_cast<double>(enc.raw_bytes) / 1e9) / (s1_ms / 1e3);
      const double s2_eff_gbs = (static_cast<double>(enc.raw_bytes) / 1e9) / (s2_ms / 1e3);
      const char* gate = ShouldCompressBf16Matrix(tc.M, tc.K) ? "ADMIT" : "SKIP ";
      std::printf(
          "  %-26s [%s] rps=%2d %.2f b/w | ref=%.3fms prod=%.3fms (%.1f GB/s) | S1=%.3fms (%.1f GB/s, %.2fx ref, %.2fx prod) | S2=%.3fms (%.1f GB/s, %.2fx prod) [%.0fMHz %.0fW] | 0-ULP PASS\n",
          tc.name, gate, enc.rows_per_sb, enc.bits_per_weight, raw_ms, prod_ms, prod_gbs, s1_ms, s1_eff_gbs,
          raw_ms / s1_ms, prod_ms / s1_ms, s2_ms, s2_eff_gbs, prod_ms / s2_ms, sclk, ppt);
    } else {
      std::printf("  %-26s rps=%2d %.2f b/w | R=1,4,8,16 S1+S2+Unpack 0-ULP PASS\n",
                  tc.name, enc.rows_per_sb, enc.bits_per_weight);
    }

    GPU_CHECK(hipFree(d_x));
    GPU_CHECK(hipFree(d_y_ref));
    GPU_CHECK(hipFree(d_y_huff));
    GPU_CHECK(hipFree(d_blob));
    GPU_CHECK(hipFree(d_w_unpacked));
    GPU_CHECK(hipFree(d_w_raw));
  }

  // Suite 1b: HALF_X=true (C2 regression), RESIDUAL=true, DraftLinear (individual=false & individual=true with
  // tokens >= 1940, C3 regression), UnpackBlocks, and DraftQRescore 0-ULP verification on M=4096, K=2048.
  {
    constexpr int M = 4096, K = 2048;
    std::vector<uint16_t> h_w(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = F32ToBf16RneHost(RandGaussian(rng) * 0.035f);
    EncodedBf16Matrix enc;
    if (!TryEncodeBf16Matrix(h_w.data(), M, K, enc, 4, true)) {
      std::fprintf(stderr, "FAIL encode Suite 1b M=%d K=%d\n", M, K);
      return 1;
    }

    uint16_t* d_w_raw = nullptr;
    uint8_t* d_blob = nullptr;
    GPU_CHECK(hipMalloc(&d_w_raw, enc.raw_bytes));
    GPU_CHECK(hipMalloc(&d_blob, enc.comp_bytes));
    GPU_CHECK(hipMemcpy(d_w_raw, h_w.data(), enc.raw_bytes, hipMemcpyHostToDevice));
    std::vector<uint8_t> h_blob(enc.comp_bytes);
    const Bf16HuffmanDeviceView view = PackDeviceBlob(enc, h_blob.data(), d_blob);
    GPU_CHECK(hipMemcpy(d_blob, h_blob.data(), enc.comp_bytes, hipMemcpyHostToDevice));

    constexpr int kMaxR = 16;
    std::vector<float> h_x(static_cast<size_t>(kMaxR) * K);
    std::vector<uint16_t> h_xh(static_cast<size_t>(kMaxR) * K);
    for (size_t i = 0; i < h_x.size(); ++i) {
      h_x[i] = RandGaussian(rng);
      h_xh[i] = F32ToF16RneHost(h_x[i]);
    }
    std::vector<float> h_post(static_cast<size_t>(kMaxR) * 4);
    for (size_t i = 0; i < h_post.size(); ++i) h_post[i] = RandGaussian(rng) * 0.5f;
    std::vector<float> h_y_init(static_cast<size_t>(kMaxR) * M);
    for (size_t i = 0; i < h_y_init.size(); ++i) h_y_init[i] = RandGaussian(rng) * 0.25f;

    float* d_x = nullptr;
    __half* d_xh = nullptr;
    float* d_post = nullptr;
    float* d_y_ref = nullptr;
    float* d_y_huff = nullptr;
    GPU_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    GPU_CHECK(hipMalloc(&d_xh, h_xh.size() * sizeof(__half)));
    GPU_CHECK(hipMalloc(&d_post, h_post.size() * sizeof(float)));
    GPU_CHECK(hipMalloc(&d_y_ref, h_y_init.size() * sizeof(float)));
    GPU_CHECK(hipMalloc(&d_y_huff, h_y_init.size() * sizeof(float)));
    GPU_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemcpy(d_xh, h_xh.data(), h_xh.size() * sizeof(__half), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemcpy(d_post, h_post.data(), h_post.size() * sizeof(float), hipMemcpyHostToDevice));

    std::vector<float> y_ref(h_y_init.size()), y_huff(h_y_init.size());
    // 1) HALF_X = true parity (R = 1, 2, 3, 4, 16; S1 + S2)
    for (int R : {1, 2, 3, 4, 16}) {
      Bf16RefGemvKernel<true, false><<<(M + 3) / 4, 128>>>(d_w_raw, M, K, d_xh, K, d_y_ref, M, nullptr, R, M, 4);
      GPU_CHECK(hipMemcpy(y_ref.data(), d_y_ref, static_cast<size_t>(R) * M * 4, hipMemcpyDeviceToHost));
      for (bool use_s2 : {false, true}) {
        LaunchBf16HuffmanGemv(view, d_xh, K, d_y_huff, M, nullptr, R, true, false, M, 4, use_s2);
        GPU_CHECK(hipMemcpy(y_huff.data(), d_y_huff, static_cast<size_t>(R) * M * 4, hipMemcpyDeviceToHost));
        if (std::memcmp(y_ref.data(), y_huff.data(), static_cast<size_t>(R) * M * 4) != 0) {
          std::fprintf(stderr, "FAIL Suite 1b HALF_X=true 0-ULP mismatch at R=%d S%d\n", R, use_s2 ? 2 : 1);
          return 1;
        }
      }
    }
    // 2) RESIDUAL = true parity: out_hidden = M (each wave row in [0, M) writes 4 disjoint streams at s*out_hidden+row).
    // Test BOTH exact ldy = 4*M and padded ldy = 4*M + 64 (PrefillHStride layout) across R = 1, 4, 16 and S1 + S2.
    {
      if (IsValidBf16ResidualLayout(M, 1024, 4, M, true)) {
        std::fprintf(stderr, "FAIL Suite 1b residual validator accepted overlapping layout\n");
        return 1;
      }
      constexpr int kResStreams = 4;
      constexpr int kPadFloats = 64;
      constexpr int kMaxResLdy = kResStreams * M + kPadFloats;
      std::vector<float> h_res_init(static_cast<size_t>(kMaxR) * kMaxResLdy);
      for (size_t i = 0; i < h_res_init.size(); ++i) h_res_init[i] = RandGaussian(rng) * 0.25f;
      float* d_res_ref = nullptr;
      float* d_res_huff = nullptr;
      GPU_CHECK(hipMalloc(&d_res_ref, h_res_init.size() * sizeof(float)));
      GPU_CHECK(hipMalloc(&d_res_huff, h_res_init.size() * sizeof(float)));
      std::vector<float> res_ref(h_res_init.size()), res_huff(h_res_init.size());

      for (int ldy_res : {kResStreams * M, kResStreams * M + kPadFloats}) {
        for (int R : {1, 2, 3, 4, 16}) {
          const size_t bytes = static_cast<size_t>(R) * ldy_res * sizeof(float);
          for (bool use_s2 : {false, true}) {
            GPU_CHECK(hipMemcpy(d_res_ref, h_res_init.data(), bytes, hipMemcpyHostToDevice));
            GPU_CHECK(hipMemcpy(d_res_huff, h_res_init.data(), bytes, hipMemcpyHostToDevice));
            Bf16RefGemvKernel<false, true><<<(M + 3) / 4, 128>>>(
                d_w_raw, M, K, d_x, K, d_res_ref, ldy_res, d_post, R, M, kResStreams);
            LaunchBf16HuffmanGemv(view, d_x, K, d_res_huff, ldy_res, d_post, R, false, true, M, kResStreams, use_s2);
            GPU_CHECK(hipMemcpy(res_ref.data(), d_res_ref, bytes, hipMemcpyDeviceToHost));
            GPU_CHECK(hipMemcpy(res_huff.data(), d_res_huff, bytes, hipMemcpyDeviceToHost));
            if (std::memcmp(res_ref.data(), res_huff.data(), bytes) != 0) {
              std::fprintf(stderr, "FAIL Suite 1b RESIDUAL=true 0-ULP mismatch at R=%d ldy=%d S%d\n", R, ldy_res,
                           use_s2 ? 2 : 1);
              return 1;
            }
            if (ldy_res > kResStreams * M) {
              for (int r = 0; r < R; ++r) {
                const size_t pad_off = static_cast<size_t>(r) * ldy_res + static_cast<size_t>(kResStreams) * M;
                if (std::memcmp(res_huff.data() + pad_off, h_res_init.data() + pad_off,
                                static_cast<size_t>(kPadFloats) * sizeof(float)) != 0) {
                  std::fprintf(stderr, "FAIL Suite 1b RESIDUAL=true corrupted pad guard at R=%d r=%d\n", R, r);
                  return 1;
                }
              }
            }
          }
        }
      }
      GPU_CHECK(hipFree(d_res_huff));
      GPU_CHECK(hipFree(d_res_ref));
    }
    // 3) DraftLinear (individual=false block IDs AND individual=true dense tokens >= 1940) + UnpackBlocks + Rescore
    Bf16RefGemvKernel<false, false><<<(M + 3) / 4, 128>>>(d_w_raw, M, K, d_x, K, d_y_ref, M, nullptr, 2, M, 4);
    GPU_CHECK(hipMemcpy(y_ref.data(), d_y_ref, static_cast<size_t>(2) * M * 4, hipMemcpyDeviceToHost));

    // Block mode: 3 blocks -> 384 draft outputs
    const std::vector<int> h_blocks = {0, 15, 31};
    constexpr int kOBlock = 3 * 128;
    int* d_sel = nullptr;
    uint16_t* d_blk_unpacked = nullptr;
    GPU_CHECK(hipMalloc(&d_sel, 256 * sizeof(int)));
    GPU_CHECK(hipMalloc(&d_blk_unpacked, static_cast<size_t>(kOBlock) * K * sizeof(uint16_t)));
    GPU_CHECK(hipMemcpy(d_sel, h_blocks.data(), h_blocks.size() * sizeof(int), hipMemcpyHostToDevice));
    LaunchBf16HuffmanUnpackBlocks(view, d_sel, 3, d_blk_unpacked);
    GPU_CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> h_blk_unpacked(static_cast<size_t>(kOBlock) * K);
    GPU_CHECK(hipMemcpy(h_blk_unpacked.data(), d_blk_unpacked, h_blk_unpacked.size() * 2, hipMemcpyDeviceToHost));
    for (int b = 0; b < 3; ++b) {
      for (int r = 0; r < 128; ++r) {
        const int tok = h_blocks[b] * 128 + r;
        if (std::memcmp(h_blk_unpacked.data() + static_cast<size_t>(b * 128 + r) * K,
                        h_w.data() + static_cast<size_t>(tok) * K, K * 2) != 0) {
          std::fprintf(stderr, "FAIL Suite 1b UnpackBlocks mismatch at block=%d row=%d\n", b, r);
          return 1;
        }
      }
    }
    LaunchBf16HuffmanDraftLinear(view, d_sel, kOBlock, d_x, K, d_y_huff, kOBlock, 2, false);
    GPU_CHECK(hipMemcpy(y_huff.data(), d_y_huff, static_cast<size_t>(2) * kOBlock * 4, hipMemcpyDeviceToHost));
    for (int r = 0; r < 2; ++r) {
      for (int o = 0; o < kOBlock; ++o) {
        const int tok = h_blocks[o >> 7] * 128 + (o & 127);
        if (y_huff[static_cast<size_t>(r) * kOBlock + o] != y_ref[static_cast<size_t>(r) * M + tok]) {
          std::fprintf(stderr, "FAIL Suite 1b DraftLinear(individual=false) mismatch r=%d o=%d\n", r, o);
          return 1;
        }
      }
    }
    // Dense mode (individual=true, tokens >= 1940 included!)
    std::vector<int> h_dense_toks(200);
    for (int i = 0; i < 200; ++i) h_dense_toks[i] = (i * 19 + 1935) % M;
    h_dense_toks[0] = 0;
    h_dense_toks[1] = 1940;
    h_dense_toks[128] = 2000;
    h_dense_toks[199] = M - 1;
    GPU_CHECK(hipMemcpy(d_sel, h_dense_toks.data(), h_dense_toks.size() * sizeof(int), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemset(d_y_huff, 0, static_cast<size_t>(2) * 200 * 4));
    LaunchBf16HuffmanDraftLinear(view, d_sel, 200, d_x, K, d_y_huff, 200, 2, true);
    GPU_CHECK(hipMemcpy(y_huff.data(), d_y_huff, static_cast<size_t>(2) * 200 * 4, hipMemcpyDeviceToHost));
    for (int r = 0; r < 2; ++r) {
      for (int o = 0; o < 200; ++o) {
        const int tok = h_dense_toks[o];
        if (y_huff[static_cast<size_t>(r) * 200 + o] != y_ref[static_cast<size_t>(r) * M + tok]) {
          std::fprintf(stderr, "FAIL Suite 1b DraftLinear(individual=true) mismatch r=%d o=%d tok=%d\n", r, o, tok);
          return 1;
        }
      }
    }
    // DraftQRescoreKernel parity against HALF_X=true reference
    Bf16RefGemvKernel<true, false><<<(M + 3) / 4, 128>>>(d_w_raw, M, K, d_xh, K, d_y_ref, M, nullptr, 2, M, 4);
    GPU_CHECK(hipMemcpy(y_ref.data(), d_y_ref, static_cast<size_t>(2) * M * 4, hipMemcpyDeviceToHost));
    const std::vector<int> h_ids = {2, 17, 30};
    const std::vector<int> h_chosen = {0, 2, 1, 0};  // 2 rows x k_blocks=2
    int* d_ids = nullptr;
    int* d_chosen = nullptr;
    float* d_logits = nullptr;
    float* d_rescored = nullptr;
    GPU_CHECK(hipMalloc(&d_ids, h_ids.size() * sizeof(int)));
    GPU_CHECK(hipMalloc(&d_chosen, h_chosen.size() * sizeof(int)));
    GPU_CHECK(hipMalloc(&d_logits, static_cast<size_t>(2) * M * sizeof(float)));
    GPU_CHECK(hipMalloc(&d_rescored, static_cast<size_t>(2 * 2) * 128 * sizeof(float)));
    GPU_CHECK(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemcpy(d_chosen, h_chosen.data(), h_chosen.size() * sizeof(int), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemset(d_logits, 0, static_cast<size_t>(2) * M * sizeof(float)));
    GPU_CHECK(hipMemset(d_rescored, 0, static_cast<size_t>(2 * 2) * 128 * sizeof(float)));
    Bf16HuffmanDraftQRescoreKernel<<<dim3(32, 2, 2), 128>>>(view, d_xh, d_ids, d_chosen, 2, M, d_logits, d_rescored);
    std::vector<float> h_logits(static_cast<size_t>(2) * M), h_rescored(static_cast<size_t>(4) * 128);
    GPU_CHECK(hipMemcpy(h_logits.data(), d_logits, h_logits.size() * 4, hipMemcpyDeviceToHost));
    GPU_CHECK(hipMemcpy(h_rescored.data(), d_rescored, h_rescored.size() * 4, hipMemcpyDeviceToHost));
    for (int r = 0; r < 2; ++r) {
      for (int slot = 0; slot < 2; ++slot) {
        const int draft_blk = h_chosen[r * 2 + slot];
        const int vocab_blk = h_ids[draft_blk];
        for (int b = 0; b < 128; ++b) {
          const float want = y_ref[static_cast<size_t>(r) * M + vocab_blk * 128 + b];
          if (h_logits[static_cast<size_t>(r) * M + draft_blk * 128 + b] != want ||
              h_rescored[static_cast<size_t>(r * 2 + slot) * 128 + b] != want) {
            std::fprintf(stderr, "FAIL Suite 1b DraftQRescore mismatch r=%d slot=%d b=%d\n", r, slot, b);
            return 1;
          }
        }
      }
    }
    std::printf("  Suite 1b (HALF_X, RESIDUAL, DraftLinear block+dense, UnpackBlocks, DraftQRescore): 0-ULP PASS\n");

    GPU_CHECK(hipFree(d_rescored));
    GPU_CHECK(hipFree(d_logits));
    GPU_CHECK(hipFree(d_chosen));
    GPU_CHECK(hipFree(d_ids));
    GPU_CHECK(hipFree(d_blk_unpacked));
    GPU_CHECK(hipFree(d_sel));
    GPU_CHECK(hipFree(d_y_huff));
    GPU_CHECK(hipFree(d_y_ref));
    GPU_CHECK(hipFree(d_post));
    GPU_CHECK(hipFree(d_xh));
    GPU_CHECK(hipFree(d_x));
    GPU_CHECK(hipFree(d_blob));
    GPU_CHECK(hipFree(d_w_raw));
  }

  // ---- Suite 2: Clean 20,736 B LDS PrefillMoeTileDownKernel Parity (MUT=0 vs MUT=kTileMutPlane32) ----
  // M covers each count of live row slots of a wave (0..3); each M runs with CRUCIBLE_MOE_DOWN_LIVE on and off.
  std::printf("\n=== Suite 2: Clean 20,736 B LDS PrefillMoeTileDownKernel ===\n");
  for (int M : {192, 113, 97, 64, 31, 16, 1}) for (int live_only : {1, 0}) {
    constexpr int N = 256, K = 256, Kbits = 5;
    const int A = K / 16, NB = N / 16;
    constexpr int T = TileDwords(Kbits);
    std::vector<uint32_t> h_tiles(static_cast<size_t>(NB) * A * T);
    for (size_t i = 0; i < h_tiles.size(); ++i) h_tiles[i] = static_cast<uint32_t>(SplitMix64(rng));
    std::vector<uint16_t> h_x(static_cast<size_t>(A) * M * 16);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = F32ToF16RneHost(RandGaussian(rng) * 0.25f);

    uint32_t* d_tiles = nullptr;
    __half* d_x = nullptr;
    __half* d_out_clean = nullptr;
    __half* d_out_ref = nullptr;
    Exl3GemmJob* d_jobs = nullptr;
    Exl3GemmItem* d_items = nullptr;
    int* d_cnt = nullptr;
    GPU_CHECK(hipMalloc(&d_tiles, h_tiles.size() * sizeof(uint32_t)));
    GPU_CHECK(hipMalloc(&d_x, h_x.size() * sizeof(__half)));
    GPU_CHECK(hipMalloc(&d_out_clean, static_cast<size_t>(M) * N * sizeof(__half)));
    GPU_CHECK(hipMalloc(&d_out_ref, static_cast<size_t>(M) * N * sizeof(__half)));
    GPU_CHECK(hipMalloc(&d_jobs, sizeof(Exl3GemmJob)));
    GPU_CHECK(hipMalloc(&d_items, 2 * sizeof(Exl3GemmItem)));
    GPU_CHECK(hipMalloc(&d_cnt, sizeof(int)));
    GPU_CHECK(hipMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), hipMemcpyHostToDevice));

    Exl3GemmItem h_items[2] = {{0, 0, 0}, {0, 0, 8}};
    int cnt = 2;
    GPU_CHECK(hipMemcpy(d_items, h_items, sizeof(h_items), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemcpy(d_cnt, &cnt, sizeof(int), hipMemcpyHostToDevice));

    Exl3GemmJob j{};
    j.tiles = d_tiles;
    j.x = d_x;
    j.I = K;
    j.O = N;
    j.K = Kbits;
    j.M = M;
    j.Xrows = M;

    j.partial = reinterpret_cast<float*>(d_out_clean);
    GPU_CHECK(hipMemcpy(d_jobs, &j, sizeof(j), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemset(d_out_clean, 0, static_cast<size_t>(M) * N * sizeof(__half)));
    PrefillMoeTileDownKernel<5, 0><<<2, 256>>>(d_jobs, d_items, d_cnt, live_only);

    j.partial = reinterpret_cast<float*>(d_out_ref);
    GPU_CHECK(hipMemcpy(d_jobs, &j, sizeof(j), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemset(d_out_ref, 0, static_cast<size_t>(M) * N * sizeof(__half)));
    PrefillMoeTileDownKernel<5, kTileMutPlane32><<<2, 256>>>(d_jobs, d_items, d_cnt, live_only);
    GPU_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> out_c(static_cast<size_t>(M) * N), out_r(static_cast<size_t>(M) * N);
    GPU_CHECK(hipMemcpy(out_c.data(), d_out_clean, out_c.size() * 2, hipMemcpyDeviceToHost));
    GPU_CHECK(hipMemcpy(out_r.data(), d_out_ref, out_r.size() * 2, hipMemcpyDeviceToHost));
    if (out_c != out_r) {
      std::fprintf(stderr, "FAIL PrefillMoeTileDownKernel 0-ULP parity at M=%d live_only=%d\n", M, live_only);
      return 1;
    }
    std::printf("  PrefillMoeTileDownKernel<5,0> (20,736 B LDS) M=%d N=%d K=%d live_only=%d: 0-ULP PASS\n", M, N, K, live_only);

    GPU_CHECK(hipFree(d_cnt));
    GPU_CHECK(hipFree(d_items));
    GPU_CHECK(hipFree(d_jobs));
    GPU_CHECK(hipFree(d_out_ref));
    GPU_CHECK(hipFree(d_out_clean));
    GPU_CHECK(hipFree(d_x));
    GPU_CHECK(hipFree(d_tiles));
  }

  // ---- Suite 3: 1:7 LdsStreamRing EXL3 K=4 GEMM (0-ULP vs independent DecodeLane<4> reference) ----
  std::printf("\n=== Suite 3: 1:7 LdsStreamRing EXL3 K=4 GEMM ===\n");
  struct RingCase {
    int M;
    int N;
    int K;
    bool bench;
  };
  const RingCase ring_cases[] = {
      {224, 256, 256, false},   // aligned exact tile multiple
      {173, 208, 256, false},   // non-multiple M and N tail (C1 regression)
      {224, 2048, 2048, true},  // full Qwen4/Flash-Next GEMM bench shape
  };
  for (const auto& rc : ring_cases) {
    const int M = rc.M, N = rc.N, K = rc.K;
    const int A = K / 16, NB = N / 16;
    std::vector<uint32_t> h_tiles(static_cast<size_t>(NB) * A * 32);
    for (size_t i = 0; i < h_tiles.size(); ++i) h_tiles[i] = static_cast<uint32_t>(SplitMix64(rng));
    std::vector<uint16_t> h_a(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_a.size(); ++i) h_a[i] = F32ToF16RneHost(RandGaussian(rng) * 0.25f);

    uint32_t* d_tiles = nullptr;
    __half* d_a = nullptr;
    float* d_ref = nullptr;
    float* d_c0 = nullptr;
    float* d_c6 = nullptr;
    GPU_CHECK(hipMalloc(&d_tiles, h_tiles.size() * sizeof(uint32_t)));
    GPU_CHECK(hipMalloc(&d_a, h_a.size() * sizeof(__half)));
    GPU_CHECK(hipMalloc(&d_ref, static_cast<size_t>(M) * N * sizeof(float)));
    GPU_CHECK(hipMalloc(&d_c0, static_cast<size_t>(M) * N * sizeof(float)));
    GPU_CHECK(hipMalloc(&d_c6, static_cast<size_t>(M) * N * sizeof(float)));
    GPU_CHECK(hipMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemcpy(d_a, h_a.data(), h_a.size() * sizeof(__half), hipMemcpyHostToDevice));
    GPU_CHECK(hipMemset(d_ref, 0, static_cast<size_t>(M) * N * sizeof(float)));
    GPU_CHECK(hipMemset(d_c0, 0, static_cast<size_t>(M) * N * sizeof(float)));
    GPU_CHECK(hipMemset(d_c6, 0, static_cast<size_t>(M) * N * sizeof(float)));

    Exl3K4RefGemmKernel<<<dim3(NB, (M + 15) / 16), 32>>>(d_tiles, d_a, d_ref, M, N, K);
    exl3_ring_gemm::LaunchExl3K4RingGemm<7, kCacheDefault>(d_tiles, d_a, d_c0, M, N, K);
    exl3_ring_gemm::LaunchExl3K4RingGemm<7, kCacheSlcDlc>(d_tiles, d_a, d_c6, M, N, K);
    GPU_CHECK(hipDeviceSynchronize());

    std::vector<float> href(static_cast<size_t>(M) * N), hc0(static_cast<size_t>(M) * N),
        hc6(static_cast<size_t>(M) * N);
    GPU_CHECK(hipMemcpy(href.data(), d_ref, href.size() * sizeof(float), hipMemcpyDeviceToHost));
    GPU_CHECK(hipMemcpy(hc0.data(), d_c0, hc0.size() * sizeof(float), hipMemcpyDeviceToHost));
    GPU_CHECK(hipMemcpy(hc6.data(), d_c6, hc6.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(hc0.data(), href.data(), href.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL Exl3K4RingGemm<7,0> vs independent DecodeLane<4> ref at M=%d N=%d K=%d\n", M, N, K);
      return 1;
    }
    if (std::memcmp(hc6.data(), href.data(), href.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL Exl3K4RingGemm<7,6> vs independent DecodeLane<4> ref at M=%d N=%d K=%d\n", M, N, K);
      return 1;
    }
    if (run_bench && rc.bench) {
      flush_mall(777);
      GPU_CHECK(hipEventRecord(ev0));
      for (int it = 0; it < 10; ++it)
        exl3_ring_gemm::LaunchExl3K4RingGemm<7, kCacheDefault>(d_tiles, d_a, d_c0, M, N, K);
      GPU_CHECK(hipEventRecord(ev1));
      GPU_CHECK(hipEventSynchronize(ev1));
      float ms = 0.0f;
      GPU_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
      ms /= 10.0f;
      const double tflops = (2.0 * M * N * K / 1e12) / (ms / 1e3);
      std::printf("  Exl3K4RingGemm<7, 0> M=%d N=%d K=%d: %.3f ms (%.2f TFLOPS) vs DecodeLane<4> 0-ULP PASS\n", M, N,
                  K, ms, tflops);
    } else {
      std::printf("  Exl3K4RingGemm<7, 0/6> M=%d N=%d K=%d: vs DecodeLane<4> 0-ULP PASS\n", M, N, K);
    }

    GPU_CHECK(hipFree(d_c6));
    GPU_CHECK(hipFree(d_c0));
    GPU_CHECK(hipFree(d_ref));
    GPU_CHECK(hipFree(d_a));
    GPU_CHECK(hipFree(d_tiles));
  }

  // ---- Suite 4: aux=6 (slc dlc) vs aux=4 vs aux=0 Streaming Probe ----
  std::printf("\n=== Suite 4: Streaming Cache Hint Probe (aux=0 vs aux=4 vs aux=6) ===\n");
  {
    constexpr uint32_t kProbeBytes = 64u << 20;
    uint32_t* d_src = nullptr;
    uint32_t* d_dst0 = nullptr;
    uint32_t* d_dst4 = nullptr;
    uint32_t* d_dst6 = nullptr;
    GPU_CHECK(hipMalloc(&d_src, kProbeBytes));
    GPU_CHECK(hipMalloc(&d_dst0, 256 * sizeof(uint32_t)));
    GPU_CHECK(hipMalloc(&d_dst4, 256 * sizeof(uint32_t)));
    GPU_CHECK(hipMalloc(&d_dst6, 256 * sizeof(uint32_t)));
    GPU_CHECK(hipMemset(d_src, 0x3C, kProbeBytes));

    StreamAuxProbeKernel<kCacheDefault><<<256, 256>>>(d_src, kProbeBytes, d_dst0);
    StreamAuxProbeKernel<kCacheDlc><<<256, 256>>>(d_src, kProbeBytes, d_dst4);
    StreamAuxProbeKernel<kCacheSlcDlc><<<256, 256>>>(d_src, kProbeBytes, d_dst6);
    GPU_CHECK(hipDeviceSynchronize());

    std::vector<uint32_t> h0(256), h4(256), h6(256);
    GPU_CHECK(hipMemcpy(h0.data(), d_dst0, 256 * 4, hipMemcpyDeviceToHost));
    GPU_CHECK(hipMemcpy(h4.data(), d_dst4, 256 * 4, hipMemcpyDeviceToHost));
    GPU_CHECK(hipMemcpy(h6.data(), d_dst6, 256 * 4, hipMemcpyDeviceToHost));
    if (h0 != h4 || h0 != h6) {
      std::fprintf(stderr, "FAIL StreamAuxProbe mismatch\n");
      return 1;
    }
    std::printf("  StreamAuxProbe (64 MiB): aux=0 == aux=4 == aux=6 bit-exact PASS\n");
    GPU_CHECK(hipFree(d_dst6));
    GPU_CHECK(hipFree(d_dst4));
    GPU_CHECK(hipFree(d_dst0));
    GPU_CHECK(hipFree(d_src));
  }

  GPU_CHECK(hipEventDestroy(ev1));
  GPU_CHECK(hipEventDestroy(ev0));
  GPU_CHECK(hipFree(d_flush));
  std::printf("\nALL v0.45.2 GPU SUITES PASS (0-ULP)\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool dry_run = false;
  bool run_bench = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dry-run") == 0) dry_run = true;
    else if (std::strcmp(argv[i], "--verify-only") == 0 || std::strcmp(argv[i], "--verify") == 0) run_bench = false;
    else if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
  }
  if (dry_run) return RunDryRun();
  return RunGpuVerifyAndBench(run_bench);
}
