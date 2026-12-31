// SPDX-License-Identifier: Apache-2.0
// Bit parity of the lane moves and of the shared-KV DFlash2 block attention with the one-head kernel.
// Uses the helpers of test_muse_glimmer_gpu_parity.hip.
#pragma once

// Lanes outside mask do not take part. Writes __shfl_xor to ref and LaneXor to got.
__global__ void __launch_bounds__(32) LaneXorKernel(const float* in, uint32_t mask, float* ref, float* got) {
  const int lane = int(threadIdx.x);
  const float v = in[lane];
  if (!(mask >> lane & 1u)) return;
  ref[lane] = __shfl_xor(v, 1);
  ref[32 + lane] = __shfl_xor(v, 2);
  ref[64 + lane] = __shfl_xor(v, 4);
  ref[96 + lane] = __shfl_xor(v, 8);
  ref[128 + lane] = __shfl_xor(v, 16);
  got[lane] = LaneXor<1>(v);
  got[32 + lane] = LaneXor<2>(v);
  got[64 + lane] = LaneXor<4>(v);
  got[96 + lane] = LaneXor<8>(v);
  got[128 + lane] = LaneXor<16>(v);
}

__global__ void __launch_bounds__(32) LaneReduceKernel(const float* in, float* ref, float* got) {
  const int lane = int(threadIdx.x);
  float peak = in[lane];
  for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off));
  ref[lane] = crucible::WaveSum(in[lane]);
  ref[32 + lane] = peak;
  got[lane] = MuseWaveSum(in[lane]);
  got[32 + lane] = MuseWaveMax32(in[lane]);
}

static std::vector<float> RandomFloats(size_t n, float amp) {
  static uint32_t seed = 0x2f6e2b1u;
  std::vector<float> v(n);
  for (float& x : v) {
    seed = seed * 1664525u + 1013904223u;
    x = (float(int32_t(seed >> 8)) / float(1 << 23) - 1.0f) * amp;
  }
  return v;
}

static std::vector<float> ReadFloats(const float* src, size_t n, hipStream_t stream) {
  std::vector<float> v(n);
  HIP_OK(hipMemcpyAsync(v.data(), src, n * sizeof(float), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  return v;
}

static bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static void TestLaneMoves(hipStream_t stream) {
  uint32_t mask = ~0u;
  for (int i = 0; i < 64; ++i) {
    DeviceArena pool(1u << 16);
    const auto* in = pool.UploadVector(RandomFloats(32, 1.0f));
    auto* out = pool.UploadVector(std::vector<float>(448, -7.0f));
    LaneXorKernel<<<1, 32, 0, stream>>>(in, mask, out, out + 160);
    LaneReduceKernel<<<1, 32, 0, stream>>>(in, out + 320, out + 384);
    HIP_OK(hipGetLastError());
    const auto v = ReadFloats(out, 448, stream);
    CHECK(std::memcmp(&v[0], &v[160], 160 * sizeof(float)) == 0);
    CHECK(std::memcmp(&v[320], &v[384], 64 * sizeof(float)) == 0);
    mask = mask * 1664525u + 1013904223u;
  }
  std::puts("Lane moves: partial waves, sum and maximum");
}

// Rows of one group start at different keys, and the ring wraps inside a tile.
static void TestDFlashSharedAttention(hipStream_t stream) {
  constexpr int Q = 32, D = 128;
  struct Case {
    int kv_heads, block, window, slots;
  };
  for (const Case c : {Case{8, 16, 2048, 1}, Case{8, 16, 71, 4}, Case{2, 6, 71, 3}, Case{8, 16, 33, 2}}) {
    const int kvd = c.kv_heads * D, rows = c.slots * c.block;
    DeviceArena pool(32u << 20);
    auto ring = [&] {
      const auto f = RandomFloats(size_t(c.window) * kvd, 0.7f);
      std::vector<uint16_t> bits(f.size());
      std::transform(f.begin(), f.end(), bits.begin(), [](float v) { return crucible::exl3_host::F32ToBf16Bits(v); });
      return pool.UploadVector(bits);
    };
    MuseDFlashBatchRings8 rings{};
    for (int b = 0; b < c.slots; ++b) {
      rings.k[b] = ring();
      rings.v[b] = ring();
    }
    const size_t n = size_t(rows) * Q * D;
    const auto* q = pool.UploadVector(RandomFloats(n, 1.1f));
    const auto* kb = pool.UploadVector(RandomFloats(size_t(rows) * kvd, 0.7f));
    const auto* vb = pool.UploadVector(RandomFloats(size_t(rows) * kvd, 0.7f));
    auto* ref = reinterpret_cast<float*>(pool.AllocBytes(n * sizeof(float)));
    auto* got = reinterpret_cast<float*>(pool.AllocBytes((n + D) * sizeof(float)));
    for (const int ctx : {0, 1, 31, 32, 33, c.window - 1, c.window}) {
      MuseDFlashBatchMeta8 meta{};
      for (int b = 0; b < c.slots; ++b) {
        meta.pos[b] = std::max(ctx, 5) + b * 37;
        meta.ctx_rows[b] = std::min(ctx + b, c.window);
      }
      const auto* on_device = pool.UploadVector(std::vector<MuseDFlashBatchMeta8>{meta});
      HIP_OK(hipMemsetAsync(ref, 0xff, n * sizeof(float), stream));
      MuseDFlashBlockAttnKernel<<<dim3(Q, rows), 32, 0, stream>>>(q, rings, kb, vb, Q, c.kv_heads, D, c.block, c.window,
                                                                meta, ref);
      const auto want = ReadFloats(ref, n, stream);
      for (const auto* dev : {static_cast<const MuseDFlashBatchMeta8*>(nullptr),
                              static_cast<const MuseDFlashBatchMeta8*>(on_device)}) {
        HIP_OK(hipMemsetAsync(got, 0xff, (n + D) * sizeof(float), stream));
        MuseDFlashBlockAttnGqa4Kernel<<<dim3(Q / 4, c.slots * ((c.block + 3) / 4)), 512, 0, stream>>>(
            q, rings, kb, vb, Q, c.kv_heads, c.block, c.window, dev ? MuseDFlashBatchMeta8{} : meta, got, dev);
        HIP_OK(hipGetLastError());
        auto have = ReadFloats(got, n + D, stream);
        CHECK(std::all_of(have.begin() + n, have.end(), [](float v) { return std::isnan(v); }));
        have.resize(n);
        CHECK(SameBits(want, have));
      }
    }
  }
  std::puts("DFlash2 block attention: shared KV tiles, ring wrap, short context and partial groups");
}
