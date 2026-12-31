// Wide and zero-spill gfx1151 Wave32 kernels for Hy4.1 Flash: 64-row zero-spill K4 MoE staged body.
// Included from gpu_slice1_kernels.h inside crucible::hy4flash::compute.
#pragma once

inline constexpr int kPlane64Words = 64 * 4 + 16;
inline constexpr int kStage64Words = 2 * kPlane64Words + kGemmPairWords;
inline constexpr int kDoubleStage64 = 2 * kStage64Words;
static_assert(kDoubleStage64 * sizeof(uint32_t) <= 20 * 1024);
static_assert(16 * 128 <= kDoubleStage64);

// Zero-spill 64-row K4 staged MoE kernel handling 1 <= tile.count <= 64 (rm = 4 -> 64 acc VGPRs).
// Paired with zero-spill Hy4RouteProjectKernel<4> (tile.count > 64) to remove all baseline VGPR spills.
template <RouteOutput Out = RouteOutput::kResult>
__global__ void __launch_bounds__(128) Hy4RouteProject64Kernel(ExpertJob j) {
  constexpr bool pack_down = Out != RouteOutput::kResult;
  const RouteTile tile = Hy4ReadUniformDesc(j.tiles, blockIdx.y);
  if (!tile.count || tile.count > 64) return;
  const auto w = j.Linear(tile.id);
  if (w.exl3_k != 4 || w.front_s) return;
  const int tid = int(threadIdx.x), lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid / 32);
  const int tiles = kLatentMoe / 16, b = int(blockIdx.x) * 8 + 2 * wave;
  constexpr int words = TileDwords(4);
  const LaneWindow<4> win(lane);
  const uint32_t bytes = uint32_t(kLatentMoe) * uint32_t(j.packed_pitch) * 2u;
  const uint32_t stride = uint32_t(j.packed_pitch) * 32u;
  const auto x = StreamRsrc(reinterpret_cast<const uint32_t*>(j.packed), bytes);
  __amdgpu_buffer_rsrc_t weights[2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
    weights[i] = StreamRsrc(w.tiles + size_t(b + i) * tiles * words, tiles * words * 4);
  const int row_x = tile.first + tid / 2;
  const uint32_t offset = row_x < tile.first + tile.count ? uint32_t(row_x) * 32u + uint32_t(tid & 1) * 16u : bytes;

  alignas(16) __shared__ uint32_t stage[kDoubleStage64];
  GemmF8 acc[8]{};
  auto load = [&](int a, U32x4& xv, uint32_t (&bits)[2][2]) {
    xv = LoadB128<0>(x, offset + uint32_t(a) * stride, 0);
    const int first = a * words;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      bits[i][0] = __builtin_amdgcn_raw_buffer_load_b32(weights[i], (first + win.d0) * 4, 0, 0);
      bits[i][1] = __builtin_amdgcn_raw_buffer_load_b32(weights[i], (first + (win.d0 + 1) % words) * 4, 0, 0);
    }
  };
  auto publish = [&](uint32_t* st, const U32x4& xv, const uint32_t (&bits)[2][2]) {
    *reinterpret_cast<U32x4*>(st + kPlane64Words * (tid & 1) + 4 * (tid / 2)) = xv;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      __half2 p[4];
      DecodeLane<4, kMulTrue16>(bits[i][0], bits[i][1], 0u, win.shift, p);
      GemmNativeStore(p, st + 2 * kPlane64Words + (2 * wave + i) * kGemmWaveWords, lane);
    }
  };
  U32x4 xv;
  uint32_t bits[2][2];
  load(0, xv, bits);
  __builtin_amdgcn_sched_barrier(0);
  publish(stage, xv, bits);
  GemmGroupSync();
  // One loop per live row tile count. See Hy4StagedBody.
  auto accumulate = [&]<int Live>() __attribute__((always_inline)) {
#pragma clang loop unroll_count(1)
    for (int a = 0; a < tiles; ++a) {
      const int cur = a & 1;
      load(a + 1, xv, bits);
      __builtin_amdgcn_sched_barrier(0);
      const uint32_t* st = stage + cur * kStage64Words;
      const auto* wptr = st + 2 * kPlane64Words + wave * 2 * kGemmWaveWords;
      const GemmH16 b0 = GemmStoredFragment(wptr, lane);
      const GemmH16 b1 = GemmStoredFragment(wptr + kGemmWaveWords, lane);
#pragma unroll
      for (int r = 0; r < Live; ++r) {
        const auto* rp = st + 4 * (16 * r + (lane & 15));
        GemmH16 af;
        auto* pair = reinterpret_cast<U32x4*>(&af);
        pair[0] = *reinterpret_cast<const U32x4*>(rp);
        pair[1] = *reinterpret_cast<const U32x4*>(rp + kPlane64Words);
        acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b0, acc[r]);
        acc[r + 4] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b1, acc[r + 4]);
      }
      publish(stage + (1 - cur) * kStage64Words, xv, bits);
      GemmGroupSync();
    }
  };
  switch ((tile.count + 15) / 16) {
    case 1: accumulate.template operator()<1>(); break;
    case 2: accumulate.template operator()<2>(); break;
    case 3: accumulate.template operator()<3>(); break;
    default: accumulate.template operator()<4>();
  }

  const int slots = j.order[tile.first + min(4 * lane + wave, tile.count - 1)];
  const int d = int(blockIdx.x) * 128 + lane * 4;
  uint16_t scale[4];
  __builtin_memcpy(scale, w.out_scale + d, sizeof(scale));
  uint16_t down_scale[4];
  if constexpr (pack_down) {
    const auto down = Hy4ReadUniformDesc(&j.experts[tile.id].down, 0);
    __builtin_memcpy(down_scale, down.in_scale + d, sizeof(down_scale));
  }
  auto index = [](int row, int col) { return row * 128 + (col ^ ((row & 1) << 4)); };
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (16 * r >= tile.count) continue;
    GemmGroupSync();
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[index(2 * z + lane / 16, (2 * wave + n) * 16 + (lane & 15))] = __float_as_uint(acc[n * 4 + r][z]);
    }
    GemmGroupSync();
#pragma unroll 1
    for (int h = 0; h < 4; ++h) {
      const int local = 4 * h + wave;
      if (16 * r + local >= tile.count) break;
      const int slot = __builtin_amdgcn_readlane(slots, 4 * r + h);
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = __uint_as_float(stage[index(local, lane * 4) + i]);
      if constexpr (pack_down) {
        float xout[4];
        exl3::TransformOut(v, scale, 4, xout);
#pragma unroll
        for (int i = 0; i < 4; ++i) xout[i] = RoutedSwiGate<Out>(j.gate[slot * kLatentMoe + d + i], xout[i]);
        const int row = tile.first + 16 * r + local;
        const int offset = (d / 16 * j.packed_pitch + row) * 16 + d % 16;
        exl3::TransformInAligned64(xout, down_scale, reinterpret_cast<uint16_t*>(j.result) + offset);
      } else {
        exl3::TransformOutAligned128(v, scale, 4, j.result + slot * kLatentMoe + d);
      }
    }
  }
}
