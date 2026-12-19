// gfx1151 paged-vs-flat bit parity for the DeepSeek-V4.1 Flash attention and indexer kernels.
// The synthetic model test (test_deepseekv41_unified_kv_gpu) uses head_dim 128, so it does not reach the
// HD = 512 Flash kernels. This test writes the same random rows into a flat bank and into scattered pool
// pages across three segments that hold stale bytes, then runs every kernel that reads compressed or indexer
// rows on both banks. The outputs must match bit for bit (memcmp):
//   attention (head_dim 512, 32 heads): scalar split, WMMA<16>, WMMA<32>, WMMA<32, prefill>, RunSplitAttention,
//   StagePrefillKeys + WMMA<32, prefill, expanded>, batched WMMA<16|32> and RunBatchedSplitAttention;
//   indexer (index_head_dim 128, 32 heads): Dsv41TiledIndexKernel, RunByteIndex and RunIu4Index, with and
//   without a candidate mask.
// Runs for the native FP4/FP8 tier and the BF16 tier, at 32 and 64 rows per page.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/exl3/host_exl3.h"
#include "../../engine/model/deepseekv41/gpu_model.h"
#include "../../engine/model/deepseekv41/gpu_weights.h"
#include "../../engine/model/deepseekv41/kv_paging.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace crucible::deepseekv41;

namespace crucible::deepseekv41 {
// Forward vision TU linear calls to this standalone test's gpu_model.h dispatch without linking deepseekv41_kernels_tu.
void RunDsv41DeviceLinearTu(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, bool exact_mode,
                            __half* xh_scratch, float* part_scratch, float* dst, hipStream_t stream, size_t part_cap) {
  gpu_detail::RunDeviceLinear(lin, src, rows, round_bf16, exact_mode, xh_scratch, part_scratch, dst, stream, part_cap);
}
}  // namespace crucible::deepseekv41

static int g_failures = 0;
static long g_compared = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

namespace {

constexpr int kSegments = 3;

float Bf16Round(float v) { return crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(v)); }

template <typename T>
std::vector<T> Download(const T* d, size_t n, hipStream_t stream) {
  std::vector<T> h(n);
  HIP_OK(hipMemcpyAsync(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  return h;
}

void Same(const float* a, const float* b, size_t n, const char* what, hipStream_t stream) {
  const auto ha = Download(a, n, stream);
  const auto hb = Download(b, n, stream);
  if (std::memcmp(ha.data(), hb.data(), n * sizeof(float)) != 0) {
    size_t i = 0;
    while (i < n && std::memcmp(&ha[i], &hb[i], sizeof(float)) == 0) ++i;
    std::fprintf(stderr, "FAIL %s: first diff at %zu (flat %g, paged %g)\n", what, i, ha[i], hb[i]);
    ++g_failures;
  }
  g_compared += static_cast<long>(n);
}

// One bank in two layouts: flat rows and pool pages scattered across three segments with stale bytes.
struct BankPair {
  Dsv41KvBank flat{static_cast<const uint8_t*>(nullptr), false};
  Dsv41KvBank paged{static_cast<const uint8_t*>(nullptr), false};
  Dsv41KvBank swapped{static_cast<const uint8_t*>(nullptr), false};  // negative control: pages 0 and 1 swapped
};

BankPair MakeBanks(Dsv41DeviceArena& arena, const std::vector<float>& rows_f32, int width, bool index, bool native,
                   int rows_shift, uint32_t seed, hipStream_t stream) {
  const int rows = static_cast<int>(rows_f32.size()) / width;
  const int group = index ? 32 : 16;
  const size_t stride = native ? size_t(width / 2 + width / group) : size_t(width) * 2u;
  const int per_page = 1 << rows_shift;
  const int pages = (rows + per_page - 1) / per_page;
  const int pps = pages / kSegments + 2;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte(0, 255);
  auto garbage = [&](size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = static_cast<uint8_t>(byte(rng));
    return v;
  };
  auto* flat = arena.UploadVector(garbage(size_t(rows) * stride));
  std::vector<uint8_t*> seg_ptrs(257, nullptr);
  for (int s = 0; s < kSegments; ++s) seg_ptrs[s] = arena.UploadVector(garbage(size_t(pps) * per_page * stride));
  for (int s = kSegments; s < 257; ++s) seg_ptrs[s] = seg_ptrs[0];
  std::vector<int32_t> slots;
  for (int s = 0; s < kSegments; ++s) {
    for (int p = 0; p < pps; ++p) slots.push_back(static_cast<int32_t>((uint32_t(s) << kDsv41PgSegShift) | uint32_t(p)));
  }
  std::shuffle(slots.begin(), slots.end(), rng);
  slots.resize(pages);
  auto* d_pids = arena.UploadVector(slots);
  auto* d_segs = reinterpret_cast<uint8_t**>(arena.AllocBytes(seg_ptrs.size() * sizeof(uint8_t*)));
  HIP_OK(hipMemcpyAsync(d_segs, seg_ptrs.data(), seg_ptrs.size() * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
  const Dsv41KvPaging pg{d_pids, d_segs, rows_shift};

  const auto* d_src = arena.UploadVector(rows_f32);
  // Flat: one launch. Paged: chunks of 37 rows, so chunk starts fall inside pages.
  auto store = [&](uint8_t* dst, int first, int n, Dsv41KvPaging p) {
    const float* s = d_src + size_t(first) * width;
    if (native) {
      hipLaunchKernelGGL(Dsv41StoreFp4Kernel, dim3(n), dim3(256), 0, stream, s, dst, n, width, index, first,
                         static_cast<const int*>(nullptr), 1, p);
    } else {
      hipLaunchKernelGGL(Dsv41StoreBf16PagedKernel, dim3(n), dim3(256), 0, stream, s, dst, n, width, first,
                         static_cast<const int*>(nullptr), 1, p);
    }
    HIP_OK(hipGetLastError());
  };
  store(flat, 0, rows, {});
  for (int first = 0; first < rows; first += 37) store(nullptr, first, std::min(37, rows - first), pg);
  HIP_OK(hipStreamSynchronize(stream));

  // Storage check: every paged row holds the same bytes as its flat row.
  const auto h_flat = Download(flat, size_t(rows) * stride, stream);
  std::vector<std::vector<uint8_t>> h_segs;
  for (int s = 0; s < kSegments; ++s) h_segs.push_back(Download(seg_ptrs[s], size_t(pps) * per_page * stride, stream));
  int bad_rows = 0;
  for (int r = 0; r < rows; ++r) {
    const int32_t pid = slots[r >> rows_shift];
    const auto& seg = h_segs[uint32_t(pid) >> kDsv41PgSegShift];
    const size_t at = Dsv41PagedSlot(pid, r, rows_shift) * stride;
    bad_rows += std::memcmp(seg.data() + at, h_flat.data() + size_t(r) * stride, stride) != 0;
  }
  CHECK(bad_rows == 0);
  std::swap(slots[0], slots[1]);
  const Dsv41KvPaging bad{arena.UploadVector(slots), d_segs, rows_shift};
  BankPair out;
  out.flat = Dsv41KvBank(flat, native);
  out.paged = Dsv41KvBank(nullptr, native, pg);
  out.swapped = Dsv41KvBank(nullptr, native, bad);
  return out;
}

std::vector<float> RandomRows(int n, float sigma, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> norm(0.0f, sigma);
  std::vector<float> v(n);
  for (auto& x : v) x = Bf16Round(norm(rng));
  return v;
}

void TestAttention(bool native, int rows_shift, hipStream_t stream) {
  constexpr int Wr = 6, Wh = 32, Wd = 512, Wwin = 20, Wcomp = 600, Wtk = Wwin + Wcomp;
  constexpr int bound = kDeepseekV41Flash.sliding_window + kDeepseekV41Flash.index_topk;
  static_assert(Wtk <= bound);
  Dsv41DeviceArena arena(64u << 20);
  const uint32_t seed = 7000u + 10u * rows_shift + (native ? 1u : 0u);
  const auto banks0 = MakeBanks(arena, RandomRows(Wcomp * Wd, 0.4f, seed), Wd, false, native, rows_shift, seed + 1,
                                stream);
  const auto banks1 = MakeBanks(arena, RandomRows(Wcomp * Wd, 0.4f, seed + 2), Wd, false, native, rows_shift,
                                seed + 3, stream);
  const auto hq = RandomRows(Wr * Wh * Wd, 0.4f, seed + 4);
  const auto hwin = RandomRows(2 * Wwin * Wd, 0.4f, seed + 5);
  const auto hsink = RandomRows(Wh, 0.3f, seed + 6);
  // Each row selects every window key and every compressed row in a random order, with -1 padding holes.
  std::mt19937 rng(seed + 7);
  std::vector<int> hidx(Wr * Wtk);
  for (int r = 0; r < Wr; ++r) {
    std::vector<int> keys(Wtk);
    std::iota(keys.begin(), keys.end(), 0);
    std::shuffle(keys.begin(), keys.end(), rng);
    for (int j = 0; j < Wtk; ++j) hidx[r * Wtk + j] = (j % 23 == 5) ? -1 : keys[j];
  }
  const float* d_q = arena.UploadVector(hq);
  const float* d_win = arena.UploadVector(hwin);
  const float* d_sink = arena.UploadVector(hsink);
  const int* d_idx = arena.UploadVector(hidx);
  const size_t out_n = size_t(Wr) * Wh * Wd;
  auto* o_flat = reinterpret_cast<float*>(arena.AllocBytes(out_n * sizeof(float)));
  auto* o_paged = reinterpret_cast<float*>(arena.AllocBytes(out_n * sizeof(float)));
  auto* work = reinterpret_cast<float*>(arena.AllocBytes(gpu_detail::SplitAttentionFloats(Wr, Wh, bound) * 4u));
  const float sc = 1.0f / std::sqrt(static_cast<float>(Wd));

  auto run = [&](const char* what, auto&& launch) {
    HIP_OK(hipMemsetAsync(o_flat, 0xff, out_n * sizeof(float), stream));
    HIP_OK(hipMemsetAsync(o_paged, 0x7f, out_n * sizeof(float), stream));
    launch(banks0.flat, banks1.flat, o_flat);
    launch(banks0.paged, banks1.paged, o_paged);
    HIP_OK(hipGetLastError());
    Same(o_flat, o_paged, out_n, what, stream);
  };
  run("scalar split", [&](Dsv41KvBank b, Dsv41KvBank, float* o) {
    hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(Wr * Wh), dim3(256), 0, stream, d_q, d_win, Wwin, b, d_sink,
                       d_idx, Wr, Wh, Wd, Wtk, sc, 1, o);
  });
  run("wmma16", [&](Dsv41KvBank b, Dsv41KvBank, float* o) {
    hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<16>, dim3(Wh / 16, Wr), dim3(256), 0, stream, d_q, d_win, Wwin,
                       b, d_sink, d_idx, Wr, Wh, Wd, Wtk, sc, 1, o, static_cast<const int*>(nullptr));
  });
  run("wmma32", [&](Dsv41KvBank b, Dsv41KvBank, float* o) {
    hipLaunchKernelGGL(Dsv41SparseAttnSplitWmmaKernel<32>, dim3(Wh / 32, Wr), dim3(512), 0, stream, d_q, d_win, Wwin,
                       b, d_sink, d_idx, Wr, Wh, Wd, Wtk, sc, 1, o, static_cast<const int*>(nullptr));
  });
  run("wmma32 prefill", [&](Dsv41KvBank b, Dsv41KvBank, float* o) {
    hipLaunchKernelGGL((Dsv41SparseAttnSplitWmmaKernel<32, true>), dim3(Wh / 32, Wr), dim3(512), 0, stream, d_q,
                       d_win, Wwin, b, d_sink, d_idx, Wr, Wh, Wd, Wtk, sc, 1, o, static_cast<const int*>(nullptr));
  });
  run("RunSplitAttention", [&](Dsv41KvBank b, Dsv41KvBank, float* o) {
    gpu_detail::RunSplitAttention(d_q, d_win, Wwin, b, d_sink, d_idx, Wr, Wh, Wtk, sc, work, o, stream);
  });
  if (!native) {
    // Exercise the model dispatch for a strip of a longer prefill. BF16 bypasses staging, so only
    // the flat bank can take the expanded kernel, which reads directly through bank.data.
    run("BF16 model prefill", [&](Dsv41KvBank b, Dsv41KvBank, float* o) {
      const auto bank = gpu_detail::StagePrefillKeys(b, Wcomp, work, size_t(Wcomp) * Wd / 2, stream);
      const bool expanded = gpu_detail::UseExpandedPrefillKeys(bank);
      CHECK(expanded == !b.pg.Paged());
      if (expanded && !bank.data) return;  // Fail the test without faulting the GPU.
      auto launch = [&]<bool Expanded>() {
        hipLaunchKernelGGL((Dsv41SparseAttnSplitWmmaKernel<32, true, Expanded>), dim3(Wh / 32, Wr), dim3(512), 0,
                           stream, d_q, d_win, Wwin, bank, d_sink, d_idx, Wr, Wh, Wd, Wtk, sc, 1, o,
                           static_cast<const int*>(nullptr));
      };
      if (expanded) launch.template operator()<true>();
      else launch.template operator()<false>();
    });
  } else {
    // Pre-expansion reads the paged rows once into flat BF16 scratch.
    const size_t words = size_t(Wcomp) * Wd / 2;
    auto* st_flat = reinterpret_cast<float*>(arena.AllocBytes(words * sizeof(float)));
    auto* st_paged = reinterpret_cast<float*>(arena.AllocBytes(words * sizeof(float)));
    const auto sf = gpu_detail::StagePrefillKeys(banks0.flat, Wcomp, st_flat, words, stream);
    const auto sp = gpu_detail::StagePrefillKeys(banks0.paged, Wcomp, st_paged, words, stream);
    CHECK(!sf.native && !sp.native);
    Same(st_flat, st_paged, words, "StagePrefillKeys", stream);
    run("wmma32 prefill expanded", [&](Dsv41KvBank b, Dsv41KvBank, float* o) {
      const auto staged = b.pg.Paged() ? sp : sf;
      hipLaunchKernelGGL((Dsv41SparseAttnSplitWmmaKernel<32, true, true>), dim3(Wh / 32, Wr), dim3(512), 0, stream,
                         d_q, d_win, Wwin, staged, d_sink, d_idx, Wr, Wh, Wd, Wtk, sc, 1, o,
                         static_cast<const int*>(nullptr));
    });
  }

  // Cross-slot batch: rows 0..2 read slot 0, rows 3..5 read slot 1 with its own window and bank.
  auto args_for = [&](Dsv41KvBank b0, Dsv41KvBank b1) {
    Dsv41BatchedAttnArgs a = {};
    const Dsv41KvBank banks[2] = {b0, b1};
    for (int s = 0; s < 2; ++s) {
      a.comp_data[s] = banks[s].data;
      a.comp_pg[s] = banks[s].pg;
      a.win_bank_off[s] = s * Wwin;
      a.win_bank_len[s] = Wwin;
      a.win_k[s] = Wwin;
      a.comp_k[s] = Wcomp;
      a.start_pos[s] = 4096;
      a.row_off[s] = s * 3;
      a.win_mode[s] = 0;
    }
    for (int r = 0; r < Wr; ++r) a.row_slot[r] = static_cast<uint8_t>(r / 3);
    return a;
  };
  run("batched wmma16", [&](Dsv41KvBank b0, Dsv41KvBank b1, float* o) {
    hipLaunchKernelGGL(Dsv41BatchedSparseAttnSplitWmmaKernel<16>, dim3(Wh / 16, Wr), dim3(256), 0, stream, d_q,
                       d_win, args_for(b0, b1), native, d_sink, d_idx, Wtk, Wr, Wh, Wd, sc, 1, o);
  });
  run("batched wmma32", [&](Dsv41KvBank b0, Dsv41KvBank b1, float* o) {
    hipLaunchKernelGGL(Dsv41BatchedSparseAttnSplitWmmaKernel<32>, dim3(Wh / 32, Wr), dim3(512), 0, stream, d_q,
                       d_win, args_for(b0, b1), native, d_sink, d_idx, Wtk, Wr, Wh, Wd, sc, 1, o);
  });
  run("RunBatchedSplitAttention", [&](Dsv41KvBank b0, Dsv41KvBank b1, float* o) {
    gpu_detail::RunBatchedSplitAttention(d_q, d_win, args_for(b0, b1), native, d_sink, d_idx, Wr, Wh, Wtk, sc, work,
                                         o, stream);
  });
}

void TestIndexer(bool native, int rows_shift, hipStream_t stream) {
  constexpr int rows = 8, heads = 32, width = 128, keys = 1031;
  const uint32_t seed = 9000u + 10u * rows_shift + (native ? 1u : 0u);
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> value(-127, 127);
  // Values on power-of-two grids, so the byte and IU4 dot products run, plus one query row and one key that
  // must take the FP32 fallback.
  std::vector<float> query(rows * heads * width), weights(rows * heads), cache(keys * width);
  std::vector<uint8_t> mask(rows * keys);
  for (auto& x : query) x = std::ldexp(float(value(rng)), -6);
  for (auto& w : weights) w = float(value(rng)) * 0.001f;
  for (auto& x : cache) x = float(value(rng)) * 0.03125f;
  for (auto& bit : mask) bit = (rng() % 4) != 0;
  query[3 * heads * width] = 0.001f;
  std::fill_n(cache.end() - width, 32, 0x1p-24f);
  Dsv41DeviceArena arena(32u << 20);
  const auto banks = MakeBanks(arena, cache, width, true, native, rows_shift, seed + 1, stream);
  const float* d_q = arena.UploadVector(query);
  const float* d_w = arena.UploadVector(weights);
  const int* d_lens = arena.UploadVector(std::vector<int>{0, 1, 17, 64, 65, 1024, keys, keys});
  const uint8_t* d_mask = arena.UploadVector(mask);
  const size_t out_n = size_t(rows) * keys;
  auto* o_flat = reinterpret_cast<float*>(arena.AllocBytes(out_n * sizeof(float)));
  auto* o_paged = reinterpret_cast<float*>(arena.AllocBytes(out_n * sizeof(float)));
  const size_t scratch_n = std::max(gpu_detail::ByteIndexFloats(rows, keys), Iu4IndexFloats(rows, keys));
  auto* scratch = reinterpret_cast<float*>(arena.AllocBytes(scratch_n * sizeof(float)));
  const float scale = 1.0f / std::sqrt(float(width)) / std::sqrt(float(heads));
  for (const bool masked : {false, true}) {
    const uint8_t* m = masked ? d_mask : nullptr;
    auto run = [&](const char* what, auto&& launch) {
      HIP_OK(hipMemsetAsync(o_flat, 0xff, out_n * sizeof(float), stream));
      HIP_OK(hipMemsetAsync(o_paged, 0x7f, out_n * sizeof(float), stream));
      launch(banks.flat, o_flat);
      launch(banks.paged, o_paged);
      HIP_OK(hipGetLastError());
      Same(o_flat, o_paged, out_n, what, stream);
    };
    run("tiled index", [&](Dsv41KvBank b, float* o) {
      hipLaunchKernelGGL(Dsv41TiledIndexKernel, dim3((keys + 7) / 8, rows), dim3(256), 0, stream, d_q, d_w, b,
                         d_lens, m, keys, scale, o, static_cast<const int*>(nullptr), 0, 0);
    });
    run("RunByteIndex", [&](Dsv41KvBank b, float* o) {
      gpu_detail::RunByteIndex(d_q, d_w, b, d_lens, m, rows, keys, scale, scratch, o, stream);
    });
    run("RunIu4Index", [&](Dsv41KvBank b, float* o) {
      RunIu4Index(d_q, d_w, b, d_lens, m, rows, keys, scale, scratch, o, stream);
    });
    // Negative control: a wrong page table must change the scores, so the parity checks above are not vacuous.
    hipLaunchKernelGGL(Dsv41TiledIndexKernel, dim3((keys + 7) / 8, rows), dim3(256), 0, stream, d_q, d_w,
                       banks.flat, d_lens, m, keys, scale, o_flat, static_cast<const int*>(nullptr), 0, 0);
    hipLaunchKernelGGL(Dsv41TiledIndexKernel, dim3((keys + 7) / 8, rows), dim3(256), 0, stream, d_q, d_w,
                       banks.swapped, d_lens, m, keys, scale, o_paged, static_cast<const int*>(nullptr), 0, 0);
    CHECK(Download(o_flat, out_n, stream) != Download(o_paged, out_n, stream));
  }
}

}  // namespace

int main() {
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));
  for (const bool native : {true, false}) {
    for (const int rows_shift : {5, 6}) {
      const int before = g_failures;
      TestAttention(native, rows_shift, stream);
      TestIndexer(native, rows_shift, stream);
      std::printf("  [%s] native=%d rows_per_page=%d\n", g_failures == before ? "OK" : "FAIL", native ? 1 : 0,
                  1 << rows_shift);
    }
  }
  HIP_OK(hipStreamDestroy(stream));
  if (g_failures) {
    std::printf("test_deepseekv41_paged_kernels_gpu: %d failures\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_paged_kernels_gpu: all suites passed, %ld outputs bit-identical\n", g_compared);
  return 0;
}
