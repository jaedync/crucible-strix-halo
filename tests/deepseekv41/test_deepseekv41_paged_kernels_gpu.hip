// gfx1151 paged-vs-flat bit parity for the DeepSeek-V4.1 Flash attention and indexer kernels.
// The synthetic model test (test_deepseekv41_unified_kv_gpu) uses head_dim 128, so it does not reach the
// HD = 512 Flash kernels. This test writes the same random rows into a flat bank and into scattered pool
// pages across three segments that hold stale bytes, then runs every kernel that reads compressed or indexer
// rows on both banks. The outputs must match bit for bit (memcmp):
//   attention (head_dim 512, 32 heads): scalar split, WMMA<16>, WMMA<32>, WMMA<32, prefill>, RunSplitAttention,
//   StagePrefillKeys + WMMA<32, prefill, expanded>, batched WMMA<16|32> and RunBatchedSplitAttention;
//   indexer (index_head_dim 128, 32 heads): Dsv41TiledIndexReuseKernel, RunByteIndex and RunIu4Index, with and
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

// Map just the live tail at long logical positions. Masked prefix pages share an unused placeholder.
constexpr int kTailPages = 8;
Dsv41KvBank LongTail(Dsv41DeviceArena& arena, Dsv41KvBank bank, int tokens, hipStream_t stream) {
  const auto tail = Download(bank.pg.page_ids, kTailPages, stream);
  std::vector<int32_t> ids(tokens / 64, tail.front());
  std::copy(tail.begin(), tail.end(), ids.end() - kTailPages);
  bank.pg.page_ids = arena.UploadVector(ids);
  return bank;
}

void CheckLongSplit(Dsv41DeviceArena& arena, const BankPair& banks, const float* q, hipStream_t stream) {
  constexpr int keys = 32, heads = 16, width = 512;
  const int shift = banks.paged.pg.rows_shift;
  std::vector<int> idx(keys);
  for (int i = 0; i < keys; ++i) idx[i] = ((i % kTailPages + 1) << shift) - 1 - i / kTailPages;
  auto score = [&](Dsv41KvBank bank, int offset) {
    auto shifted = idx;
    for (int& key : shifted) key += offset;
    auto* scores = reinterpret_cast<float*>(arena.AllocBytes(heads * keys * sizeof(float)));
    auto* values = reinterpret_cast<uint16_t*>(arena.AllocBytes(width * keys * sizeof(uint16_t)));
    hipLaunchKernelGGL(Dsv41SplitScoreKernel, dim3(1), dim3(256), 0, stream, q, nullptr, 0, bank,
                       arena.UploadVector(shifted), heads, keys, 0.125f, scores, values, nullptr);
    HIP_OK(hipGetLastError());
    return scores;
  };
  const auto* ref = score(banks.flat, 0);
  for (int tokens : {30720, 122880, 262144}) {
    const auto bank = LongTail(arena, banks.paged, tokens, stream);
    const auto* got = score(bank, (tokens / 64 - kTailPages) << shift);
    Same(ref, got, heads * keys, "long split scores", stream);
  }
}

void CheckLongIndex(Dsv41DeviceArena& arena, const BankPair& banks, const float* q, const float* w,
                    hipStream_t stream) {
  const int shift = banks.paged.pg.rows_shift;
  const int tail = kTailPages << shift;
  auto score = [&](Dsv41KvBank bank, int cols) {
    std::vector<uint8_t> mask(cols, 0);
    std::fill(mask.end() - tail, mask.end(), 1);
    auto* scores = reinterpret_cast<float*>(arena.AllocBytes(cols * sizeof(float)));
    const auto* len = arena.UploadVector(std::vector<int>{cols - 3});
    const auto* candidates = arena.UploadVector(mask);
    hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3(1, ClampGridDimY(cols / 8)), dim3(256), 0, stream, q, w,
                       bank, len, candidates, 1, cols, 0.125f, scores, 0, 0);
    HIP_OK(hipGetLastError());
    return scores + (cols - tail);
  };
  const auto* ref = score(banks.flat, tail);
  for (int tokens : {30720, 122880, 262144}) {
    const auto bank = LongTail(arena, banks.paged, tokens, stream);
    Same(ref, score(bank, (tokens / 64) << shift), tail, "long tiled scores", stream);
  }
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
  CheckLongSplit(arena, banks0, d_q, stream);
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
    // The expanded kernel requires a contiguous bank. With insufficient scratch the paged path must survive.
    const size_t words = size_t(Wcomp) * Wd / 2;
    CHECK(!gpu_detail::UseExpandedPrefillKeys(
        gpu_detail::StagePrefillKeys(banks0.paged, Wcomp, work, words - 1, stream)));
    CHECK(!gpu_detail::UseExpandedPrefillKeys(Dsv41KvBank(nullptr, false)));
    run("BF16 model prefill", [&](Dsv41KvBank b, Dsv41KvBank, float* o) {
      const auto bank = gpu_detail::StagePrefillKeys(b, Wcomp, work, words, stream);
      const bool expanded = gpu_detail::UseExpandedPrefillKeys(bank);
      CHECK(expanded && bank.data == (b.pg.Paged() ? reinterpret_cast<const uint8_t*>(work) : b.data));
      if (b.pg.Paged()) Same(reinterpret_cast<const float*>(banks0.flat.data), work, words, "BF16 gather", stream);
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
  // Separate the extreme query and key dimensions to keep every exact product finite.
  query[7 * heads * width + 1] = 1e20f;
  cache[35 * width + 5] = 1e20f;
  std::fill_n(cache.end() - width, 32, 0x1p-24f);
  Dsv41DeviceArena arena(32u << 20);
  const auto banks = MakeBanks(arena, cache, width, true, native, rows_shift, seed + 1, stream);
  const float* d_q = arena.UploadVector(query);
  const float* d_w = arena.UploadVector(weights);
  CheckLongIndex(arena, banks, d_q, d_w, stream);
  const int* d_lens = arena.UploadVector(std::vector<int>{0, 1, 17, 64, 65, 1024, keys, keys});
  const uint8_t* d_mask = arena.UploadVector(mask);
  const size_t out_n = size_t(rows) * keys;
  auto* o_flat = reinterpret_cast<float*>(arena.AllocBytes(out_n * sizeof(float)));
  auto* o_paged = reinterpret_cast<float*>(arena.AllocBytes(out_n * sizeof(float)));
  const size_t scratch_n = std::max(gpu_detail::ByteIndexFloats(rows, keys), Iu4IndexFloats(rows, keys));
  auto* scratch = reinterpret_cast<float*>(arena.AllocBytes(scratch_n * sizeof(float)));
  const float scale = 1.0f / std::sqrt(float(width)) / std::sqrt(float(heads));
  // A rejected tile must not access the absent query or key bank. Include a partial causal tail,
  // a padded stride and a successful packed tile that the fallback must leave untouched.
  const auto* rejected = arena.UploadVector(std::vector<uint8_t>(64, 0));
  const auto* limits = arena.UploadVector(std::vector<int>{19, 17});
  const auto* flags = arena.UploadVector(std::vector<int>{1, 0, 1, 0, 1});
  HIP_OK(hipMemsetAsync(o_paged, 0, 48 * sizeof(float), stream));
  hipLaunchKernelGGL(Dsv41TiledIndexFallbackPersistentKernel, dim3(3), dim3(256), 0, stream, nullptr, nullptr,
                     Dsv41KvBank(nullptr, false), limits, rejected, 2, 19, scale, o_paged, flags, 24, 32);
  HIP_OK(hipGetLastError());
  const auto skipped = Download(o_paged, 48, stream);
  for (int i = 0; i < 48; ++i) {
    const bool untouched = i % 24 >= 19 || (i >= 8 && i < 16);
    CHECK(skipped[i] == (untouched ? 0.0f : -INFINITY));
  }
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
      hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3((rows + 7) / 8, (keys + 7) / 8), dim3(256), 0, stream, d_q,
                         d_w, b, d_lens, m, rows, keys, scale, o, 0, 0);
    });
    const auto exact = Download(o_flat, out_n, stream);
    auto check_fallback = [&] {
      const auto got = Download(o_paged, out_n, stream);
      CHECK(std::memcmp(got.data() + 7 * keys, exact.data() + 7 * keys, keys * sizeof(float)) == 0);
      CHECK(std::memcmp(got.data() + 6 * keys + 32, exact.data() + 6 * keys + 32, 8 * sizeof(float)) == 0);
    };
    run("RunByteIndex", [&](Dsv41KvBank b, float* o) {
      gpu_detail::RunByteIndex(d_q, d_w, b, d_lens, m, rows, keys, scale, scratch, o, stream);
    });
    check_fallback();
    run("RunIu4Index", [&](Dsv41KvBank b, float* o) {
      RunIu4Index(d_q, d_w, b, d_lens, m, rows, keys, scale, scratch, o, stream);
    });
    check_fallback();
    // Negative control: a wrong page table must change the scores, so the parity checks above are not vacuous.
    hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3((rows + 7) / 8, (keys + 7) / 8), dim3(256), 0, stream, d_q,
                       d_w, banks.flat, d_lens, m, rows, keys, scale, o_flat, 0, 0);
    hipLaunchKernelGGL(Dsv41TiledIndexReuseKernel, dim3((rows + 7) / 8, (keys + 7) / 8), dim3(256), 0, stream, d_q,
                       d_w, banks.swapped, d_lens, m, rows, keys, scale, o_paged, 0, 0);
    CHECK(Download(o_flat, out_n, stream) != Download(o_paged, out_n, stream));
  }
}

void TestProjectionScratch() {
  Dsv41DeviceLayerWeights dl;
  dl.wq_b.in_dim = 1024;
  dl.wq_b.out_dim = 32768;
  dl.wq_b.exl3_k = 5;
  dl.wo_a_exl3_k = 6;
  dl.wo_a_groups.resize(1);
  dl.d_wo_a_groups = dl.wo_a_groups.data();  // Only the presence of the table matters for dispatch.
  auto reuse = [&](int rows, bool has_xh) {
    return gpu_detail::CanHoistPrefillKeys(dl, kDeepseekV41Flash, rows, 128, has_xh);
  };
  CHECK(reuse(256, true));
  CHECK(!reuse(256, false));
  CHECK(!reuse(129, true));  // The last strip uses EXL3 partials.
  dl.wq_b.exl3_k = -2;
  CHECK(!reuse(129, true));  // Only wo_a needs partials.
  dl.wo_a_exl3_k = 0;
  dl.wo_a_groups[0].exl3_k = -2;
  CHECK(reuse(129, false));
  dl.d_wo_a_groups = nullptr;
  CHECK(!reuse(129, false));
}

}  // namespace

int main() {
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  TestProjectionScratch();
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
