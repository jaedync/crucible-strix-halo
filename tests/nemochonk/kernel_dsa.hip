// hipcc -std=c++20 -O3 --offload-arch=gfx1151 -I. tests/nemochonk/kernel_dsa.hip -o kernel_dsa
#include "../../engine/model/nemochonk/kernels/dsa.h"
#include "../../engine/model/nemochonk/kernels/dsa_decode_fast.h"
#include "kernel_dsa_ref.h"
#include "../../bench/nemochonk_kernels/dsa.h"

#include <bit>
#include <numeric>
#include <random>

namespace nk = crucible::nemochonk::kernels;
using dsa_ref::check;

namespace {

void hip_check(hipError_t status, const char* expr, int line) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "line %d: %s: %s\n", line, expr, hipGetErrorString(status));
    std::exit(1);
  }
}
#define HIP_DSA(expr) hip_check((expr), #expr, __LINE__)

template <class T>
struct Buffer {
  T* data = nullptr;
  size_t count;
  explicit Buffer(size_t n) : count(n) {
    if (n) HIP_DSA(hipMalloc(&data, bytes()));
  }
  explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) {
    if (count) HIP_DSA(hipMemcpy(data, host.data(), bytes(), hipMemcpyHostToDevice));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (data) HIP_DSA(hipFree(data));
  }
  size_t bytes() const { return count * sizeof(T); }
  std::vector<T> read(hipStream_t stream) const {
    HIP_DSA(hipStreamSynchronize(stream));
    std::vector<T> host(count);
    if (count) HIP_DSA(hipMemcpy(host.data(), data, bytes(), hipMemcpyDeviceToHost));
    return host;
  }
};

void compare(const char* name, const std::vector<float>& result, const std::vector<float>& expected,
             float tolerance = 1e-5f, bool diagnostic = false) {
  check(result.size() == expected.size(), "comparison shape");
  const auto ordered = [](float f) {
    const unsigned bits = std::bit_cast<unsigned>(f);
    return bits >> 31 ? 0x80000000u - (bits & 0x7fffffffu) : 0x80000000u + bits;
  };
  float peak = 0;
  size_t exact = 0, index = 0;
  unsigned max_ulp = 0, peak_ulp = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const float a = result[i], b = expected[i];
    exact += std::bit_cast<unsigned>(a) == std::bit_cast<unsigned>(b);
    if (a == b) continue;
    check(std::isfinite(a) && std::isfinite(b), "nonfinite mismatch");
    const float delta = std::abs(a - b);
    const unsigned ulp = std::max(ordered(a), ordered(b)) - std::min(ordered(a), ordered(b));
    if (delta > peak) {
      index = i;
      peak = delta;
      peak_ulp = ulp;
    }
    max_ulp = std::max(max_ulp, ulp);
  }
  std::printf("%s n=%zu bit_equal=%zu max_abs=%.9g at=%zu ulp_at_max_abs=%u max_ulp=%u status=%s\n",
              name, result.size(), exact, peak, index, peak_ulp, max_ulp, peak <= tolerance ? "pass" : "miss");
  if (peak > tolerance && !diagnostic) {
    std::fprintf(stderr, "%s at %zu: got %.9g, expected %.9g, error %.9g\n", name, index, result[index],
                 expected[index], peak);
    std::exit(1);
  }
}

template <class T>
void compare_bytes(const Buffer<T>& actual, const std::vector<uint8_t>& expected, hipStream_t stream) {
  check(expected.size() == actual.bytes(), "cache wire size");
  const auto host = actual.read(stream);
  const auto* bytes = reinterpret_cast<const uint8_t*>(host.data());
  for (size_t i = 0; i < expected.size(); ++i) {
    if (bytes[i] != expected[i]) {
      std::fprintf(stderr, "cache mismatch at %zu: got %02x, expected %02x\n", i, bytes[i], expected[i]);
      std::exit(1);
    }
  }
}

void fill(std::vector<float>& values, std::mt19937& rng) {
  for (float& v : values) v = (int(rng() % 257) - 128) / 64.0f;
}

void select_test(int n, int k, hipStream_t stream) {
  nk::DsaBatch batch{5, n, std::max(-1, n - 5)};
  std::vector<float> scores(size_t(n) * 5);
  std::mt19937 rng(177);
  for (int p = 0; p < n; ++p) {
    scores[p] = (int(rng() % 23) - 11) / 4.0f;
    scores[n + p] = (p & 1) ? -0.0f : 0.0f;
    scores[2 * n + p] = p % 9 ? -float(p) : dsa_ref::inf;
    scores[3 * n + p] = p % 3 ? -dsa_ref::inf : std::numeric_limits<float>::quiet_NaN();
    scores[4 * n + p] = std::bit_cast<float>(uint32_t(rng()));
  }
  Buffer<float> device_scores(scores);
  Buffer<int> ids(size_t(5) * k);
  HIP_DSA(nk::launch_dsa_select(device_scores.data, ids.data, batch, k, stream));
  const auto got = ids.read(stream);
  for (int r = 0; r < 5; ++r) {
    auto ref = dsa_ref::select(n ? scores.data() + n * r : nullptr, batch.visible(r), k);
    check(std::equal(ref.begin(), ref.end(), got.begin() + k * r), "radix selection / cache order");
  }
  HIP_DSA(nk::launch_dsa_select(device_scores.data, ids.data, batch, k, stream));
  check(got == ids.read(stream), "deterministic selection");

  // Multi-workgroup exact selection parity across all adversarial score patterns.
  if (n >= nk::dsa_detail::kMwgMinContext) {
    const size_t mwg_bytes = nk::dsa_detail::dsa_mwg_select_bytes(batch.queries, n, k);
    Buffer<uint8_t> mwg_scratch(mwg_bytes);
    HIP_DSA(hipMemsetAsync(mwg_scratch.data, 0xcd, mwg_bytes, stream));
    HIP_DSA(hipMemsetAsync(ids.data, 0xab, ids.bytes(), stream));
    HIP_DSA(nk::launch_dsa_select_fast(device_scores.data, ids.data, batch, batch.queries, k,
                                       mwg_scratch.data, mwg_bytes, stream));
    check(got == ids.read(stream), "multi-workgroup exact selection parity");
  }
}

void select_mwg_edge_test(hipStream_t stream) {
  constexpr int k = nk::kDsaTopK;
  // Cover queries=1, 4, 8 at long context with monotonic, all-equal, late-tie, and mixed visible lengths.
  for (int q : {1, 4, 8}) {
    const int n = (q == 1) ? 262144 : 65551;
    std::vector<float> scores(size_t(q) * n);
    std::mt19937 rng(262 + q);
    for (int r = 0; r < q; ++r) {
      float* row = scores.data() + size_t(r) * n;
      for (int p = 0; p < n; ++p) {
        if (r == 0) row[p] = float(p) * 0.25f;                                   // strictly increasing
        else if (r == 1) row[p] = float(n - p) * 0.25f;                          // strictly decreasing
        else if (r == 2) row[p] = (p % 17 == 0) ? 3.5f : 1.25f;                  // massive ties spanning blocks
        else if (r == 3) row[p] = (p == n - 1 || p == 5) ? 9.0f : -dsa_ref::inf; // < k finite scores
        else if (r == 4) row[p] = (p & 1) ? -0.0f : 0.0f;                        // all equal +/-0.0
        else if (r == 5) row[p] = (p % 3 == 0) ? 7.0f : (int(rng() % 5) - 2);    // tie cutoff mid-block
        else if (r == 6) row[p] = std::numeric_limits<float>::quiet_NaN();       // all NaN
        else row[p] = std::bit_cast<float>(uint32_t(rng()));                     // random bit patterns
      }
    }
    const nk::DsaBatch batch{q, n, n - q};
    Buffer<float> d_scores(scores);
    Buffer<int> ref_ids(size_t(q) * k), mwg_ids(size_t(q) * k);
    const size_t mwg_bytes = nk::dsa_detail::dsa_mwg_select_bytes(q, n, k);
    Buffer<uint8_t> mwg_scratch(mwg_bytes);
    HIP_DSA(nk::launch_dsa_select(d_scores.data, ref_ids.data, batch, k, stream));
    HIP_DSA(hipMemsetAsync(mwg_scratch.data, 0xef, mwg_bytes, stream));
    HIP_DSA(nk::launch_dsa_select_fast(d_scores.data, mwg_ids.data, batch, q, k,
                                       mwg_scratch.data, mwg_bytes, stream));
    check(ref_ids.read(stream) == mwg_ids.read(stream), "mwg edge-case exact parity");
  }
  // Mixed visible length: row 0 has visible == k (2048), row 1 has visible == k + 1 (2049) across n = 65551.
  const int n = 65551;
  std::vector<float> scores(size_t(2) * n);
  for (int p = 0; p < n; ++p) {
    scores[p] = (p % 3) ? float(p) : -dsa_ref::inf;
    scores[n + p] = float((p * 37) % 1024) - 512.0f;
  }
  const nk::DsaBatch mixed{2, n, 2047};
  Buffer<float> d_scores(scores);
  Buffer<int> ref_ids(size_t(2) * k), mwg_ids(size_t(2) * k);
  const size_t mwg_bytes = nk::dsa_detail::dsa_mwg_select_bytes(2, n, k);
  Buffer<uint8_t> mwg_scratch(mwg_bytes);
  HIP_DSA(nk::launch_dsa_select(d_scores.data, ref_ids.data, mixed, k, stream));
  HIP_DSA(nk::launch_dsa_select_fast(d_scores.data, mwg_ids.data, mixed, 2, k,
                                     mwg_scratch.data, mwg_bytes, stream));
  check(ref_ids.read(stream) == mwg_ids.read(stream), "mwg mixed visible parity");
}

void select_window_merge_stress_test(hipStream_t stream) {
  // Directly exercise every select_window_merge path: fast skip, Subcase A (<= k),
  // Subcase B LDS (<= 2048), Subcase B fallback (> 2048), ping-pong buf=1 copy, causal masking,
  // Wave-7-only LDS handoff (H1), and Subcase A last_window dst_buf=1 with new_count < k (H2).
  constexpr int k = nk::kDsaTopK, win = 4096, n = 20500, q = 9;
  std::vector<float> full_scores(size_t(q) * n);
  std::mt19937 rng(26299);
  for (int p = 0; p < n; ++p) {
    full_scores[0 * n + p] = (p & 1) ? -0.0f : 0.0f;                           // fast skip on all later windows
    full_scores[1 * n + p] = (p % 17 == 0) ? float(p) : -dsa_ref::inf;         // Subcase A (< k finite total)
    full_scores[2 * n + p] = (p % 23 == 0) ? float(p) : 0.5f;                  // Subcase B LDS (<= 2048 qualifying)
    full_scores[3 * n + p] = float(p) * 0.125f;                                // Subcase B fallback (> 2048 qualifying)
    full_scores[4 * n + p] = (p < 6000) ? float(p) : -float(p);                // ping-pong buf=1 then skip to last window
    full_scores[5 * n + p] = std::numeric_limits<float>::quiet_NaN();          // all NaN
    full_scores[6 * n + p] = (int(rng() % 19) - 9) / 2.0f;                     // quantized ties across windows
    full_scores[7 * n + p] = (p == 255 || p == 4096 + 255) ? 5.0f : -dsa_ref::inf; // H1: Wave-7-only qualifying entries
    // H2: < k finite scores with old_count % 256 != 0 landing in Subcase A on last_window W5 [20480, 20500) with dst_buf == 1.
    full_scores[8 * n + p] = ((p < 100) || (p >= 20480 && p < 20495)) ? float(p) : -dsa_ref::inf;
  }
  // Queries 0..6 hit mid-window causal mask; queries 7..8 see all windows through last_window.
  std::vector<int> ref(size_t(q) * k);
  for (int r = 0; r < q; ++r) {
    const int vis = r < 7 ? (12300 + r + 1) : n;
    const auto rvec = dsa_ref::select(full_scores.data() + size_t(r) * n, vis, k);
    std::copy(rvec.begin(), rvec.end(), ref.begin() + size_t(r) * k);
  }
  // Test queries 0..6 with causal mask 12300 and queries 7..8 with full visibility n.
  for (int group : {0, 1}) {
    const int g0 = group == 0 ? 0 : 7;
    const int gq = group == 0 ? 7 : 2;
    const nk::DsaBatch batch{gq, n, group == 0 ? 12300 : (n - 1)};
    const size_t scratch_bytes = nk::dsa_detail::dsa_stream_select_bytes(gq, k, win);
    Buffer<uint8_t> d_scratch(scratch_bytes);
    HIP_DSA(hipMemsetAsync(d_scratch.data, 0xaa, scratch_bytes, stream));
    auto* win_scores = reinterpret_cast<float*>(d_scratch.data);
    auto* kept_keys = reinterpret_cast<uint32_t*>(win_scores + size_t(gq) * win);
    auto* kept_ids = reinterpret_cast<int*>(kept_keys + 2 * size_t(gq) * k);
    auto* meta = reinterpret_cast<nk::dsa_detail::StreamSelectMeta*>(kept_ids + 2 * size_t(gq) * k);

    std::vector<float> h_win(size_t(gq) * win);
    for (int start = 0; start < n; start += win) {
      const int end = std::min(start + win, n);
      const bool last = (end >= n);
      std::fill(h_win.begin(), h_win.end(), -dsa_ref::inf);
      for (int r = 0; r < gq; ++r) {
        for (int p = start; p < end; ++p) {
          h_win[size_t(r) * win + (p - start)] =
              p < batch.visible(r) ? full_scores[size_t(g0 + r) * n + p] : -dsa_ref::inf;
        }
      }
      HIP_DSA(hipMemcpyAsync(win_scores, h_win.data(), h_win.size() * sizeof(float), hipMemcpyHostToDevice, stream));
      nk::dsa_detail::select_window_merge<<<gq, 256, 0, stream>>>(
          win_scores, win, start, end, last, batch, k, kept_keys, kept_ids, meta);
      HIP_DSA(hipGetLastError());
    }
    HIP_DSA(hipStreamSynchronize(stream));
    std::vector<int> got(size_t(gq) * k);
    HIP_DSA(hipMemcpy(got.data(), kept_ids, got.size() * sizeof(int), hipMemcpyDeviceToHost));
    check(std::equal(got.begin(), got.end(), ref.begin() + size_t(g0) * k),
          "select_window_merge stress parity");
  }
}

// Verify all 254 finite E4M3FN bytes convert bit-exact to normal FP16 via unpack_e4m3_16.
__global__ void CheckE4m3F16(uint16_t* out) {
  const int tid = threadIdx.x;
  if (tid >= 16) return;
  nk::dsa_detail::DsaU32x4 raw;
  for (int d = 0; d < 4; ++d) {
    const unsigned b = unsigned(tid * 16 + d * 4);
    raw[d] = b | ((b + 1) << 8) | ((b + 2) << 16) | ((b + 3) << 24);
  }
  const nk::dsa_detail::F16x16 unpacked = nk::dsa_detail::unpack_e4m3_16(raw);
  uint16_t bits[16];
  __builtin_memcpy(bits, &unpacked, sizeof(bits));
  for (int i = 0; i < 16; ++i) out[tid * 16 + i] = bits[i];
}

void e4m3_f16_exact_test(hipStream_t stream) {
  Buffer<uint16_t> out(256);
  CheckE4m3F16<<<1, 32, 0, stream>>>(out.data);
  HIP_DSA(hipGetLastError());
  const auto got = out.read(stream);
  int exact = 0;
  for (int b = 0; b < 256; ++b) {
    if ((b & 0x7f) == 0x7f) continue;  // NaN codes
    const float ref = dsa_ref::fp8(uint8_t(b));
    const float val = float(std::bit_cast<_Float16>(got[b]));
    check(val == ref, "E4M3FN -> FP16 exact bit conversion");
    // Every non-zero finite E4M3FN value must be a normal FP16 (exponent != 0).
    if (ref != 0.0f) check((got[b] & 0x7c00u) != 0u, "E4M3FN -> normal FP16 (no denormal)");
    ++exact;
  }
  check(exact == 254, "all 254 finite E4M3FN codes checked");
}

void panel_index_f16_test(hipStream_t stream, bool bench) {
  constexpr int n = 262144, rows = 37;
  constexpr int pages_total = (n + 63) / 64;
  std::vector<nk::DsaIndexPage> pages(pages_total + 16);
  std::vector<nk::DsaIndexQuery> query(rows);
  std::mt19937 rng(1456);
  const auto code = [&] { return uint8_t((rng() & 128u) | (rng() % 121)); };
  const float scales[] = {0.0f, 0x1p-126f, 0x1p-8f, 0.25f, 1.0f, 8.0f};
  for (auto& page : pages) {
    for (auto& row : page.k) for (auto& value : row) value = code();
    for (auto& scale : page.scale) scale = scales[rng() % 6];
  }
  for (auto& q : query) {
    for (auto& head : q.q) for (auto& value : head) value = code();
    for (auto& weight : q.weight) weight = (int(rng() % 65536) - 32768) * 1.231e-7f;
  }
  Buffer<nk::DsaIndexQuery> dq(query);
  Buffer<nk::DsaIndexPage> dp(pages);
  std::vector<nk::DsaIndexPage*> h_segs(nk::kDsaSegmentTableSlots, nullptr);
  for (int i = 0; i < pages_total; i += 1024) h_segs[i >> 10] = dp.data + i;
  h_segs[256] = dp.data + pages_total;
  Buffer<nk::DsaIndexPage*> d_segs(h_segs);
  std::vector<int32_t> seg_pids(pages_total);
  std::iota(seg_pids.begin(), seg_pids.end(), 0);
  std::shuffle(seg_pids.begin(), seg_pids.end(), rng);
  seg_pids[0] = (256 << nk::kDsaSegShift) | 1;
  seg_pids[512] = (256 << nk::kDsaSegShift) | 7;
  Buffer<int32_t> d_seg_pids(seg_pids);

  const size_t f16_win_panels = nk::dsa_panel_scratch_panels(n, rows, nk::dsa_detail::kStreamWindowF16);
  Buffer<nk::dsa_detail::IndexPanelF16> panels(f16_win_panels);
  Buffer<nk::dsa_detail::IndexPanelF16> retained(nk::dsa_detail::kRetainedKeysF16 / 16);
  Buffer<float> scores_ref(size_t(n) * rows), scores_f16(size_t(n) * rows);

  // Compare FP16 WMMA scores against exact Karatsuba/scalar scores across flat and segmented layouts.
  for (const auto& tc : {std::tuple{16384, 37, 16347, 0, false},
                         std::tuple{65551, 37, 65514, nk::dsa_detail::kStreamWindowF16, true},
                         std::tuple{262144, 19, 262125, nk::dsa_detail::kStreamWindowF16, true}}) {
    const auto [ctx, qn, first, win, paged] = tc;
    const nk::DsaBatch batch{qn, ctx, first, paged ? d_seg_pids.data : nullptr, nullptr,
                             paged ? d_segs.data : nullptr};
    const nk::DsaIndexPage* pg_arg = paged ? nullptr : dp.data;
    HIP_DSA((nk::launch_dsa_index_scores<6, false>(dq.data, pg_arg, scores_ref.data, batch, stream)));
    HIP_DSA(nk::launch_dsa_panel_scores_f16(dq.data, pg_arg, scores_f16.data, batch, panels.data, true, stream,
                                            win, paged ? retained.data : nullptr));
    const auto ref = scores_ref.read(stream);
    const auto got = scores_f16.read(stream);
    float max_rel_peak = 0.0f, max_abs = 0.0f, worst_ref = 0.0f, worst_got = 0.0f;
    for (int r = 0; r < qn; ++r) {
      float peak = 1e-6f;
      for (int p = 0; p < ctx; ++p) {
        const float rv = ref[size_t(r) * ctx + p];
        if (rv != -dsa_ref::inf) peak = std::max(peak, std::abs(rv));
      }
      for (int p = 0; p < ctx; ++p) {
        const size_t i = size_t(r) * ctx + p;
        if (ref[i] == -dsa_ref::inf) {
          check(got[i] == -dsa_ref::inf, "F16 index causal mask");
          continue;
        }
        const float err = std::abs(got[i] - ref[i]);
        const float rel = err / peak;
        if (rel > max_rel_peak) {
          max_rel_peak = rel;
          worst_ref = ref[i];
          worst_got = got[i];
        }
        max_abs = std::max(max_abs, err);
      }
    }
    std::printf("F16 index ctx=%d q=%d paged=%d max_rel_peak=%.3e max_abs=%.3e (ref=%.6g got=%.6g)\n",
                ctx, qn, int(paged), max_rel_peak, max_abs, worst_ref, worst_got);
    check(max_rel_peak < 1e-5f, "F16 WMMA index score accuracy");

    // Multi-batch streaming selection with retained F16 windows must match full-score select_ids.
    const int swin = win ? win : nk::dsa_detail::kStreamWindowF16;
    const size_t sbytes = nk::dsa_detail::dsa_stream_select_bytes(qn, nk::kDsaTopK, swin);
    Buffer<uint8_t> sbuf(sbytes);
    Buffer<int> ids_from_f16(size_t(qn) * nk::kDsaTopK);
    HIP_DSA(nk::launch_dsa_select(scores_f16.data, ids_from_f16.data, batch, nk::kDsaTopK, stream));
    const auto expected_ids = ids_from_f16.read(stream);
    HIP_DSA(hipMemsetAsync(retained.data, 0x77, retained.bytes(), stream));
    std::vector<int> streamed_ids(size_t(qn) * nk::kDsaTopK);
    for (int r : {0, 8}) {
      auto sub = batch;
      sub.first += r;
      sub.queries = r ? qn - r : 8;
      int* ptr = nullptr;
      HIP_DSA(nk::launch_dsa_panel_select_f16(dq.data + r, pg_arg, sub, nk::kDsaTopK, panels.data, !r,
                                              sbuf.data, sbytes, &ptr, stream, swin, retained.data));
      HIP_DSA(hipStreamSynchronize(stream));
      HIP_DSA(hipMemcpy(streamed_ids.data() + size_t(r) * nk::kDsaTopK, ptr,
                        size_t(sub.queries) * nk::kDsaTopK * sizeof(int), hipMemcpyDeviceToHost));
    }
    check(streamed_ids == expected_ids, "F16 streaming retained select parity");
  }

  // Streamed tail past kRetainedKeysF16 (475,136) exercises non-retained tail repacking across calls.
  {
    constexpr int tail_ctx = nk::dsa_detail::kRetainedKeysF16 + 16384;
    constexpr int tail_pages = (tail_ctx + 63) / 64;
    constexpr int tail_q = 12;
    std::vector<int32_t> tail_pids(tail_pages);
    for (int i = 0; i < tail_pages; ++i) tail_pids[i] = seg_pids[i % pages_total];
    Buffer<int32_t> d_tail_pids(tail_pids);
    const nk::DsaBatch tbatch{tail_q, tail_ctx, tail_ctx - tail_q, d_tail_pids.data, nullptr, d_segs.data};
    const int swin = nk::dsa_detail::kStreamWindowF16;
    const size_t sbytes = nk::dsa_detail::dsa_stream_select_bytes(tail_q, nk::kDsaTopK, swin);
    Buffer<uint8_t> sbuf(sbytes);
    Buffer<float> tscores(size_t(tail_ctx) * tail_q);
    Buffer<int> expected_tail(size_t(tail_q) * nk::kDsaTopK);
    HIP_DSA(nk::launch_dsa_panel_scores_f16(dq.data, nullptr, tscores.data, tbatch, panels.data, true, stream,
                                            swin, retained.data));
    HIP_DSA(nk::launch_dsa_select(tscores.data, expected_tail.data, tbatch, nk::kDsaTopK, stream));
    const auto exp_t = expected_tail.read(stream);
    HIP_DSA(hipMemsetAsync(retained.data, 0x55, retained.bytes(), stream));
    std::vector<int> got_t(size_t(tail_q) * nk::kDsaTopK);
    for (int r : {0, 5}) {
      auto sub = tbatch;
      sub.first += r;
      sub.queries = r ? tail_q - r : 5;
      int* ptr = nullptr;
      HIP_DSA(nk::launch_dsa_panel_select_f16(dq.data + r, nullptr, sub, nk::kDsaTopK, panels.data, !r,
                                              sbuf.data, sbytes, &ptr, stream, swin, retained.data));
      HIP_DSA(hipStreamSynchronize(stream));
      HIP_DSA(hipMemcpy(got_t.data() + size_t(r) * nk::kDsaTopK, ptr,
                        size_t(sub.queries) * nk::kDsaTopK * sizeof(int), hipMemcpyDeviceToHost));
    }
    check(got_t == exp_t, "F16 streaming tail past kRetainedKeysF16 parity");
    std::printf("F16 index tail ctx=%d q=%d retained+streamed parity PASS\n", tail_ctx, tail_q);
  }

  if (bench) {
    constexpr int bctx = 131072, bq = 512;
    std::vector<nk::DsaIndexQuery> bqueries(bq);
    for (int i = 0; i < bq; ++i) bqueries[i] = query[i % rows];
    Buffer<nk::DsaIndexQuery> dbq(bqueries);
    Buffer<nk::dsa_detail::IndexPanel> k_panels(nk::dsa_panel_scratch_panels(bctx, bq, nk::dsa_detail::kStreamWindow));
    Buffer<nk::dsa_detail::IndexPanel> k_ret(nk::dsa_detail::kRetainedKeys / 16);
    Buffer<nk::dsa_detail::IndexPanelF16> f_panels(nk::dsa_panel_scratch_panels(bctx, bq, nk::dsa_detail::kStreamWindowF16));
    const size_t sbytes = nk::dsa_detail::dsa_stream_select_bytes(bq, nk::kDsaTopK, nk::dsa_detail::kStreamWindowF16);
    Buffer<uint8_t> sbuf(sbytes);
    const nk::DsaBatch bbatch{bq, bctx, bctx - bq, d_seg_pids.data, nullptr, d_segs.data};
    int* out_ids = nullptr;
    dsa_bench::ColdAbba timing(stream);
    timing.run("index_select 128K q=512 Karatsuba/F16", size_t(bctx) * 132, [&](bool cand) {
      return cand ? nk::launch_dsa_panel_select_f16(dbq.data, nullptr, bbatch, nk::kDsaTopK, f_panels.data, true,
                                                    sbuf.data, sbytes, &out_ids, stream,
                                                    nk::dsa_detail::kStreamWindowF16, retained.data)
                  : nk::launch_dsa_panel_select(dbq.data, nullptr, bbatch, nk::kDsaTopK, k_panels.data, true,
                                                sbuf.data, sbytes, &out_ids, stream,
                                                nk::dsa_detail::kStreamWindow, k_ret.data);
    });
  }
}

void gather_fp8_test(hipStream_t stream, bool bench) {
  constexpr int pages = 4097, k = nk::kDsaTopK;
  std::mt19937 rng(2913);
  std::vector<int32_t> map(pages);
  std::iota(map.begin(), map.end(), 0);
  std::shuffle(map.begin(), map.end(), rng);
  std::vector<nk::DsaKvRow> rows(pages * 64);
  for (auto& row : rows) {
    for (int d = 0; d < 256; ++d) {
      row.k[d] = uint8_t((rng() & 128u) | (rng() % 96));
      row.v[d] = uint8_t((rng() & 128u) | (rng() % 96));
    }
    row.scale[0] = 0.0625f;
    row.scale[1] = 0.125f;
    row.scale[2] = 0.0625f;
    row.scale[3] = 0.25f;
  }
  Buffer<nk::DsaKvRow> kv(rows);
  std::vector<void*> segments(nk::kDsaSegmentTableSlots, nullptr);
  for (int p = 0; p < pages; p += 1024) segments[p >> 10] = kv.data + 64 * p;
  Buffer<void*> segs(segments);
  Buffer<int32_t> pt(map);

  constexpr int qn = 8;
  std::vector<float> hq(qn * 4096);
  fill(hq, rng);
  // Large query magnitude on head 0 to verify q_scale prevents FP16 overflow.
  for (int d = 0; d < 256; ++d) hq[d] *= 512.0f;
  Buffer<float> dq(hq), out_fp8(qn * 4096), out_mqa(qn * 4096);
  Buffer<uint8_t> ws(nk::dsa_workspace_bytes(qn, 2));

  // Normal-scale parity (including short span < 128 and long paged contexts up to 256K).
  for (int ctx : {64, 2048, 32769, 122880, 262144}) {
    const int k_use = std::min(k, ctx);
    std::vector<int> ids(size_t(qn) * k_use);
    for (int r = 0; r < qn; ++r) {
      for (int i = 0; i < k_use; ++i) {
        ids[size_t(r) * k_use + i] = (i < 4 && i < ctx) ? i : int(rng() % ctx);
      }
    }
    Buffer<int> di(ids);
    const nk::DsaBatch batch{qn, ctx, ctx - qn, pt.data, segs.data};
    HIP_DSA((nk::launch_dsa_mqa<true, nk::DsaKvRow>(dq.data, nullptr, di.data, out_mqa.data, nullptr, batch, k_use, 2,
                                                    ws.data, ws.bytes(), stream)));
    HIP_DSA(nk::launch_dsa_gather_fp8(dq.data, nullptr, di.data, out_fp8.data, batch, k_use,
                                      reinterpret_cast<nk::dsa_detail::Partial*>(ws.data), stream));
    const auto ref = out_mqa.read(stream);
    const auto got = out_fp8.read(stream);
    compare("GatherAttentionFp8 vs MQA", got, ref, 2e-3f);
    // Split prompt parity: single-query calls must be bit-identical to batched call.
    Buffer<float> out_split(qn * 4096);
    for (int r = 0; r < qn; ++r) {
      const nk::DsaBatch one{1, ctx, ctx - qn + r, pt.data, segs.data};
      HIP_DSA(nk::launch_dsa_gather_fp8(dq.data + r * 4096, nullptr, di.data + size_t(r) * k_use,
                                        out_split.data + r * 4096, one, k_use,
                                        reinterpret_cast<nk::dsa_detail::Partial*>(ws.data), stream));
    }
    check(got == out_split.read(stream), "GatherAttentionFp8 split parity");
  }

  // Boundary & extreme scale tests: visible==0, k_scale=2^120 with tiny q (2^-120 and 2^-125),
  // v_scale=2^-126 on non-peak key, and v_scale=2^110.
  {
    std::vector<nk::DsaKvRow> erows(64);
    for (auto& r : erows) {
      for (int d = 0; d < 256; ++d) { r.k[d] = 0; r.v[d] = 0; }
      r.scale[0] = r.scale[1] = r.scale[2] = r.scale[3] = 1.0f;
    }
    // Key 0: k_scale=2^120, k[0]=k[1]=240, v_scale=2^-126, v[0]=448 (non-peak weight with key 1).
    erows[0].scale[0] = 0x1p120f;
    erows[0].k[0] = erows[0].k[1] = dsa_ref::encode(240.0f);
    erows[0].scale[2] = 0x1p-126f;
    erows[0].v[0] = dsa_ref::encode(448.0f);
    // Key 1: same logit as key 0 so both get weight 0.5, with v_scale=2^-126, v[1]=224.
    erows[1].scale[0] = 0x1p120f;
    erows[1].k[0] = erows[1].k[1] = dsa_ref::encode(240.0f);
    erows[1].scale[2] = 0x1p-126f;
    erows[1].v[1] = dsa_ref::encode(224.0f);
    // Key 2: huge v_scale=2^110 on channel 2.
    erows[2].scale[0] = 1.0f;
    erows[2].k[2] = dsa_ref::encode(8.0f);
    erows[2].scale[2] = 0x1p110f;
    erows[2].v[2] = dsa_ref::encode(2.0f);

    Buffer<nk::DsaKvRow> ekv(erows);
    std::vector<float> eq(3 * 4096, 0.0f);
    // Query 0: tiny_q = 2^-120 (H1 trace 1: dot = 30.0f, M1 non-peak 2^-126 v_scale).
    eq[0 * 4096 + 0] = 0x1p-120f;
    eq[0 * 4096 + 1] = 0x1p-120f;
    // Query 1: tiny_q = 2^-125 (H1 trace 2: q_scale * 0.0625 would FTZ-flush to 0).
    eq[1 * 4096 + 0] = 0x1p-125f;
    // Query 2: huge v_scale=2^110 active.
    eq[2 * 4096 + 2] = 16.0f;

    Buffer<float> deq(eq), e_fp8(3 * 4096), e_mqa(3 * 4096);
    // Keep q0/q1 on tiny-v_scale keys {0, 1} so M1 (v_scale=2^-126 FTZ) is tested cleanly,
    // and q2 on {2, 0, 1} to test huge v_scale=2^110 alongside tiny v_scale.
    std::vector<int> eids = {0, 1, 0, 0, 1, 0, 2, 0, 1};
    Buffer<int> deids(eids);
    Buffer<uint8_t> ews(nk::dsa_workspace_bytes(3, 2));
    // visible == 0 check (first = -1 -> visible(0) = 0).
    const nk::DsaBatch zero_vis{1, 3, -1};
    HIP_DSA(nk::launch_dsa_gather_fp8(deq.data, ekv.data, deids.data, e_fp8.data, zero_vis, 3,
                                      reinterpret_cast<nk::dsa_detail::Partial*>(ews.data), stream));
    const auto zout = e_fp8.read(stream);
    for (int d = 0; d < 4096; ++d) check(zout[d] == 0.0f, "GatherAttentionFp8 visible==0 output is zero");

    const nk::DsaBatch ebatch{3, 3, 2};
    HIP_DSA((nk::launch_dsa_mqa<true, nk::DsaKvRow>(deq.data, ekv.data, deids.data, e_mqa.data, nullptr, ebatch, 3, 2,
                                                    ews.data, ews.bytes(), stream)));
    HIP_DSA(nk::launch_dsa_gather_fp8(deq.data, ekv.data, deids.data, e_fp8.data, ebatch, 3,
                                      reinterpret_cast<nk::dsa_detail::Partial*>(ews.data), stream));
    const auto eref = e_mqa.read(stream);
    const auto egot = e_fp8.read(stream);
    float max_rel = 0.0f;
    for (int r = 0; r < 3; ++r) {
      for (int h = 0; h < 16; ++h) {
        float hpeak = 0.0f;
        const size_t base_i = size_t(r) * 4096 + size_t(h) * 256;
        for (int d = 0; d < 256; ++d) hpeak = std::max(hpeak, std::abs(eref[base_i + d]));
        for (int d = 0; d < 256; ++d) {
          const size_t i = base_i + d;
          check(std::isfinite(egot[i]) && std::isfinite(eref[i]), "GatherAttentionFp8 extreme scale finite");
          if (hpeak > 0.0f) max_rel = std::max(max_rel, std::abs(egot[i] - eref[i]) / hpeak);
          else check(std::abs(egot[i]) <= 1e-6f, "GatherAttentionFp8 extreme scale zero channel");
        }
      }
    }
    std::printf("GatherAttentionFp8 extreme scales max_rel=%.3e (q0v0=%.3e vs %.3e, q1v0=%.3e vs %.3e, q2v2=%.3e vs %.3e)\n",
                max_rel, egot[0], eref[0], egot[4096], eref[4096], egot[2 * 4096 + 2], eref[2 * 4096 + 2]);
    check(max_rel < 2e-3f && egot[0] > 0.0f && egot[4096] > 0.0f && egot[2 * 4096 + 2] > 0x1p109f,
          "GatherAttentionFp8 extreme scale accuracy");
  }

  if (bench) {
    constexpr int bq = 256, bctx = 131072;
    std::vector<float> bq_host(bq * 4096);
    for (int r = 0; r < bq; ++r) std::copy_n(hq.data() + (r % qn) * 4096, 4096, bq_host.data() + r * 4096);
    std::vector<int> bids(size_t(bq) * k);
    for (int r = 0; r < bq; ++r) {
      for (int i = 0; i < k; ++i) bids[size_t(r) * k + i] = int(rng() % bctx);
    }
    Buffer<float> dbq(bq_host), dout(bq * 4096);
    Buffer<int> dbi(bids);
    Buffer<uint8_t> bws(nk::dsa_workspace_bytes(bq, 2));
    const nk::DsaBatch bbatch{bq, bctx, bctx - bq, pt.data, segs.data};
    dsa_bench::ColdAbba timing(stream);
    timing.run("gather_attn 128K q=256 MQA/GatherFp8", size_t(bq) * k * 528, [&](bool cand) {
      return cand ? nk::launch_dsa_gather_fp8(dbq.data, nullptr, dbi.data, dout.data, bbatch, k,
                                              reinterpret_cast<nk::dsa_detail::Partial*>(bws.data), stream)
                  : nk::launch_dsa_mqa<true, nk::DsaKvRow>(dbq.data, nullptr, dbi.data, dout.data, nullptr, bbatch,
                                                           k, 2, bws.data, bws.bytes(), stream);
    });
  }
}

// Compare every bit with the signed 64-bit index. Include a partial page,
// a partial query tile and a second call that reuses the packed keys.
void panel_index_test(hipStream_t stream, int n, int rows, bool bench) {
  std::vector<nk::DsaIndexPage> pages((n + 63) / 64);
  std::vector<nk::DsaIndexQuery> query(rows);
  std::mt19937 rng(456);
  const auto code = [&] { return uint8_t((rng() & 128u) | (rng() % 127)); };
  for (auto& page : pages) {
    for (auto& row : page.k) for (auto& value : row) value = code();
    for (auto& scale : page.scale) scale = 1.0f / (1 << (rng() % 9));
  }
  for (auto& q : query) {
    for (auto& head : q.q) for (auto& value : head) value = code();
    for (auto& weight : q.weight) weight = (int(rng() % 65536) - 32768) * 1.231e-7f;
  }
  // Largest products and exact cancellation down to one E4M3FN quantum squared.
  std::fill_n(query[0].q[0], 128, 126);
  std::fill_n(pages[0].k[0], 128, 126);
  query[1] = {};
  query[1].weight[0] = 1;
  query[1].q[0][0] = query[1].q[0][1] = 126;
  query[1].q[0][2] = 1;
  pages[0].k[1][0] = 126;
  pages[0].k[1][1] = 254;
  pages[0].k[1][2] = 1;
  Buffer<nk::DsaIndexQuery> q(query);
  Buffer<nk::DsaIndexPage> keys(pages);
  Buffer<nk::dsa_detail::IndexPanel> panels((n + 15) / 16 + (rows + 3) / 4);
  Buffer<float> scores(n * rows);
  const nk::DsaBatch batch{rows, n, n - rows};
  const auto scan = [&](bool panel) {
    return panel ? nk::launch_dsa_panel_scores(q.data, keys.data, scores.data, batch, panels.data, true, stream)
                 : nk::launch_dsa_index_scores(q.data, keys.data, scores.data, batch, stream);
  };
  HIP_DSA(scan(false));
  const auto control = scores.read(stream);
  HIP_DSA(hipMemsetAsync(scores.data, 0xff, scores.bytes(), stream));
  HIP_DSA(scan(true));
  check(!std::memcmp(scores.read(stream).data(), control.data(), scores.bytes()), "WMMA index bit parity");
  HIP_DSA(hipMemsetAsync(scores.data, 0xff, scores.bytes(), stream));
  int r = 0;
  for (int width : {1, 4, 8, rows - 13}) {
    const nk::DsaBatch sub{width, n, batch.first + r};
    HIP_DSA(nk::launch_dsa_panel_scores(q.data + r, keys.data, scores.data + r * n, sub,
                                         panels.data, !r, stream));
    r += width;
  }
  check(!std::memcmp(scores.read(stream).data(), control.data(), scores.bytes()), "WMMA index split parity");
  if (bench) {
    dsa_bench::ColdAbba timing(stream);
    timing.run("index context=16384 queries=256 scalar/WMMA+pack", size_t(n) * 132, scan);
  }
}

// The control uses flat physical IDs, so it has the same split arithmetic
// without page lookups. Include a draft crossing at the last slot of a page.
template <bool Draft>
void paged_mqa_test(hipStream_t stream) {
  using Row = std::conditional_t<Draft, nk::DsaDraftRow, nk::DsaKvRow>;
  constexpr int pages = 4097, k = nk::kDsaTopK;
  std::mt19937 rng(913);
  std::vector<int32_t> map(pages);
  std::iota(map.begin(), map.end(), 0);
  std::shuffle(map.begin(), map.end(), rng);
  std::vector<Row> rows(pages * 64);
  for (auto& row : rows) {
    if constexpr (Draft) {
      row.kv[0][0] = nk::format::Bfloat(float(rng() % 16));
      row.kv[1][255] = nk::format::Bfloat(float(rng() % 128));
    } else {
      row.k[0] = rng() % 64;
      row.v[255] = rng() % 127;
      row.scale[0] = row.scale[3] = 1.f;
    }
  }
  Buffer<Row> kv(rows);
  std::vector<void*> segments(nk::kDsaSegmentTableSlots);
  for (int p = 0; p < pages; p += 1024) segments[p >> 10] = kv.data + 64 * p;
  Buffer<void*> segs(segments);
  Buffer<int32_t> pt(map);
  Buffer<float> q(std::vector<float>(4096, 1.f)), out(4096);
  Buffer<uint8_t> workspace(nk::dsa_workspace_bytes(1, 64));
  for (int n : {32767, 32768, 32769, 65551, 122880, 262144}) {
    std::vector<int> logical(k), physical(k);
    for (int i = 0; i < k; ++i) {
      const int id = i == 0 ? 63 : i == 1 ? 64 : i == k - 1 ? n - 1 : int(rng() % n);
      logical[i] = id;
      const int sp = id + int(Draft);
      physical[i] = map[sp >> 6] * 64 + (sp & 63);
    }
    Buffer<int> ids(logical), flat(physical);
    const auto run = [&]<bool Prefill>(nk::DsaBatch batch, const Row* cache, const int* list, int splits) {
      HIP_DSA((nk::launch_dsa_mqa<Prefill>(q.data, cache, list, out.data, nullptr, batch, k, splits,
                                            workspace.data, workspace.bytes(), stream)));
      return out.read(stream);
    };
    for (int splits : {1, 2, 7, 64}) {
      const nk::DsaBatch control{1, pages * 64, pages * 64 - 1};
      const nk::DsaBatch paged{1, n, n - 1, pt.data, segs.data};
      const auto ref = run.template operator()<false>(control, kv.data, flat.data, splits);
      const auto got = run.template operator()<false>(paged, nullptr, ids.data, splits);
      check(!std::memcmp(ref.data(), got.data(), out.bytes()), "segmented MQA bit parity");
      if constexpr (!Draft) {
        const auto a = run.template operator()<true>(control, kv.data, flat.data, splits);
        const auto b = run.template operator()<true>(paged, nullptr, ids.data, splits);
        check(!std::memcmp(a.data(), b.data(), out.bytes()), "segmented prefill MQA bit parity");
      }
    }
  }
}

// Verify windowed panel scoring for context > kPanelLimit against the scalar
// fallback bit-for-bit across flat, permuted-page, and multi-segment layouts.
void panel_window_test(hipStream_t stream) {
  constexpr int n = 262144;  // Both retained windows and a streamed tail.
  constexpr int rows = 37;  // Non-multiple of 4 and 8.
  constexpr int pages_total = (n + 63) / 64;
  std::vector<nk::DsaIndexPage> pages(pages_total + 16);  // +16 pages for overflow segment 256.
  std::vector<nk::DsaIndexQuery> query(rows);
  std::mt19937 rng(789);
  const auto code = [&] { return uint8_t((rng() & 128u) | (rng() % 127)); };
  const float scales[] = {0.0f, 0x1p-126f, 0x1p-8f, 0.25f, 1.0f, 8.0f};
  for (auto& page : pages) {
    for (auto& row : page.k) for (auto& value : row) value = code();
    for (auto& scale : page.scale) scale = scales[rng() % 6];
  }
  for (auto& q : query) {
    for (auto& head : q.q) for (auto& value : head) value = code();
    for (auto& weight : q.weight) weight = (int(rng() % 65536) - 32768) * 1.231e-7f;
  }
  // Adversarial values across window boundaries (16383/16384, 32767/32768, 65535/65536).
  std::fill_n(query[0].q[0], 128, 126);
  std::fill_n(pages[0].k[0], 128, 126);
  pages[0].scale[0] = 1.0f;
  query[1] = {};
  query[1].weight[0] = 1.0f;
  query[1].weight[1] = -1.0f;
  query[1].q[0][0] = query[1].q[0][1] = 126;
  query[1].q[0][2] = 1;
  for (int pos : {1, 16383, 16384, 32767, 32768, 65535, 65550}) {
    const int pg = pos >> 6, sl = pos & 63;
    std::fill_n(pages[pg].k[sl], 128, 0);
    pages[pg].k[sl][0] = 126;
    pages[pg].k[sl][1] = 254;
    pages[pg].k[sl][2] = 1;
    pages[pg].scale[sl] = 1.0f;
  }
  query[2] = {};
  for (int h = 0; h < 4; ++h) query[2].weight[h] = -1.0f;
  std::fill_n(pages[1].k[0], 128, 128);  // -0.0 in E4M3FN.
  pages[1].scale[0] = 1.0f;

  Buffer<nk::DsaIndexQuery> dq(query);
  Buffer<nk::DsaIndexPage> dp(pages);
  std::vector<nk::DsaIndexPage*> h_segs(nk::kDsaSegmentTableSlots, nullptr);
  for (int i = 0; i < pages_total; i += 1024) h_segs[i >> 10] = dp.data + i;
  h_segs[256] = dp.data + pages_total;
  Buffer<nk::DsaIndexPage*> d_segs(h_segs);

  std::vector<int32_t> flat_pids(pages_total);
  std::iota(flat_pids.begin(), flat_pids.end(), 0);
  std::shuffle(flat_pids.begin(), flat_pids.end(), rng);
  std::vector<int32_t> seg_pids = flat_pids;
  seg_pids[0] = (256 << nk::kDsaSegShift) | 2;
  seg_pids[256] = (256 << nk::kDsaSegShift) | 5;   // pos 16384
  seg_pids[512] = (256 << nk::kDsaSegShift) | 9;   // pos 32768
  seg_pids[1024] = (256 << nk::kDsaSegShift) | 13; // pos 65536
  Buffer<int32_t> d_flat_pids(flat_pids), d_seg_pids(seg_pids);

  const size_t win_panels = nk::dsa_panel_scratch_panels(n, rows, nk::dsa_detail::kPanelWindow);
  Buffer<nk::dsa_detail::IndexPanel> panels(win_panels);
  Buffer<nk::dsa_detail::IndexPanel> retained(nk::dsa_detail::kRetainedKeys / 16);
  Buffer<float> scores(size_t(n) * rows);
  Buffer<int> ids_ref(size_t(rows) * nk::kDsaTopK), ids_got(size_t(rows) * nk::kDsaTopK);

  // Reject misaligned/negative key_window and reuse on multi-window calls.
  const nk::DsaBatch full{rows, n, n - rows};
  check(nk::launch_dsa_panel_scores(dq.data, dp.data, scores.data, full, panels.data, true, stream, -16) ==
            hipErrorInvalidValue,
        "negative key_window");
  check(nk::launch_dsa_panel_scores(dq.data, dp.data, scores.data, full, panels.data, true, stream, 17) ==
            hipErrorInvalidValue,
        "misaligned key_window");
  check(nk::launch_dsa_panel_scores(dq.data, dp.data, scores.data, full, panels.data, false, stream,
                                    nk::dsa_detail::kPanelWindow) == hipErrorInvalidValue,
        "multi-window cannot reuse prior keys");

  struct Case { int ctx; int q; int first; int win; int mode; };
  // mode 0 = contiguous flat, 1 = permuted flat page_ids, 2 = multi-segment idx_segs + overflow.
  for (const auto& tc : {Case{34817, 19, 32000, nk::dsa_detail::kPanelWindow, 0},
                         Case{34817, 19, 32000, 128, 1},
                         Case{65551, rows, 65551 - rows, nk::dsa_detail::kPanelWindow, 2},
                         Case{122880, 19, 122861, nk::dsa_detail::kPanelWindow, 2},
                         Case{n, rows, n - rows, nk::dsa_detail::kPanelWindow, 2},
                         Case{n, 1, -1, nk::dsa_detail::kPanelWindow, 2}}) {
    const nk::DsaBatch batch{tc.q, tc.ctx, tc.first,
                             tc.mode == 0 ? nullptr : (tc.mode == 1 ? d_flat_pids.data : d_seg_pids.data),
                             nullptr,
                             tc.mode == 2 ? d_segs.data : nullptr};
    const nk::DsaIndexPage* pg_arg = tc.mode == 2 ? nullptr : dp.data;
    const size_t bytes = size_t(tc.q) * tc.ctx * sizeof(float);
    HIP_DSA(hipMemsetAsync(scores.data, 0xaa, bytes, stream));
    HIP_DSA((nk::launch_dsa_index_scores<6, false>(dq.data, pg_arg, scores.data, batch, stream)));
    HIP_DSA(nk::launch_dsa_select(scores.data, ids_ref.data, batch, nk::kDsaTopK, stream));
    const auto control = scores.read(stream);
    const auto ref_ids = ids_ref.read(stream);
    HIP_DSA(hipMemsetAsync(scores.data, 0x55, bytes, stream));
    HIP_DSA(nk::launch_dsa_panel_scores(dq.data, pg_arg, scores.data, batch, panels.data, true, stream, tc.win));
    HIP_DSA(nk::launch_dsa_select(scores.data, ids_got.data, batch, nk::kDsaTopK, stream));
    const auto actual = scores.read(stream);
    const auto got_ids = ids_got.read(stream);
    check(!std::memcmp(actual.data(), control.data(), bytes), "windowed WMMA index bit parity");
    check(std::equal(ref_ids.begin(), ref_ids.begin() + size_t(tc.q) * nk::kDsaTopK, got_ids.begin()),
          "windowed WMMA top-k ID parity");
    // Streaming windowed prefill selection must match exact full-context top-k IDs bit-for-bit.
    const int swin = tc.win == 128 ? 128 : nk::dsa_detail::kStreamWindow;
    const size_t sbytes = nk::dsa_detail::dsa_stream_select_bytes(tc.q, nk::kDsaTopK, swin);
    Buffer<uint8_t> stream_scratch(sbytes);
    HIP_DSA(hipMemsetAsync(stream_scratch.data, 0xdd, sbytes, stream));
    int* stream_ids_ptr = nullptr;
    HIP_DSA(nk::launch_dsa_panel_select(dq.data, pg_arg, batch, nk::kDsaTopK, panels.data, true,
                                        stream_scratch.data, sbytes, &stream_ids_ptr, stream, swin, nullptr));
    HIP_DSA(hipStreamSynchronize(stream));
    std::vector<int> stream_ids(size_t(tc.q) * nk::kDsaTopK);
    HIP_DSA(hipMemcpy(stream_ids.data(), stream_ids_ptr, stream_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
    check(std::equal(ref_ids.begin(), ref_ids.begin() + stream_ids.size(), stream_ids.begin()),
          "streaming windowed panel select ID parity");
    if (tc.q <= 8) continue;
    HIP_DSA(hipMemsetAsync(scores.data, 0xaa, bytes, stream));
    for (int r : {0, 8}) {
      auto sub = batch;
      sub.first += r;
      sub.queries = r ? tc.q - r : 8;
      HIP_DSA(hipMemsetAsync(panels.data, 0x55, panels.bytes(), stream));
      HIP_DSA(nk::launch_dsa_panel_scores(dq.data + r, pg_arg, scores.data + r * tc.ctx,
                                          sub, panels.data, !r, stream, tc.win, retained.data));
    }
    check(!std::memcmp(scores.read(stream).data(), control.data(), bytes), "retained keys and scales");
    // Multi-batch streaming selection with poisoned retained buffer (regression for C1:
    // Batch 0 has scan_end < batch.context inside kRetainedKeys; Batch 1 must find packed keys).
    HIP_DSA(hipMemsetAsync(retained.data, 0x77, retained.bytes(), stream));
    std::vector<int> retained_stream_ids(size_t(tc.q) * nk::kDsaTopK);
    for (int r : {0, 8}) {
      auto sub = batch;
      sub.first += r;
      sub.queries = r ? tc.q - r : 8;
      HIP_DSA(hipMemsetAsync(panels.data, 0x55, panels.bytes(), stream));
      HIP_DSA(hipMemsetAsync(stream_scratch.data, 0xee, sbytes, stream));
      int* sub_ptr = nullptr;
      HIP_DSA(nk::launch_dsa_panel_select(dq.data + r, pg_arg, sub, nk::kDsaTopK, panels.data, !r,
                                          stream_scratch.data, sbytes, &sub_ptr, stream, swin, retained.data));
      HIP_DSA(hipStreamSynchronize(stream));
      HIP_DSA(hipMemcpy(retained_stream_ids.data() + size_t(r) * nk::kDsaTopK, sub_ptr,
                        size_t(sub.queries) * nk::kDsaTopK * sizeof(int), hipMemcpyDeviceToHost));
    }
    check(std::equal(ref_ids.begin(), ref_ids.begin() + retained_stream_ids.size(), retained_stream_ids.begin()),
          "streaming retained panel select ID parity");
  }
}

void index_test(hipStream_t stream) {
  constexpr int n = 2115, count = 4, k = 2048;
  const nk::DsaBatch batch{count, n, n - count};
  std::mt19937 rng(31);
  std::vector<float> q(n * 512), key(n * 128), gates(n * 4);
  fill(q, rng);
  fill(key, rng);
  fill(gates, rng);
  std::fill_n(q.data(), 128, 0.0f);
  std::fill_n(key.data(), 128, -0.0f);
  std::fill_n(q.end() - 512, 128, 0.0f);
  // A few E4M3FN subnormals and negative gates must reach the dot product.
  key[128] = 448.0f;
  for (int d = 1; d < 128; ++d) key[128 + d] = float((d % 15) - 7) / 512;
  for (int i = n - count; i < n; ++i) {
    for (int h = 0; h < 4; ++h) q[i * 512 + h * 128] = 0;
    gates[i * 4 + 2] = -1.5f;
  }
  Buffer<float> dq(q), dk(key), dw(gates);
  Buffer<nk::DsaIndexPage> pages((n + 63) / 64);
  Buffer<nk::DsaIndexQuery> index_q(n);
  HIP_DSA(hipMemsetAsync(pages.data, 0xa5, pages.bytes(), stream));
  for (int first : {0, 65}) {
    const int size = first ? n - first : 65;
    HIP_DSA(nk::launch_dsa_pack_index(dq.data + 512 * first, dk.data + 128 * first, dw.data + 4 * first,
                                      index_q.data + first, pages.data, size, first, stream));
  }
  std::vector<uint8_t> page_bytes(pages.bytes(), 0xa5), query_bytes(index_q.bytes());
  for (int i = 0; i < n; ++i) {
    dsa_ref::pack_index_k(key.data() + i * 128, page_bytes.data(), i);
    dsa_ref::pack_index_q(q.data() + i * 512, gates.data() + i * 4, query_bytes.data() + i * 528);
  }
  compare_bytes(pages, page_bytes, stream);
  compare_bytes(index_q, query_bytes, stream);
  std::vector<float> expected(n * count, -dsa_ref::inf);
  for (int r = 0; r < count; ++r) {
    for (int p = 0; p < batch.visible(r); ++p) {
      expected[r * n + p] = dsa_ref::score(query_bytes.data() + (n - count + r) * 528, page_bytes.data(), p);
    }
  }
  Buffer<float> scores(n * count);
  Buffer<int> ids(count * k);
  const auto* query = index_q.data + n - count;
  HIP_DSA(nk::launch_dsa_index_scores(query, pages.data, scores.data, batch, stream));
  HIP_DSA(nk::launch_dsa_select(scores.data, ids.data, batch, k, stream));
  const auto result = scores.read(stream);
  compare("index scores", result, expected);
  const auto selected = ids.read(stream);
  for (int r = 0; r < count; ++r) {
    const auto ref = dsa_ref::select(expected.data() + n * r, batch.visible(r), k);
    check(std::equal(ref.begin(), ref.end(), selected.begin() + r * k), "FP32 oracle top-2048");
  }
  HIP_DSA(nk::launch_dsa_index_scores<0>(query, pages.data, scores.data, batch, stream));
  compare("index cache hint", scores.read(stream), result, 0);
}

// A lost positive residual changes the last selected ID, not just the score error.
void index_cutoff_test(hipStream_t stream, int stride, float large, float small) {
  constexpr int k = nk::kDsaTopK, n = k + 1;
  constexpr nk::DsaBatch batch{1, n, k};
  std::vector<nk::DsaIndexQuery> query(1);
  std::vector<nk::DsaIndexPage> pages((n + 63) / 64);
  auto* q_bytes = reinterpret_cast<uint8_t*>(query.data());
  auto* page_bytes = reinterpret_cast<uint8_t*>(pages.data());
  std::array<float, 512> q{};
  std::array<float, 128> key{};
  const float gates[4] = {1};
  q[0] = q[stride] = key[0] = large;
  q[2 * stride] = small;
  dsa_ref::pack_index_q(q.data(), gates, q_bytes);
  for (int p = 0; p < k - 1; ++p) dsa_ref::pack_index_k(key.data(), page_bytes, p);
  // Position k-1 is zero. At k, the first two products cancel exactly.
  // Stride 16 crosses lanes. Stride 1 pairs the small term with the first positive term.
  key[stride] = -large;
  key[2 * stride] = small;
  dsa_ref::pack_index_k(key.data(), page_bytes, k);
  const float expected = dsa_ref::score(q_bytes, page_bytes, k);
  Buffer<nk::DsaIndexQuery> dq(query);
  Buffer<nk::DsaIndexPage> dp(pages);
  Buffer<float> scores(n);
  Buffer<int> ids(k);
  HIP_DSA(nk::launch_dsa_index_scores(dq.data, dp.data, scores.data, batch, stream));
  HIP_DSA(nk::launch_dsa_select(scores.data, ids.data, batch, k, stream));
  const auto result = scores.read(stream);
  check(expected > 0 && result[k - 1] == 0 && result[k] == expected, "index cutoff residual");
  const auto selected = ids.read(stream);
  for (int i = 0; i < k; ++i) check(selected[i] == (i == k - 1 ? k : i), "index cutoff membership");

  // Only the last row contributes to the uniform softmax.
  std::vector<nk::DsaKvRow> cache(n);
  cache[k].v[0] = dsa_ref::encode(1);
  cache[k].scale[2] = 1;
  Buffer<nk::DsaKvRow> kv(cache);
  Buffer<float> zeros(std::vector<float>(4096)), out(4096);
  Buffer<uint8_t> workspace(nk::dsa_workspace_bytes(1, 8));
  HIP_DSA(nk::launch_dsa_mqa(zeros.data, kv.data, ids.data, out.data, nullptr, batch, k, 8,
                             workspace.data, workspace.bytes(), stream));
  const auto y = out.read(stream);
  for (int h = 0; h < 16; ++h) check(y[h * 256] == 1.0f / k, "index cutoff attention");
}

void check_attention(nk::DsaBatch batch, int k, std::initializer_list<int> splits, hipStream_t stream,
                     const std::vector<float>& query, const std::vector<float>& key,
                     const std::vector<float>& value, const std::vector<int>& ids);

void attention_test(nk::DsaBatch batch, int k, std::initializer_list<int> splits,
                    hipStream_t stream, float probe_scale = 1, bool extreme = false) {
  const int n = batch.context, count = batch.queries;
  std::mt19937 rng(117);
  std::vector<float> key(n * 256), value(n * 256), query(count * 4096);
  fill(key, rng);
  fill(value, rng);
  fill(query, rng);
  if (n>=2048) {
    for (float& v:query) v=nk::format::Expand(nk::format::Bfloat(v));
  }
  if (n) {
    std::fill_n(key.begin(), 128, 0.0f);
    // Exercise the same maximum, subnormal and halfway codes at two block scales.
    value[0] = 448 * probe_scale;
    for (int i = 1; i < 128; ++i) value[i] = probe_scale * (i - 64) / 1024.0f;
  }
  if (extreme) {
    std::fill(query.begin(), query.end(), 0.0f);
    for (int h = 0; h < 16; ++h) query[h * 256 + 128] = h & 1 ? 1024.0f : -1024.0f;
    for (int i = 0; i < n; ++i) key[i * 256 + 128] = i == n - 1 ? 10 : -10;
  }
  std::vector<int> ids(k * count, -1), permutation(n);
  std::iota(permutation.begin(), permutation.end(), 0);
  for (int r = 0; r < count; ++r) {
    if (!extreme) std::shuffle(permutation.begin(), permutation.end(), rng);
    std::copy_n(permutation.begin(), std::min(n, k), ids.begin() + r * k);
    if (k >= 4 && k < 2048 && !extreme) {
      ids[r * k] = 0;
      ids[r * k + 1] = -1;
      ids[r * k + 2] = n;
      ids[r * k + 3] = std::numeric_limits<int>::min();
      if (r == 1 && k > 16) std::fill_n(ids.begin() + r * k + 8, 8, -1);
    }
  }
  check_attention(batch, k, splits, stream, query, key, value, ids);
}

void check_attention(nk::DsaBatch batch, int k, std::initializer_list<int> splits, hipStream_t stream,
                     const std::vector<float>& query, const std::vector<float>& key,
                     const std::vector<float>& value, const std::vector<int>& ids) {
  const int n = batch.context, count = batch.queries;
  Buffer<float> dk(key), dv(value), dq(query), out(count * 4096), lse(count * 16);
  Buffer<int> di(ids);
  Buffer<nk::DsaKvRow> kv(n);
  HIP_DSA(nk::launch_dsa_pack_kv(dk.data, dv.data, kv.data, n, stream));
  std::vector<uint8_t> rows(kv.bytes());
  for (int p = 0; p < n; ++p) {
    dsa_ref::pack_kv(key.data() + p * 256, value.data() + p * 256, rows.data() + p * 528);
  }
  compare_bytes(kv, rows, stream);
  std::vector<float> expected(out.count), expected_lse(lse.count), serial(out.count), serial_lse(lse.count),
      fp64(out.count), fp64_lse(lse.count);
  for (int r = 0; r < count; ++r) {
    const auto oracle = [&](auto compute, auto& y, auto& logs) {
      compute(query.data() + r * 4096, rows.data(), k ? ids.data() + r * k : nullptr, k,
              batch.visible(r), y.data() + r * 4096, logs.data() + r * 16);
    };
    oracle(dsa_ref::attention<false>, serial, serial_lse);
    oracle(dsa_ref::attention<true>, expected, expected_lse);
    oracle(dsa_ref::attention64, fp64, fp64_lse);
  }
  if (n>=2048) {
    using namespace nk::dsa_detail;
    Buffer<Partial> partials(count*16*2);
    HIP_DSA(nk::launch_dsa_gather_fp8(dq.data,kv.data,di.data,out.data,batch,k,partials.data,stream));
    const auto panel=out.read(stream);
    compare("WMMA FP8 attention vs FP64",panel,fp64,2e-3f);
    for (int i=0;i<count;++i) {
      HIP_DSA(nk::launch_dsa_gather_fp8(dq.data+i*4096,kv.data,di.data+i*k,out.data+i*4096,
                                        {1,n,batch.first+i},k,partials.data,stream));
    }
    const auto split = out.read(stream);
    check(!std::memcmp(split.data(), panel.data(), out.bytes()), "WMMA FP8 split prompt bit parity");
  }
  compare("serial FP32 vs FP64 diagnostic", serial, fp64, 1e-5f, true);
  compare("compensated FP32 vs FP64", expected, fp64);
  compare("compensated LSE vs FP64", expected_lse, fp64_lse);
  for (int s : splits) {
    Buffer<uint8_t> workspace(nk::dsa_workspace_bytes(count, s));
    std::printf("attention queries=%d context=%d k=%d splits=%d\n", count, n, k, s);
    const auto launch = [&](size_t bytes) {
      return nk::launch_dsa_mqa(dq.data, kv.data, di.data, out.data, lse.data, batch, k, s,
                                workspace.data, bytes, stream);
    };
    if (workspace.bytes()) check(launch(workspace.bytes() - 1) == hipErrorInvalidValue, "short workspace");
    HIP_DSA(hipMemsetAsync(out.data, 0xff, out.bytes(), stream));
    HIP_DSA(hipMemsetAsync(lse.data, 0xff, lse.bytes(), stream));
    HIP_DSA(launch(workspace.bytes()));
    const auto result = out.read(stream), logs = lse.read(stream);
    compare("MQA vs serial FP32 diagnostic", result, serial, 1e-5f, true);
    compare("LSE vs serial FP32 diagnostic", logs, serial_lse, 1e-5f, true);
    if (n>=2048) {
      // This case has a full, unpadded prefix. Check the faster prompt FMAs
      // independently of the compensated decode implementation.
      HIP_DSA(nk::launch_dsa_mqa<true>(dq.data,kv.data,di.data,out.data,lse.data,batch,k,s,
                                      workspace.data,workspace.bytes(),stream));
      compare("prefill vs FP64",out.read(stream),fp64,1e-5f);
    }
    compare("MQA vs FP64", result, fp64);
    compare("MQA vs compensated FP32", result, expected, n <= 1 ? 0.0f : 1e-5f);
    compare("LSE vs compensated FP32", logs, expected_lse);
  }
}

void attention_precision_test(hipStream_t stream) {
  // Offset 8 uses a third lane. Offset 128 adds the small product to +64 in lane 0.
  for (int offset : {8, 128}) {
    std::vector<float> q(4096), key(512), value(512);
    for (int h = 0; h < 16; ++h) {
      q[h * 256] = q[h * 256 + 4] = 8;
      q[h * 256 + offset] = 0x1p-9f;
    }
    key[256] = 8;
    key[256 + 4] = -8;
    key[256 + offset] = 0x1p-9f;
    value[256] = 448;
    check_attention({1, 2, 1}, 2, {1, 2}, stream, q, key, value, {0, 1});
  }
  {
    std::vector<float> q(4096), key(768), value(768);
    value[0] = 1536;
    value[256] = 0x1p-14f;
    value[512] = -1536;
    check_attention({1, 3, 2}, 3, {1, 2}, stream, q, key, value, {0, 1, 2});
    // Repeat across tile boundaries and across the final merge.
    std::vector<int> ids(17, -1);
    ids[0] = 0;
    ids[8] = 1;
    ids[16] = 2;
    check_attention({1, 3, 2}, 17, {1, 3}, stream, q, key, value, ids);
    // The small term shares a split with +1536. Only the merge sees -1536.
    ids.resize(9);
    ids[1] = 1;
    ids[8] = 2;
    check_attention({1, 3, 2}, 9, {1, 2}, stream, q, key, value, ids);
  }
  {
    std::vector<float> q(4096), key(256), value(256);
    value[0] = 0x1.ep127f;  // 240 * 2^120; 256 * 2^120 would overflow.
    value[128] = 0x1p-149f;
    check_attention({1, 1, 0}, 1, {1, 2}, stream, q, key, value, {0});
  }
}

void benchmark(hipStream_t stream) {
  dsa_bench::ColdAbba timing(stream);
  std::mt19937 rng(19);
  const auto fp8 = [&] { return uint8_t((rng() & 128u) | (rng() % 121)); };
  std::vector<nk::DsaIndexQuery> host_q(1);
  for (int h = 0; h < 4; ++h) {
    for (uint8_t& code : host_q[0].q[h]) code = fp8();
    host_q[0].weight[h] = (h - 1.5f) * 0.04419417382415922f / 128;
  }
  Buffer<nk::DsaIndexQuery> query(host_q);
  for (const int n : {16384, 131072, 1048576}) {
    const nk::DsaBatch batch{1, n, n - 1};
    std::vector<nk::DsaIndexPage> host_pages(n / 64);
    for (auto& page : host_pages) {
      for (auto& row : page.k) {
        for (uint8_t& code : row) code = fp8();
      }
      std::fill_n(page.scale, 64, 1.0f / 128);
    }
    Buffer<nk::DsaIndexPage> pages(host_pages);
    Buffer<float> scores(n);
    const auto scan = [&](bool candidate) {
      return candidate ? nk::launch_dsa_index_scores(query.data, pages.data, scores.data, batch, stream)
                       : nk::launch_dsa_index_scores<0>(query.data, pages.data, scores.data, batch, stream);
    };
    HIP_DSA(scan(false));
    const auto control = scores.read(stream);
    HIP_DSA(scan(true));
    compare("index controls", scores.read(stream), control, 0);
    char label[96];
    std::snprintf(label, sizeof(label), "index context=%d aux=0/6", n);
    timing.run(label, size_t(n) * 132, scan);
    if (n != 16384) continue;

    constexpr int k = 2048;
    Buffer<int> ids(k);
    HIP_DSA(nk::launch_dsa_select(scores.data, ids.data, batch, k, stream));
    const auto selected = ids.read(stream);
    check(selected == dsa_ref::select(control.data(), n, k), "benchmark membership");
    std::vector<nk::DsaKvRow> host_kv(n);
    for (auto& row : host_kv) {
      for (uint8_t& code : row.k) code = fp8();
      for (uint8_t& code : row.v) code = fp8();
      std::fill_n(row.scale, 4, 1.0f / 128);
    }
    std::vector<float> host_query(4096), expected(4096), expected_lse(16);
    fill(host_query, rng);
    dsa_ref::attention<true>(host_query.data(), reinterpret_cast<const uint8_t*>(host_kv.data()), selected.data(),
                             k, n, expected.data(), expected_lse.data());
    Buffer<nk::DsaKvRow> kv(host_kv);
    Buffer<float> q(host_query), out(4096);
    Buffer<uint8_t> workspace(nk::dsa_workspace_bytes(1, 64));
    const auto attention = [&](bool candidate) {
      return nk::launch_dsa_mqa(q.data, kv.data, ids.data, out.data, nullptr, batch, k, candidate ? 64 : 8,
                                workspace.data, workspace.bytes(), stream);
    };
    for (bool candidate : {false, true}) {
      HIP_DSA(attention(candidate));
      compare("benchmark MQA", out.read(stream), expected);
    }
    timing.run("MQA context=16384 topk=2048 splits=8/64", k * 528, attention);
    timing.run("scan+select+MQA context=16384 aux=0/6 splits=8/64", 0, [&](bool candidate) {
      HIP_DSA(scan(candidate));
      HIP_DSA(nk::launch_dsa_select(scores.data, ids.data, batch, k, stream));
      return attention(candidate);
    });
    compare("benchmark pipeline", out.read(stream), expected);
  }
}

struct TestRowView {
  void* kv;
  nk::DsaIndexPage* pages;
  void* const* kv_segs;
  nk::DsaIndexPage* const* idx_segs;
  const int32_t* page_ids;
  int pos;
};
struct TestBatchView {
  const TestRowView* rows;
  int context;
  __device__ int visible(int r) const { return rows[r].pos + 1; }
};

void fast_decode_test(hipStream_t stream) {
  // M2: invalid launch argument checks matching dsa.h guards.
  {
    nk::DsaBatch b1{1, 64, 0, nullptr, nullptr, nullptr};
    nk::DsaIndexQuery dummy_iq{};
    nk::DsaIndexPage dummy_pg{};
    nk::DsaKvRow dummy_kv{};
    float dummy_f = 0.0f;
    int dummy_id = 0;
    alignas(16) uint8_t dummy_ws[32]{};
    check(nk::dsa_decode_fast::LaunchFastIndexScoresF16<false>(nullptr, &dummy_pg, &dummy_f, b1, stream) ==
              hipErrorInvalidValue,
          "fast index null query");
    check(nk::dsa_decode_fast::LaunchFastIndexScoresF16<false>(&dummy_iq, nullptr, &dummy_f, b1, stream) ==
              hipErrorInvalidValue,
          "fast index null pages");
    check(nk::dsa_decode_fast::LaunchFastIndexScoresF16<false>(&dummy_iq, &dummy_pg, nullptr, b1, stream) ==
              hipErrorInvalidValue,
          "fast index null scores");
    check(nk::dsa_decode_fast::LaunchFastIndexScoresF16<false>(nullptr, nullptr, nullptr, {0, 0, -1}, stream) ==
              hipSuccess,
          "fast index empty batch");
    check(nk::dsa_decode_fast::LaunchFastMqaDecode(&dummy_f, &dummy_kv, &dummy_id, &dummy_f, b1, 2, 16, dummy_ws,
                                                   1 << 20, stream) == hipErrorInvalidValue,
          "fast mqa queries mismatch");
    check(nk::dsa_decode_fast::LaunchFastMqaDecode(&dummy_f, &dummy_kv, &dummy_id, &dummy_f, b1, 1, 2049, dummy_ws,
                                                   1 << 20, stream) == hipErrorInvalidValue,
          "fast mqa oversize count");
    check(nk::dsa_decode_fast::LaunchFastMqaDecode(&dummy_f, &dummy_kv, &dummy_id, &dummy_f, b1, 1, 16, nullptr,
                                                   1 << 20, stream) == hipErrorInvalidValue,
          "fast mqa null workspace with splits>1");
    check(nk::dsa_decode_fast::LaunchFastMqaDecode(&dummy_f, &dummy_kv, &dummy_id, &dummy_f, b1, 1, 16, dummy_ws + 4,
                                                   1 << 20, stream) == hipErrorInvalidValue,
          "fast mqa unaligned workspace");
    check(nk::dsa_decode_fast::LaunchFastMqaDecode(&dummy_f, &dummy_kv, &dummy_id, &dummy_f, b1, 1, 16, dummy_ws, 16,
                                                   stream) == hipErrorInvalidValue,
          "fast mqa undersized workspace");
    check(nk::dsa_decode_fast::LaunchFastMqaDecode(&dummy_f, &dummy_kv, nullptr, &dummy_f, b1, 1, 8, nullptr, 0,
                                                   stream) == hipErrorInvalidValue,
          "fast mqa null ids for DsaBatch");
    check(nk::dsa_decode_fast::LaunchFastIndexScoresF16Batch<TestBatchView, false>(&dummy_iq, &dummy_f, {nullptr, 64},
                                                                                   1, stream) == hipErrorInvalidValue,
          "fast batch index null rows");
    // R2-M: reject segment-only storage with null page_ids and enforce view query/context bounds.
    nk::DsaIndexPage* dummy_idx_seg = &dummy_pg;
    void* dummy_kv_seg = &dummy_kv;
    nk::DsaBatch b_idx_seg_no_pt{1, 64, 0, nullptr, nullptr, &dummy_idx_seg};
    nk::DsaBatch b_kv_seg_no_pt{1, 64, 0, nullptr, &dummy_kv_seg, nullptr};
    TestRowView dummy_row{};
    check(nk::dsa_decode_fast::LaunchFastIndexScoresF16<false>(&dummy_iq, nullptr, &dummy_f, b_idx_seg_no_pt, stream) ==
              hipErrorInvalidValue,
          "fast index segs without page_ids");
    check(nk::dsa_decode_fast::LaunchFastMqaDecode(&dummy_f, nullptr, &dummy_id, &dummy_f, b_kv_seg_no_pt, 1, 8,
                                                   dummy_ws, 1 << 20, stream) == hipErrorInvalidValue,
          "fast mqa segs without page_ids");
    check(nk::dsa_decode_fast::LaunchFastIndexScoresF16Batch<TestBatchView, false>(&dummy_iq, &dummy_f,
                                                                                   {&dummy_row, 64}, 65536, stream) ==
              hipErrorInvalidValue,
          "fast batch index queries > 65535");
    check(nk::dsa_decode_fast::LaunchFastIndexScoresF16Batch<TestBatchView, false>(
              &dummy_iq, &dummy_f, {&dummy_row, nk::kDsaContext + 1}, 1, stream) == hipErrorInvalidValue,
          "fast batch index context > kDsaContext");
    check(nk::dsa_decode_fast::LaunchFastMqaDecode<TestBatchView>(&dummy_f, nullptr, nullptr, &dummy_f,
                                                                  {&dummy_row, 64}, 65536, 8, dummy_ws, 1 << 20,
                                                                  stream) == hipErrorInvalidValue,
          "fast batch mqa queries > 65535");
    check(nk::dsa_decode_fast::LaunchFastMqaDecode<TestBatchView>(&dummy_f, nullptr, nullptr, &dummy_f,
                                                                  {&dummy_row, nk::kDsaContext + 1}, 1, 8, dummy_ws,
                                                                  1 << 20, stream) == hipErrorInvalidValue,
          "fast batch mqa context > kDsaContext");
  }

  // R2-H2 boundary repro: pos=2048 with Q=(256, 2^-9, 256) and K[2048]=(256, 2^-9, -256).
  // Non-exact M=1, 8, 9, 16 (serial DsaBatch and packed AttentionView) must select identical IDs
  // (ids[2047] == 2047 via fdot2) and match row 0 MQA output bitwise; exact integer scoring selects 2048.
  {
    constexpr int kMaxM = 16, kPos = 2048, kCtx = kPos + kMaxM, k = nk::kDsaTopK;
    std::vector<nk::DsaIndexPage> host_pg((kCtx + 63) / 64);
    for (auto& pg : host_pg) {
      std::memset(pg.k, 0, sizeof(pg.k));
      for (float& s : pg.scale) s = 1.0f;
    }
    // E4M3FN: 0x78 = +256, 0xf8 = -256, 0x01 = +2^-9.
    for (int p = 0; p < 2047; ++p) host_pg[p >> 6].k[p & 63][0] = 0x78;
    // p = 2047 stays zero (score 0); p = 2048 cancels in fdot2 ((65536 + 2^-18) - 65536 = 0) but is +2^-18 exact.
    host_pg[2048 >> 6].k[2048 & 63][0] = 0x78;
    host_pg[2048 >> 6].k[2048 & 63][2] = 0x01;
    host_pg[2048 >> 6].k[2048 & 63][4] = 0xf8;
    std::vector<nk::DsaIndexQuery> host_iq(kMaxM);
    for (auto& q : host_iq) {
      std::memset(q.q, 0, sizeof(q.q));
      for (float& w : q.weight) w = 0.0f;
      q.q[0][0] = 0x78;
      q.q[0][2] = 0x01;
      q.q[0][4] = 0x78;
      q.weight[0] = 1.0f;
    }
    std::vector<nk::DsaKvRow> host_kv(kCtx);
    for (auto& r : host_kv) {
      std::memset(r.k, 0, sizeof(r.k));
      std::memset(r.v, 0, sizeof(r.v));
      for (float& sc : r.scale) sc = 1.0f;
    }
    host_kv[2047].v[0] = 0x38;  // +1.0
    host_kv[2048].v[0] = 0xb8;  // -1.0
    Buffer<nk::DsaIndexPage> dev_pg(host_pg);
    Buffer<nk::DsaIndexQuery> dev_iq(host_iq);
    Buffer<nk::DsaKvRow> dev_kv(host_kv);
    std::vector<float> zero_q(size_t(kMaxM) * 4096, 0.0f);
    Buffer<float> dev_q(zero_q);
    Buffer<uint8_t> ws(nk::dsa_workspace_bytes(kMaxM, 64));

    // Confirm exact integer index scoring selects 2048 on this repro.
    {
      nk::DsaBatch b_ex{1, kPos + 1, kPos, nullptr, nullptr, nullptr};
      Buffer<float> ex_sc(size_t(kPos + 1));
      Buffer<int> ex_id(k);
      HIP_DSA((nk::launch_dsa_index_scores<6, false>(dev_iq.data, dev_pg.data, ex_sc.data, b_ex, stream)));
      HIP_DSA(nk::launch_dsa_select_fast(ex_sc.data, ex_id.data, b_ex, 1, k, nullptr, 0, stream));
      const auto h_ex = ex_id.read(stream);
      check(h_ex[k - 1] == 2048, "R2-H2 exact control selects 2048");
    }

    std::vector<int> ref_ids;
    std::vector<float> ref_out;
    for (int m : {1, 8, 9, 16}) {
      const int c = kPos + m;
      nk::DsaBatch b{m, c, kPos, nullptr, nullptr, nullptr};
      Buffer<float> sc(size_t(m) * c), out(size_t(m) * 4096);
      Buffer<int> ids(size_t(m) * k);
      HIP_DSA((nk::dsa_decode_fast::LaunchFastIndexScoresF16<false>(dev_iq.data, dev_pg.data, sc.data, b, stream)));
      HIP_DSA(nk::launch_dsa_select_fast(sc.data, ids.data, b, m, k, nullptr, 0, stream));
      HIP_DSA(nk::dsa_decode_fast::LaunchFastMqaDecode(
          dev_q.data, dev_kv.data, ids.data, out.data, b, m, k, ws.data, ws.bytes(), stream));
      const auto h_ids = ids.read(stream);
      const auto h_out = out.read(stream);
      check(h_ids[k - 1] == 2047, "R2-H2 fast serial selects 2047 across M=1/8/9/16");
      if (m == 1) {
        ref_ids.assign(h_ids.begin(), h_ids.begin() + k);
        ref_out.assign(h_out.begin(), h_out.begin() + 4096);
      } else {
        check(std::equal(ref_ids.begin(), ref_ids.end(), h_ids.begin()), "R2-H2 serial IDs invariant across M=8/9/16");
        check(std::memcmp(ref_out.data(), h_out.data(), 4096 * sizeof(float)) == 0,
              "R2-H2 serial MQA row 0 bitwise match across M=8/9/16");
      }

      std::vector<TestRowView> rows(static_cast<size_t>(m));
      for (int r = 0; r < m; ++r) rows[size_t(r)] = {dev_kv.data, dev_pg.data, nullptr, nullptr, nullptr, kPos + r};
      Buffer<TestRowView> dev_rows(rows);
      TestBatchView view{dev_rows.data, c};
      Buffer<float> b_sc(size_t(m) * c), b_out(size_t(m) * 4096);
      Buffer<int> b_ids(size_t(m) * k);
      HIP_DSA((nk::dsa_decode_fast::LaunchFastIndexScoresF16Batch<TestBatchView, false>(
          dev_iq.data, b_sc.data, view, m, stream)));
      HIP_DSA(nk::launch_dsa_select_fast(b_sc.data, b_ids.data, view, m, k, nullptr, 0, stream));
      HIP_DSA((nk::dsa_decode_fast::LaunchFastMqaDecode<TestBatchView>(
          dev_q.data, nullptr, b_ids.data, b_out.data, view, m, k, ws.data, ws.bytes(), stream)));
      const auto hb_ids = b_ids.read(stream);
      const auto hb_out = b_out.read(stream);
      check(std::equal(ref_ids.begin(), ref_ids.end(), hb_ids.begin()), "R2-H2 packed IDs match serial across M=1/8/9/16");
      check(std::memcmp(ref_out.data(), hb_out.data(), 4096 * sizeof(float)) == 0,
            "R2-H2 packed MQA row 0 bitwise match across M=1/8/9/16");
    }
  }

  // H4a width-invariance repro: pos=128 with V at {0, 8, 128} = {+2^24, -2^24, +1}.
  // Queries=1, 2, and 8 must produce bit-identical row 0 output equal to 1/129.
  {
    constexpr int ctx = 136;
    std::vector<nk::DsaKvRow> host_kv(ctx);
    for (auto& r : host_kv) {
      std::memset(r.k, 0, sizeof(r.k));
      std::memset(r.v, 0, sizeof(r.v));
      for (float& sc : r.scale) sc = 1.0f;
    }
    // E4M3FN 0x78 = +256, 0xf8 = -256.
    host_kv[0].v[0] = 0x78;
    host_kv[0].scale[2] = 65536.0f;   // +256 * 2^16 = +2^24
    host_kv[8].v[0] = 0xf8;
    host_kv[8].scale[2] = 65536.0f;   // -256 * 2^16 = -2^24
    host_kv[128].v[0] = 0x78;
    host_kv[128].scale[2] = 1.0f / 256.0f;  // +256 * 2^-8 = +1
    Buffer<nk::DsaKvRow> dev_kv(host_kv);
    std::vector<float> zero_q(8 * 4096, 0.0f);
    Buffer<float> dev_q(zero_q);
    Buffer<uint8_t> ws(nk::dsa_workspace_bytes(8, 64));
    std::vector<float> row0_q1;
    for (int queries : {1, 2, 8}) {
      const int c = 128 + queries;
      std::vector<int> hids(size_t(queries) * c);
      for (int r = 0; r < queries; ++r) std::iota(hids.begin() + size_t(r) * c, hids.begin() + size_t(r + 1) * c, 0);
      Buffer<int> dids(hids);
      Buffer<float> out(size_t(queries) * 4096);
      nk::DsaBatch b{queries, c, 128, nullptr, nullptr, nullptr};
      HIP_DSA(nk::dsa_decode_fast::LaunchFastMqaDecode(
          dev_q.data, dev_kv.data, dids.data, out.data, b, queries, c, ws.data, ws.bytes(), stream));
      const auto h = out.read(stream);
      check(std::isfinite(h[0]) && std::fabs(h[0] - (1.0f / 129.0f)) < 1e-6f, "H4a MQA cancellation value");
      if (queries == 1) row0_q1.assign(h.begin(), h.begin() + 4096);
      else check(std::memcmp(row0_q1.data(), h.data(), 4096 * sizeof(float)) == 0,
                 "H4a MQA width-invariant row 0 bitwise match");
    }
  }

  // M1 tie-breaking check: identical keys yield identical finite scores and exact [0..k-1] selection.
  {
    constexpr int ctx = 2100, qn = 3, k = nk::kDsaTopK;
    std::vector<nk::DsaIndexPage> host_pg((ctx + 63) / 64);
    for (auto& pg : host_pg) {
      for (int s = 0; s < 64; ++s) {
        std::memset(pg.k[s], 0x38, 128);  // E4M3FN +1.0
        pg.scale[s] = 1.0f;
      }
    }
    std::vector<nk::DsaIndexQuery> host_iq(qn);
    for (auto& q : host_iq) {
      for (int h = 0; h < 4; ++h) {
        std::memset(q.q[h], 0x38, 128);
        q.weight[h] = 0.25f;
      }
    }
    Buffer<nk::DsaIndexPage> dev_pg(host_pg);
    Buffer<nk::DsaIndexQuery> dev_iq(host_iq);
    nk::DsaBatch batch{qn, ctx, ctx - qn, nullptr, nullptr, nullptr};
    Buffer<float> ref_sc(size_t(qn) * ctx), fast_sc(size_t(qn) * ctx);
    Buffer<int> ref_id(size_t(qn) * k), fast_id(size_t(qn) * k);
    HIP_DSA((nk::launch_dsa_index_scores<6, false>(dev_iq.data, dev_pg.data, ref_sc.data, batch, stream)));
    HIP_DSA((nk::dsa_decode_fast::LaunchFastIndexScoresF16<false>(dev_iq.data, dev_pg.data, fast_sc.data, batch, stream)));
    HIP_DSA(nk::launch_dsa_select(ref_sc.data, ref_id.data, batch, k, stream));
    HIP_DSA(nk::launch_dsa_select(fast_sc.data, fast_id.data, batch, k, stream));
    check(ref_id.read(stream) == fast_id.read(stream), "M1 tied scores select identical ascending IDs");
  }

  std::mt19937 rng(918273);
  auto fp8 = [&] { return uint8_t((rng() % 126) + ((rng() & 1) << 7)); };
  for (int context : {2071, 4129}) {
    const int pages = (context + 63) / 64;
    // Split pages across two segments to verify segment boundary resolution in both fast kernels.
    const int seg0_pages = pages / 2;
    const int seg1_pages = pages - seg0_pages;
    std::vector<nk::DsaIndexPage> host_pg0(seg0_pages), host_pg1(seg1_pages);
    std::vector<nk::DsaIndexPage> host_pages(pages);
    for (int p = 0; p < pages; ++p) {
      auto& pg = host_pages[p];
      for (int s = 0; s < 64; ++s) {
        for (int j = 0; j < 128; ++j) pg.k[s][j] = fp8();
        pg.scale[s] = 0.05f + 0.01f * float(rng() % 20);
      }
      if (p < seg0_pages) host_pg0[p] = pg;
      else host_pg1[p - seg0_pages] = pg;
    }
    std::vector<nk::DsaKvRow> host_kv0(size_t(seg0_pages) * 64), host_kv1(size_t(seg1_pages) * 64);
    std::vector<nk::DsaKvRow> host_kv(size_t(pages) * 64);
    for (int p = 0; p < pages; ++p) {
      for (int s = 0; s < 64; ++s) {
        auto& row = host_kv[size_t(p) * 64 + s];
        for (uint8_t& c : row.k) c = fp8();
        for (uint8_t& c : row.v) c = fp8();
        for (float& sc : row.scale) sc = 1.0f / 128.0f;
        if (p < seg0_pages) host_kv0[size_t(p) * 64 + s] = row;
        else host_kv1[size_t(p - seg0_pages) * 64 + s] = row;
      }
    }
    std::vector<int32_t> host_pt(pages), host_seg_pt(pages);
    std::iota(host_pt.begin(), host_pt.end(), 0);
    std::shuffle(host_pt.begin(), host_pt.end(), rng);
    for (int i = 0; i < pages; ++i) {
      const int p = host_pt[i];
      host_seg_pt[i] = p < seg0_pages ? p : ((1 << 10) | (p - seg0_pages));
    }
    Buffer<nk::DsaIndexPage> dev_pages(host_pages), dev_pg0(host_pg0), dev_pg1(host_pg1);
    Buffer<nk::DsaKvRow> dev_kv(host_kv), dev_kv0(host_kv0), dev_kv1(host_kv1);
    Buffer<int32_t> dev_pt(host_pt), dev_seg_pt(host_seg_pt);
    std::vector<nk::DsaIndexPage*> h_idx_segs{dev_pg0.data, dev_pg1.data};
    std::vector<void*> h_kv_segs{dev_kv0.data, dev_kv1.data};
    Buffer<nk::DsaIndexPage*> dev_idx_segs(h_idx_segs);
    Buffer<void*> dev_kv_segs(h_kv_segs);

    for (int queries : {1, 2, 3, 4, 5, 6, 7, 8, 10}) {
      std::vector<nk::DsaIndexQuery> host_iq(queries);
      for (auto& q : host_iq) {
        for (int h = 0; h < 4; ++h) {
          for (int j = 0; j < 128; ++j) q.q[h][j] = fp8();
          q.weight[h] = (int(rng() % 201) - 100) / 50.0f;
        }
      }
      Buffer<nk::DsaIndexQuery> dev_iq(host_iq);
      nk::DsaBatch batch{queries, context, context - queries, dev_seg_pt.data, dev_kv_segs.data, dev_idx_segs.data};
      Buffer<float> ref_scores(size_t(queries) * context), fast_scores(size_t(queries) * context),
          batch_scores(size_t(queries) * context);
      HIP_DSA((nk::launch_dsa_index_scores<6, false>(dev_iq.data, nullptr, ref_scores.data, batch, stream)));
      HIP_DSA((nk::dsa_decode_fast::LaunchFastIndexScoresF16<false>(
          dev_iq.data, nullptr, fast_scores.data, batch, stream)));
      // Verify per-row AttentionView scorer is bit-identical to multi-query DsaBatch scorer (H4b).
      std::vector<TestRowView> h_views(queries);
      for (int r = 0; r < queries; ++r) {
        h_views[r] = {nullptr, nullptr, dev_kv_segs.data, dev_idx_segs.data, dev_seg_pt.data, context - queries + r};
      }
      Buffer<TestRowView> d_views(h_views);
      TestBatchView tview{d_views.data, context};
      HIP_DSA((nk::dsa_decode_fast::LaunchFastIndexScoresF16Batch<TestBatchView, false>(
          dev_iq.data, batch_scores.data, tview, queries, stream)));
      const auto got_scores = fast_scores.read(stream);
      const auto got_batch_scores = batch_scores.read(stream);
      const auto ref_scores_h = ref_scores.read(stream);
      check(std::memcmp(got_scores.data(), got_batch_scores.data(), got_scores.size() * sizeof(float)) == 0,
            "H4b serial vs packed fast index scores bitwise match");
      float peak = 1.0f, worst_abs = 0.0f;
      for (float v : ref_scores_h) if (std::isfinite(v)) peak = std::max(peak, std::fabs(v));
      for (size_t i = 0; i < got_scores.size(); ++i) {
        if (!std::isfinite(ref_scores_h[i])) {
          check(got_scores[i] == ref_scores_h[i], "fast_decode index_scores masked -inf");
          continue;
        }
        check(std::isfinite(got_scores[i]), "fast_decode index_scores live finite");
        worst_abs = std::max(worst_abs, std::fabs(got_scores[i] - ref_scores_h[i]));
      }
      const float rel_peak = worst_abs / peak;
      std::printf("fast_decode index_scores ctx=%d q=%d max_abs=%.3e peak=%.2f max_rel_peak=%.3e\n",
                  context, queries, worst_abs, peak, rel_peak);
      check(rel_peak <= 2e-6f, "fast_decode index_scores max_rel_peak tolerance");

      // M1: select IDs from BOTH score buffers and compare selected IDs directly (and test hole handling).
      const int k = std::min(context, nk::kDsaTopK);
      Buffer<int> ref_ids(size_t(queries) * k), fast_ids(size_t(queries) * k);
      HIP_DSA(nk::launch_dsa_select(ref_scores.data, ref_ids.data, batch, k, stream));
      HIP_DSA(nk::launch_dsa_select(fast_scores.data, fast_ids.data, batch, k, stream));
      auto h_ref_ids = ref_ids.read(stream), h_fast_ids = fast_ids.read(stream);
      int id_diffs = 0;
      for (size_t i = 0; i < h_ref_ids.size(); ++i) id_diffs += int(h_ref_ids[i] != h_fast_ids[i]);
      check(id_diffs <= queries * 2, "M1 selected IDs match between ref and fast index scores");
      // Inject explicit -1 holes into selected IDs to verify live[i] hole masking in FastMqaDecode.
      for (int r = 0; r < queries; ++r) {
        h_fast_ids[size_t(r) * k + 3] = -1;
        h_fast_ids[size_t(r) * k + k - 1] = -1;
      }
      Buffer<int> holed_ids(h_fast_ids);
      std::vector<float> host_q(size_t(queries) * 4096);
      fill(host_q, rng);
      Buffer<float> dev_q(host_q), ref_out(size_t(queries) * 4096), fast_out(size_t(queries) * 4096),
          batch_out(size_t(queries) * 4096);
      Buffer<uint8_t> ws(nk::dsa_workspace_bytes(queries, 64));
      HIP_DSA((nk::launch_dsa_mqa<false, nk::DsaKvRow>(
          dev_q.data, nullptr, holed_ids.data, ref_out.data, nullptr, batch, k, 64, ws.data, ws.bytes(), stream)));
      HIP_DSA(nk::dsa_decode_fast::LaunchFastMqaDecode(
          dev_q.data, nullptr, holed_ids.data, fast_out.data, batch, queries, k, ws.data, ws.bytes(), stream));
      HIP_DSA((nk::dsa_decode_fast::LaunchFastMqaDecode<TestBatchView>(
          dev_q.data, nullptr, holed_ids.data, batch_out.data, tview, queries, k, ws.data, ws.bytes(), stream)));
      const auto h_fast_out = fast_out.read(stream);
      const auto h_batch_out = batch_out.read(stream);
      const auto h_ref_out = ref_out.read(stream);
      for (size_t i = 0; i < h_fast_out.size(); ++i) {
        check(std::isfinite(h_fast_out[i]) && std::isfinite(h_batch_out[i]), "fast_decode MQA finite");
      }
      check(std::memcmp(h_fast_out.data(), h_batch_out.data(), h_fast_out.size() * sizeof(float)) == 0,
            "H4a serial vs packed FastMqaDecode bitwise match");
      compare("fast_decode MQA", h_fast_out, h_ref_out, 2e-4f);
    }
  }
}

}  // namespace

// Preserve the descending XOR tree, including cancellation across lane 16.
__global__ void CheckPrefillSum(int* failures) {
  unsigned i=blockIdx.x*256+threadIdx.x;
  unsigned bits=i*2654435761u;
  float x=__uint_as_float((bits&0x807fffffu)|((96+bits%55)<<23));
  float expected=x;
  for (int d=16;d;d/=2) expected+=__shfl_xor(expected,d,32);
  if (__float_as_uint(nk::dsa_detail::prefill_sum(x))!=__float_as_uint(expected)) atomicAdd(failures,1);
}

int main(int argc, char** argv) {
  const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
  check(argc == 1 || bench, "usage: kernel_dsa [--bench]");
  hipStream_t stream;
  HIP_DSA(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  Buffer<int> failures(std::vector<int>{0});
  CheckPrefillSum<<<128,256,0,stream>>>(failures.data);
  HIP_DSA(hipGetLastError());
  check(!failures.read(stream)[0],"prefill dot order");
  HIP_DSA(nk::launch_dsa_index_scores(nullptr, nullptr, nullptr, {0, 0, -1}, stream));
  check(nk::launch_dsa_select(nullptr, nullptr, {1, 2, 0}, 2049, stream) == hipErrorInvalidValue,
        "oversize top-k");
  for (int n : {0, 1, 2048, 2057, 32767, 32768, 32769, 65541, 65551, 122880, 262144}) select_test(n, 2048, stream);
  select_test(479, 1, stream);
  select_mwg_edge_test(stream);
  select_window_merge_stress_test(stream);
  e4m3_f16_exact_test(stream);
  panel_index_f16_test(stream, bench);
  gather_fp8_test(stream, bench);
  index_test(stream);
  panel_index_test(stream, 2115, 19, false);
  panel_index_test(stream, 16384, 256, bench);
  panel_window_test(stream);
  paged_mqa_test<false>(stream);
  paged_mqa_test<true>(stream);
  for (int stride : {16, 1}) {
    index_cutoff_test(stream, stride, 1, 0x1p-13f);
    index_cutoff_test(stream, stride, 448, 0x1p-9f);  // Largest and smallest nonzero E4M3FN values.
  }
  attention_precision_test(stream);
  attention_test({1, 0, -1}, 0, {1, 4}, stream);
  attention_test({3, 1, -1}, 1, {1, 4}, stream);
  attention_test({4, 72, 64}, 69, {1, 3, 13}, stream);
  attention_test({3, 97, 92}, 79, {1, 3, 13}, stream, 1.0f / 128);
  attention_test({1, 37, 36}, 37, {1, 4}, stream, 1.0f, true);
  attention_test({1, 2071, 2070}, 2048, {8, 64, 128}, stream);
  attention_test({4, 2307, 2303}, 2048, {2}, stream);
  // A final partial tile must not contribute any padded values.
  attention_test({3, 2048, 2045}, 191, {2}, stream);
  fast_decode_test(stream);
  std::puts("DSA parity passed");
  if (bench) benchmark(stream);
  HIP_DSA(hipStreamDestroy(stream));
}
