// Host side of the low-bit draft head (CRUCIBLE_DRAFT_HEAD): the switch, the row
// format and its quantizer, the reference dot product and the block order of the rescoring. No HIP code, so the
// CPU test (tests/draft_quant_host_test.cpp) checks the same functions that the loader and the kernels use.
//
// The draft head is one third of each MTP draft call (0.55 ms of 1.36 ms on 4.05): a GEMV over the 64K retained
// tokens, bound by its 126 MB of K6 EXL3 tiles. The low-bit head reads a copy of the same rows at 4 or 2 bits for
// coarse logits, then recomputes the 8 best 128-token blocks from the EXL3 tiles (the rescoring). The choice comes
// from the recomputed logits only. Drafts only: the verify pass checks every proposed token with the full head.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "../model/flashnext/geometry.h"
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#define DRAFTQ_X86_VECTOR 1
#endif

#ifdef __HIPCC__
#define DRAFTQ_HD __host__ __device__
#else
#define DRAFTQ_HD
#endif

namespace crucible {

// Blocks of 128 tokens that the rescoring recomputes from the EXL3 tiles, per scored row.
inline constexpr int kDraftQBlocks = 8;
// K splits of the rescoring GEMV: (kHidden / 16) input tiles, 16 per split.
inline constexpr int kDraftQSplits = kHidden / 256;

// CRUCIBLE_DRAFT_HEAD: unset, "" or "exl3" keep the EXL3 block head (0); "q4" and "q2" give the coarse width in
// bits. Any other text gives -1 (the caller stops).
inline int ResolveDraftHeadBits(const char* v) {
  if (!v || !*v || std::strcmp(v, "exl3") == 0) return 0;
  if (std::strcmp(v, "q4") == 0) return 4;
  if (std::strcmp(v, "q2") == 0) return 2;
  return -1;
}

// Row format. A row of I inputs is L = I * bits / 128 uint4 loads (4 words each); load c holds the input pairs
// q * L + c, q = 0 .. 64 / bits - 1 (pair h = inputs 2h, 2h + 1). So the 32 lanes of a wave, which read loads
// c .. c + 31, read 32 consecutive half2 words of x from LDS (no bank conflict). One fp16 scale per load: the
// elements of a load spread over the whole row, which the EXL3 input transform makes close to Gaussian.
constexpr int DraftQLoads(int I, int bits) { return I * bits / 128; }
constexpr int DraftQWords(int I, int bits) { return 4 * DraftQLoads(I, bits); }
constexpr int DraftQScales(int I, int bits) { return DraftQLoads(I, bits); }
// The level offset: a code q in [0, 2^bits) stands for (q - c) * scale, c = (2^bits - 1) / 2.
constexpr float DraftQCenter(int bits) { return ((1 << bits) - 1) * 0.5f; }

// Element e: pair h = e / 2 = q * L + c. Word 4c + q / (16 / bits); in the word, pair slot q % (16 / bits) holds
// the even element at bits [s, s + bits) and the odd one at [s + 16, s + 16 + bits), s = slot * bits: one shift and
// one mask give the half2 pair, and 0x6400 | q is the fp16 value 1024 + q (the device unpack in draft_quant.h).
inline int DraftQGroup(int e, int I, int bits) { return (e / 2) % DraftQLoads(I, bits); }
inline int DraftQWord(int e, int I, int bits) {
  const int L = DraftQLoads(I, bits), h = e / 2;
  return 4 * (h % L) + (h / L) / (16 / bits);
}
inline int DraftQShift(int e, int I, int bits) { return (e & 1) * 16 + ((e / 2) / DraftQLoads(I, bits)) % (16 / bits) * bits; }

// The clip ratios of the 16 scale trials.
inline constexpr int kDraftQTrials = 16;
inline constexpr std::array<float, kDraftQTrials> kDraftQClip = [] {
  std::array<float, kDraftQTrials> clip{};
  for (int k = 0; k < kDraftQTrials; ++k) clip[k] = 1.f - 0.03f * k;
  return clip;
}();

// Quantizes rows: per load, the scale with the least squared error among 16 clip ratios of the absolute maximum.
// The engine builds for plain x86-64, so the choice of the AVX2 or AVX-512 code is at run time. All paths do the same
// float32 operations on each element and add the errors of a trial in element order: words and scales are bit-equal.
struct DraftQuantizer {
  // Tests: 1 or 8 forces a path with fewer trials side by side, so a test can compare the paths on one host.
  static std::atomic<int>& MostLanes() {
    static std::atomic<int> most{kDraftQTrials};
    return most;
  }
  // The trials that run side by side: 16 (AVX-512), 8 (AVX2) or 1 (the plain path).
  static int Lanes() {
#ifdef DRAFTQ_X86_VECTOR
    static const int supported = !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("f16c") ? 1
                                 : __builtin_cpu_supports("avx512f")                                ? 16
                                                                                                    : 8;
    return std::min(supported, MostLanes().load(std::memory_order_relaxed));
#else
    return 1;
#endif
  }

  static void PlainRow(const float* w, int I, int bits, uint32_t* words, _Float16* scales) noexcept {
    const int levels = 1 << bits, L = DraftQLoads(I, bits), n = 128 / bits;
    const float c = DraftQCenter(bits);
    std::fill(words, words + DraftQWords(I, bits), 0u);
    float x[64];
    int at[64];
    for (int g = 0; g < L; ++g) {
      for (int i = 0; i < n; ++i) at[i] = 2 * ((i / 2) * L + g) + (i & 1), x[i] = w[at[i]];
      float amax = 0.f;
      for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
      float best_s = 0.f, best_err = std::numeric_limits<float>::infinity();
      if (amax > 0.f && std::isfinite(amax)) {
        for (const float clip : kDraftQClip) {
          // The scale is rounded to fp16 first, so the error is the one of the stored value.
          const float s = float(_Float16(amax / c * clip));
          if (!(s > 0.f)) continue;
          float err = 0.f;
          for (int i = 0; i < n; ++i) {
            const float q = std::clamp(std::nearbyint(x[i] / s + c), 0.f, float(levels - 1));
            const float d = x[i] - (q - c) * s;
            err += d * d;
          }
          if (err < best_err) best_err = err, best_s = s;
        }
      }
      scales[g] = _Float16(best_s);
      for (int i = 0; i < n; ++i) {
        const uint32_t q = best_s > 0.f ? uint32_t(std::clamp(std::nearbyint(x[i] / best_s + c), 0.f, float(levels - 1)))
                                        : uint32_t(c + 0.5f);
        words[DraftQWord(at[i], I, bits)] |= q << DraftQShift(at[i], I, bits);
      }
    }
  }

#ifdef DRAFTQ_X86_VECTOR
  // The first scale with the least error, or 0 when no trial has a usable scale.
  static float LeastError(const float* s, const float* err) noexcept {
    float best_s = 0.f, best_err = std::numeric_limits<float>::infinity();
    for (int k = 0; k < kDraftQTrials; ++k)
      if (s[k] > 0.f && err[k] < best_err) best_err = err[k], best_s = s[k];
    return best_s;
  }
  // The trials of one load of n elements, with a lane for each, so each lane adds its errors in element order.
  // full: the scale of clip ratio 1. max(0, v) and min(top, v) give v back for a NaN, as std::clamp does.
  // No FMA here or in the build flags (-ffp-contract with an FMA target): it rounds differently.
  [[gnu::target("avx2,f16c")]] static float BestScale8(const float* x, int n, int bits, float full) noexcept {
    const __m256 c = _mm256_set1_ps(DraftQCenter(bits)), top = _mm256_set1_ps(float((1 << bits) - 1));
    const __m256 zero = _mm256_setzero_ps(), peak = _mm256_set1_ps(full);
    const __m256 clip0 = _mm256_loadu_ps(kDraftQClip.data()), clip1 = _mm256_loadu_ps(kDraftQClip.data() + 8);
    constexpr int kNearest = _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC;
    constexpr int kToHalf = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    const __m256 s0 = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_mul_ps(peak, clip0), kToHalf));
    const __m256 s1 = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_mul_ps(peak, clip1), kToHalf));
    __m256 err0 = zero, err1 = zero;
    for (int i = 0; i < n; ++i) {
      const __m256 v = _mm256_broadcast_ss(x + i);
      __m256 q0 = _mm256_round_ps(_mm256_add_ps(_mm256_div_ps(v, s0), c), kNearest);
      __m256 q1 = _mm256_round_ps(_mm256_add_ps(_mm256_div_ps(v, s1), c), kNearest);
      q0 = _mm256_min_ps(top, _mm256_max_ps(zero, q0));
      q1 = _mm256_min_ps(top, _mm256_max_ps(zero, q1));
      const __m256 d0 = _mm256_sub_ps(v, _mm256_mul_ps(_mm256_sub_ps(q0, c), s0));
      const __m256 d1 = _mm256_sub_ps(v, _mm256_mul_ps(_mm256_sub_ps(q1, c), s1));
      err0 = _mm256_add_ps(err0, _mm256_mul_ps(d0, d0));
      err1 = _mm256_add_ps(err1, _mm256_mul_ps(d1, d1));
    }
    alignas(32) float s[kDraftQTrials], err[kDraftQTrials];
    _mm256_store_ps(s, s0), _mm256_store_ps(s + 8, s1);
    _mm256_store_ps(err, err0), _mm256_store_ps(err + 8, err1);
    return LeastError(s, err);
  }
  // As BestScale8. An AVX-512 target has FMA, and compilers can join a product and a sum of intrinsics. The empty asm
  // after each product stops that for every compiler and flag.
  [[gnu::target("avx512f")]] static float BestScale16(const float* x, int n, int bits, float full) noexcept {
    const __m512 c = _mm512_set1_ps(DraftQCenter(bits)), top = _mm512_set1_ps(float((1 << bits) - 1));
    const __m512 zero = _mm512_setzero_ps();
    constexpr int kNearest = _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC;
    constexpr int kToHalf = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    const __m512 s = _mm512_cvtph_ps(
        _mm512_cvtps_ph(_mm512_mul_ps(_mm512_set1_ps(full), _mm512_loadu_ps(kDraftQClip.data())), kToHalf));
    __m512 err = zero;
    for (int i = 0; i < n; ++i) {
      const __m512 v = _mm512_set1_ps(x[i]);
      __m512 q = _mm512_roundscale_ps(_mm512_add_ps(_mm512_div_ps(v, s), c), kNearest);
      q = _mm512_min_ps(top, _mm512_max_ps(zero, q));
      __m512 level = _mm512_mul_ps(_mm512_sub_ps(q, c), s);
      asm("" : "+v"(level));
      const __m512 d = _mm512_sub_ps(v, level);
      __m512 square = _mm512_mul_ps(d, d);
      asm("" : "+v"(square));
      err = _mm512_add_ps(err, square);
    }
    alignas(64) float scales[kDraftQTrials], errors[kDraftQTrials];
    _mm512_store_ps(scales, s), _mm512_store_ps(errors, err);
    return LeastError(scales, errors);
  }
  // q4 and q2 only.
  [[gnu::target("avx2,f16c")]] static void VectorRow(const float* w, int I, int bits, uint32_t* words,
                                                     _Float16* scales, bool wide) noexcept {
    const int L = DraftQLoads(I, bits), n = 128 / bits;
    const float center = DraftQCenter(bits);
    const __m256 c = _mm256_set1_ps(center), zero = _mm256_setzero_ps(), top = _mm256_set1_ps(float((1 << bits) - 1));
    constexpr int kNearest = _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC;
    constexpr int kToHalf = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    // Shifts of 8 elements in a row (4 pairs, the odd element 16 bits up); in q2, a word takes two such vectors.
    const __m256i pair = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3), odd = _mm256_setr_epi32(0, 16, 0, 16, 0, 16, 0, 16);
    const __m256i shift = _mm256_add_epi32(_mm256_mullo_epi32(pair, _mm256_set1_epi32(bits)), odd);
    const int per_word = 32 / bits;
    std::fill(words, words + DraftQWords(I, bits), 0u);
    alignas(32) float x[64];
    for (int g = 0; g < L; ++g) {
      for (int q = 0; q < n / 2; ++q) std::memcpy(x + 2 * q, w + 2 * (q * L + g), 2 * sizeof(float));
      __m256 peak = zero;
      for (int i = 0; i < n; i += 8)
        peak = _mm256_max_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), _mm256_load_ps(x + i)), peak);  // skips a NaN
      alignas(32) float lanes[8];
      _mm256_store_ps(lanes, peak);
      const float amax = *std::max_element(lanes, lanes + 8);
      float best_s = 0.f;
      if (amax > 0.f && std::isfinite(amax))
        best_s = wide ? BestScale16(x, n, bits, amax / center) : BestScale8(x, n, bits, amax / center);
      const __m128i half = _mm_cvtps_ph(_mm_set_ss(best_s), kToHalf);
      std::memcpy(scales + g, &half, sizeof(_Float16));
      const __m256 best = _mm256_set1_ps(best_s);
      for (int i = 0; i < n; i += 8) {
        __m256i q = _mm256_set1_epi32(int(center + 0.5f));
        if (best_s > 0.f) {
          const __m256 level = _mm256_round_ps(_mm256_add_ps(_mm256_div_ps(_mm256_load_ps(x + i), best), c), kNearest);
          q = _mm256_cvttps_epi32(_mm256_min_ps(top, _mm256_max_ps(zero, level)));
        }
        q = _mm256_sllv_epi32(q, shift);
        __m128i word = _mm_or_si128(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        word = _mm_or_si128(word, _mm_unpackhi_epi64(word, word));
        word = _mm_or_si128(word, _mm_shuffle_epi32(word, 1));
        words[4 * g + i / per_word] |= uint32_t(_mm_cvtsi128_si32(word)) << (i % per_word / 2 * bits);
      }
    }
  }
  [[gnu::target("avx2,f16c")]] static void VectorFloats(const _Float16* in, int n, float* out) noexcept {
    int i = 0;
    for (; i + 8 <= n; i += 8)
      _mm256_storeu_ps(out + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i))));
    for (; i < n; ++i) out[i] = float(in[i]);
  }
#endif

  static void Row(const float* w, int I, int bits, uint32_t* words, _Float16* scales) noexcept {
#ifdef DRAFTQ_X86_VECTOR
    if (const int lanes = Lanes(); (bits == 4 || bits == 2) && lanes > 1)
      return VectorRow(w, I, bits, words, scales, lanes == 16);
#endif
    PlainRow(w, I, bits, words, scales);
  }
  static void Floats(const _Float16* in, int n, float* out) noexcept {
#ifdef DRAFTQ_X86_VECTOR
    if (Lanes() > 1) return VectorFloats(in, n, out);
#endif
    for (int i = 0; i < n; ++i) out[i] = float(in[i]);
  }
};

// words: DraftQWords(I, bits) (overwritten); scales: DraftQScales(I, bits) fp16 values.
inline void DraftQuantRow(const float* w, int I, int bits, uint32_t* words, _Float16* scales) {
  DraftQuantizer::Row(w, I, bits, words, scales);
}

// Helper threads that stay between calls: a draft head that grows quantizes one 128-row block at a time, and a thread
// start costs more than its share of such a block. One caller at a time. The threads sleep while no call runs.
class DraftQuantPool {
 public:
  // Throws std::system_error when a thread cannot start; the threads that did start end first.
  explicit DraftQuantPool(int helpers) {
    try {
      threads_.reserve(size_t(std::max(helpers, 0)));
      while (int(threads_.size()) < helpers) threads_.emplace_back([this] { Help(); });
    } catch (...) {
      Stop();
      throw;
    }
  }
  ~DraftQuantPool() { Stop(); }
  DraftQuantPool(const DraftQuantPool&) = delete;
  DraftQuantPool& operator=(const DraftQuantPool&) = delete;
  size_t Helpers() const { return threads_.size(); }

  // Calls run(item) once for each item below `count`, on this thread and the helpers, and comes back when each call
  // ended. `run` must not throw. A helper that wakes after the last item was taken does not delay the return.
  template <class Run>
  void ForEach(size_t count, const Run& run) {
    static_assert(noexcept(run(size_t(0))), "an item must not throw on a helper thread");
    const Job job{&run, [](const void* self, size_t item) noexcept { (*static_cast<const Run*>(self))(item); }, count};
    if (threads_.empty() || count < 2) {
      for (size_t item = 0; item < count; ++item) job.call(job.run, item);
      return;
    }
    {
      std::lock_guard lock(mutex_);
      job_ = &job;
      next_.store(0, std::memory_order_relaxed);
    }
    work_.notify_all();
    Take(job);
    std::unique_lock lock(mutex_);
    job_ = nullptr;  // before the wait: a late helper finds no job
    done_.wait(lock, [this] { return !busy_; });
  }

 private:
  struct Job {
    const void* run;
    void (*call)(const void*, size_t) noexcept;
    size_t count;
  };
  void Take(const Job& job) noexcept {
    for (size_t item; (item = next_.fetch_add(1, std::memory_order_relaxed)) < job.count;) job.call(job.run, item);
  }
  void Help() {
    std::unique_lock lock(mutex_);
    for (;;) {
      work_.wait(lock, [this] { return stop_ || (job_ && next_.load(std::memory_order_relaxed) < job_->count); });
      if (stop_) return;
      const Job& job = *job_;
      ++busy_;
      lock.unlock();
      Take(job);
      lock.lock();
      if (!--busy_) done_.notify_one();
    }
  }
  void Stop() noexcept {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    work_.notify_all();
    for (auto& thread : threads_) thread.join();
    threads_.clear();
  }

  std::mutex mutex_;
  std::condition_variable work_, done_;
  const Job* job_ = nullptr;
  std::atomic<size_t> next_ = 0;
  size_t busy_ = 0;
  bool stop_ = false;
  std::vector<std::thread> threads_;
};

// Quantizes `rows` fp16 rows of kHidden inputs: row r goes to words + r * DraftQWords and scales + r * DraftQScales.
inline void DraftQuantRows(DraftQuantPool& pool, const _Float16* dense, size_t rows, int bits, uint32_t* words,
                           _Float16* scales) {
  constexpr size_t kRows = 8;  // rows of one item
  const size_t wpr = size_t(DraftQWords(kHidden, bits)), ng = size_t(DraftQScales(kHidden, bits));
  pool.ForEach((rows + kRows - 1) / kRows, [&](size_t item) noexcept {
    float w[kHidden];
    for (size_t row = item * kRows; row < std::min(rows, (item + 1) * kRows); ++row) {
      DraftQuantizer::Floats(dense + row * kHidden, kHidden, w);
      DraftQuantizer::Row(w, kHidden, bits, words + row * wpr, scales + row * ng);
    }
  });
}

// Reorders q2 rows into 512 B WMMA tile pairs: [tile of 16 rows][load pair][lane 0..15 = even load, 16..31 = odd load].
inline void DraftQ2TilePairs(DraftQuantPool& pool, const uint32_t* words, const _Float16* scales, size_t rows,
                             uint32_t* tile_words, _Float16* tile_scales) {
  constexpr int L = DraftQLoads(kHidden, 2), kPairs = L / 2;
  pool.ForEach(rows / 16, [&](size_t tile) noexcept {
    for (int gp = 0; gp < kPairs; ++gp)
      for (int r16 = 0; r16 < 16; ++r16) {
        const size_t src = (tile * 16 + r16) * L + gp * 2, dst = (tile * kPairs + gp) * 32 + r16;
        for (const size_t odd : {size_t(0), size_t(1)}) {
          std::memcpy(tile_words + (dst + odd * 16) * 4, words + (src + odd) * 4, 4 * sizeof(uint32_t));
          tile_scales[dst + odd * 16] = scales[src + odd];
        }
      }
  });
}

// The host work of a head that starts or grows. The buffers stay between calls, without a clear: a head that grows
// adds a few blocks between decode steps, and new pages for each call cost more than the copy into them.
class DraftQuantStage {
 public:
  static constexpr int kChunk = 32;  // blocks of one pass: 21 MB of fp16 rows

  // For each chunk of at most kChunk of the `blocks` blocks: read(first block, blocks, rows) fills the fp16 rows, and
  // write(first row, rows, words, scales) stores the quantized rows. tiled (q2 only): as DraftQ2TilePairs orders them.
  template <class Read, class Write>
  void Run(DraftQuantPool& pool, int blocks, int bits, bool tiled, const Read& read, const Write& write) {
    const size_t most = size_t(std::clamp(blocks, 0, kChunk)) * 128;
    dense_.Reserve(most * kHidden);
    words_.Reserve(most * size_t(DraftQWords(kHidden, bits)));
    scales_.Reserve(most * size_t(DraftQScales(kHidden, bits)));
    if (tiled) tile_words_.Reserve(words_.size), tile_scales_.Reserve(scales_.size);
    for (int first = 0; first < blocks; first += kChunk) {
      const int count = std::min(kChunk, blocks - first);
      const size_t rows = size_t(count) * 128;
      read(first, count, dense_.data.get());
      DraftQuantRows(pool, dense_.data.get(), rows, bits, words_.data.get(), scales_.data.get());
      if (tiled)
        DraftQ2TilePairs(pool, words_.data.get(), scales_.data.get(), rows, tile_words_.data.get(), tile_scales_.data.get());
      const auto& words = tiled ? tile_words_ : words_;
      const auto& scales = tiled ? tile_scales_ : scales_;
      write(size_t(first) * 128, rows, words.data.get(), scales.data.get());
    }
  }

 private:
  template <class T>
  struct Buffer {
    std::unique_ptr<T[]> data;
    size_t size = 0;
    void Reserve(size_t n) {
      if (n <= size) return;
      size = 0;
      data.reset();  // before the new buffer: the old values are not needed
      data = std::make_unique_for_overwrite<T[]>(n);
      size = n;
    }
  };
  Buffer<_Float16> dense_, scales_, tile_scales_;
  Buffer<uint32_t> words_, tile_words_;
};

// The stored code and value of element e.
inline uint32_t DraftQCode(const uint32_t* words, int e, int I, int bits) {
  return (words[DraftQWord(e, I, bits)] >> DraftQShift(e, I, bits)) & ((1u << bits) - 1);
}
inline float DraftQValue(const uint32_t* words, const _Float16* scales, int e, int I, int bits) {
  return (float(DraftQCode(words, e, I, bits)) - DraftQCenter(bits)) * float(scales[DraftQGroup(e, I, bits)]);
}

// The arithmetic of one row (draft_quant.h DraftQGemvKernel, up to the fp32 order inside a load): per load, fp16
// (q - c) times fp16 x summed in fp32, times the load's scale; the loads summed in order.
inline float DraftQDotRef(const uint32_t* words, const _Float16* scales, const _Float16* x, int I, int bits) {
  const int L = DraftQLoads(I, bits);
  float total = 0.f;
  for (int g = 0; g < L; ++g) {
    float part = 0.f;
    for (int q = 0; q < 64 / bits; ++q)
      for (int half = 0; half < 2; ++half) {
        const int e = 2 * (q * L + g) + half;
        part += float(_Float16(float(DraftQCode(words, e, I, bits)) - DraftQCenter(bits))) * float(x[e]);
      }
    total += part * float(scales[g]);
  }
  return total;
}

// The order of the rescoring: block a comes before block b when its coarse maximum is larger, or equal with the
// lower index. NaN counts as -inf. The rescoring takes the blocks of rank 0 .. kDraftQBlocks - 1.
DRAFTQ_HD inline bool DraftQBefore(float a, int ia, float b, int ib) {
  const float x = a == a ? a : -INFINITY, y = b == b ? b : -INFINITY;
  return x > y || (x == y && ia < ib);
}

// Rank of block j among n block maxima (the number of blocks before it); stops counting at `cap`.
DRAFTQ_HD inline int DraftQRank(const float* maxima, int n, int j, int cap) {
  int rank = 0;
  for (int k = 0; k < n && rank < cap; ++k) rank += k != j && DraftQBefore(maxima[k], k, maxima[j], j);
  return rank;
}

// EXL3 bit-widths supported by DraftQuantHead rescoring and dense-row unpacking (matches ValidateLinear).
constexpr bool DraftQuantSupportedK(int k) { return k >= 3 && k <= 8; }

template <class Fn>
inline bool DispatchDraftQuantK(int k, Fn&& fn) {
  switch (k) {
    case 8: fn.template operator()<8>(); return true;
    case 7: fn.template operator()<7>(); return true;
    case 6: fn.template operator()<6>(); return true;
    case 5: fn.template operator()<5>(); return true;
    case 4: fn.template operator()<4>(); return true;
    case 3: fn.template operator()<3>(); return true;
    default: return false;
  }
}

}  // namespace crucible
