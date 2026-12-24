#include "../engine/layers/qsa_numerics.h"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>
using namespace crucible;

template<class F> void Reject(F run) {
  bool rejected = false;
  try { run(); } catch (const std::exception&) { rejected = true; }
  assert(rejected);
}

void AllocationTest() {
  for (int fail = 0; fail < 4; ++fail) {
    std::map<void*, size_t> live;
    int calls = 0;
    Reject([&] {
      CacheBufferTransaction tx({32, 64, 128, 256}, [&](size_t bytes) -> void* {
        if (calls++ == fail) return nullptr;
        void* p = new char[bytes]; live[p] = bytes; return p;
      }, [&](void* p) { assert(live.erase(p) == 1); delete[] static_cast<char*>(p); });
    });
    assert(live.empty());
  }
  std::map<void*, size_t> live;
  auto alloc = [&](size_t bytes) { void* p = new char[bytes]; live[p] = bytes; return p; };
  auto release = [&](void* p) { assert(live.erase(p) == 1); delete[] static_cast<char*>(p); };
  Reject([&] { CacheBufferTransaction tx({1, 2, 3, 4}, alloc, release); throw std::runtime_error("publish"); });
  assert(live.empty());
  std::array<void*, 4> owned;
  { CacheBufferTransaction tx({1, 2, 3, 4}, alloc, release); owned = tx.Pointers(); tx.Commit(); }
  assert(live.size() == 4);
  for (void* p : owned) release(p);
}

// Review M1 round 3 L-1: a release that fails must not stop the others; the loop frees every buffer first.
void ReleaseFailureTest() {
  std::map<void*, size_t> live;
  int calls = 0;
  void* first = nullptr;
  Reject([&] {
    CacheBufferTransaction tx({1, 2, 3, 4}, [&](size_t bytes) -> void* {
      if (calls++ == 3) return nullptr;
      void* p = new char[bytes]; live[p] = bytes; if (!first) first = p; return p;
    }, [&](void* p) {
      if (p == first) throw std::runtime_error("release failed");
      assert(live.erase(p) == 1); delete[] static_cast<char*>(p);
    });
  });
  assert(live.size() == 1 && live.count(first) == 1);
  delete[] static_cast<char*>(first);
}

void LifetimeTest() {
  for (int pos : {0, 1, 2, 3, 13, 14, 15, 16, 1023, 65535, 131071}) {
    for (int rows : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 2048}) {
      std::vector<int> ring(kQsaRawSlots * kQsaRawDim, -1);
      for (int p = std::max(0, pos - kQsaRawSlots); p < pos; ++p)
        for (int j = 0; j < kQsaRawDim; ++j) ring[QsaRawOffset(kQsaRawSlots, p, j)] = p * 128 + j;
      if (!QsaRawUsesChunk(kQsaRawSlots, rows))
        for (int p = pos; p < pos + rows; ++p)
          for (int j = 0; j < 128; ++j) ring[QsaRawOffset(kQsaRawSlots, p, j)] = p * 128 + j;
      for (int b = pos / 4; b < (pos + rows) / 4; ++b)
        for (int t = 0; t < 4; ++t) for (int j = 0; j < 128; ++j) {
          const int p = b * 4 + t;
          const int value = QsaRawFromChunk(kQsaRawSlots, rows, pos, p) ? p * 128 + j
                            : ring[QsaRawOffset(kQsaRawSlots, p, j)];
          assert(value == p * 128 + j);
        }
      if (QsaRawUsesChunk(kQsaRawSlots, rows))
        for (int p = pos + std::max(0, rows - kQsaRawSlots); p < pos + rows; ++p)
          for (int j = 0; j < 128; ++j) ring[QsaRawOffset(kQsaRawSlots, p, j)] = p * 128 + j;
      const int keep_begin = rows <= 8 ? 1 : rows;
      for (int keep = keep_begin; keep <= rows; ++keep)
        for (int p = std::max(0, (pos + keep) / 4 * 4); p < pos + keep; ++p)
          for (int j = 0; j < 128; ++j) assert(ring[QsaRawOffset(kQsaRawSlots, p, j)] == p * 128 + j);
    }
  }
}

void TestQsaFlatPrefix() {
  std::vector<int32_t> ids;
  assert(!QsaFlatPrefix(ids, 1));
  for (int first : {0, 7, 255, 256, 511, 65535, 65536, -1}) {
    ids.clear();
    for (int n = 1; n <= 257; ++n) {
      ids.push_back(first + n - 1);
      const bool fits = first >= 0 && first < 65536 && first / 256 == ids.back() / 256;
      for (int end : {64 * n - 63, 64 * n}) assert(QsaFlatPrefix(ids, end) == fits);
      assert(!QsaFlatPrefix(ids, 64 * n + 1));
      if (n > 1) {
        ++ids[n / 2];
        assert(!QsaFlatPrefix(ids, 64 * n));
        assert(QsaFlatPrefix(ids, 1) == (first >= 0 && first < 65536));
        --ids[n / 2];
      }
    }
  }
  assert(!QsaFlatPrefix(ids, 0));
}

int main() {
  TestQsaFlatPrefix();
  assert(CompactStateFlag(nullptr) && !CompactStateFlag("0") && CompactStateFlag("1"));
  Reject([] { CompactStateFlag("yes"); });
  // Compact state is default on (unset or 1); 0 opts out to full storage, and malformed values still fail.
  assert(EngineCompactState(nullptr) && !EngineCompactState("0") && EngineCompactState("1"));
  Reject([] { EngineCompactState("yes"); });
  Reject([] { EngineCompactState(""); });
  assert(!CacheAllocationFits(9, 1, 9));
  assert(!CacheAllocationFits(10, 2, 9));
  assert(CacheAllocationFits(10, 1, 9));
  assert(CacheAllocationFits(size_t(-1), 1, 9));
  for (int ctx : {1, 127, 128, 129, 16384, 65536, 131072, 262144}) {
    const auto full = QsaCacheBytes(ctx, false), bounded = QsaCacheBytes(ctx, true);
    assert(full[0] == size_t(ctx) * 1024 && full[1] == full[0]);
    assert(full[2] == size_t(ctx) * 512 && bounded[2] == 8192);
    assert(full[3] == size_t((ctx + 127) / 128) * 16384);
    assert(QsaRawSnapshotBytes(16, ctx) == 8192 && QsaRawSnapshotBytes(16, 0) == 0);
    assert(QsaRawSnapshotBytes(0, ctx) == size_t(ctx) * 512);
    const size_t one_bounded = bounded[0] + bounded[1] + bounded[2] + bounded[3];
    assert(QsaSequenceCacheBytes(ctx, false, false) == QsaSequenceCacheBytes(ctx, false, true));
    assert(QsaSequenceCacheBytes(ctx, true, true) - QsaSequenceCacheBytes(ctx, true, false) == one_bounded);
    if (ctx >= 16)
      assert(QsaSequenceCacheBytes(ctx, false, true) - QsaSequenceCacheBytes(ctx, true, true)
             == size_t(kLayers / kQsaPeriod + 1) * (ctx - 16) * 512);
    // Serve admission charges the lazy MTP cache, so a later promotion cannot fail on memory.
    for (bool compact : {false, true})
      assert(ServeQsaCacheBytes(ctx, compact) == QsaSequenceCacheBytes(ctx, compact, true));
    assert(ServeQsaCacheBytes(ctx, true) > QsaSequenceCacheBytes(ctx, true, false));
    // Admission also charges the MTP cache that an existing compact slot still lacks.
    assert(MissingMtpCacheBytes(ctx, true, false) == QsaSequenceCacheBytes(ctx, true, true) - QsaSequenceCacheBytes(ctx, true, false));
    assert(MissingMtpCacheBytes(ctx, true, true) == 0 && MissingMtpCacheBytes(ctx, false, false) == 0);
  }
  assert(ServeQsaCacheBytes(262144, true, 262144, 0, true) - ServeQsaCacheBytes(262144, true, 37120, 0, true)
         == 225024ull * 2112);
  // the MTP cache holds its own row count; the trunk caches keep the context.
  for (int ctx : {32768, 106496, 131072, 196608, 262144})
    for (bool compact : {false, true}) {
      const int rows = std::min(ctx, 33280);
      assert(QsaSequenceCacheBytes(ctx, compact, true, ctx) == QsaSequenceCacheBytes(ctx, compact, true));
      assert(ServeQsaCacheBytes(ctx, compact, ctx) == ServeQsaCacheBytes(ctx, compact));
      assert(QsaSequenceCacheBytes(ctx, true, false, rows) == QsaSequenceCacheBytes(ctx, true, false));
      const size_t saved = ServeQsaCacheBytes(ctx, compact) - ServeQsaCacheBytes(ctx, compact, rows);
      assert(saved == size_t(ctx - rows) * (compact ? 2176 : 2688));
      assert(MissingMtpCacheBytes(rows, true, false) ==
             QsaSequenceCacheBytes(ctx, true, true, rows) - QsaSequenceCacheBytes(ctx, true, false, rows));
    }
  assert(ServeQsaCacheBytes(196608, false) - ServeQsaCacheBytes(196608, false, 33280) == 439025664ull);
  Reject([] { QsaSequenceCacheBytes(1024, false, true, 1025); });
  Reject([] { QsaSequenceCacheBytes(1024, false, true, 0); });
  Reject([] { QsaCacheBytes(0, true); });
  // YaRN contexts: the storage formula holds to 1,048,576; the mode decides the cap.
  assert(QsaCacheBytes(524288, true)[0] == size_t(524288) * 1024 && QsaCacheBytes(1048576, false)[2] == size_t(1048576) * 512);
  Reject([] { QsaCacheBytes(1048577, true); });

  // Runtime per-checkpoint BF16 ik_pool policy (EXL3 auto-enabled, FP8 strictly FP32, CRUCIBLE_EXACT=1 forces FP32).
  assert(ResolveQsaPoolBf16(nullptr, false, false) == true);   // EXL3 + unset -> BF16
  assert(ResolveQsaPoolBf16("", false, false) == true);        // EXL3 + empty -> BF16
  assert(ResolveQsaPoolBf16("auto", false, false) == true);    // EXL3 + auto -> BF16
  assert(ResolveQsaPoolBf16(nullptr, false, true) == false);   // FP8 + unset -> FP32 (never BF16 in auto)
  assert(ResolveQsaPoolBf16("auto", false, true) == false);    // FP8 + auto -> FP32 (review M4)
  assert(ResolveQsaPoolBf16("0", false, false) == false);      // EXL3 + 0 -> FP32 rollback
  assert(ResolveQsaPoolBf16("1", false, true) == true);        // FP8 + 1 -> BF16 opt-in
  assert(ResolveQsaPoolBf16("1", true, false) == false);       // CRUCIBLE_EXACT=1 forces FP32
  assert(ResolveQsaPoolBf16("auto", true, false) == false);    // CRUCIBLE_EXACT=1 forces FP32
  for (const char* bad : {"2", "yes", "true", " 1", "on", "fp32"}) {
    Reject([&] { ResolveQsaPoolBf16(bad, false, false); });
    Reject([&] { ResolveQsaPoolBf16(bad, true, false); });
  }
  // numerics.h checks the text without the QSA geometry. It must refuse what the resolvers refuse, in the same words.
  const auto fault = [](auto call) -> std::string {
    try { call(); } catch (const std::invalid_argument& e) { return e.what(); }
    return "";
  };
  for (const char* text : {(const char*)nullptr, "", "0", "1", "2", "auto", "AUTO", " 1", "on", "bf16", "fp16", "fp32", "q8",
                           "Q8", "q8 ", "q8-q4_1", "q8-q4_0", "q4_1"}) {
    assert(fault([&] { CheckQsaPoolBf16Text(text); }) == fault([&] { (void)ResolveQsaPoolBf16(text, false, false); }));
    assert(fault([&] { CheckQsaKvQuantText(text); }) == fault([&] { (void)ResolveQsaKvQuant(text, false); }));
  }
  assert(!fault([] { CheckQsaPoolBf16Text("q8"); }).empty() && !fault([] { CheckQsaKvQuantText("auto"); }).empty());
  // Regression M1: invalid CRUCIBLE_QSA_POOL_BF16 must fail even when CRUCIBLE_EXACT=1 is set.
  {
    setenv("CRUCIBLE_EXACT", "1", 1);
    setenv("CRUCIBLE_QSA_POOL_BF16", "bogus", 1);
    Reject([] { (void)QsaPoolBf16FromEnv(false); });
    Reject([] { ValidateNumericsSwitches(); });
    setenv("CRUCIBLE_QSA_POOL_BF16", "1", 1);
    assert(QsaPoolBf16FromEnv(false) == false);  // CRUCIBLE_EXACT=1 overrides valid "1" to FP32
    ValidateNumericsSwitches();
    unsetenv("CRUCIBLE_QSA_POOL_BF16");
    unsetenv("CRUCIBLE_EXACT");
  }

  // Runtime BF16 vs FP32 pool sizing & tile byte offsets inside one binary.
  assert(QsaPoolTileBytes(false) == 16384 && QsaPoolTileBytes(true) == 8192);
  assert(QsaPoolBytes(262144, false) == 2048ull * 16384 && QsaPoolBytes(262144, true) == 2048ull * 8192);
  assert(QsaCacheBytes(262144, true, true)[3] == QsaCacheBytes(262144, true, false)[3] / 2);
  assert(QsaSnapshotSpans(0, 16, 256, true)[3].bytes == 2 * 8192);
  assert(QsaSnapshotSpans(0, 16, 256, false)[3].bytes == 2 * 16384);
  assert(QsaSequenceCacheBytes(262144, true, true, 262144, 0, true) <
         QsaSequenceCacheBytes(262144, true, true, 262144, 0, false));
  assert(ServeQsaCacheBytes(262144, true, 262144, 0, false) -
             ServeQsaCacheBytes(262144, true, 262144, 0, true) ==
         size_t(kLayers / kQsaPeriod + 1) * (QsaPoolBytes(262144, false) - QsaPoolBytes(262144, true)));
  uint8_t dummy[32768] = {};
  assert(static_cast<const uint8_t*>(QsaPoolTilePtr(dummy, 2, true)) == dummy + 2 * 8192);
  assert(static_cast<const uint8_t*>(QsaPoolTilePtr(dummy, 2, false)) == dummy + 2 * 16384);

  // Runtime CRUCIBLE_QSA_KV_QUANT policy & inline Q8_0-g32 / hybrid Q8_0-K + Q4_1-V sizing.
  assert(KvqPositionBytes(kQsaKvLayoutFp16) == 1024);
  assert(KvqPositionBytes(kQsaKvLayoutQ8) == 544);
  Reject([] { (void)KvqPositionBytes(kQsaKvLayoutQ8Q4_1); });  // asymmetric: must use KvqLayoutDesc
  Reject([] { (void)KvqPositionBytes(2); });
  Reject([] { (void)KvqPositionBytes(-1); });
  assert(KvqKPositionBytes(kQsaKvLayoutQ8Q4_1) == 544);
  assert(KvqVPositionBytes(kQsaKvLayoutQ8Q4_1) == 320);
  assert(KvqTotalPositionBytes(kQsaKvLayoutQ8Q4_1) == 864);
  assert(ResolveQsaKvQuant(nullptr, false) == kQsaKvLayoutFp16);
  assert(ResolveQsaKvQuant("", false) == kQsaKvLayoutFp16);
  assert(ResolveQsaKvQuant("fp16", false) == kQsaKvLayoutFp16);
  assert(ResolveQsaKvQuant("q8", false) == kQsaKvLayoutQ8);
  assert(ResolveQsaKvQuant("q8-q4_1", false) == kQsaKvLayoutQ8Q4_1);
  assert(ResolveQsaKvQuant("q8", true) == kQsaKvLayoutFp16);       // CRUCIBLE_EXACT=1 forces fp16
  assert(ResolveQsaKvQuant("q8-q4_1", true) == kQsaKvLayoutFp16);  // CRUCIBLE_EXACT=1 forces fp16
  for (const char* bad : {"fp8", "q4", "q4_0", "q8-q4_0", "int8", "1", "0", "auto", "Q8"}) {
    Reject([&] { (void)ResolveQsaKvQuant(bad, false); });
    Reject([&] { (void)ResolveQsaKvQuant(bad, true); });
  }
  {
    setenv("CRUCIBLE_EXACT", "1", 1);
    setenv("CRUCIBLE_QSA_KV_QUANT", "bogus", 1);
    Reject([] { (void)QsaKvLayoutFromEnv(); });
    Reject([] { ValidateNumericsSwitches(); });
    setenv("CRUCIBLE_QSA_KV_QUANT", "q8", 1);
    assert(QsaKvLayoutFromEnv() == kQsaKvLayoutFp16);
    ValidateNumericsSwitches();
    setenv("CRUCIBLE_QSA_KV_QUANT", "q8-q4_1", 1);
    assert(QsaKvLayoutFromEnv() == kQsaKvLayoutFp16);
    ValidateNumericsSwitches();
    unsetenv("CRUCIBLE_EXACT");
    assert(QsaKvLayoutFromEnv() == kQsaKvLayoutQ8Q4_1);
    setenv("CRUCIBLE_QSA_KV_QUANT", "q8", 1);
    assert(QsaKvLayoutFromEnv() == kQsaKvLayoutQ8);
    unsetenv("CRUCIBLE_QSA_KV_QUANT");
    assert(QsaKvLayoutFromEnv() == kQsaKvLayoutFp16);
  }
  {
    const auto fp16 = QsaCacheBytes(262144, true, false, kQsaKvLayoutFp16);
    const auto q8 = QsaCacheBytes(262144, true, false, kQsaKvLayoutQ8);
    const auto q84 = QsaCacheBytes(262144, true, false, kQsaKvLayoutQ8Q4_1);
    assert(q8[0] == size_t(262144) * 544 && q8[1] == q8[0]);
    assert(q84[0] == size_t(262144) * 544 && q84[1] == size_t(262144) * 320);
    assert(q8[2] == fp16[2] && q8[3] == fp16[3]);
    assert(q84[2] == fp16[2] && q84[3] == fp16[3]);
    assert(QsaSnapshotSpans(kQsaKvLayoutQ8, 16, 256, true)[0].bytes == 256ull * 544);
    assert(QsaSnapshotSpans(kQsaKvLayoutQ8, 16, 256, true)[1].unit_bytes == 544);
    assert(QsaSnapshotSpans(kQsaKvLayoutQ8Q4_1, 16, 256, true)[0].bytes == 256ull * 544);
    assert(QsaSnapshotSpans(kQsaKvLayoutQ8Q4_1, 16, 256, true)[0].unit_bytes == 544);
    assert(QsaSnapshotSpans(kQsaKvLayoutQ8Q4_1, 16, 256, true)[1].bytes == 256ull * 320);
    assert(QsaSnapshotSpans(kQsaKvLayoutQ8Q4_1, 16, 256, true)[1].unit_bytes == 320);
    assert(ServeQsaCacheBytes(262144, true, 37120, 0, true, kQsaKvLayoutQ8Q4_1) <
           ServeQsaCacheBytes(262144, true, 37120, 0, true, kQsaKvLayoutQ8));
    assert(ServeQsaCacheBytes(262144, true, 37120, 0, true, kQsaKvLayoutQ8) <
           ServeQsaCacheBytes(262144, true, 37120, 0, true, kQsaKvLayoutFp16));
    assert(MissingMtpCacheBytes(37120, true, false, true, kQsaKvLayoutQ8) ==
           QsaSequenceCacheBytes(262144, true, true, 37120, 0, true, kQsaKvLayoutQ8) -
               QsaSequenceCacheBytes(262144, true, false, 37120, 0, true, kQsaKvLayoutQ8));
    assert(MissingMtpCacheBytes(37120, true, false, true, kQsaKvLayoutQ8Q4_1) ==
           QsaSequenceCacheBytes(262144, true, true, 37120, 0, true, kQsaKvLayoutQ8Q4_1) -
               QsaSequenceCacheBytes(262144, true, false, 37120, 0, true, kQsaKvLayoutQ8Q4_1));
  }

  AllocationTest(); ReleaseFailureTest(); LifetimeTest();
}
