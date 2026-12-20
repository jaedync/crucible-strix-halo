// Exercise the same arithmetic on flat storage and on an exact-length table of scattered pages.
#include "../bench/prefill_common.h"
#include "../engine/layers/kernels/prefill_qsa_union.h"
#include <algorithm>
#include <numeric>

using namespace crucible;
using namespace crucible::prefill;
using namespace prefill_bench;

namespace {
template <class T>
void Equal(const std::vector<T>& ref, const Buffer<T>& got, const char* stage) {
  const auto values = got.Get();
  if (values.size() != ref.size() || std::memcmp(ref.data(), values.data(), values.size() * sizeof(T))) {
    std::fprintf(stderr, "paged prefill mismatch: %s\n", stage);
    std::exit(1);
  }
}

// Both layouts receive the same keys, but one packs 32 blocks per tile and the other packs 16.
template <bool Bf16>
__global__ void FillPool(QsaCache flat, QsaCache paged) {
  const int b = blockIdx.x, d = threadIdx.x;
  const float x = ((int)((b * 73856093u ^ d * 19349663u) % 4093u) - 2046) / 2048.f;
  QsaCachePoolStoreOf<Bf16>(flat, b, d, x);
  QsaCachePoolStoreOf<Bf16>(paged, b, d, x);
}

std::vector<int32_t> Pages(int count, unsigned seed) {
  std::vector<int32_t> ids(count);
  // Alternate segments, with holes and an independent permutation of the logical order.
  for (int i = 0; i < count; ++i) ids[i] = ((i % 4) << kQsaSegShift) | ((i / 4 * 71 + 31) & kQsaSegMask);
  std::shuffle(ids.begin(), ids.end(), std::mt19937(seed));
  return ids;
}

void FillKv(Buffer<uint8_t>& flat, Buffer<uint8_t>& paged, const std::vector<int32_t>& ids, unsigned seed) {
  const size_t bytes = flat.n / ids.size();
  std::mt19937 rng(seed);
  std::vector<uint8_t> data(flat.n);
  // Restrict exponent bits so the same input generator gives finite FP16 values and quantization scales.
  for (size_t i = 0; i < data.size(); i += 2) {
    data[i] = rng();
    data[i + 1] = 0x18 + rng() % 12;
  }
  flat.Set(data);
  paged.Nan();
  for (size_t i = 0; i < ids.size(); ++i)
    HIP_OK(hipMemcpy(paged.p + ids[i] * bytes, flat.p + i * bytes, bytes, hipMemcpyDeviceToDevice));
}

struct Storage {
  const std::vector<int32_t> ids;
  Buffer<int32_t> table;
  Buffer<uint8_t> k, v, pool, pk, pv, pp;
  Buffer<QsaPagedLayerSegs> segments{1};
  QsaCache flat{}, paged{};

  Storage(int end, int layout, bool bf16) : ids(Pages((end + 63) / 64, end)), table(ids),
      k(ids.size() * 64 * KvqKPositionBytes(layout)), v(ids.size() * 64 * KvqVPositionBytes(layout)),
      pool(QsaPoolBytes(end, bf16)), pk(1024 * 64 * KvqKPositionBytes(layout)),
      pv(1024 * 64 * KvqVPositionBytes(layout)), pp(1024 * 16 * 128 * (bf16 ? 2 : 4)) {
    FillKv(k, pk, ids, 11);
    FillKv(v, pv, ids, 13);
    QsaPagedLayerSegs seg{};
    for (int i = 0; i < 4; ++i) {
      seg.k[i] = pk.p + i * (pk.n / 4);
      seg.v[i] = pv.p + i * (pv.n / 4);
      seg.pool[i] = pp.p + i * (pp.n / 4);
    }
    segments.Set({seg});
    flat.k = reinterpret_cast<__half*>(k.p);
    flat.v = reinterpret_cast<__half*>(v.p);
    flat.ik_pool = reinterpret_cast<QsaPoolElem*>(pool.p);
    flat.pool_bf16 = paged.pool_bf16 = bf16;
    flat.kv_layout = paged.kv_layout = layout;
    paged.page_ids = table.p;
    paged.paged_segs = segments.p;
    if (bf16) FillPool<true><<<end / 4, 128>>>(flat, paged);
    else FillPool<false><<<end / 4, 128>>>(flat, paged);
    CheckLaunch();
  }
};

void CheckScores(QsaArgs a, QsaCache paged) {
  Buffer<float> scores(size_t(a.R) * a.sstride), scratch(QsaSelectScratchFloats(a.R));
  Buffer<float> qt(QsaQueryTileFloats(a.R));
  a.scores = scores.p;
  scores.Nan();
  LaunchQsaBlockedPrefillSelect(a, scratch.p, qt.p, nullptr);
  CheckLaunch();
  const auto ref = scores.Get();
  const auto tiles = qt.Get();
  std::vector<int> selected(size_t(a.R) * kSelBlocks);
  HIP_OK(hipMemcpy(selected.data(), a.sel, selected.size() * sizeof(int), hipMemcpyDeviceToHost));
  a.c = paged;
  qt.Nan(); scores.Nan();
  HIP_OK(hipMemset(a.sel, 0xff, selected.size() * sizeof(int)));
  LaunchQsaBlockedPrefillSelect(a, scratch.p, qt.p, nullptr);
  CheckLaunch();
  Equal(tiles, qt, "SGPR dispatch");
  Equal(ref, scores, "blocked scores");
  std::vector<int> got(selected.size());
  HIP_OK(hipMemcpy(got.data(), a.sel, got.size() * sizeof(int), hipMemcpyDeviceToHost));
  if (got != selected) std::abort();
  scores.Nan();
  LaunchQsaPrefillSgprScores<8, 4>(a, qt.p);
  CheckLaunch();
  Equal(ref, scores, "SGPR scores");
  scores.Nan();
  LaunchQsaBlockedPrefillSelect(a, scratch.p, nullptr, nullptr);
  CheckLaunch();
  Equal(ref, scores, "scores without query tiles");
}

// The public prefill wrapper must preserve the previous four-row order even
// when the gate reads a dense view of a sparse, paged request.
void CheckDispatch(int end) {
  constexpr int rows = 19;
  Storage storage(end, kQsaKvLayoutFp16, true);
  Buffer<float> raw(end * kIdxDim), k(Random(rows * kQsaKvWidth, .5f, 11)), v(Random(rows * kQsaKvWidth, .5f, 12));
  Buffer<float> q(Random(rows * kQsaQWidth, .5f, 13)), norm(std::vector<float>(kHeadDim, 1.f));
  const auto queries = Random(rows * kQsaIdxWidth, .5f, 14);
  Buffer<float> idx(queries), scores(size_t(rows) * (end / 4)), context(rows * kQsaOutWidth);
  Buffer<__half> hi(context.n), xh(context.n), suh(Half(Random(kQsaOutWidth, 1.f, 15)));
  Buffer<__half> wk(size_t(end) * kQsaKvWidth), wv(wk.n);
  Buffer<int> sel(rows * kSelBlocks), nsel(rows), list(QsaUnionListInts(rows)), count(rows);
  QsaUnion u{list.p, count.p};
  QsaArgs a{};
  a.q = q.p; a.k = k.p; a.v = v.p; a.idx = idx.p; a.rope = PlainRopeTable();
  a.q_norm1 = a.k_norm1 = a.iq_norm1 = a.ik_norm1 = norm.p;
  a.scores = scores.p; a.sstride = end / 4; a.sel = sel.p; a.nsel = nsel.p;
  a.suh_o = suh.p; a.xh_o = xh.p; a.pos0 = end - rows; a.R = rows;
  auto run = [&](QsaCache cache, bool eight, QsaKvWindow* window) {
    idx.Set(queries); raw.Zero(); xh.Nan();
    a.c = cache; a.c.ik_raw = raw.p;
    QsaPrefill f{a, context.p, hi.p, nullptr, nullptr, eight};
    LaunchQsaPrefillUnion(f, u, [](const char*) {}, nullptr, 0, window);
    CheckLaunch();
  };
  run(storage.flat, false, nullptr);
  const auto expected = xh.Get();
  run(storage.paged, true, nullptr);
  Equal(expected, xh, "paged prefill order");
  QsaKvWindow window{wk.p, wv.p, end};
  run(storage.paged, true, &window);
  Equal(expected, xh, "gathered prefill order");
  if (window.copied != end) std::abort();

  // A contiguous prefix may start inside a nonzero segment. Cache writes and
  // index scoring stay paged even when flash reads directly from that segment.
  std::vector<int32_t> ids(storage.ids.size());
  std::iota(ids.begin(), ids.end(), 259);
  if (!QsaFlatPrefix(ids, end)) std::abort();
  storage.table.Set(ids);
  FillKv(storage.k, storage.pk, ids, 11);
  FillKv(storage.v, storage.pv, ids, 13);
  FillPool<true><<<end / 4, 128>>>(storage.flat, storage.paged);
  const size_t offset = size_t(ids.front()) * 64 * kQsaKvWidth;
  QsaKvWindow direct{reinterpret_cast<__half*>(storage.pk.p) + offset,
                     reinterpret_cast<__half*>(storage.pv.p) + offset, end, end};
  run(storage.paged, true, &direct);
  Equal(expected, xh, "direct prefill order");
}

void Check(int end, int layout, bool bf16) {
  constexpr int rows = 19;
  Storage storage(end, layout, bf16);
  Buffer<int> sel(rows * kSelBlocks), nsel(rows), list(QsaUnionListInts(rows)), count(rows);
  Buffer<float> idx(Random(rows * kQsaIdxWidth, .5f, 3)), gates(Random(rows * kQsaQWidth, 1.f, 4));
  Buffer<__half> hi(Half(Random(rows * kQsaOutWidth, .4f, 1))), suh(Half(Random(kQsaOutWidth, 1.f, 2)));
  Buffer<float> context(rows * kQsaOutWidth);
  Buffer<__half> xh(rows * kQsaOutWidth);
  QsaArgs a{};
  a.c = storage.flat; a.idx = idx.p; a.q = gates.p; a.suh_o = suh.p; a.xh_o = xh.p;
  a.sel = sel.p; a.nsel = nsel.p; a.R = rows; a.pos0 = end - rows; a.sstride = end / 4;
  const bool dense = end / 4 <= kSelBlocks;
  if (dense) nsel.Set(std::vector<int>(rows, -1));
  else CheckScores(a, storage.paged);
  if (layout == kQsaKvLayoutFp16) {
    Buffer<__half> wk(size_t(end) * kQsaKvWidth), wv(wk.n);
    wk.Nan(); wv.Nan();
    QsaKvWindow window{wk.p, wv.p, end};
    QsaArgs part = a;
    part.c = storage.paged;
    part.pos0 = 0;
    std::mt19937 rng(end);
    while (part.pos0 < end - rows) {
      part.R = std::min(1 + int(rng() % 2048), end - rows - part.pos0);
      part.c = storage.paged;
      StageQsaWindow(part, window, nullptr);
      part.pos0 += part.R;
    }
    part = a;
    part.c = storage.paged;
    StageQsaWindow(part, window, nullptr);
    CheckLaunch();
    if (part.c.page_ids || window.copied != end) std::abort();
    for (auto pair : {std::pair{&wk, &storage.k}, std::pair{&wv, &storage.v}}) {
      const auto ref = pair.second->Get();
      if (std::memcmp(pair.first->Get().data(), ref.data(), wk.n * sizeof(__half))) std::abort();
    }
    --window.capacity;
    part.c = storage.paged;
    StageQsaWindow(part, window, nullptr);
    if (!part.c.page_ids) std::abort();
  }
  QsaUnion u{list.p, count.p};
  std::vector<__half> legacy;
  for (bool eight : {false, true}) {
    QsaPrefill f{a, context.p, hi.p, nullptr, nullptr, eight};
    LaunchQsaUnionFlash(f, u);
    CheckLaunch();
    const auto ref = context.Get();
    LaunchQsaUnionFlashGate(f, u);
    CheckLaunch();
    const auto gated = xh.Get();
    if (!eight) legacy = gated;
    // Dense masks have the same key order for either tile size. Sparse masks need not.
    if (eight && dense) Equal(legacy, xh, "dense four- and eight-row gate");
    f.input.c = storage.paged;
    if (UseQsaUnion8(f) != eight) std::abort();
    context.Nan();
    LaunchQsaUnionFlash(f, u);
    CheckLaunch();
    Equal(ref, context, "staged context");
    context.Nan(); xh.Nan();
    const auto poison = context.Get();
    LaunchQsaUnionFlashGate(f, u);
    CheckLaunch();
    Equal(gated, xh, "fused gate");
    Equal(poison, context, "fused gate must not materialize context");
  }
}
}  // namespace

int main() {
  for (int end : {2048, 2051, 2052, 4115}) CheckDispatch(end);
  for (int layout : {kQsaKvLayoutFp16, kQsaKvLayoutQ8, kQsaKvLayoutQ8Q4_1})
    for (bool bf16 : {false, true})
      for (int end : {65, 2048, 4096, 4160, 4167, 32835}) Check(end, layout, bf16);
  std::puts("PASS: scattered paged QSA prefill");
}
