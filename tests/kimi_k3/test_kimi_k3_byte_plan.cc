// Kimi K3 byte planner: exact payloads, paged pools, the smallest slot, peaks and admission.
#include "../../engine/model/kimi_k3/byte_plan.h"
#include "fixture.h"

#include <cinttypes>

using namespace kimi_k3_test;

namespace {

constexpr uint64_t kGiB = uint64_t(1) << 30;

void TestExactPayload() {
  const auto pro = PublishedGeometry(true), base = PublishedGeometry(false);
  const auto a = k3::ExactStatePayload(pro, PublishedSchedule(pro));
  const auto b = k3::ExactStatePayload(base, PublishedSchedule(base));
  // 69 layers x 96 heads x (128^2 matrix + 3 streams x 128 channels x 3 taps) x 4 bytes.
  CHECK(a.recurrent_bytes == 464633856ull);
  CHECK(a.recurrent_bytes == 69ull * 96 * (128 * 128 + 3 * 128 * 3) * 4);
  CHECK(b.recurrent_bytes == a.recurrent_bytes);
  // 24 layers x (512 latent + 64 extra key + 128 index key) x 2 bytes. Dense MLA has no index row.
  CHECK(a.global_bytes_per_token == 33792 && b.global_bytes_per_token == 27648);
  CHECK(k3::ExactSequenceBytes(a, 131072) == 464633856ull + 33 * kGiB / 8);
  CHECK(k3::ExactSequenceBytes(a, 1048576) == 464633856ull + 33 * kGiB);
  // Seven complete blocks, one partial block and the embedding: nine rows of 7168 FP32 values for each live row.
  CHECK(a.attn_res_bytes_per_row == 9ull * 7168 * 4);

  k3::StorageFormats fp8;
  fp8.latent = fp8.extra_key = fp8.index_key = k3::ElementFormat::kFp8Scaled;  // each row adds one FP32 scale
  CHECK(k3::ExactStatePayload(pro, PublishedSchedule(pro), fp8).global_bytes_per_token == 24 * (516 + 68 + 132));
  k3::StorageFormats bad;
  bad.kda_state = k3::ElementFormat::kFp8Scaled;
  CHECK_REFUSES(k3::ExactStatePayload(pro, PublishedSchedule(pro), bad), "kda_state");
  CHECK_REFUSES(k3::ExactStatePayload(pro, TinySchedule(TinyGeometry(true))), "schedule");
}

// The published scenario table: weights, free space before and after a 16 GiB reserve, and free space with the state at
// 128 Ki and 1 Mi tokens, in GiB with three decimals.
void TestScenarioTable() {
  struct Line {
    int milli_bpw;
    double weights, raw, reserved, at_128k, at_1m;
  };
  const Line table[] = {
      {2400, 93.598, 34.402, 18.402, 13.844, -15.031},     {2500, 97.498, 30.502, 14.502, 9.944, -18.931},
      {2600, 101.398, 26.602, 10.602, 6.045, -22.830},     {2700, 105.298, 22.702, 6.702, 2.145, -26.730},
      {2800, 109.198, 18.802, 2.802, -1.755, -30.630},     {2900, 113.097, 14.903, -1.097, -5.655, -34.530},
      {3000, 116.997, 11.003, -4.997, -9.555, -38.430},    {3100, 120.897, 7.103, -8.897, -13.455, -42.330},
      {3200, 124.797, 3.203, -12.797, -17.355, -46.230},   {3300, 128.697, -0.697, -16.697, -21.255, -50.130},
      {3400, 132.597, -4.597, -20.597, -25.155, -54.030},  {3500, 136.497, -8.497, -24.497, -29.055, -57.930},
      {3600, 140.397, -12.397, -28.397, -32.955, -61.830}, {3700, 144.297, -16.297, -32.297, -36.855, -65.730},
      {3800, 148.197, -20.197, -36.197, -40.754, -69.629}, {3900, 152.097, -24.097, -40.097, -44.654, -73.529},
      {4000, 155.997, -27.997, -43.997, -48.554, -77.429}, {4250, 165.746, -37.746, -53.746, -58.304, -87.179}};
  const auto g = PublishedGeometry(true);
  const auto payload = k3::ExactStatePayload(g, PublishedSchedule(g));
  const auto gib = [](double bytes) { return bytes / double(kGiB); };
  const auto near = [](double a, double b) { return std::fabs(a - b) <= 0.00051; };
  for (const Line& line : table) {
    const double w = double(k3::WeightBytesAtRate(335000000000ull, line.milli_bpw));
    const double free = 128.0 * double(kGiB) - w, after = free - 16.0 * double(kGiB);
    CHECK(near(gib(w), line.weights) && near(gib(free), line.raw) && near(gib(after), line.reserved));
    CHECK(near(gib(after - double(k3::ExactSequenceBytes(payload, 131072))), line.at_128k));
    CHECK(near(gib(after - double(k3::ExactSequenceBytes(payload, 1048576))), line.at_1m));
  }
  CHECK(k3::WeightBytesAtRate(335000000000ull, 2600) == 108875000000ull);
  CHECK(k3::WeightBytesAtRate(1, 2500) == 1 && k3::WeightBytesAtRate(3, 4250) == 2);  // rounds up to a whole byte
  CHECK_REFUSES(k3::WeightBytesAtRate(UINT64_MAX / 2, 2600), "overflow");
  CHECK_REFUSES(k3::WeightBytesAtRate(1, 0), "milli_bpw");
  // The helpers are public, so each one refuses the input that has no answer.
  CHECK(k3::AlignUp(1, 256) == 256 && k3::AlignUp(256, 256) == 256 && k3::AlignUp(0, 256) == 0);
  CHECK_REFUSES(k3::AlignUp(1, 0), "divide");
  CHECK_REFUSES(k3::CeilDivide(1, 0), "divide");
  for (const auto format : {k3::ElementFormat::kFp32, k3::ElementFormat::kBf16, k3::ElementFormat::kFp8Scaled}) {
    CHECK_REFUSES(k3::RowBytes(format, -4), "elements");
    CHECK_REFUSES(k3::RowBytes(format, 0), "elements");
  }
}

void TestPagedPool() {
  const auto g = PublishedGeometry(true);
  const auto s = PublishedSchedule(g);
  const k3::PageLayout pages;  // 64 tokens, 512 pages for each segment, two segments at least
  const auto plan = [&](int slots, int64_t ctx) { return k3::PlanPagedState(g, s, {}, pages, slots, ctx); };
  const auto a = plan(1, 131072);
  CHECK(a.page_bytes == 64ull * 33792 && a.segment_bytes == 512 * a.page_bytes);
  CHECK(a.pages_per_slot == 2048 && a.segments == 4 && a.pool_bytes == 33 * kGiB / 8);
  const auto b = plan(1, 131073);  // one more token takes one more page, and that page takes one more segment
  CHECK(b.pages_per_slot == 2049 && b.segments == 5 && b.pool_bytes == 5 * a.segment_bytes);
  CHECK(plan(1, 1).segments == 2 && plan(1, 65536).segments == 2 && plan(1, 65537).segments == 3);
  // Slots share the pool: two slots of 1.5 segments need three segments, not four.
  CHECK(plan(2, 49152).segments == 3);
  CHECK(a.recurrent_slot_bytes == 464633856ull);  // each array is already a multiple of 256 bytes
  CHECK(plan(3, 64).recurrent_bytes == 3 * a.recurrent_slot_bytes);

  // Small arrays round up one by one: two planes of one layer never share an aligned block.
  const auto tiny = TinyGeometry(true);
  const k3::PageLayout small{.page_tokens = 4, .pages_per_segment = 2, .min_segments = 1};
  const auto t = k3::PlanPagedState(tiny, TinySchedule(tiny), {}, small, 1, 9);
  CHECK(t.page_bytes == 4ull * 3 * (5 + 3 + 4) * 2);
  CHECK(t.pages_per_slot == 3 && t.segments == 2 && t.segment_bytes == 3ull * 3 * 256);
  CHECK(t.recurrent_slot_bytes == 6ull * (256 + 512));  // 3 x 4 x 4 x 4 = 192 and 3 x 12 x 3 x 4 = 432
  CHECK(t.pool_bytes >=
        k3::ExactSequenceBytes(k3::ExactStatePayload(tiny, TinySchedule(tiny)), 9) - 6ull * (192 + 432));

  CHECK_REFUSES(plan(0, 64), "slots");
  CHECK_REFUSES(plan(1, 0), "context");
  CHECK_REFUSES(plan(1, 1048577), "context");
  CHECK_REFUSES(k3::PlanPagedState(g, s, {}, {.page_tokens = 0}, 1, 64), "page");
  CHECK_REFUSES(plan(INT32_MAX, 1048576), "overflow");
}

k3::FixedBytes Scenario(int milli_bpw) {
  k3::FixedBytes f;
  f.weights = k3::WeightBytesAtRate(335000000000ull, milli_bpw);
  f.largest_weight_allocation = 163840ull * 7168 * 2;  // the BF16 embedding
  f.host_reserve = 11 * kGiB;
  f.conversation_cache = 2 * kGiB;
  f.other_reserve = 3 * kGiB;
  return f;
}

void TestPeaks() {
  const auto g = PublishedGeometry(true);
  const auto s = PublishedSchedule(g);
  k3::SlotRequest one{.slots = 1, .context = 131072, .live_rows = 1, .snapshots = 0};
  const auto base = k3::PlanMemory(g, s, {}, {}, Scenario(2600), one);
  CHECK(base.serve_peak_bytes == Scenario(2600).weights + 16 * kGiB + 33 * kGiB / 8 + 464633856ull + 258048ull);
  CHECK(base.load_peak_bytes == Scenario(2600).weights + 16 * kGiB);

  auto more = one;
  more.snapshots = 3;
  more.live_rows = 512;
  const auto wide = k3::PlanMemory(g, s, {}, {}, Scenario(2600), more);
  CHECK(wide.serve_peak_bytes - base.serve_peak_bytes == 3 * 464633856ull + 511 * 258048ull);

  // The staging copy ends before the pool starts, so the two peaks do not add.
  auto f = Scenario(2600);
  f.load_staging = 20 * kGiB;
  f.prefill_scratch = 1 * kGiB;
  const auto staged = k3::PlanMemory(g, s, {}, {}, f, one);
  CHECK(staged.load_peak_bytes == base.load_peak_bytes + 20 * kGiB);
  CHECK(staged.serve_peak_bytes == base.serve_peak_bytes + kGiB);
  CHECK(staged.peak_bytes == staged.load_peak_bytes && base.peak_bytes == base.serve_peak_bytes);
  f.media = f.largest_media_allocation = 5 * kGiB;
  f.draft = f.largest_draft_allocation = 7 * kGiB;
  const auto media = k3::PlanMemory(g, s, {}, {}, f, one);
  CHECK(media.peak_bytes == staged.peak_bytes + 12 * kGiB);
  f.weights = UINT64_MAX - kGiB;
  CHECK_REFUSES(k3::PlanMemory(g, s, {}, {}, f, one), "overflow");
  CHECK_REFUSES(k3::PlanMemory(g, s, {}, {}, Scenario(2600), {.slots = 1, .context = 64, .live_rows = 0}), "live_rows");
  auto unknown = Scenario(2600);
  unknown.largest_weight_allocation = 0;
  CHECK_REFUSES(k3::PlanMemory(g, s, {}, {}, unknown, one), "largest_weight_allocation");
  unknown.largest_weight_allocation = unknown.weights + 1;
  CHECK_REFUSES(k3::PlanMemory(g, s, {}, {}, unknown, one), "largest_weight_allocation");
}

// Media and draft weights are resident like the text weights, so their largest allocations count too.
void TestSideModels() {
  const auto g = TinyGeometry(true);
  const auto s = TinySchedule(g);
  const k3::PageLayout pages{.page_tokens = 1, .pages_per_segment = 1, .min_segments = 1};
  const k3::SlotRequest one{.slots = 1, .context = 1};
  const k3::MemoryLimits limits{65536, 65536, 8192};
  k3::FixedBytes text;
  text.weights = text.largest_weight_allocation = 1024;
  CHECK(k3::AdmitSlots(g, s, {}, pages, text, one, limits).admitted);
  const auto check = [&](uint64_t k3::FixedBytes::* total, uint64_t k3::FixedBytes::* largest, const char* name) {
    auto f = text;
    f.*total = 16384;
    f.*largest = 0;
    CHECK_REFUSES(k3::PlanMemory(g, s, {}, pages, f, one), name);  // a total without its largest part
    f.*largest = 16385;
    CHECK_REFUSES(k3::PlanMemory(g, s, {}, pages, f, one), name);
    f.*largest = 16384;
    CHECK(k3::PlanMemory(g, s, {}, pages, f, one).largest_allocation_bytes == 16384);
    const auto refused = k3::AdmitSlots(g, s, {}, pages, f, one, limits);
    CHECK(!refused.admitted && refused.reason.find("allocation of 16384") != std::string::npos);
    f.*largest = 8192;  // the same total in two parts
    CHECK(k3::AdmitSlots(g, s, {}, pages, f, one, limits).admitted);
    f.*total = 0;
    CHECK_REFUSES(k3::PlanMemory(g, s, {}, pages, f, one), name);  // a part of nothing
  };
  check(&k3::FixedBytes::media, &k3::FixedBytes::largest_media_allocation, "largest_media_allocation");
  check(&k3::FixedBytes::draft, &k3::FixedBytes::largest_draft_allocation, "largest_draft_allocation");
  check(&k3::FixedBytes::weights, &k3::FixedBytes::largest_weight_allocation, "largest_weight_allocation");
}

void TestAdmission() {
  const auto g = PublishedGeometry(true);
  const auto s = PublishedSchedule(g);
  const k3::MemoryLimits uma{
      .device_bytes = 128 * kGiB, .host_available_bytes = 128 * kGiB, .largest_allocation_bytes = 128 * kGiB};
  const auto admit = [&](int milli_bpw, k3::SlotRequest r, k3::MemoryLimits m) {
    return k3::AdmitSlots(g, s, {}, {}, Scenario(milli_bpw), r, m);
  };
  const k3::SlotRequest want{.slots = 1, .context = 131072, .live_rows = 1, .min_context = 4096};
  const auto fits = admit(2600, want, uma);
  CHECK(fits.admitted && fits.slots == 1 && fits.context == 131072 && !fits.reduced);
  // 1 Mi tokens fit at no listed rate: the context goes down to the last whole segment that fits.
  auto million = want;
  million.context = 1048576;
  const auto cut = admit(2600, million, uma);
  CHECK(cut.admitted && cut.reduced && cut.slots == 1 && cut.context == 9 * 32768);
  CHECK(cut.plan.peak_bytes <= 128 * kGiB && cut.plan.peak_bytes + cut.plan.state.segment_bytes > 128 * kGiB);
  // Context goes down before slots, and slots go down when the smallest context does not fit.
  auto four = million;
  four.slots = 4;
  const auto shared = admit(2600, four, uma);
  CHECK(shared.admitted && shared.slots == 4 && shared.context >= 4096 && shared.context < cut.context);
  four.min_context = 131072;
  const auto fewer = admit(2600, four, uma);
  CHECK(fewer.admitted && fewer.slots == 2 && fewer.context >= 131072);
  // The pack stops when one smallest slot does not fit. The reserve alone is past the limit at 2.9 bpw.
  const auto refused = admit(2900, want, uma);
  CHECK(!refused.admitted && refused.slots == 0 && refused.reason.find("one slot") != std::string::npos);
  CHECK(!admit(3000, want, uma).admitted);
  // Each limit works alone.
  auto host = uma;
  host.host_available_bytes = 110 * kGiB;
  CHECK(!admit(2600, want, host).admitted);
  auto device = uma;
  device.device_bytes = 110 * kGiB;
  CHECK(!admit(2600, want, device).admitted);
  auto pieces = uma;
  pieces.largest_allocation_bytes = kGiB / 4;
  const auto piece = admit(2600, want, pieces);
  CHECK(!piece.admitted && piece.reason.find("allocation") != std::string::npos);
  // A weight tensor can be the largest allocation: each state segment fits in 2 GiB and the embedding does not.
  pieces.largest_allocation_bytes = 2 * kGiB;
  CHECK(!admit(2600, want, pieces).admitted);
  pieces.largest_allocation_bytes = 163840ull * 7168 * 2;
  CHECK(admit(2600, want, pieces).admitted);
  auto inverted = want;
  inverted.min_context = want.context + 1;
  CHECK_REFUSES(admit(2600, inverted, uma), "min_context");
}

// Admission over random budgets: the result fits, and the next page or the next slot does not.
void TestAdmissionProperty() {
  const auto g = TinyGeometry(true);
  const auto s = TinySchedule(g);
  Random rng(41);
  int admitted = 0, refused = 0, reduced = 0;
  for (int n = 0; n < 4000; ++n) {
    const k3::PageLayout pages{
        .page_tokens = 1 << rng.Below(4), .pages_per_segment = 1 + rng.Below(5), .min_segments = 1 + rng.Below(3)};
    k3::SlotRequest r{.slots = 1 + rng.Below(4), .context = 1 + rng.Below(400), .live_rows = 1 + rng.Below(3)};
    r.min_context = 1 + rng.Below(int(r.context));
    r.snapshots = rng.Below(3);
    k3::FixedBytes f;
    f.weights = f.largest_weight_allocation = uint64_t(rng.Below(20000));
    f.load_staging = uint64_t(rng.Below(60000));
    f.media = f.largest_media_allocation = uint64_t(rng.Below(3) * 1000);
    f.draft = f.largest_draft_allocation = uint64_t(rng.Below(3) * 1000);
    const uint64_t budget = uint64_t(20000 + rng.Below(160000));
    const k3::MemoryLimits m{budget, budget, budget};
    const auto peak = [&](int slots, int64_t context) {
      auto at = r;
      at.slots = slots;
      at.context = context;
      return k3::PlanMemory(g, s, {}, pages, f, at).peak_bytes;
    };
    const auto got = k3::AdmitSlots(g, s, {}, pages, f, r, m);
    if (!got.admitted) {
      ++refused;
      CHECK(peak(1, r.min_context) > budget);
      continue;
    }
    ++admitted;
    reduced += got.reduced;
    CHECK(got.slots >= 1 && got.slots <= r.slots && got.context >= r.min_context && got.context <= r.context);
    CHECK(got.plan.peak_bytes == peak(got.slots, got.context) && got.plan.peak_bytes <= budget);
    if (got.context < r.context) CHECK(peak(got.slots, got.context + 1) > budget);
    if (got.slots < r.slots) CHECK(peak(got.slots + 1, r.min_context) > budget);
    CHECK(got.reduced == (got.slots != r.slots || got.context != r.context));
  }
  CHECK(admitted > 500 && refused > 100 && reduced > 300);
}

}  // namespace

int main() {
  TestExactPayload();
  TestScenarioTable();
  TestPagedPool();
  TestPeaks();
  TestSideModels();
  TestAdmission();
  TestAdmissionProperty();
  return Report("kimi_k3_byte_plan");
}
