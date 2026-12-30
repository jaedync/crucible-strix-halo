// Restore cannot move a short image tail from the cold bulk launch to a small-row kernel.
#include "../engine/gfx1151/limits.h"
#include "mock_qsa_kv_slab.h"
#include "batch_mock_engine.h"
#include <filesystem>
#include <unistd.h>

using namespace crucible;

struct VisionEngine : MockEngine {
  bool HasVision() const { return true; }
  int PhaseMoePrefillRows(int) const { return 2048; }
  void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
    histories[slot].assign(prefix.begin(), prefix.end());
  }
};

// A page cut must not shift the cold 4096-row grid. In particular 4420 - 320 = 4096 + 4.
static void CheckLaunchGrid(const std::string& path, size_t length, bool routed = false) {
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 192;
  opts.min_segments = opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 256;
  MockQsaKvSlab slab(64, 32, 2);
  QsaUnifiedKvController pool(slab, opts);
  VisionEngine engine;
  engine.context = 8192;
  engine.prefill_rows = engine.launch_rows = 4096;
  BatchSession<VisionEngine> session(engine, 2);
  session.SetUnifiedKvPool(&pool);
  ServeRequest req;
  req.ids.assign(length, 7);
  req.images = {ImageInput{.offset = 240, .height = 128, .width = 256, .digest = std::string(64, 'a'), .path = path}};
  std::fill_n(req.ids.begin() + 240, 32, kImagePad);
  req.max_tokens = 2;
  req.spec = 0;
  req.shared_prefix_tokens = 320;
  if (routed) {
    req.in_thinking = true;
    req.think_moe_top_k = 25;
    req.think_end_id = 99;
  }
  for (int id : {1, 2}) {
    req.ids[320] = id;
    engine.chunks.clear();
    const size_t cached = session.Open(id, req, true).at(0).cached_tokens;
    CHECK(cached == (id == 1 ? 0u : 320u));
    while (session.Prefill(id).empty()) {}
    CHECK(!engine.chunks.empty());
    const int tail = -engine.chunks.back();
    const int step = routed ? engine.PhaseMoePrefillRows(25) : engine.prefill_rows;
    const int cold_tail = int(length % size_t(step));
    CHECK(cold_tail > 0 && cold_tail <= kMaxRows ? tail == cold_tail : tail > kMaxRows);
    session.Close(id);
  }
}

// An arbitrary number of hits on one shared start must not consume the other slot's reserve.
static void CheckDistinctSharedStarts() {
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 16;
  opts.min_segments = opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 8 * opts.recurrent_checkpoint_bytes;
  MockQsaKvSlab slab(64, 32, 2);
  QsaUnifiedKvController ctrl(slab, opts);
  uint64_t id = 0;
  const auto visit = [&](int token, bool shared, bool cached) {
    const std::vector<int32_t> prompt(65, token);
    ++id;
    const auto result = ctrl.OpenRequest(id, 0, id, kLocalTenant, prompt, {}, "auto", 64, shared ? 64 : 0);
    CHECK(result.ok && result.matched_tokens == (cached ? 64u : 0u));
    if (!cached) {
      ctrl.CanonicalizeCompleted(0, 64);
      ctrl.SaveRecurrentCheckpointAt(0, 64);
    }
    ctrl.ReleaseSlot(0, 64, true);
  };
  // Prove all three leaves, so eviction chooses within one tier.
  for (int token : {1, 2, 3}) {
    visit(token, token != 3, false);
    visit(token, token != 3, true);
  }
  for (int i = 0; i < 8; ++i) visit(2, true, true);
  const auto evicted = ctrl.Pool().EvictOneColdLeaf({}, false);
  CHECK(evicted.evicted && evicted.evicted_gdp_checkpoint);
  CHECK(ctrl.Pool().PlanPrefix(kLocalTenant, std::vector<int32_t>(65, 3), {}).matched_nodes.empty());
  visit(1, true, true);
  visit(2, true, true);

  // Exercise floor invalidation. Make the least recently shared key the most recently read.
  int missing = 3;
  for (int oldest : {1, 3, 2, 1, 2, 3, 1}) {
    visit(missing, true, false);
    visit(missing, true, true);
    visit(6 - missing - oldest, true, true);
    visit(oldest, false, true);
    const auto next = ctrl.Pool().EvictOneColdLeaf({}, false);
    CHECK(next.evicted && next.evicted_gdp_checkpoint);
    CHECK(ctrl.Pool().PlanPrefix(kLocalTenant, std::vector<int32_t>(65, oldest), {}).matched_nodes.empty());
    missing = oldest;
    ctrl.Pool().CheckInvariants();
  }
}

int main() {
  CheckDistinctSharedStarts();
  auto path = (std::filesystem::temp_directory_path() / "crucible-image-XXXXXX").string();
  const int fd = mkstemp(path.data());
  CHECK(fd >= 0 && ftruncate(fd, 128 * 256 * 3) == 0 && close(fd) == 0);
  CheckLaunchGrid(path, 2052, true);
  for (size_t n = 1; n <= size_t(kMaxRows + 1); ++n) {
    CheckLaunchGrid(path, 2048 + 320 + n, true);
    CheckLaunchGrid(path, 4096 + 320 + n);
    CheckLaunchGrid(path, 4096 + n);
  }
  CHECK(unlink(path.c_str()) == 0);
  QsaKvPoolOptions opts;
  opts.max_slots = 2;
  opts.pages_per_segment = 16;
  opts.min_segments = opts.max_segments = 1;
  opts.page_payload_bytes = opts.page_budget_bytes = 64;
  opts.recurrent_checkpoint_bytes = 32;
  opts.cache_budget_bytes = 256;
  MockQsaKvSlab slab(64, 32, 2);
  QsaUnifiedKvController ctrl(slab, opts);
  std::vector<int32_t> tokens(410, 7);
  ImageSpanDesc image{.offset = 240, .end = 272, .height = 128, .width = 256};
  image.digest[0] = 1;
  const std::span<const ImageSpanDesc> images(&image, 1);
  CHECK(ctrl.OpenRequest(1, 0, 1, kLocalTenant, tokens, images, "auto", 409, 320).ok);
  ctrl.CanonicalizeCompleted(0, 320);
  ctrl.SaveRecurrentCheckpointAt(0, 320);
  for (int rows : {4, kMaxRows, kMaxRows + 1}) {
    const auto prompt = std::span(tokens).first(320 + rows);
    auto result = ctrl.OpenRequest(2 + rows, 1, 2 + rows, kLocalTenant, prompt, images, "auto");
    CHECK(result.ok && result.matched_tokens == (rows > kMaxRows ? 320u : 0u));
    ctrl.ReleaseSlot(1, result.matched_tokens, true);
  }
  ctrl.ReleaseSlot(0, 320, true);
  ctrl.Pool().CheckInvariants();
}
