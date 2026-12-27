// Standalone probe for both #492 defect checks. It uses only APIs present in the parent of #492.
#include <tests/mock_qsa_kv_slab.h>

#include <iostream>

namespace {
using namespace crucible;

uint32_t Probe(const std::string& directory) {
  const bool delayed = !directory.empty();
  QsaKvPoolOptions options;
  options.max_slots = options.max_segments = 3;
  options.min_segments = options.pages_per_segment = 1;
  options.page_payload_bytes = options.page_budget_bytes = 1024;
  options.reserve_bytes = 4096;
  options.idle_shrink_seconds = 0;
  options.state_dir = directory;
  MockQsaKvSlab slab(1024, 0, 3);
  QsaUnifiedKvController c(slab, options);
  nemochonk::HostPressureSample sample;
  sample.valid = true;
  sample.host_available_bytes = 16384;
  c.SetHostPressureOverrideForTest(sample);
  for (int i = 0; i < 3; ++i) {
    CHECK(c.OpenRequest(i + 1, i, 1, kLocalTenant, MakeTokens(100 * i, kKvPageTokens), {}, "auto").ok);
    c.CanonicalizeCompleted(i, kKvPageTokens);
  }
  c.ReleaseSlot(0, kKvPageTokens, false);
  if (!delayed) c.ReleaseSlot(1, kKvPageTokens, false);
  c.ReleaseSlot(2, kKvPageTokens, delayed);
  CHECK(c.Pool().AllocatedSegments() == 3);
  if (delayed) {
    CHECK(c.SpillStore());
    c.SpillStore()->SetWorkerPausedForTest(true);
    CHECK(c.SpillColdPages(1) == 1);
    sample.host_available_bytes = options.reserve_bytes - 1;
    c.SetHostPressureOverrideForTest(sample);
    c.TickMaintenance();
    CHECK(c.Pool().HasRetiringSegment());
    c.AdvanceTimeForTest(std::chrono::seconds(11));
    c.SpillStore()->Flush();
    c.KvPoolStatusJson();  // Drain the completion without a fresh contraction decision.
    CHECK(c.Pool().AllocatedSegments() == 2);
  }
  sample.host_available_bytes = options.reserve_bytes + 1;
  sample.psi_some_avg10 = 10.0;
  c.SetHostPressureOverrideForTest(sample);
  c.TickMaintenance();
  c.Pool().CheckInvariants();
  return c.Pool().AllocatedSegments();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const auto sync = Probe("");
  const auto delayed = Probe(argv[1]);
  std::cout << "segments after PSI: synchronous=" << sync << " delayed=" << delayed << '\n';
  return sync == 2 && delayed == 2 ? 0 : 1;
}
