// CPU batch-v1 peer for the Rust scheduler. Only the model and GPU slab are test doubles.
#include "../engine/gfx1151/limits.h"
#include "../engine/layers/cache_storage.h"
#include "../engine/model/flashnext/fixed_state.h"
#include "../engine/runtime/qwen4_kv_pool.h"
#include "../engine/serve/batch_serve_loop.h"
#include "batch_mock_engine.h"
#include "mock_qsa_kv_slab.h"
#include <iostream>
#include <fstream>
using namespace crucible;
struct HostEngine : MockEngine {
  void EnableProfile(bool) {}
  void Report(int) {}
  void RestorePagedPrefixState(int slot, std::span<const int> prefix) {
    histories[slot].assign(prefix.begin(), prefix.end());
  }
};
int main(int argc, char** argv) {
  QsaKvPoolOptions opts;
  for (int i = 1; i + 1 < argc; ++i) if (std::string_view(argv[i]) == "--state-dir") opts.state_dir = argv[i+1];
  assert(!opts.state_dir.empty());
  opts.max_slots = 4;
  opts.pages_per_segment = 16;
  opts.min_segments = 1;
  opts.max_segments = 8;
  opts.page_payload_bytes = opts.page_budget_bytes = 1024;
  opts.recurrent_checkpoint_bytes = 256;
  opts.cache_budget_bytes = 256 * 128;
  opts.reserve_bytes = 8ULL << 30;
  opts.state_disk_gib = 1;
  opts.runtime_identity_key = "host-rotation";
  MockQsaKvSlab slab(1024, 256, 4);
  QsaUnifiedKvController ctrl(slab, opts);
  ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
  HostEngine engine;
  engine.context = 256;
  engine.prefill_rows = 64;
  BatchSession<HostEngine> session(engine, 4);
  session.SetUnifiedKvPool(&ctrl);
  StdoutServeOutput out;
  BatchCommandLoop<HostEngine> loop(engine, session, 256, out);
  BatchReadyFields rf;
  rf.context = 256;
  rf.streams = 4;
  rf.prefill_rows = 64;
  rf.slot_contexts = "256,256,256,256";
  rf.line_bytes = 65536;
  rf.model = ReadyModelJson();
  rf.kv_pool = true;
  out.Line(BatchReadyLine(rf));
  out.Flush();
  int yields = 0, peak = 0, contracted = 0;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!loop.Handle(line, false)) return 1;
    if (line.find("close") != std::string::npos && ++yields == 33) {
      ctrl.SpillColdPages(16);
      ctrl.FlushSpills();
      peak = ctrl.Pool().AllocatedSegments();
      ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{4ULL << 30, 18.5, true});
      ctrl.TickMaintenance();
      contracted = ctrl.Pool().AllocatedSegments();
      ctrl.SetHostPressureOverrideForTest(nemochonk::HostPressureSample{64ULL << 30, 0.0, true});
      std::ofstream(std::filesystem::path(opts.state_dir) / "rotation.txt")
          << yields << " " << peak << " " << contracted << " " << ctrl.Pool().Stats().spills_completed;
    }
    ctrl.Pool().CheckInvariants();
  }
  ctrl.FlushSpills();
  // Each prompt belongs to a different client. Only a resumed lease can match those pages.
  assert(ctrl.Pool().Stats().probation_promotions == 0);
  assert(peak > contracted && contracted > 0 && ctrl.Pool().Stats().spills_completed > 0);
}
