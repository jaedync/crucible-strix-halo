// Shows finding F7c, which stays open: PagedPrefillCut (prefill_batch_plan.h) misses two checkpoints. The output of a request
// stays correct; a later request reuses fewer tokens. Findings F2 and F4 are in engine.hip, so they have only model checks.
// The tests of the fixed findings are in tests/qwen4_kv_lifecycle_test.cpp and tests/tool_phase_test.cpp.
#include "../../../engine/serve/prefill_batch_plan.h"

#include <cstdio>
#include <vector>

using namespace crucible;

int main() {
  // The shared prefix ends 6 rows after the cursor, so the cut leaves the bulk kernels (more than kMaxRows rows).
  const int short_cut = PagedPrefillCut(/*cursor=*/250, /*rows=*/250, /*prompt_len=*/500, /*shared_prefix_tokens=*/256);
  // Position 256 is inside the image at [100, 300). The page end at 64 is free, but the prompt gets no cut at all.
  ImageInput image{};
  image.offset = 100;
  image.height = 10 * kVisionUnit;
  image.width = 20 * kVisionUnit;
  const std::vector<ImageInput> images{image};
  const int image_cut = PagedPrefillCut(/*cursor=*/0, /*rows=*/310, /*prompt_len=*/310, /*shared_prefix_tokens=*/0, images,
                                        {}, 0, "auto", /*exact_mode=*/false, kKvPageTokens);
  const bool open = short_cut == 6 && image_cut == 310;
  std::printf("F7c %s: cut after %d rows, cut before an image after %d rows\n", open ? "is open" : "has changed", short_cut,
              image_cut);
  return open ? 0 : 1;
}
