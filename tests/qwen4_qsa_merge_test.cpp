#define QWEN4_MODEL_TARGET 1
#include "../engine/model/flashnext/geometry.h"
#include "../engine/layers/qsa_top_plan.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

using namespace crucible;
namespace {
void TestWaveMergeOwnership() {
  // The two four-value fragments must go through the same 128-wide transforms as the block merge.
  std::vector<int> hits(kHeadDim);
  for (int lane = 0; lane < 32; ++lane) {
    for (int half = 0; half < 2; ++half) {
      const int first = QsaTailMergeChannel(lane, half);
      assert(first / 128 == half && (first % 128) / 4 == lane);
      for (int i = 0; i < 4; ++i) ++hits.at(first + i);
    }
  }
  for (int n : hits) assert(n == 1);
}

void TestTailKernelReleaseFenceBeforeBarrier() {
#ifdef CRUCIBLE_REPO_ROOT
  const std::filesystem::path root = CRUCIBLE_REPO_ROOT;
#else
  const std::filesystem::path root = std::filesystem::path(__FILE__).parent_path().parent_path();
#endif
  std::ifstream in(root / "engine/layers/qsa_long.h");
  assert(in.good());
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string src = ss.str();

  const size_t kpos = src.find("QsaAttnTailKernel(");
  assert(kpos != std::string::npos);
  const size_t split_pos = src.find("QsaGqaSplitBody(", kpos);
  const size_t fence_pos = src.find("__builtin_amdgcn_fence(__ATOMIC_RELEASE, \"agent\")", split_pos);
  const size_t bar_pos = src.find("__syncthreads();", split_pos);
  const size_t sig_pos = src.find("__hip_atomic_fetch_add(sync", split_pos);
  // Regression guard: multi-wave partial stores must be agent-released BEFORE __syncthreads() so wave 0
  // never signals sync while waves 1..kQsaGqa-1 still have in-flight global stores.
  assert(split_pos != std::string::npos);
  assert(fence_pos != std::string::npos);
  assert(bar_pos != std::string::npos);
  assert(sig_pos != std::string::npos);
  assert(split_pos < fence_pos && fence_pos < bar_pos && bar_pos < sig_pos);
}

}  // namespace

int main() {
  TestWaveMergeOwnership();
  TestTailKernelReleaseFenceBeforeBarrier();
}
