#pragma once

#include <hip/hip_runtime.h>

namespace crucible {

// ROCm 10.2 can leave a barrier on the null stream after instantiation.
// Submit it before replay without waiting for unrelated work to finish.
inline hipError_t InstantiateGraph(hipGraphExec_t* out, hipGraph_t graph) {
  hipGraphExec_t exec = nullptr;
  const auto created = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
  if (created != hipSuccess) return created;
  auto status = hipStreamQuery(nullptr);
  if (status == hipErrorNotReady) {
    // Keep the expected query result out of the next kernel's launch check.
    const auto last = hipGetLastError();
    status = last == hipErrorNotReady ? hipSuccess : last;
  }
  if (status != hipSuccess) {
    const auto cleanup = hipGraphExecDestroy(exec);
    return cleanup == hipSuccess ? status : cleanup;
  }
  *out = exec;
  return hipSuccess;
}

}  // namespace crucible
