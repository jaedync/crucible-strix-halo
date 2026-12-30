// Host-runnable ASan+UBSan RAII and cleanup unit tests for the 4 paged KV slabs (CRU-H10)
// and NemoChonk DFlash2 HIP graph capture cleanup (CRU-L3).
//
// Exercises real production classes directly:
//   - crucible::ffi::hy4flash::Hy4FlashGpuPagedStorage (engine/ffi/hy4flash_gpu_paged_storage.h)
//   - crucible::deepseekv41::Dsv41UnifiedKvSlab        (engine/model/deepseekv41/gpu_state.h)
//   - crucible::glm5next::Glm5NextUnifiedKvSlab        (engine/model/glm5next/gpu_state.h)
//   - crucible::nemochonk::Buffer & UnifiedKvSlab      (engine/model/nemochonk/{weights,gpu_forward}.h)
//   - crucible::nemochonk::dflash2_gpu::GpuRuntime     (engine/model/nemochonk/dflash2_gpu.h)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mock_hip {

std::mutex mu;
std::unordered_map<void*, size_t> live_dev;
std::unordered_set<void*> live_streams;
std::unordered_set<void*> live_events;
std::unordered_set<void*> live_graphs;
std::unordered_set<void*> live_graph_execs;

std::atomic<uintptr_t> next_handle{0x30000};
std::atomic<int> double_frees{0};
std::atomic<int> invalid_handles{0};

std::atomic<int> fail_dev_malloc_after{-1};
std::atomic<int> fail_dev_free_after{-1};
std::atomic<int> fail_graph_instantiate_after{-1};

bool ShouldTrigger(std::atomic<int>& counter) {
  int cur = counter.load(std::memory_order_relaxed);
  while (cur >= 0) {
    if (cur == 0) return true;
    if (counter.compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) return false;
  }
  return false;
}

void ResetFaults() {
  fail_dev_malloc_after.store(-1, std::memory_order_relaxed);
  fail_dev_free_after.store(-1, std::memory_order_relaxed);
  fail_graph_instantiate_after.store(-1, std::memory_order_relaxed);
  double_frees.store(0, std::memory_order_relaxed);
  invalid_handles.store(0, std::memory_order_relaxed);
}

size_t LiveDevCount() {
  std::lock_guard<std::mutex> lk(mu);
  return live_dev.size();
}
size_t LiveGraphCount() {
  std::lock_guard<std::mutex> lk(mu);
  return live_graphs.size();
}
size_t LiveGraphExecCount() {
  std::lock_guard<std::mutex> lk(mu);
  return live_graph_execs.size();
}

}  // namespace mock_hip

extern "C" {

const char* hipGetErrorString(hipError_t err) {
  return err == hipSuccess ? "hipSuccess" : "mockHipError";
}

hipError_t query_error = hipSuccess;
hipError_t hipGetLastError(void) { return std::exchange(query_error, hipSuccess); }

hipError_t hipMalloc(void** ptr, size_t bytes) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_dev_malloc_after)) return hipErrorOutOfMemory;
  void* p = std::calloc(1, bytes ? bytes : 1);
  if (!p) return hipErrorOutOfMemory;
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_dev[p] = bytes;
  }
  *ptr = p;
  return hipSuccess;
}

hipError_t hipFree(void* ptr) {
  if (!ptr) return hipSuccess;
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    if (mock_hip::live_dev.erase(ptr) != 1) {
      mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
      return hipErrorInvalidValue;
    }
  }
  std::free(ptr);
  return mock_hip::ShouldTrigger(mock_hip::fail_dev_free_after) ? hipErrorUnknown : hipSuccess;
}

hipError_t hipHostMalloc(void** ptr, size_t bytes, unsigned int) {
  void* p = std::calloc(1, bytes ? bytes : 1);
  if (!p) return hipErrorOutOfMemory;
  *ptr = p;
  return hipSuccess;
}
hipError_t hipHostFree(void* ptr) {
  std::free(ptr);
  return hipSuccess;
}
hipError_t hipHostRegister(void*, size_t, unsigned int) { return hipSuccess; }
hipError_t hipHostUnregister(void*) { return hipSuccess; }
hipError_t hipHostGetDevicePointer(void** dev_ptr, void* host_ptr, unsigned int) {
  *dev_ptr = host_ptr;
  return hipSuccess;
}
hipError_t hipGetDevice(int* dev) {
  *dev = 0;
  return hipSuccess;
}
hipError_t hipDeviceGetAttribute(int* val, hipDeviceAttribute_t, int) {
  *val = 1;
  return hipSuccess;
}

hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind) {
  if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
  return hipSuccess;
}
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t) {
  if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
  return hipSuccess;
}
hipError_t hipMemcpyWithStream(void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t) {
  if (bytes > 0 && dst && src) std::memcpy(dst, src, bytes);
  return hipSuccess;
}
hipError_t hipMemcpy2DAsync(void* dst, size_t dp, const void* src, size_t sp, size_t w, size_t h, hipMemcpyKind,
                            hipStream_t) {
  for (size_t r = 0; r < h; ++r) {
    if (w > 0 && dst && src) std::memcpy(static_cast<uint8_t*>(dst) + r * dp, static_cast<const uint8_t*>(src) + r * sp, w);
  }
  return hipSuccess;
}
hipError_t hipMemset(void* dst, int value, size_t bytes) {
  if (bytes > 0 && dst) std::memset(dst, value, bytes);
  return hipSuccess;
}
hipError_t hipMemsetAsync(void* dst, int value, size_t bytes, hipStream_t) {
  if (bytes > 0 && dst) std::memset(dst, value, bytes);
  return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int) {
  auto* h = reinterpret_cast<hipStream_t>(mock_hip::next_handle.fetch_add(16, std::memory_order_relaxed));
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_streams.insert(h);
  }
  *stream = h;
  return hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t stream) {
  if (!stream) {
    mock_hip::invalid_handles.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  std::lock_guard<std::mutex> lk(mock_hip::mu);
  if (mock_hip::live_streams.erase(stream) != 1) {
    mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipDeviceSynchronize(void) { return hipSuccess; }
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned int) { return hipSuccess; }

hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int) {
  auto* h = reinterpret_cast<hipEvent_t>(mock_hip::next_handle.fetch_add(16, std::memory_order_relaxed));
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_events.insert(h);
  }
  *event = h;
  return hipSuccess;
}
hipError_t hipEventDestroy(hipEvent_t event) {
  if (!event) {
    mock_hip::invalid_handles.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  std::lock_guard<std::mutex> lk(mock_hip::mu);
  if (mock_hip::live_events.erase(event) != 1) {
    mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }

int null_queries = 0;
hipError_t query_status = hipSuccess;
hipError_t hipStreamQuery(hipStream_t stream) {
  if (stream) return hipErrorInvalidHandle;
  ++null_queries;
  if (query_status == hipErrorNotReady) query_error = query_status;
  return query_status;
}
hipError_t hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode) { return hipSuccess; }
hipError_t hipStreamEndCapture(hipStream_t, hipGraph_t* graph) {
  auto* g = reinterpret_cast<hipGraph_t>(mock_hip::next_handle.fetch_add(16, std::memory_order_relaxed));
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_graphs.insert(g);
  }
  *graph = g;
  return hipSuccess;
}
hipError_t hipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t, hipGraphNode_t*, char*, size_t) {
  if (mock_hip::ShouldTrigger(mock_hip::fail_graph_instantiate_after)) return hipErrorUnknown;
  auto* e = reinterpret_cast<hipGraphExec_t>(mock_hip::next_handle.fetch_add(16, std::memory_order_relaxed));
  {
    std::lock_guard<std::mutex> lk(mock_hip::mu);
    mock_hip::live_graph_execs.insert(e);
  }
  *exec = e;
  return hipSuccess;
}
hipError_t hipGraphDestroy(hipGraph_t graph) {
  if (!graph) {
    mock_hip::invalid_handles.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  std::lock_guard<std::mutex> lk(mock_hip::mu);
  if (mock_hip::live_graphs.erase(graph) != 1) {
    mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  return hipSuccess;
}
hipError_t hipGraphExecDestroy(hipGraphExec_t exec) {
  if (!exec) {
    mock_hip::invalid_handles.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  std::lock_guard<std::mutex> lk(mock_hip::mu);
  if (mock_hip::live_graph_execs.erase(exec) != 1) {
    mock_hip::double_frees.fetch_add(1, std::memory_order_relaxed);
    return hipErrorInvalidHandle;
  }
  return hipSuccess;
}
hipError_t hipGraphLaunch(hipGraphExec_t, hipStream_t) { return hipSuccess; }

hipError_t __hipPushCallConfiguration(dim3, dim3, size_t, hipStream_t) { return hipSuccess; }
hipError_t __hipPopCallConfiguration(dim3*, dim3*, size_t*, hipStream_t*) { return hipSuccess; }
hipError_t hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t) { return hipSuccess; }

}  // extern "C"

#include "../engine/ffi/hy4flash_gpu_paged_storage.h"
#include "../engine/model/deepseekv41/gpu_state.h"
#include "../engine/model/glm5next/gpu_state.h"
#include "../engine/model/nemochonk/gpu_forward.h"
#include "../engine/model/nemochonk/dflash2_gpu.h"

// External kernel-launcher stubs for NemoChonk DFlash2 GpuRuntime host execution.
namespace crucible::nemochonk::dflash2_gpu {
void LaunchPackG64Tiled(const uint16_t*, uint8_t*, uint16_t*, int, int, bool, int*, void*) {}
void LaunchPackBf16Tiled(const uint16_t*, uint16_t*, int, int, void*) {}
void LaunchLinear(const GpuLinearRef&, const float*, int, float*, int, uint16_t*, size_t, bool, void*) {}
void LaunchFusedQ4ScreenTopK(const uint8_t*, const uint16_t*, int, int, const float*, uint16_t*, int, int, float,
                             float, DFlashHeadMode, const BatchSlotDesc*, int, int, int*, float*, int*, float*, void*) {}
void LaunchScaleSoftcapLogits(float*, int, int, float, float, void*) {}
void LaunchScatterTap(const float*, uint16_t*, int, int, int, int, int, void*) {}
void LaunchGatherTapsBf16ToFp32(const uint16_t*, int, const int*, float*, int, int, void*) {}
void LaunchCommitContext(const GpuWeightsRef&, const uint16_t*, int, int, int, GpuKvSlotRef&, const GpuWorkspaceRef&,
                         bool, void*) {}
void LaunchCommitContextFp32(const GpuWeightsRef&, const float*, int, int, GpuKvSlotRef&, const GpuWorkspaceRef&, bool,
                             void*) {}
void LaunchDraftBlock(const GpuWeightsRef&, const GpuKvSlotRef&, const uint16_t*, int, int, const GpuWorkspaceRef&,
                      bool, void*) {}
void LaunchDraftBlockBatch(const GpuWeightsRef&, const BatchSlotDesc*, int, const uint16_t*, const GpuWorkspaceRef&,
                           bool, void*) {}
void LaunchTopK32(const float*, int, int, int, int*, float*, int*, float*, void*) {}
void LaunchLinearWalk(const GpuWeightsRef&, const float*, const int*, const float*, int, int, double, uint64_t, int,
                      const AdaptiveVerifyCurve&, DraftLinearOut*, void*) {}
void LaunchLinearWalkBatch(const GpuWeightsRef&, const float*, const int*, const float*, const BatchSlotDesc*, int,
                           const AdaptiveVerifyCurve&, DraftLinearOut*, void*) {}
void LaunchLinearWalkStep(const GpuWeightsRef&, const float*, const int*, const float*, const SingleStepArgs*,
                          DraftLinearOut*, void*) {}
void LaunchPlanTree(const GpuWeightsRef&, const float*, const int*, const float*, const GpuTreePlanParams&, void*,
                    void*) {}
void LaunchPlanTreeStep(const GpuWeightsRef&, const float*, const int*, const float*, const SingleStepArgs*, void*,
                        void*) {}
void LaunchWideGdpScan(int, kernels::GdpWeights, kernels::GdpRows, float*, float*, int, DFlashTreeFork, void*) {}
void LaunchWideGdpAccept(float*, const float*, int, DFlashTreeFork, void*) {}
void LaunchTreeIds16(int*, int, int, int, DFlashTreeFork, void*) {}
void LaunchMaskSiblings16(float*, int, int, int, int, DFlashTreeFork, void*) {}
}  // namespace crucible::nemochonk::dflash2_gpu

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

// (c1) CRU-H10: Hy4FlashGpuPagedStorage::FreeSegment with failing hipFree must not leave dangling unique_ptr
// or double-free on retry or destructor.
void TestHy4FlashSlabFailingFreeSegment() {
  mock_hip::ResetFaults();
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  const unsigned long rec_before = crucible::RecordedDeviceFailures();
  {
    crucible::ffi::hy4flash::Hy4FlashPagedKvOptions opts{};
    opts.max_slots = 1;
    opts.pages_per_segment = 2;
    opts.initial_segments = 1;
    opts.max_segments = 4;
    hipStream_t st = nullptr;
    HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    {
      crucible::ffi::hy4flash::Hy4FlashGpuPagedStorage storage(opts, st);
      CHECK(storage.TryAllocateSegment(1));
      CHECK(storage.HasSegment(1));
      mock_hip::fail_dev_free_after.store(0, std::memory_order_relaxed);
      try {
        storage.FreeSegment(1);
      } catch (const crucible::FatalError& err) {
        CHECK(err.Kind() == crucible::FatalKind::kDevice);
      }
      mock_hip::fail_dev_free_after.store(-1, std::memory_order_relaxed);
      CHECK(!storage.HasSegment(1));
      // Retry must be a safe no-op with zero double-free.
      storage.FreeSegment(1);
      CHECK(mock_hip::double_frees.load() == 0);
    }
    HIP_OK(hipStreamDestroy(st));
  }
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
  CHECK(crucible::RecordedDeviceFailures() > rec_before);
}

// (c2) CRU-H10: Dsv41UnifiedKvSlab::FreeSegment with failing hipFree must clear seg_mem before hipFree
// so retry and destructor never double-free.
void TestDeepseekV41SlabFailingFreeSegment() {
  mock_hip::ResetFaults();
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  const unsigned long rec_before = crucible::RecordedDeviceFailures();
  {
    crucible::deepseekv41::Dsv41PagedKvGeometry g{};
    g.num_sources = 1;
    g.layer_id[0] = 0;
    g.ratio[0] = 1;
    g.rows_per_page[0] = 64;
    g.rows_shift[0] = 6;
    g.comp_row_bytes = 64;
    g.index_row_bytes = 32;
    g.flat_comp_off[0] = 0;
    g.flat_index_off[0] = 64 * 64;
    g.page_payload_bytes = 64 * 96;

    crucible::deepseekv41::Dsv41UnifiedKvSlab slab;
    slab.Init(g, /*pps=*/2, /*slots=*/1);
    CHECK(slab.TryAllocateSegment(0));
    CHECK(slab.HasSegment(0));
    mock_hip::fail_dev_free_after.store(0, std::memory_order_relaxed);
    try {
      slab.FreeSegment(0);
    } catch (const crucible::FatalError& err) {
      CHECK(err.Kind() == crucible::FatalKind::kDevice);
    }
    mock_hip::fail_dev_free_after.store(-1, std::memory_order_relaxed);
    CHECK(!slab.HasSegment(0));
    slab.FreeSegment(0);
    CHECK(mock_hip::double_frees.load() == 0);
  }
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
  CHECK(crucible::RecordedDeviceFailures() > rec_before);
}

// (c3) CRU-H10: Glm5NextUnifiedKvSlab::FreeSegment with failing hipFree must clear segment_bases before hipFree
// so retry and destructor never double-free.
void TestGlm5NextSlabFailingFreeSegment() {
  mock_hip::ResetFaults();
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  const unsigned long rec_before = crucible::RecordedDeviceFailures();
  {
    crucible::glm5next::Glm5NextConfig cfg{};
    cfg.geom = crucible::glm5next::kGlm5NextTiny;
    cfg.layer_types = cfg.geom.DefaultLayerTypes();
    cfg.mlp_layer_types = cfg.geom.DefaultMlpTypes();
    cfg.eos_token_ids = {1, 2, 3};
    cfg.has_vision = false;

    crucible::glm5next::Glm5NextUnifiedKvSlab slab(cfg, /*pps=*/2, /*max_segs=*/4, /*slots=*/1);
    CHECK(slab.TryAllocateSegment(0));
    CHECK(slab.segment_bases[0] != nullptr);
    mock_hip::fail_dev_free_after.store(0, std::memory_order_relaxed);
    try {
      slab.FreeSegment(0);
    } catch (const crucible::FatalError& err) {
      CHECK(err.Kind() == crucible::FatalKind::kDevice);
    }
    mock_hip::fail_dev_free_after.store(-1, std::memory_order_relaxed);
    CHECK(slab.segment_bases[0] == nullptr);
    slab.FreeSegment(0);
    CHECK(mock_hip::double_frees.load() == 0);
  }
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
  CHECK(crucible::RecordedDeviceFailures() > rec_before);
}

// (c4) CRU-H10: nemochonk::Buffer::Reset() and UnifiedKvSlab::FreeSegment with failing hipFree must detach
// ptr_ before hipFree so retry and destructor never double-free.
void TestNemochonkSlabAndBufferFailingFreeSegment() {
  mock_hip::ResetFaults();
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  const unsigned long rec_before = crucible::RecordedDeviceFailures();

  // Direct Buffer::Reset() test.
  {
    crucible::nemochonk::Buffer buf;
    buf.Allocate(1024);
    CHECK(buf.Data() != nullptr);
    mock_hip::fail_dev_free_after.store(0, std::memory_order_relaxed);
    try {
      buf.Reset();
    } catch (const crucible::FatalError& err) {
      CHECK(err.Kind() == crucible::FatalKind::kDevice);
    }
    mock_hip::fail_dev_free_after.store(-1, std::memory_order_relaxed);
    CHECK(buf.Data() == nullptr);
    buf.Reset();
    CHECK(mock_hip::double_frees.load() == 0);
  }
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
  CHECK(crucible::RecordedDeviceFailures() > rec_before);

  // UnifiedKvSlab::FreeSegment test.
  const unsigned long rec_before2 = crucible::RecordedDeviceFailures();
  {
    crucible::nemochonk::gpu::UnifiedKvSlab slab;
    slab.ConfigureDynamic(/*pps=*/2, /*initial=*/1, /*max=*/4, /*slots=*/1);
    CHECK(slab.TryAllocateSegment(1));
    CHECK(slab.AllocatedSegments() == 2);
    mock_hip::fail_dev_free_after.store(0, std::memory_order_relaxed);
    try {
      slab.FreeSegment(1);
    } catch (const crucible::FatalError& err) {
      CHECK(err.Kind() == crucible::FatalKind::kDevice);
    }
    mock_hip::fail_dev_free_after.store(-1, std::memory_order_relaxed);
    CHECK(slab.AllocatedSegments() == 1);
    CHECK(mock_hip::double_frees.load() == 0);
  }
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
  CHECK(crucible::RecordedDeviceFailures() > rec_before2);
}

// (e5) CRU-L3: nemochonk::dflash2_gpu::GpuRuntime graph capture must destroy hipGraph_t if hipGraphInstantiate throws.
void TestNemochonkDFlash2GraphInstantiateFailureDestroysGraph() {
  using namespace crucible::nemochonk;
  using namespace crucible::nemochonk::dflash2_gpu;
  mock_hip::ResetFaults();
  NemoDFlashGeometry g{};
  g.hidden = 64;
  g.layers = 1;
  g.q_heads = 2;
  g.kv_heads = 1;
  g.head_dim = 32;
  g.intermediate = 64;
  g.vocab = 64;
  g.block_size = 4;
  g.conv_taps = 2;
  g.conv_group_size = 16;
  g.selector_rank = 16;
  g.selector_top_k = 8;
  g.mask_token_id = 0;
  g.sliding_window = 16;
  g.global_window = 16;
  g.max_context = 64;
  g.num_taps = 1;
  g.tap_mode = NemoDFlashTapMode::kReadout;
  g.target_layer_ids[0] = 0;
  g.tap_sublayer_ids[0] = 0;
  g.rms_norm_eps = 1e-5f;
  g.rope_theta = 10000.0f;
  g.output_multiplier = 1.0f;
  g.final_logit_softcap = 0.0f;
  CHECK(g.IsValid(/*allow_synthetic_target=*/true));

  auto mk_lin = [](int in_d, int out_d) {
    NemoDFlashHostLinear l;
    l.in_dim = in_d;
    l.out_dim = out_d;
    l.dense.assign(size_t(in_d) * size_t(out_d), 0.01f);
    return l;
  };
  NemoDFlashHostWeights hw{};
  hw.geom = g;
  hw.format = NemoDFlashPackFormat::kDenseBf16;
  hw.sel_hidden_proj = mk_lin(g.hidden, g.selector_rank);
  hw.sel_pred.assign(size_t(g.vocab) * size_t(g.selector_rank), 0);
  hw.sel_succ.assign(size_t(g.vocab) * size_t(g.selector_rank), 0);
  hw.fc = mk_lin(g.FeatureWidth(), g.hidden);
  hw.hidden_norm.assign(size_t(g.hidden), 1.0f);
  hw.norm.assign(size_t(g.hidden), 1.0f);
  hw.layers.resize(1);
  auto& L = hw.layers[0];
  L.input_norm.assign(size_t(g.hidden), 1.0f);
  L.post_attn_norm.assign(size_t(g.hidden), 1.0f);
  L.q_norm.assign(size_t(g.head_dim), 1.0f);
  L.k_norm.assign(size_t(g.head_dim), 1.0f);
  L.attn_conv_base.assign(size_t(2 * g.conv_taps) * size_t(g.hidden), 0);
  L.mlp_conv_base.assign(size_t(2 * g.conv_taps) * size_t(g.hidden), 0);
  L.attn_conv_proj = mk_lin(g.hidden, g.ConvProjOut());
  L.mlp_conv_proj = mk_lin(g.hidden, g.ConvProjOut());
  L.q_proj = mk_lin(g.hidden, g.QDim());
  L.k_proj = mk_lin(g.hidden, g.KvDim());
  L.v_proj = mk_lin(g.hidden, g.KvDim());
  L.o_proj = mk_lin(g.QDim(), g.hidden);
  L.gate_proj = mk_lin(g.hidden, g.intermediate);
  L.up_proj = mk_lin(g.hidden, g.intermediate);
  L.down_proj = mk_lin(g.intermediate, g.hidden);

  {
    GpuRuntime rt;
    rt.Init(hw, /*max_tap_rows=*/16, /*exact=*/false, /*tree=*/false, /*allocate_wide_gdp_saved=*/false);
    CHECK(rt.GraphEnabled());
    mock_hip::fail_graph_instantiate_after.store(0, std::memory_order_relaxed);
    SingleStepArgs args{};
    DraftLinearOut out_lin{};
    uint16_t emb = 0;
    uint8_t codes = 0;
    uint16_t scales = 0;
    bool threw = false;
    try {
      rt.RunSingleFastDraft(&emb, &codes, &scales, args, /*run_tree=*/false, &out_lin, nullptr);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    mock_hip::fail_graph_instantiate_after.store(-1, std::memory_order_relaxed);
    CHECK(threw);
    CHECK(mock_hip::LiveGraphCount() == 0);
    CHECK(mock_hip::LiveGraphExecCount() == 0);
    CHECK(null_queries == 0);
    query_status = hipErrorUnknown;
    threw = false;
    try {
      rt.RunSingleFastDraft(&emb, &codes, &scales, args, false, &out_lin, nullptr);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    CHECK(null_queries == 1);
    CHECK(mock_hip::LiveGraphCount() == 0);
    CHECK(mock_hip::LiveGraphExecCount() == 0);
    query_status = hipErrorNotReady;
    rt.RunSingleFastDraft(&emb, &codes, &scales, args, false, &out_lin, nullptr);
    CHECK(null_queries == 2);
    CHECK(mock_hip::LiveGraphExecCount() == 1);
    CHECK(hipGetLastError() == hipSuccess);
    rt.RunSingleFastDraft(&emb, &codes, &scales, args, false, &out_lin, nullptr);
    CHECK(null_queries == 2);
    query_status = hipSuccess;
  }
  CHECK(crucible::InstantiateGraph(nullptr, nullptr) == hipErrorInvalidValue);
  CHECK(mock_hip::LiveGraphExecCount() == 0);
  CHECK(mock_hip::LiveDevCount() == 0);
  CHECK(mock_hip::double_frees.load() == 0);
}

}  // namespace

int main() {
  TestHy4FlashSlabFailingFreeSegment();
  TestDeepseekV41SlabFailingFreeSegment();
  TestGlm5NextSlabFailingFreeSegment();
  TestNemochonkSlabAndBufferFailingFreeSegment();
  TestNemochonkDFlash2GraphInstantiateFailureDestroysGraph();
  if (g_failures != 0) {
    std::fprintf(stderr, "FAIL: paged_slabs_raii_host_test (%d failures)\n", g_failures);
    return 1;
  }
  std::puts("PASS: paged_slabs_raii_host_test");
  return 0;
}
