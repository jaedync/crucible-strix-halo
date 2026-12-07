// Standalone gfx1151 bitwise verifier and ABAB benchmark for the UMA zero-copy ring.
// Compares:
//   Arm A (baseline): GPU work -> hipDeviceSynchronize -> CPU fill -> PinnedInputBuffer hipMemcpyAsync -> GPU consume
//   Arm B (UMA ring): GPU work overlaps CPU background fill into hipHostMallocMapped|Coherent ring -> UmaWaitKernel -> GPU consume
// across PLE decode (16 x 128 uint16_t = 4 KiB) and xgrammar bitmask (248,320 bits = 31 KiB) payloads.
#include "../engine/gfx1151/pinned_buffer.h"
#include "../engine/gfx1151/uma_ring.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace crucible;
using namespace crucible::uma;

// Simulates GPU trunk work (~120 us on gfx1151) while CPU prepares next-step payload.
__global__ void SimulateTrunkWorkKernel(float* buf, int n, int iters) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = buf[i];
  for (int k = 0; k < iters; ++k) v = v * 0.9999f + 0.0001f;
  buf[i] = v;
}

// Consumes uint16_t payload (PLE rows or bitmask words) and writes deterministic checksum per lane.
__global__ void ConsumePayloadKernel(const uint16_t* __restrict__ payload, int words, uint32_t* __restrict__ out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  uint32_t acc = 2166136261u ^ static_cast<uint32_t>(tid);
  for (int i = tid; i < words; i += stride) {
    acc = (acc ^ static_cast<uint32_t>(payload[i])) * 16777619u;
  }
  out[tid] = acc;
}

void FillPayload(uint16_t* dst, int words, int step, int cpu_spin_iters) {
  uint32_t mix = static_cast<uint32_t>(step * 2654435761u);
  for (int s = 0; s < cpu_spin_iters; ++s) mix = mix * 1664525u + 1013904223u;
  const uint16_t tag = static_cast<uint16_t>(mix & 0xFFFFu);
  for (int i = 0; i < words; ++i) {
    dst[i] = static_cast<uint16_t>((tag ^ static_cast<uint16_t>(i * 131 + step * 17)) & 0xFFFFu);
  }
}

bool VerifyBitwise(int words, const char* label) {
  constexpr int kSteps = 16;
  constexpr int kOutThreads = 256;
  uint16_t* d_copy = nullptr;
  uint32_t *d_out_a = nullptr, *d_out_b = nullptr;
  HIP_OK(hipMalloc(&d_copy, sizeof(uint16_t) * words));
  HIP_OK(hipMalloc(&d_out_a, sizeof(uint32_t) * kOutThreads));
  HIP_OK(hipMalloc(&d_out_b, sizeof(uint32_t) * kOutThreads));

  PinnedInputBuffer<uint16_t, 32768> pinned;
  UmaCoherentRing<uint16_t, 2> ring(static_cast<size_t>(words));
  std::vector<uint32_t> h_a(kOutThreads), h_b(kOutThreads);

  for (int step = 1; step <= kSteps; ++step) {
    // Arm A: PinnedInputBuffer hipMemcpyAsync
    uint16_t* p_a = pinned.Begin(static_cast<size_t>(words));
    FillPayload(p_a, words, step, 64);
    pinned.Commit(d_copy, static_cast<size_t>(words), 0);
    ConsumePayloadKernel<<<1, kOutThreads>>>(d_copy, words, d_out_a);
    HIP_OK(hipMemcpy(h_a.data(), d_out_a, sizeof(uint32_t) * kOutThreads, hipMemcpyDeviceToHost));

    // Arm B: UmaCoherentRing async background CPU producer -> UmaWaitKernel -> direct zero-copy read
    int slot = 0;
    uint32_t seq = 0;
    uint16_t* p_b = ring.BeginSlot(static_cast<size_t>(words), &slot, &seq);
    uint32_t* sig = ring.ReadyHostPtr(slot);
    std::thread producer([=]() {
      FillPayload(p_b, words, step, 64);
      __atomic_store_n(sig, seq, __ATOMIC_RELEASE);
    });
    const uint16_t* dev_b = ring.EnqueueWaitAndGetDevicePtr(slot, seq, 0);
    ConsumePayloadKernel<<<1, kOutThreads>>>(dev_b, words, d_out_b);
    ring.RecordConsumed(slot, 0);
    producer.join();
    HIP_OK(hipMemcpy(h_b.data(), d_out_b, sizeof(uint32_t) * kOutThreads, hipMemcpyDeviceToHost));

    if (ring.ErrorFlag() != 0u) {
      std::fprintf(stderr, "FAIL [%s] step %d: UmaWaitKernel error=0x%x\n", label, step, ring.ErrorFlag());
      return false;
    }
    if (std::memcmp(h_a.data(), h_b.data(), sizeof(uint32_t) * kOutThreads) != 0) {
      std::fprintf(stderr, "FAIL [%s] step %d: bitwise mismatch between PinnedInputBuffer and UmaCoherentRing\n",
                   label, step);
      return false;
    }
  }
  HIP_OK(hipFree(d_copy));
  HIP_OK(hipFree(d_out_a));
  HIP_OK(hipFree(d_out_b));
  std::printf("BITWISE PASS [%s]: %d steps x %d words (0 mismatches, error_flag=0)\n", label, kSteps, words);
  return true;
}

double BenchBaselineUs(int words, int steps, int gpu_iters, int cpu_iters) {
  constexpr int kWorkN = 65536;
  constexpr int kOutThreads = 256;
  float* d_work = nullptr;
  uint16_t* d_copy = nullptr;
  uint32_t* d_out = nullptr;
  HIP_OK(hipMalloc(&d_work, sizeof(float) * kWorkN));
  HIP_OK(hipMemset(d_work, 0, sizeof(float) * kWorkN));
  HIP_OK(hipMalloc(&d_copy, sizeof(uint16_t) * words));
  HIP_OK(hipMalloc(&d_out, sizeof(uint32_t) * kOutThreads));
  PinnedInputBuffer<uint16_t, 32768> pinned;

  HIP_OK(hipDeviceSynchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int s = 1; s <= steps; ++s) {
    SimulateTrunkWorkKernel<<<kWorkN / 256, 256>>>(d_work, kWorkN, gpu_iters);
    HIP_OK(hipDeviceSynchronize());
    uint16_t* p = pinned.Begin(static_cast<size_t>(words));
    FillPayload(p, words, s, cpu_iters);
    pinned.Commit(d_copy, static_cast<size_t>(words), 0);
    ConsumePayloadKernel<<<1, kOutThreads>>>(d_copy, words, d_out);
  }
  HIP_OK(hipDeviceSynchronize());
  const auto t1 = std::chrono::steady_clock::now();
  HIP_OK(hipFree(d_work));
  HIP_OK(hipFree(d_copy));
  HIP_OK(hipFree(d_out));
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / steps;
}

double BenchUmaOverlapUs(int words, int steps, int gpu_iters, int cpu_iters) {
  constexpr int kWorkN = 65536;
  constexpr int kOutThreads = 256;
  float* d_work = nullptr;
  uint32_t* d_out = nullptr;
  HIP_OK(hipMalloc(&d_work, sizeof(float) * kWorkN));
  HIP_OK(hipMemset(d_work, 0, sizeof(float) * kWorkN));
  HIP_OK(hipMalloc(&d_out, sizeof(uint32_t) * kOutThreads));
  UmaCoherentRing<uint16_t, 2> ring(static_cast<size_t>(words));

  // Persistent worker thread mirrors PleHostTable's front_ thread.
  struct Job {
    uint16_t* dst = nullptr;
    uint32_t* sig = nullptr;
    uint32_t seq = 0;
    int step = 0;
  };
  std::atomic<uint32_t> job_gen{0}, done_gen{0};
  std::atomic<bool> stop{false};
  Job cur_job{};
  std::thread worker([&]() {
    uint32_t seen = 0;
    while (!stop.load(std::memory_order_acquire)) {
      const uint32_t g = job_gen.load(std::memory_order_acquire);
      if (g == seen) continue;
      seen = g;
      FillPayload(cur_job.dst, words, cur_job.step, cpu_iters);
      __atomic_store_n(cur_job.sig, cur_job.seq, __ATOMIC_RELEASE);
      done_gen.store(seen, std::memory_order_release);
    }
  });

  HIP_OK(hipDeviceSynchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int s = 1; s <= steps; ++s) {
    int slot = 0;
    uint32_t seq = 0;
    uint16_t* dst = ring.BeginSlot(static_cast<size_t>(words), &slot, &seq);
    while (done_gen.load(std::memory_order_acquire) != static_cast<uint32_t>(s - 1)) {}
    cur_job = Job{dst, ring.ReadyHostPtr(slot), seq, s};
    job_gen.store(static_cast<uint32_t>(s), std::memory_order_release);

    SimulateTrunkWorkKernel<<<kWorkN / 256, 256>>>(d_work, kWorkN, gpu_iters);
    const uint16_t* dev = ring.EnqueueWaitAndGetDevicePtr(slot, seq, 0);
    ConsumePayloadKernel<<<1, kOutThreads>>>(dev, words, d_out);
    ring.RecordConsumed(slot, 0);
  }
  HIP_OK(hipDeviceSynchronize());
  const auto t1 = std::chrono::steady_clock::now();
  stop.store(true, std::memory_order_release);
  worker.join();
  if (ring.ErrorFlag() != 0u) {
    std::fprintf(stderr, "FAIL: UmaWaitKernel error=0x%x during benchmark\n", ring.ErrorFlag());
    std::abort();
  }
  HIP_OK(hipFree(d_work));
  HIP_OK(hipFree(d_out));
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / steps;
}

}  // namespace

int main() {
  if (!VerifyBitwise(2048, "ple_decode_4kib")) return 1;
  if (!VerifyBitwise(15520, "xgrammar_mask_31kib")) return 1;

  constexpr int kSteps = 100;
  constexpr int kGpuIters = 128;
  constexpr int kCpuIters = 25000;
  constexpr int kWords = 15520 + 2048;  // 31 KiB mask + 4 KiB PLE combined
  // Warmup
  (void)BenchBaselineUs(kWords, 10, kGpuIters, kCpuIters);
  (void)BenchUmaOverlapUs(kWords, 10, kGpuIters, kCpuIters);

  std::printf("ABAB UMA Zero-Copy Overlap (words=%d, steps=%d):\n", kWords, kSteps);
  for (int p = 0; p < 3; ++p) {
    const double a = BenchBaselineUs(kWords, kSteps, kGpuIters, kCpuIters);
    const double b = BenchUmaOverlapUs(kWords, kSteps, kGpuIters, kCpuIters);
    std::printf("  pair %d: baseline=%.2f us/step  uma_ring=%.2f us/step  speedup=%.3fx\n", p + 1, a, b, a / b);
  }
  std::printf("POC3_LIVE_VERIFY: PASS\n");
  return 0;
}
