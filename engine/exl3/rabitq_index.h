// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rabitq_cache.h"
#include "../runtime/meminfo.h"
#include <memory>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace crucible::rabitq {
inline void Check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(std::string("RaBitQ: ") + hipGetErrorString(status));
}

struct DeviceBytes { const void* ptr; size_t bytes; };
inline CacheKey WeightKey(std::initializer_list<DeviceBytes> parts) {
  Sha256 hash;
  std::vector<uint8_t> chunk(4 << 20);
  for (auto [ptr, bytes] : parts) {
    hash.Update(reinterpret_cast<const uint8_t*>(&bytes), sizeof(bytes));
    for (size_t off = 0; off < bytes; off += chunk.size()) {
      const size_t n = std::min(bytes - off, chunk.size());
      Check(hipMemcpy(chunk.data(), static_cast<const uint8_t*>(ptr) + off, n, hipMemcpyDeviceToHost));
      hash.Update(chunk.data(), n);
    }
  }
  return hash.Digest();
}

struct Factors {
  float alpha0, error0, alpha2, error2;
  float residual, projection_error, norm, projection_step;
};
struct Query {
  float sub[kMaxRank], sub_norm, norm, residual, error, quantum;
  int sum;
  unsigned plane[8][kMaxDim / 32];
  int seeds[kSeeds];
  double cutoff;
  int ordered_max;
};
struct View {
  int dim, rows, rank;
  const float* basis;
  int8_t* projections;
  unsigned *high, *low;
  Factors* factors;
  Query* x;
  Packet* packet;
  float *rough, *upper, *exact;
  int *dots, *chosen, *flags;
  AuditRow* audit;
};

struct FreeDevice {
  void operator()(void* p) const noexcept {
    if (const auto e = hipFree(p); e != hipSuccess)
      std::fprintf(stderr, "RaBitQ release: %s\n", hipGetErrorString(e));
  }
};
using DevicePtr = std::unique_ptr<void, FreeDevice>;
inline DevicePtr Allocate(size_t bytes) {
  void* p = nullptr;
  Check(hipMalloc(&p, bytes));
  return DevicePtr(p);
}

// The same scratch serves both stages. Index lifetime equals weight lifetime;
// exactly one owner issues work on the default stream at a time.
struct Index {
  View view{};
  Packet result{};
  std::vector<DevicePtr> memory;
  CacheKey key{};
  bool ready = false;
  template<class T> T* Array(size_t n) {
    memory.push_back(Allocate(sizeof(T) * n));
    return static_cast<T*>(memory.back().get());
  }
  void Init(int d, int n, const char* path, const CacheKey& weights, bool exl3 = false) {
    // Stage 0 specializes these widths. Gather needs full blocks and
    // each of the largest seed grid's shards needs at least 128 rows.
    if ((d != kHeadScreenDimQwen4 && d != kHeadScreenDimFlashNext && d != kMaxDim) ||
        n < kSeeds * 128 || n % 256 || n > kHeadScreenMaxBlocks * 128)
      throw std::invalid_argument("unsupported RaBitQ shape");
    const auto basis = ReadCache(path, d, weights);
    const int rank = int(basis.size() / d);
    const size_t codes = size_t(n) * d / 32;
    size_t avail = 0, total = 0;
    Check(hipMemGetInfo(&avail, &total));
    if (!IndexFitsMemory(d, n, rank, exl3, avail, AvailableHostMemoryForStart()))
      throw std::runtime_error("insufficient headroom for RaBitQ");
    std::vector<float> values(basis.begin(), basis.end());
    auto* b = Array<float>(values.size());
    Check(hipMemcpy(b, values.data(), values.size() * sizeof(float), hipMemcpyHostToDevice));
    key = weights;
    view = {d, n, rank, b, Array<int8_t>(size_t(n) * rank), Array<unsigned>(codes), Array<unsigned>(codes),
            Array<Factors>(n), Array<Query>(1), Array<Packet>(1), Array<float>(n), Array<float>(n), Array<float>(n),
            Array<int>(n), Array<int>(n), Array<int>(n / 128), nullptr};
  }
  void Done() {
    Check(hipGetLastError());
    int bad = 0;
    Check(hipMemcpy(&bad, &view.packet->bad, sizeof(bad), hipMemcpyDeviceToHost));
    if (bad) throw std::runtime_error("nonfinite or out-of-range RaBitQ weights");
    ready = true;
    std::fprintf(stderr, "RaBitQ: %d x %d, PCA rank %d, z=%.1f\n", view.rows, view.dim, view.rank, kZ);
  }
  int Winner() const {
    int id = -1;
    float peak = -INFINITY;
    if (result.bad || result.count <= 0 || result.count >= kCap || !std::isfinite(result.peak) ||
        !std::isfinite(result.omitted) || !std::isfinite(result.mass)) return -1;
    for (int j = 0; j < result.count; ++j) {
      const auto c = result.items[j];
      if (c.id < 0 || c.id >= view.rows || !std::isfinite(c.score)) return -1;
      if (c.score > peak || (c.score == peak && c.id < id)) { id = c.id; peak = c.score; }
    }
    // The exact seed must survive. A tie with an omitted ID cannot prove argmax.
    return peak >= result.peak && result.omitted < peak ? id : -1;
  }
};

struct Exl3Head {
  const uint32_t* tiles;
  const __half *su, *sv;
  int dim, rows, bits;
  CacheKey Key() const {
    return WeightKey({{tiles, size_t(dim) * rows * bits / 8}, {su, size_t(dim) * 2}, {sv, size_t(rows) * 2}});
  }
};
void BuildExl3(Index& index, Exl3Head head, const char* path);
void ScoreExl3(Index& index, Exl3Head head, const __half* x, Plan plan, bool audit);

#ifdef RABITQ_BENCH
namespace bench {
template<class T> void Record(Index& index, int width, const T* device) {
  std::vector<T> raw(width);
  Check(hipMemcpy(raw.data(), device, width * sizeof(T), hipMemcpyDeviceToHost));
  std::vector<float> row(raw.begin(), raw.end());
  Capture(index.key.data(), width, row.data());
}
inline void Compare(const Index& index, const float* full) {
  const int n = index.view.rows;
  std::vector<AuditRow> audit(n);
  std::vector<float> reference(n);
  Check(hipMemcpy(audit.data(), index.view.audit, n * sizeof(AuditRow), hipMemcpyDeviceToHost));
  Check(hipMemcpy(reference.data(), full, n * sizeof(float), hipMemcpyDeviceToHost));
  Inspect(n, audit.data(), reference.data());
}
}
#endif
}  // namespace crucible::rabitq
