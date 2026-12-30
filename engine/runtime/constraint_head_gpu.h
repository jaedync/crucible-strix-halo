// A sparse EXL3 score still needs all 128 channels of its output Hadamard block.
#pragma once
#include "constraint_forced.h"
#include "../exl3/plans.h"

namespace crucible {
namespace constraint_head {
// EXL3 codewords decode to bounded halves. A finite transformed input and finite output
// scales bound every fp32 dot, split sum and butterfly, including the blocks we omit.
__global__ void __launch_bounds__(256) CheckInputs(const __half* xh, int n, const __half* scales, int width,
                                                    int* invalid) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if ((i < n && !isfinite(__half2float(xh[i]))) || (i < width && !isfinite(__half2float(scales[i]))))
    atomicExch(invalid, 1);
}

__global__ void __launch_bounds__(256) Gather(const float* logits, const int* offsets, int n, float* values) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) values[i] = logits[offsets[i]];
}

// Only constrained passes allocate descriptors. Each transfer completes before the next pass reuses them.
template <class T>
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { if (data_) HIP_OK_CLEANUP(hipFree(data_)); }
  T* Reserve(size_t count) {
    if (count > capacity_) {
      T* next = nullptr;
      HIP_OK(hipMalloc(&next, count * sizeof(T)));
      if (data_) HIP_OK_CLEANUP(hipFree(data_));
      data_ = next;
      capacity_ = count;
    }
    return data_;
  }
  T* Copy(std::span<const T> src) {
    T* dst = Reserve(src.size());
    HIP_OK(hipMemcpy(dst, src.data(), src.size_bytes(), hipMemcpyHostToDevice));
    return dst;
  }
 private:
  T* data_ = nullptr;
  size_t capacity_ = 0;
};

struct Schedule {
  std::vector<LinJob> jobs;
  std::vector<GemvItem> items;
  std::vector<XfItem> outputs;
  std::vector<int> offsets, dense;

  // Keep the native split count and layout. Separate output transforms avoid sharing the
  // last-split counters across rows with different masks.
  void Add(const LinJob& full, int row, const ConstraintRow& mask) {
    if (mask.ids.empty()) { dense.push_back(row); return; }
    if (mask.Forced()) return;
    const int index = int(jobs.size());
    auto& j = jobs.emplace_back(full);
    j.R = 1;
    j.xh += size_t(row) * j.I;
    j.partial += size_t(index) * j.S * j.O;
    j.dst += size_t(row) * j.ldd;
    int last = -1;
    for (int id : mask.ids) {
      offsets.push_back(row * j.ldd + id);
      const int block = id / 128;
      if (block == last) continue;
      last = block;
      for (int s = 0; s < j.S; ++s) items.push_back({index, s, block * 8, 8});
      outputs.push_back({index, 0, block});
    }
  }
};
}  // namespace constraint_head

class ConstraintHeadGpu {
 public:
  // Empty result: recompute the native full head before publishing any choices.
  template <class Run, class Argmax>
  std::vector<int> Project(const Group& full, std::span<ConstraintRow* const> rows, Run run, Argmax argmax) {
    if (full.jobs.size() != 1 || rows.empty() || int(rows.size()) != full.R || full.R > kPackedRows) return {};
    const auto& j = full.jobs.front();
    if (j.R != full.R || j.O <= 0 || j.O > 262144 || j.ldd != j.O || j.O % 128 || j.epi != kEpiStore) return {};
    constraint_head::Schedule plan;
    for (int r = 0; r < j.R; ++r) {
      const auto* row = rows[r];
      if (!row || row->ids.size() > kSparseLegalLimit || !row->values.empty() || row->skipped) return {};
      if (!row->ids.empty() && (row->ids.front() < 0 || row->ids.back() >= j.O ||
          !std::is_sorted(row->ids.begin(), row->ids.end()))) return {};
      plan.Add(j, r, *row);
    }
    if (plan.dense.size() == rows.size()) return {};
    LinInKernel<<<(full.nin + 7) / 8, 256>>>(full.d_jobs, full.d_in, full.nin);
    int* bad = invalid_.Reserve(1);
    HIP_OK(hipMemsetAsync(bad, 0, sizeof(int), 0));
    const int n = j.I * j.R;
    constraint_head::CheckInputs<<<(std::max(n, j.O) + 255) / 256, 256>>>(j.xh, n, j.svh, j.O, bad);
    std::vector<float> values(plan.offsets.size());
    if (!values.empty()) {
      run(Sparse(full, plan));
      const int count = int(values.size());
      auto* indices = offsets_.Copy(plan.offsets);
      auto* scores = scores_.Reserve(values.size());
      constraint_head::Gather<<<(count + 255) / 256, 256>>>(j.dst, indices, count, scores);
      HIP_OK(hipMemcpy(values.data(), scores, values.size() * sizeof(float), hipMemcpyDeviceToHost));
    }
    int invalid = 0;
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(&invalid, bad, sizeof(int), hipMemcpyDeviceToHost));
    if (invalid || !std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) return {};
    std::vector<int> ids(rows.size());
    if (!plan.dense.empty()) {
      run(Dense(full, plan.dense));
      const auto dense_ids = argmax(int(plan.dense.size()));
      if (dense_ids.size() != plan.dense.size()) return {};
      RestoreDense(j, plan.dense, dense_ids, ids);
    }
    Commit(rows, values, ids);
    return ids;
  }

 private:
  Group Subgroup(const Group& full, std::span<const LinJob> jobs, int rows) {
    Group g = full;
    g.jobs.assign(jobs.begin(), jobs.end());
    g.d_jobs = jobs_.Copy(jobs);
    if (full.d_front) g.d_front = g.d_jobs;
    g.fuse = 0;
    g.R = rows;
    g.lds = full.lds / full.R * rows;
    return g;
  }
  Group Sparse(const Group& full, const constraint_head::Schedule& plan) {
    Group g = Subgroup(full, plan.jobs, 1);
    g.d_items = items_.Copy(plan.items);
    g.nitems = int(plan.items.size());
    g.d_out = outputs_.Copy(plan.outputs);
    g.nout = int(plan.outputs.size());
    return g;
  }
  // Pack toward the front in ascending order, then restore the full rows in reverse. The
  // sparse scores are already on the host, so the dense subgroup may reuse their scratch.
  Group Dense(const Group& full, std::span<const int> dense) {
    auto job = full.jobs.front();
    job.R = int(dense.size());
    for (int i = 0; i < job.R; ++i)
      if (i != dense[i]) HIP_OK(hipMemcpyAsync(job.xh + i * job.I, job.xh + dense[i] * job.I,
                                               sizeof(__half) * job.I, hipMemcpyDeviceToDevice, 0));
    Group g = Subgroup(full, {&job, 1}, job.R);
    g.nout = job.R * (job.O / 128);
    return g;
  }
  static void RestoreDense(const LinJob& j, std::span<const int> dense, std::span<const int> packed,
                           std::vector<int>& ids) {
    for (int i = int(dense.size()) - 1; i >= 0; --i) {
      ids[dense[i]] = packed[i];
      if (i != dense[i]) HIP_OK(hipMemcpyAsync(j.dst + dense[i] * j.O, j.dst + i * j.O,
                                               sizeof(float) * j.O, hipMemcpyDeviceToDevice, 0));
    }
  }
  static void Commit(std::span<ConstraintRow* const> rows, std::span<const float> values, std::vector<int>& ids) {
    for (size_t i = 0; i < rows.size(); ++i) {
      auto& row = *rows[i];
      if (row.ids.empty()) continue;
      if (row.Forced()) {
        ids[i] = row.ids.front();
        row.skipped = true;
      } else {
        auto scores = values.first(row.ids.size());
        row.values.assign(scores.begin(), scores.end());
        values = values.subspan(scores.size());
        ids[i] = row.ids[std::max_element(scores.begin(), scores.end()) - scores.begin()];
      }
    }
  }
  constraint_head::Buffer<LinJob> jobs_;
  constraint_head::Buffer<GemvItem> items_;
  constraint_head::Buffer<XfItem> outputs_;
  constraint_head::Buffer<int> offsets_, invalid_;
  constraint_head::Buffer<float> scores_;
};
}  // namespace crucible
