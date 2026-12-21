// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../engine/gfx1151/common.h"
#include "../engine/model/nemochonk/kernels/formats.h"
#include "nemochonk_trunk_common.h"
#include "nemochonk_trunk_beam.h"
#include <rocsolver/rocsolver.h>
#include <random>

namespace crucible::nemochonk::trunk {
template<class T = float> struct Device {
  T* data{};
  size_t n;
  explicit Device(size_t count) : n(count) { HIP_OK(hipMalloc(&data, n * sizeof(T))); }
  Device(const Device&) = delete;
  ~Device() { HIP_OK_CLEANUP(hipFree(data)); }
  std::vector<T> Get() const {
    std::vector<T> host(n);
    HIP_OK(hipMemcpy(host.data(), data, n * sizeof(T), hipMemcpyDeviceToHost));
    return host;
  }
  void Put(const std::vector<T>& host) {
    Require(host.size() == n, "wrong upload size");
    HIP_OK(hipMemcpy(data, host.data(), n * sizeof(T), hipMemcpyHostToDevice));
  }
  void Load(const fs::path& path) {
    File file(path);
    Require(file.size == n * sizeof(T), "wrong calibration file size");
    std::vector<T> h(n);
    file.Read(0, h.data(), file.size);
    Put(h);
  }
};

// [I,O] row-major in memory, or [O,I] column-major to rocBLAS. Each axis uses independent WHT128s.
__global__ void Butterfly(float* a, int stride, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int index = t + (t / stride) * stride;
  if (index >= n) return;
  float x = a[index], y = a[index + stride];
  a[index] = x + y;
  a[index + stride] = x - y;
}
inline void Rotate(float* a, int in, int out) {
  for (int axis : {1, out}) for (int j = 1; j < 128; j *= 2)
    Butterfly<<<in * out / 512, 256>>>(a, j * axis, in * out);
  HIP_OK(hipGetLastError());
}

// Apply the exact checkpoint rounding once, before computing either diagonal.
__global__ void PrepareWeight(const uint16_t* raw, const float* scale, float* w, int in, int out) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  uint16_t bf = scale ? kernels::format::Prepare(raw[t], scale[t / 32]) : raw[t];
  w[(t % in) * out + t / in] = kernels::format::Expand(bf);
}
__global__ void Normalize(const float* w, const float* u, const float* v, float* target, int out) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  target[t] = w[t] / (128 * u[t / out] * v[t % out]);
}
__global__ void Scale(float* a, float sc) { a[blockIdx.x * blockDim.x + threadIdx.x] *= sc; }
__global__ void Residual(float* q, const float* w, const float* u, const float* v, int out) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  q[t] = w[t] - q[t] * (u[t / out] * v[t % out] / 128);
}

struct Weights {
  int in, out;
  Device<> original, u, v, target;
  Weights(st::Checkpoint& ck, const Layout& layout, const Matrix& m, uint32_t seed)
      : in(m.in), out(m.out), original(in * out), u(in), v(out), target(in * out) {
    std::vector<uint16_t> raw(in * out);
    std::vector<float> scales;
    size_t offset = 0;
    for (const auto& src : m.sources) {
      auto key = src + ".weight";
      const auto& t = layout.at(key);
      ck.Require(key, {"BF16"}, t.shape);
      ck.ReadBytes(key, raw.data() + offset, t.Bytes());
      if (auto skey = src + ".qscale_weight"; layout.contains(skey)) {
        if (scales.empty()) scales.resize(in * out / 32);
        ck.Require(skey, {"F32"}, layout.at(skey).shape);
        ck.ReadBytes(skey, scales.data() + offset / 32, layout.at(skey).Bytes());
      }
      offset += t.Bytes() / 2;
    }
    Require(offset == raw.size(), "incomplete stack");
    for (float x : scales) Require(kernels::format::ValidQScale(x), "invalid checkpoint scale");
    Device<uint16_t> bf(raw.size());
    Device<> scale(std::max(size_t(1), scales.size()));
    bf.Put(raw);
    if (!scales.empty()) scale.Put(scales);
    PrepareWeight<<<in * out / 256, 256>>>(bf.data, scales.empty() ? nullptr : scale.data, original.data, in, out);
    auto w = original.Get();
    std::mt19937 rng(seed);
    auto sign = [&] { return rng() & 1 ? -1.f : 1.f; };
    std::vector<float> sv(out), su(in);
    for (size_t t = 0; t < w.size(); ++t) sv[t % out] += w[t] * w[t];
    double mean = 0;
    for (float& x : sv) { x = std::sqrt(x / in); mean += x / out; }
    Require(mean > 0 && std::isfinite(mean), "invalid weight RMS");
    for (float& x : sv) x = sign() * std::max(float(x / mean), 1e-5f);
    for (int i = 0; i < in; ++i) {
      double sum = 0;
      for (int j = 0; j < out; ++j) {
        float x = w[i * out + j] / sv[j];
        sum += x * x;
      }
      su[i] = sign() * std::max(float(std::sqrt(sum / out) / 1.24371088), 1e-6f);
    }
    u.Put(su);
    v.Put(sv);
    Normalize<<<in * out / 256, 256>>>(original.data, u.data, v.data, target.data, out);
    Rotate(target.data, in, out);
  }
};

__global__ void GramScale(float* g, const float* u, int n, int train_rows) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  g[t] *= u[t / n] * u[t % n] / (128 * train_rows);
}
__global__ void Regularize(float* g, int n, float sigma_reg) {
  __shared__ float sums[256];
  int lane = threadIdx.x;
  float sum = 0;
  for (int j = lane; j < n; j += 256) sum += g[j * (n + 1)];
  sums[lane] = sum;
  __syncthreads();
  for (int s = 128; s > 0; s /= 2) {
    if (lane < s) sums[lane] += sums[lane + s];
    __syncthreads();
  }
  for (int j = lane; j < n; j += 256) g[j * (n + 1)] += sigma_reg * sums[0] / n;
}

// A = chol(H). For block j, D_j = A_jj A_jj^T; solve L_kj A_jj = A_kj from right to left.
// Keep the block diagonal in A intact. Feedback reads only blocks strictly below it.
__global__ void BlockLDL(float* a, float* metric, int n) {
  int j = 16 * blockIdx.x, row = j + 16 + blockIdx.y * 256 + threadIdx.x;
  __shared__ float diag[16][16];
  int r = threadIdx.x / 16, c = threadIdx.x % 16;
  diag[r][c] = c <= r ? a[(j + c) * n + j + r] : 0;
  __syncthreads();
  if (blockIdx.y == 0) {
    float d = 0;
    for (int t = 0; t < 16; ++t) d = fmaf(diag[r][t], diag[c][t], d);
    metric[16 * j + threadIdx.x] = d;
  }
  if (row >= n) return;
  float l[16];
#pragma unroll
  for (int col = 15; col >= 0; --col) {
    float x = a[(j + col) * n + row];
#pragma unroll
    for (int t = col + 1; t < 16; ++t) x = fmaf(-l[t], diag[t][col], x);
    l[col] = x / diag[col][col];
    a[(j + col) * n + row] = l[col];
  }
}
struct Factors {
  Device<> lower, d;
  Factors(rocblas_handle h, const fs::path& path, const Weights& w, float sigma_reg = 0.3f, int train_rows = kTrain)
      : lower(w.in * w.in), d(w.in * 16) {
    Require(sigma_reg > 0.f && std::isfinite(sigma_reg), "invalid sigma_reg");
    Require(train_rows > 0, "invalid train_rows");
    int n = w.in;
    lower.Load(path);
    GramScale<<<n * n / 256, 256>>>(lower.data, w.u.data, n, train_rows);
    Rotate(lower.data, n, n);
    Regularize<<<1, 256>>>(lower.data, n, sigma_reg);
    Device<int> info(1);
    Check(rocsolver_spotrf(h, rocblas_fill_lower, n, lower.data, n, info.data));
    Require(info.Get()[0] == 0, "Gram Cholesky failed");
    BlockLDL<<<dim3(n / 16, (n + 255) / 256), 256>>>(lower.data, d.data, n);
    HIP_OK(hipGetLastError());
  }
};
}  // namespace crucible::nemochonk::trunk
