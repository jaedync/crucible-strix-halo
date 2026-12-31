// SPDX-License-Identifier: Apache-2.0
// The W2 tests link without the target TU. Keep packed projections independent
// of its lane kernels by using the same host oracle as the checkpoint inspector.
#include "../../engine/exl3/host_exl3.h"
#include "../../engine/gfx1151/common.h"
#include "../../engine/model/hy4flash/hy4flash_tu_api.h"

namespace crucible::hy4flash {
namespace {
__global__ void DenseReference(Hy4DeviceLinear w, const float* x, int stride, float* y, int out_stride) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= w.logical_out) return;
  float sum = 0;
  for (int i = 0; i < w.in_dim; ++i) {
    const size_t at = size_t(col) * w.in_dim + i;
    const float weight = w.weight_f32 ? w.weight_f32[at] :
        w.weight_f16 ? Fp16ToFloat(w.weight_f16[at]) : Bf16(w.weight_bf16[at]);
    sum += weight * x[blockIdx.y * stride + i];
  }
  y[blockIdx.y * out_stride + col] = sum;
}

template<class T>
std::vector<T> Readback(const T* device, size_t count, Hy4Stream stream) {
  std::vector<T> host(count);
  HIP_OK(hipMemcpyWithStream(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost, stream));
  return host;
}
}  // namespace

void RunHy4DeviceLinearTu(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
                          Hy4LinearScratch, bool, Hy4Stream stream) {
  if (w.in_dim <= 0 || stride < w.in_dim || w.logical_out <= 0 || out_stride < w.logical_out || rows < 1)
    throw std::invalid_argument("invalid test projection");
  if (!w.exl3_k) {
    const dim3 grid((w.logical_out + 127) / 128, rows);
    DenseReference<<<grid, 128, 0, stream>>>(w, x, stride, y, out_stride);
    HIP_OK(hipGetLastError());
    return;
  }
  const int a = w.in_dim / 16, b = w.out_dim / 16, words = TileDwords(w.exl3_k);
  auto tiles = Readback(w.tiles, size_t(a) * b * words, stream);
  if (w.front_s) {
    const auto front = tiles;
    for (int i = 0; i < b; ++i)
      for (int j = 0; j < a; ++j)
        std::copy_n(front.data() + words * FrontTile(i, j, a, b, w.front_s), words, tiles.data() + words * (i * a + j));
  }
  const auto in = Readback(w.in_scale, w.in_dim, stream), out = Readback(w.out_scale, w.out_dim, stream);
  const auto src = Readback(x, size_t(rows - 1) * stride + w.in_dim, stream);
  std::vector<float> dst(w.out_dim);
  for (int r = 0; r < rows; ++r) {
    exl3_host::HostMul1MatVec(tiles.data(), in.data(), out.data(), nullptr, src.data() + r * stride,
                              w.in_dim, w.out_dim, w.exl3_k, dst.data());
    HIP_OK(hipMemcpyWithStream(y + r * out_stride, dst.data(), w.logical_out * sizeof(float),
                               hipMemcpyHostToDevice, stream));
  }
}

void RunHy4DflyBatchLinearTu(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
                             Hy4LinearScratch s, bool exact, int, Hy4Stream stream) {
  RunHy4DeviceLinearTu(w, x, rows, stride, y, out_stride, s, exact, stream);
}
}  // namespace crucible::hy4flash
