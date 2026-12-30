#include "gdp.h"
#include "../../gfx1151/wht128_dpp.h"
#include "../../runtime/fatal.h"

#include <hip/hip_runtime.h>

#include <string>

namespace crucible::nemochonk {
namespace {
using namespace gdp_detail;

constexpr int lanes = 32, waves = 32, columns = key_dim / lanes, rows = value_dim / waves;
constexpr int v_begin = (1 + updates) * lanes;
constexpr int gate_begin = v_begin + updates * value_dim;
constexpr int logits_begin = gate_begin + value_dim;
static_assert(value_dim == 2 * lanes && key_dim % lanes == 0 && logits_begin + updates < lanes * waves);

__device__ __forceinline__ float bf16(uint16_t bits) { return __uint_as_float(uint32_t(bits) << 16); }
__device__ __forceinline__ float device_exp32(float x) { return static_cast<float>(exp(double(x))); }
__device__ __forceinline__ float swish(float x) { return x / (1.0f + device_exp32(-x)); }

__device__ __forceinline__ float round_activation(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return x;
  return bf16((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float filter(float x, const uint16_t* taps, float* history, int channels) {
  x = round_activation(x);
  const float a = history[0], b = history[channels], c = history[2 * channels];
  history[0] = b;
  history[channels] = c;
  history[2 * channels] = x;
  float sum = fmaf(b, bf16(taps[1]), a * bf16(taps[0]));
  sum = fmaf(c, bf16(taps[2]), sum);
  return round_activation(swish(fmaf(x, bf16(taps[3]), sum)));
}

// Each caller has 32 active lanes. Use DPP without changing the CPU tree.
__device__ __forceinline__ float wave_sum(float x) {
  x += XorLaneMov<16>(x);
  x += XorLaneMov<8>(x);
  x += XorLaneMov<4>(x);
  x += XorLaneMov<2>(x);
  return x + XorLaneMov<1>(x);
}

__device__ __forceinline__ float wave_dot(const float* x, const float* y) {
  float sum = 0;
#pragma unroll
  for (int i = 0; i < columns; ++i) sum = fmaf(x[i], y[i], sum);
  return wave_sum(sum);
}

// One block owns a head. Each wave holds two entire state rows across all
// three ordered Householder updates. No intermediate state leaves registers.
template<int Heads>
__global__ void __launch_bounds__(lanes * waves) gdp_kernel(
    float* __restrict__ y, const float* q, const float* k, const float* v, const float* gate,
    const float* decay, const float* beta, const uint16_t* qc, const uint16_t* kc, const uint16_t* vc,
    const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm,
    float* __restrict__ matrix, float* __restrict__ history) {
  constexpr int q_size = Heads * key_dim, k_size = q_size * updates;
  constexpr int stride = q_size + k_size + Heads * updates * value_dim;
  __shared__ float qk[1 + updates][key_dim], values[updates * value_dim], strength[updates], retention;
  __shared__ float gates[value_dim], gain[value_dim], result[value_dim];
  const int h = blockIdx.x, tid = threadIdx.x, wave = tid / lanes, lane = tid % lanes;
  const int base = h * value_dim;
  float s[rows][columns];
#pragma unroll
  for (int r = 0; r < rows; ++r) {
#pragma unroll
    for (int i = 0; i < columns; ++i) s[r][i] = matrix[(base + r * waves + wave) * key_dim + i * lanes + lane];
  }

  // Waves 0..3 prepare Q,K0,K1,K2. Each remaining channel has one writer.
  if (tid < v_begin) {
    const int offset = (wave == 0 ? h : h * updates + wave - 1) * key_dim;
    const float* x = wave == 0 ? q : k;
    const uint16_t* taps = wave == 0 ? qc : kc;
    float* prior = history + (wave == 0 ? 0 : q_size);
    float vec[columns];
#pragma unroll
    for (int i = 0; i < columns; ++i) {
      const int c = offset + i * lanes + lane;
      vec[i] = filter(x[c], taps + 4 * c, prior + c, stride);
    }
    const float inv = 1.0f / sqrtf(wave_dot(vec, vec) + l2_eps);
#pragma unroll
    for (int i = 0; i < columns; ++i) qk[wave][i * lanes + lane] = vec[i] * inv * (wave == 0 ? q_scale : 1.0f);
  } else if (tid < gate_begin) {
    const int c = h * updates * value_dim + tid - v_begin;
    values[tid - v_begin] = filter(v[c], vc + 4 * c, history + q_size + k_size + c, stride);
  } else if (tid < logits_begin) {
    const int r = tid - gate_begin;
    gates[r] = swish(round_activation(gate[base + r]));
    gain[r] = bf16(norm[base + r]);
  } else if (tid < logits_begin + updates) {
    const int u = tid - logits_begin;
    strength[u] = 1.0f / (1.0f + device_exp32(-round_activation(beta[h * updates + u])));
  } else if (tid == logits_begin + updates) {
    const float d = round_activation(decay[h]) + bf16(dt_bias[h]);
    const float softplus = d > 20.0f ? d : static_cast<float>(log1p(double(device_exp32(d))));
    const float log_decay = -device_exp32(bf16(a_log[h])) * softplus;
    retention = device_exp32(Heads == 40 ? fmaxf(log_decay,-20.f) : log_decay);
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < rows; ++r) {
#pragma unroll
    for (int i = 0; i < columns; ++i) s[r][i] *= retention;
  }
#pragma unroll
  for (int u = 0; u < updates; ++u) {
    float key[columns];
#pragma unroll
    for (int i = 0; i < columns; ++i) key[i] = qk[1 + u][i * lanes + lane];
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      const float target = values[u * value_dim + r * waves + wave];
      const float delta = strength[u] * (target - wave_dot(s[r], key));
#pragma unroll
      for (int i = 0; i < columns; ++i) s[r][i] = fmaf(delta, key[i], s[r][i]);
    }
  }

  float query[columns];
#pragma unroll
  for (int i = 0; i < columns; ++i) query[i] = qk[0][i * lanes + lane];
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    const int row = r * waves + wave;
    const float readout = wave_dot(s[r], query);
#pragma unroll
    for (int i = 0; i < columns; ++i) matrix[(base + row) * key_dim + i * lanes + lane] = s[r][i];
    if (lane == 0) result[row] = round_activation(readout);
  }
  __syncthreads();
  if (wave == 0) {
    const float a = result[lane] * gates[lane];
    const float b = result[lane + lanes] * gates[lane + lanes];
    const float inv = 1.0f / sqrtf(wave_sum(fmaf(b, b, a * a)) / value_dim + rms_eps);
    y[base + lane] = a * inv * gain[lane];
    y[base + lane + lanes] = b * inv * gain[lane + lanes];
  }
}
}  // namespace

void gpu_gdp(float* y, const float* q, const float* k, const float* v, const float* gate, const float* decay,
             const float* beta, const uint16_t* qc, const uint16_t* kc, const uint16_t* vc,
             const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm, void* state, void* /*scratch*/) {
  auto* matrix = static_cast<float*>(state);
  hipLaunchKernelGGL(gdp_kernel<gdp_detail::heads>, dim3(gdp_detail::heads), dim3(lanes * waves), 0, nullptr,
                     y, q, k, v, gate, decay, beta, qc, kc, vc, a_log, dt_bias, norm,
                     matrix, matrix + gdp_detail::matrix_size);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess) {
    throw FatalError(FatalKind::kDevice, 1, std::string("GDP kernel: ") + hipGetErrorString(status));
  }
}

void gpu_flash_gdp(float* y, const float* q, const float* k, const float* v, const float* gate, const float* decay,
                   const float* beta, const uint16_t* qc, const uint16_t* kc, const uint16_t* vc,
                   const uint16_t* a_log, const uint16_t* dt_bias, const uint16_t* norm, float* state) {
  constexpr int heads = 40;
  gdp_kernel<heads><<<heads,lanes * waves>>>(y,q,k,v,gate,decay,beta,qc,kc,vc,a_log,dt_bias,norm,
                                              state,state+heads*key_dim*value_dim);
  const auto status = hipGetLastError();
  if (status != hipSuccess) throw FatalError(FatalKind::kDevice,1,hipGetErrorString(status));
}
}  // namespace crucible::nemochonk
