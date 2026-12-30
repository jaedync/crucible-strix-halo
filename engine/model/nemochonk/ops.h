#pragma once
#include "schema.h"
#include <bit>
#include <cmath>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define NEMO_HD __host__ __device__
#else
#define NEMO_HD
#endif

namespace crucible::nemochonk {
NEMO_HD inline float UnpackBf(uint16_t bits) {
  return __builtin_bit_cast(float, uint32_t(bits) << 16);
}
NEMO_HD inline float RoundBf(float x) {
  uint32_t u = __builtin_bit_cast(uint32_t, x);
  if ((u & 0x7fffffff) > 0x7f800000u) return x;
  return UnpackBf(uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16));
}
namespace vector_ops {
NEMO_HD inline float Logistic(float x) { return 1.f / (1.f + expf(-x)); }
struct Read {
  float* dst;
  const float* src;
  const uint16_t* logits;
  int width;
  NEMO_HD void operator()(int i) const {
    int base = (i / width) * (3 * width) + i % width;
    float sum = 0;
    for (int s = 0; s < 3; ++s)
      sum = fmaf(src[base + s*width], RoundBf(Logistic(UnpackBf(logits[s]))), sum);
    dst[i] = RoundBf(sum);
  }
};
struct Write {
  float* dst;
  const float* update;
  const uint16_t *logits, *retention;
  int width;
  NEMO_HD void operator()(int i) const {
    int stream = (i/width) % 3;
    float keep = fmaf(-.1f, Logistic(-UnpackBf(retention[stream])), 1.f);
    float gain = 2.f * Logistic(UnpackBf(logits[stream]));
    dst[i] = RoundBf(fmaf(update[i/(3*width)*width + i%width], gain, dst[i]*keep));
  }
};
struct Binary {
  float* dst;
  const float* x;
  const float* y;
  bool round;
  NEMO_HD void operator()(int i) const {
    float sum = x[i] + (y ? y[i] : 0.f);
    dst[i] = round ? RoundBf(sum) : sum;
  }
};
struct Activate {
  float* dst;
  bool routed;
  NEMO_HD void operator()(int i) const {
    float v = 16.f * tanhf(RoundBf(dst[i]) / 16.f);
    if (routed) v = RoundBf(v);
    dst[i] = v < 0.f ? 0.f : RoundBf(v * v);
  }
};
struct Embed {
  float* dst;
  const uint16_t* embedding;
  NEMO_HD void operator()(int i) const { dst[i] = UnpackBf(embedding[i%kWidth]); }
};
struct Mix {
  float* dst;
  const float *x, *w;
  int width;
  NEMO_HD void operator()(int i) const { Apply(i,kTop); }
  NEMO_HD void Apply(int i,int top_k) const {
    float sum = 0;
    const int base = (i/width)*top_k;
    for (int e = base; e < base+top_k; ++e) sum = fmaf(RoundBf(x[e*width+i%width]), w[e], sum);
    dst[i] = RoundBf(sum);
  }
};
struct DynamicMix : Mix {
  int top_k;
  NEMO_HD void operator()(int i) const { Apply(i,top_k); }
};
struct Normalize {
  float* y;
  const float* x;
  const uint16_t *weight, *bias;
  int width;
  bool native;
  NEMO_HD float Value(int i, float mean) const { return x[i] - mean; }
  NEMO_HD float Inv(float sum) const {
    return 1.f / sqrtf(sum/width + (bias ? 1e-6f : 1e-5f));
  }
  NEMO_HD void Store(int i, float mean, float inv) const {
    int j = i%width;
    float unit = Value(i,mean)*inv;
    if (native) unit = RoundBf(unit);
    y[i] = RoundBf(fmaf(unit, UnpackBf(weight[j]), bias ? UnpackBf(bias[j]) : 0.f));
  }
};
struct Router {
  int* ids;
  float* weights;
  const float *logits, *bias;
  NEMO_HD Router Row(int r, int stride=kTop) const {
    return {ids+r*stride, weights+r*stride, logits+r*kExperts, bias};
  }
  NEMO_HD float Score(int i) const { return Logistic(logits[i]) + bias[i]; }
  NEMO_HD bool Better(int lhs, int rhs) const {
    return Score(lhs) > Score(rhs) || (Score(lhs) == Score(rhs) && lhs < rhs);
  }
  // Eq. 4 can require more scores than output slots. Keep denominator-only
  // ranks private so a narrow route never writes into the following row.
  NEMO_HD void FinishRanks(const int* ranked,int top_k,int denom_k) const {
    float sum=0;
    for (int i=0;i<denom_k;++i) sum+=Logistic(logits[ranked[i]]);
    for (int i=0;i<top_k;++i) {
      ids[i]=ranked[i];
      weights[i]=Logistic(logits[ranked[i]])/(sum+1e-20f)*3.16f;
    }
  }
  NEMO_HD void Finish() const {
    // The bias changes the selected set, not the mixture coefficients.
    float sum = 0;
    for (int i = 0; i < kTop; ++i) sum += weights[i] = Logistic(logits[ids[i]]);
    for (int i = 0; i < kTop; ++i) weights[i] = weights[i] / sum * 3.16f;
  }
};
constexpr int kNormThreads = 256;
struct Cpu {
  // Match the wave reduction order before BF16 rounding, including tied midpoints.
  template<class F> static float Reduce(int n, F accumulate) {
    float lanes[kNormThreads]{};
    for (int i=0;i<n;++i) lanes[i%kNormThreads] = accumulate(lanes[i%kNormThreads],i);
    float result = 0;
    for (int base=0;base<kNormThreads;base+=32) {
      for (int d=16; d; d/=2)
        for (int lane=0; lane<d; ++lane) lanes[base+lane] += lanes[base+lane+d];
      result += lanes[base];
    }
    return result;
  }
  template<class F> static void Each(int n, F f) { for (int i = 0; i < n; ++i) f(i); }
  static void Norm(int rows, Normalize op) {
    int n = op.width;
    for (int r = 0; r < rows; ++r) {
      float mean = op.bias ? Reduce(n,[&](float sum, int i) { return sum+op.x[r*n+i]; })/n : 0.f;
      float sum = Reduce(n,[&](float acc, int i) {
        float v = op.Value(r*n+i,mean);
        return fmaf(v,v,acc);
      });
      float inv = op.Inv(sum);
      for (int i = 0; i < n; ++i) op.Store(r*n+i, mean, inv);
    }
  }
  static void Route(Router op, int rows) {
    for (int r=0; r<rows; ++r) RouteOne(op.Row(r));
  }
  static void Rank(Router op,int* ids,int count) {
    for (int i=0;i<kExperts;++i) {
      int j=std::min(i,count);
      while (j && op.Better(i,ids[j-1])) {
        if (j<count) ids[j]=ids[j-1];
        --j;
      }
      if (j<count) ids[j]=i;
    }
  }
  static void RouteOne(Router op) {
    Rank(op,op.ids,kTop);
    op.Finish();
  }
  static void RouteDynamic(Router batch,int rows,MoeRoutingConfig cfg) {
    int ranked[kMaxRouteK];
    for (int r=0;r<rows;++r) {
      const auto op=batch.Row(r,cfg.top_k);
      Rank(op,ranked,cfg.SelectTopK());
      op.FinishRanks(ranked,cfg.top_k,cfg.DenomTopK());
    }
  }
};
#ifdef __HIPCC__
template<class F> __global__ void MapKernel(int n, F op) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) op(i);
}
__device__ inline float Sum(float x) {
  __shared__ float partial[kNormThreads/32];
  int t = threadIdx.x;
  for (int d = 16; d; d /= 2) x += __shfl_down(x,d,32);
  // A fused block may have spare waves. Only the original eight waves
  // contribute to the 256-thread normalization tree.
  if (t < kNormThreads && t % 32 == 0) partial[t/32] = x;
  __syncthreads();
  float result = 0;
  for (int i = 0; i < kNormThreads/32; ++i) result += partial[i];
  __syncthreads();
  return result;
}
__global__ void NormKernel(Normalize op) {
  int first = blockIdx.x*op.width + threadIdx.x, end = (blockIdx.x+1)*op.width;
  float mean = 0, sum = 0;
  if (op.bias) {
    for (int i = first; i < end; i += kNormThreads) mean += op.x[i];
    mean = Sum(mean)/op.width;
  }
  for (int i = first; i < end; i += kNormThreads) {
    float v = op.Value(i, mean);
    sum = fmaf(v,v,sum);
  }
  float inv = op.Inv(Sum(sum));
  for (int i = first; i < end; i += kNormThreads) op.Store(i, mean, inv);
}
template<bool LogitBias = false>
__device__ __forceinline__ void RankRow(Router op,int* ranked,int count) {
  __shared__ float scores[kExperts];
  __shared__ int order[kExperts];
  int t = threadIdx.x;
  scores[t] = LogitBias ? op.logits[t]+op.bias[t] : op.Score(t);
  order[t] = t;
  __syncthreads();
  // Keep a total order for ties. Recompute the maximum only along the live lanes.
  for (int rank = 0; rank < count; ++rank) {
    for (int d = kExperts/2; d; d /= 2) {
      if (t < d) {
        int a = order[t], b = order[t+d];
        if (scores[a] < scores[b] || (scores[a] == scores[b] && b < a)) order[t] = b;
      }
      __syncthreads();
    }
    if (!t) {
      ranked[rank] = order[0];
      scores[order[0]] = -INFINITY;
    }
    order[t] = t;
    __syncthreads();
  }
}
__global__ void RouteKernel(Router batch) {
  const auto op=batch.Row(blockIdx.x);
  RankRow(op,op.ids,kTop);
  if (!threadIdx.x) op.Finish();
}
__global__ void DynamicRouteKernel(Router batch,int top_k,int denom_k,int count) {
  __shared__ int ranked[kMaxRouteK];
  const auto op=batch.Row(blockIdx.x,top_k);
  RankRow(op,ranked,count);
  if (!threadIdx.x) op.FinishRanks(ranked,top_k,denom_k);
}
struct Gpu {
  static void RouteDynamic(Router batch,int rows,MoeRoutingConfig cfg) {
    DynamicRouteKernel<<<rows,kExperts>>>(batch,cfg.top_k,cfg.DenomTopK(),cfg.SelectTopK());
  }
  template<class F> static void Each(int n, F f) { MapKernel<<<(n+255)/256,256>>>(n,f); }
  static void Norm(int rows, Normalize op) { NormKernel<<<rows,kNormThreads>>>(op); }
  static void Route(Router op, int rows) { RouteKernel<<<rows,kExperts>>>(op); }
};
#endif

template<class Device> struct Ops {
  static void Read(float* y, const float* x, const uint16_t* read, int m, int n) {
    Device::Each(m*n, vector_ops::Read{y,x,read,n});
  }
  static void Write(float* y, const float* x, const uint16_t* write, const uint16_t* keep, int m, int n) {
    Device::Each(m*3*n, vector_ops::Write{y,x,write,keep,n});
  }
  static void Norm(float* y, const float* x, const uint16_t* w, const uint16_t* bias, int m, int n, bool native=false) {
    Device::Norm(m, Normalize{y,x,w,bias,n,native});
  }
  static void Route(int* ids, float* w, const float* x, const float* bias, int m=1, MoeRoute route={}) {
    if (route.top_k==kTop) return Device::Route(Router{ids,w,x,bias},m);
    if (route.top_k<1 || route.top_k>kMaxRouteK) throw std::invalid_argument("invalid NemoChonk route width");
    Device::RouteDynamic({ids,w,x,bias},m,{route.top_k,kTop,route.alpha_norm});
  }
  static void Activate(float* y, int n, bool routed=false) { Device::Each(n, vector_ops::Activate{y,routed}); }
  static void Mix(float* y, const float* x, const float* w, int n, int m=1, int top_k=kTop) {
    const vector_ops::Mix op{y,x,w,n};
    if (top_k==kTop) Device::Each(m*n,op);
    else Device::Each(m*n,DynamicMix{op,top_k});
  }
  static void Embed(float* y, const uint16_t* w, int count) { Device::Each(count*kWidth, vector_ops::Embed{y,w}); }
  static void Add(float* y, const float* x, const float* z, int n, bool round=true) {
    Device::Each(n, Binary{y,x,z,round});
  }
  static void Round(float* y, int n) { Add(y,y,nullptr,n); }
};
}  // namespace vector_ops
using CpuOps = vector_ops::Ops<vector_ops::Cpu>;
#ifdef __HIPCC__
using GpuOps = vector_ops::Ops<vector_ops::Gpu>;
#endif
}  // namespace crucible::nemochonk
#undef NEMO_HD
