// Opt-in reproducible QSA input snapshots. No capture on the normal fast path.
#pragma once
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#include "ops.h"
#include "qsa_capture_policy.h"
#include "../runtime/fatal.h"
#include "../switches.h"

namespace crucible {

template<class T>
inline void QsaWriteCapture(const std::string& name, const T* device, size_t count) {
  std::vector<T> host(count);
  HIP_OK(hipMemcpy(host.data(),device,count*sizeof(T),hipMemcpyDeviceToHost));
  std::ofstream file(name,std::ios::binary);
  if (!file.write(reinterpret_cast<const char*>(host.data()),count*sizeof(T))) {
    std::fprintf(stderr,"cannot write QSA capture: %s\n",name.c_str());
    std::exit(1);
  }
}

// The pool of n positions as FP32 in the FP32 tiled layout ([n/128][128 dims][32 blocks]), whatever the pool stores:
// capture readers (tools, benches) keep one format. A BF16 pool gives its exact BF16 values.
inline void QsaWritePoolCapture(const std::string& name, const QsaPoolElem* device, int n,
                                bool pool_bf16 = kQsaPoolBf16) {
  if (!pool_bf16) {
    QsaWriteCapture(name, reinterpret_cast<const float*>(device), QsaPoolElems(n));
    return;
  }
  std::vector<QsaPoolBf16> host(QsaPoolElems(n));
  HIP_OK(hipMemcpy(host.data(), device, host.size() * sizeof(QsaPoolBf16), hipMemcpyDeviceToHost));
  std::vector<float> out(host.size());
  for (int b = 0; b < int(host.size() / 128); ++b)
    for (int d = 0; d < 128; ++d) out[QsaPoolOffsetOf<false>(b, d)] = Bf16ToFloat(host[QsaPoolOffsetOf<true>(b, d)].bits);
  std::ofstream file(name, std::ios::binary);
  if (!file.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float))) {
    std::fprintf(stderr, "cannot write QSA capture: %s\n", name.c_str());
    std::exit(1);
  }
}

// K or V cache of n positions as FP16 [n][kKvHeads][kHeadDim], dequantizing Q8_0-g32 or Q4_1-g32 on host when needed.
inline void QsaWriteKvCapture(const std::string& name, const __half* device, int n, int kv_layout, bool is_v = false) {
  if (kv_layout == kQsaKvLayoutFp16) {
    QsaWriteCapture(name, device, (size_t)n * kKvHeads * kHeadDim);
    return;
  }
  const auto desc = KvqLayoutDesc(kv_layout);
  const bool q4_1 = is_v && kv_layout == kQsaKvLayoutQ8Q4_1;
  const size_t pos_bytes = is_v ? desc.v_pos_bytes : desc.k_pos_bytes;
  const size_t head_bytes = is_v ? desc.v_head_bytes : desc.k_head_bytes;
  const size_t raw_bytes = (size_t)n * pos_bytes;
  std::vector<uint8_t> raw(raw_bytes);
  HIP_OK(hipMemcpy(raw.data(), device, raw_bytes, hipMemcpyDeviceToHost));
  std::vector<__half> out((size_t)n * kKvHeads * kHeadDim);
  for (int p = 0; p < n; ++p) {
    for (int g = 0; g < kKvHeads; ++g) {
      const uint8_t* head = raw.data() + ((size_t)p * kKvHeads + g) * head_bytes;
      __half* dst = out.data() + ((size_t)p * kKvHeads + g) * kHeadDim;
      if (q4_1) {
        const auto* scales = reinterpret_cast<const __half*>(head + kQsaQ4_1ScaleOffset);
        const auto* mins = reinterpret_cast<const __half*>(head + kQsaQ4_1MinOffset);
        for (int d = 0; d < kHeadDim; ++d) {
          const int q = (int(head[d >> 1]) >> ((d & 1) * 4)) & 15;
          dst[d] = __float2half(std::fma(static_cast<float>(q), __half2float(scales[d >> 5]), __half2float(mins[d >> 5])));
        }
      } else {
        const auto* q = reinterpret_cast<const int8_t*>(head);
        const auto* scales = reinterpret_cast<const __half*>(head + kHeadDim);
        for (int d = 0; d < kHeadDim; ++d) {
          dst[d] = __float2half(static_cast<float>(q[d]) * __half2float(scales[d >> 5]));
        }
      }
    }
  }
  std::ofstream file(name, std::ios::binary);
  if (!file.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(__half))) {
    std::fprintf(stderr, "cannot write QSA capture: %s\n", name.c_str());
    std::exit(1);
  }
}

// q_normed: a.q holds the normalized query (false in prefill).
inline void CaptureQsa(const QsaArgs& a, int layer, bool q_normed = true) {
  const char* dir = crucible::SwitchText("CRUCIBLE_QSA_CAPTURE_DIR");
  const char* at = crucible::SwitchText("CRUCIBLE_QSA_CAPTURE_AT");
  if (!dir || !at || a.pos0+a.R != std::atoi(at)) return;
  const int n = a.pos0+a.R;
  const std::string prefix = std::string(dir)+"/qsa_"+std::to_string(layer);
  const QsaCaptureKind mode = QsaCaptureMode(crucible::SwitchText("CRUCIBLE_QSA_CAPTURE_INDEX_ONLY"), q_normed);
  if (mode == QsaCaptureKind::kRefused) {
    crucible::SwitchFatal(crucible::FatalText("QSA capture at %d: %s",n,kQsaFullCaptureRefusal));
  }
  std::ofstream meta(prefix+".meta");
  if (!(meta << a.pos0 << ' ' << a.R << '\n')) {
    std::fprintf(stderr,"cannot write QSA metadata: %s\n",prefix.c_str());
    std::exit(1);
  }
  if (mode == QsaCaptureKind::kIndexOnly) {
    std::ofstream kind(prefix+".capture-kind");
    if (!(kind << "index-only\n")) {
      std::fprintf(stderr,"cannot label QSA capture: %s\n",prefix.c_str());
      std::exit(1);
    }
    QsaWriteCapture(prefix+".idx.f32",a.idx,(size_t)a.R*kQsaIdxWidth);
    QsaWritePoolCapture(prefix+".pool.f32",a.c.ik_pool,n,a.c.pool_bf16);
    QsaWriteCapture(prefix+".sel.i32",a.sel,(size_t)a.R*512);
    QsaWriteCapture(prefix+".nsel.i32",a.nsel,a.R);
    return;
  }
  QsaWriteCapture(prefix+".q.f32",a.q,(size_t)a.R*kQsaQWidth);
  QsaWriteCapture(prefix+".idx.f32",a.idx,(size_t)a.R*kQsaIdxWidth);
  QsaWritePoolCapture(prefix+".pool.f32",a.c.ik_pool,n,a.c.pool_bf16);
  QsaWriteKvCapture(prefix+".k.f16",a.c.k,n,a.c.kv_layout,false);
  QsaWriteKvCapture(prefix+".v.f16",a.c.v,n,a.c.kv_layout,true);
  QsaWriteCapture(prefix+".sel.i32",a.sel,(size_t)a.R*512);
  QsaWriteCapture(prefix+".nsel.i32",a.nsel,a.R);
  QsaWriteCapture(prefix+".suh.f16",a.suh_o,kQsaOutWidth);
}

}  // namespace crucible
