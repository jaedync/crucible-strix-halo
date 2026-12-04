// GPU kernel numerical parity test for Looped Qwen3.8-Flash-Next.
// Compiles with ROCm hipcc (gfx1151) and runs in <1s on a gfx1151 GPU.
// Verifies every device kernel in loop_adapter_device.h against loop_adapter.h CPU references
// on both synthetic multi-row tensors and (optionally) a real ckpt_final.safetensors file.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../engine/layers/loop_adapter_device.h"

namespace {

using namespace crucible;

template <typename T>
T* DevUpload(const std::vector<T>& h) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

template <typename T>
std::vector<T> DevDownload(const T* d, size_t n) {
  std::vector<T> h(n);
  HIP_OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

float MaxAbsErr(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

std::vector<float> RandVec(std::mt19937& rng, size_t n, float scale = 0.5f) {
  std::normal_distribution<float> dist(0.f, scale);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

void RequireClose(const char* name, float err, float tol) {
  std::printf("  %-36s max_abs_err = %.3e (tol %.1e) %s\n",
              name, err, tol, err <= tol ? "PASS" : "FAIL");
  if (err > tol || !std::isfinite(err)) std::exit(1);
}

void Wht128Local(float* buf) {
  for (int stride = 1; stride < 128; stride <<= 1) {
    for (int base = 0; base < 128; base += (stride << 1)) {
      for (int i = 0; i < stride; ++i) {
        const float a = buf[base + i], b = buf[base + i + stride];
        buf[base + i] = a + b;
        buf[base + i + stride] = a - b;
      }
    }
  }
}

void LoopCdHiddenRef(const float* m_cur, const float* m_ref, float* r_out, int n_tok, float omega) {
  for (int t = 0; t < n_tok; ++t) {
    for (int c = 0; c < kStreams; ++c) {
      const size_t base = ((size_t)t * kStreams + (size_t)c) * kHidden;
      float sc = 0.f, sb = 0.f;
      for (int i = 0; i < kHidden; ++i) {
        const float cv = m_cur[base + i];
        const float bv = cv + omega * (cv - m_ref[base + i]);
        sc += cv * cv;
        sb += bv * bv;
      }
      const float scale = std::sqrt(sc / float(kHidden) + kEps) / std::sqrt(sb / float(kHidden) + kEps);
      for (int i = 0; i < kHidden; ++i) {
        const float cv = m_cur[base + i];
        r_out[base + i] = (cv + omega * (cv - m_ref[base + i])) * scale;
      }
    }
  }
}

void TestWorkspaceEntry(std::mt19937& rng, int n_tok, const LoopHostWorkspaceEntry& ws, int rank, int pass_idx) {
  const int ldh = kWide + 256;
  auto h_state_strided = RandVec(rng, (size_t)n_tok * ldh);
  auto h_anchor = RandVec(rng, (size_t)n_tok * kWide);
  std::vector<float> h_state_flat((size_t)n_tok * kWide);
  for (int t = 0; t < n_tok; ++t)
    for (int j = 0; j < kWide; ++j)
      h_state_flat[(size_t)t * kWide + j] = h_state_strided[(size_t)t * ldh + j];

  std::vector<float> cpu_out((size_t)n_tok * kWide);
  LoopWorkspaceEntryRef(h_anchor.data(), h_state_flat.data(), ws, pass_idx, rank, cpu_out.data(), n_tok);

  float* d_state = DevUpload(h_state_strided);
  float* d_anchor = DevUpload(h_anchor);
  float* d_norm_s = DevUpload(ws.norm_s_w);
  float* d_norm_a = DevUpload(ws.norm_a_w);
  float* d_ea = DevUpload(ws.entry_a);
  float* d_eb = DevUpload(ws.entry_b);
  float* d_gs = DevUpload(ws.gs_eff[pass_idx]);
  float* d_gm = DevUpload(ws.gm_eff[pass_idx]);

  float *d_ns = nullptr, *d_na = nullptr, *d_rms = nullptr, *d_tmp = nullptr, *d_out = nullptr;
  HIP_OK(hipMalloc(&d_ns, (size_t)n_tok * kWide * sizeof(float)));
  HIP_OK(hipMalloc(&d_na, (size_t)n_tok * kWide * sizeof(float)));
  HIP_OK(hipMalloc(&d_rms, (size_t)n_tok * kStreams * sizeof(float)));
  HIP_OK(hipMalloc(&d_tmp, (size_t)n_tok * rank * sizeof(float)));
  HIP_OK(hipMalloc(&d_out, (size_t)n_tok * ldh * sizeof(float)));
  HIP_OK(hipMemset(d_out, 0, (size_t)n_tok * ldh * sizeof(float)));

  LoopGroupedRmsNormKernel<<<dim3(kStreams, n_tok), 256>>>(d_state, ldh, d_norm_s, d_ns, nullptr);
  LoopGroupedRmsNormKernel<<<dim3(kStreams, n_tok), 256>>>(d_anchor, kWide, d_norm_a, d_na, d_rms);
  if (n_tok >= 16) {
    LoopWorkspaceProjATiledKernel<<<dim3((rank + 31) / 32, (n_tok + 63) / 64), 256>>>(d_ns, d_na, d_ea, d_tmp, n_tok, rank);
    LoopWorkspaceCombineTiledKernel<<<dim3((kWide + 31) / 32, (n_tok + 63) / 64), 256>>>(
        d_anchor, d_ns, d_rms, d_tmp, d_eb, d_gs, d_gm, d_out, ldh, n_tok, rank);
  } else {
    LoopWorkspaceProjAKernel<<<dim3(rank, n_tok), 256>>>(d_ns, d_na, d_ea, d_tmp, rank);
    LoopWorkspaceCombineKernel<<<dim3((kWide + 255) / 256, n_tok), 256>>>(
        d_anchor, d_ns, d_rms, d_tmp, d_eb, d_gs, d_gm, d_out, ldh, rank);
  }
  HIP_OK(hipDeviceSynchronize());

  auto gpu_strided = DevDownload(d_out, (size_t)n_tok * ldh);
  std::vector<float> gpu_flat((size_t)n_tok * kWide);
  for (int t = 0; t < n_tok; ++t)
    for (int j = 0; j < kWide; ++j)
      gpu_flat[(size_t)t * kWide + j] = gpu_strided[(size_t)t * ldh + j];

  char label[64];
  std::snprintf(label, sizeof(label), "WorkspaceEntry(R=%d,r=%d,p=%d)", n_tok, rank, pass_idx);
  RequireClose(label, MaxAbsErr(cpu_out, gpu_flat), 2e-4f);

  for (float* p : {d_state, d_anchor, d_norm_s, d_norm_a, d_ea, d_eb, d_gs, d_gm, d_ns, d_na, d_rms, d_tmp, d_out})
    HIP_OK(hipFree(p));
}

void TestMixerAndCd(std::mt19937& rng, int n_tok, const LoopHostMixer& mx, int rank, int pass_idx) {
  const int ldh = kWide + 128;
  auto h_x_strided = RandVec(rng, (size_t)n_tok * ldh);
  auto h_mprev = RandVec(rng, (size_t)n_tok * kWide);
  auto h_ref = RandVec(rng, (size_t)n_tok * kWide);
  std::vector<float> h_x_flat((size_t)n_tok * kWide);
  for (int t = 0; t < n_tok; ++t)
    for (int j = 0; j < kWide; ++j)
      h_x_flat[(size_t)t * kWide + j] = h_x_strided[(size_t)t * ldh + j];

  std::vector<float> cpu_mx((size_t)n_tok * kWide);
  LoopCrossPassMixerRef(h_x_flat.data(), h_mprev.data(), mx, pass_idx, rank, cpu_mx.data(), n_tok);

  float* d_x = DevUpload(h_x_strided);
  float* d_mp = DevUpload(h_mprev);
  float* d_nw = DevUpload(mx.norm_w);
  float* d_ma = DevUpload(mx.mix_a);
  float* d_mb = DevUpload(mx.mix_b);
  float* d_g = DevUpload(mx.g_eff[pass_idx]);
  float* d_dk = DevUpload(mx.dk_eff[pass_idx]);
  float *d_nx = nullptr, *d_tmp = nullptr, *d_out = nullptr;
  HIP_OK(hipMalloc(&d_nx, (size_t)n_tok * kWide * sizeof(float)));
  HIP_OK(hipMalloc(&d_tmp, (size_t)n_tok * rank * sizeof(float)));
  HIP_OK(hipMalloc(&d_out, (size_t)n_tok * ldh * sizeof(float)));

  LoopGroupedRmsNormKernel<<<dim3(kStreams, n_tok), 256>>>(d_mp, kWide, d_nw, d_nx, nullptr);
  if (n_tok >= 16) {
    LoopLoraProjAF32TiledKernel<<<dim3((rank + 31) / 32, (n_tok + 63) / 64), 256>>>(d_nx, kWide, d_ma, d_tmp, n_tok, kWide, rank);
    LoopMixerCombineTiledKernel<<<dim3((kWide + 31) / 32, (n_tok + 63) / 64), 256>>>(
        d_x, ldh, d_tmp, d_mb, d_g, d_dk, d_out, ldh, n_tok, rank);
  } else {
    LoopLoraProjAF32Kernel<<<dim3(rank, n_tok), 256>>>(d_nx, kWide, d_ma, d_tmp, kWide, rank);
    LoopMixerCombineKernel<<<dim3((kWide + 255) / 256, n_tok), 256>>>(
        d_x, ldh, d_tmp, d_mb, d_g, d_dk, d_out, ldh, rank);
  }
  HIP_OK(hipDeviceSynchronize());

  auto gpu_mx_strided = DevDownload(d_out, (size_t)n_tok * ldh);
  std::vector<float> gpu_mx((size_t)n_tok * kWide);
  for (int t = 0; t < n_tok; ++t)
    for (int j = 0; j < kWide; ++j)
      gpu_mx[(size_t)t * kWide + j] = gpu_mx_strided[(size_t)t * ldh + j];

  char label[64];
  std::snprintf(label, sizeof(label), "CrossPassMixer(R=%d,r=%d,p=%d)", n_tok, rank, pass_idx);
  RequireClose(label, MaxAbsErr(cpu_mx, gpu_mx), 2e-4f);

  const float omega = 0.25f;
  std::vector<float> cpu_cd((size_t)n_tok * kWide);
  LoopCdHiddenRef(cpu_mx.data(), h_ref.data(), cpu_cd.data(), n_tok, omega);

  float* d_ref = DevUpload(h_ref);
  LoopCdHiddenKernel<<<dim3(kStreams, n_tok), 256>>>(d_out, ldh, d_ref, d_out, ldh, omega);
  HIP_OK(hipDeviceSynchronize());
  auto gpu_cd_strided = DevDownload(d_out, (size_t)n_tok * ldh);
  std::vector<float> gpu_cd((size_t)n_tok * kWide);
  for (int t = 0; t < n_tok; ++t)
    for (int j = 0; j < kWide; ++j)
      gpu_cd[(size_t)t * kWide + j] = gpu_cd_strided[(size_t)t * ldh + j];

  std::snprintf(label, sizeof(label), "LoopCdHidden(R=%d,omega=0.25)", n_tok);
  RequireClose(label, MaxAbsErr(cpu_cd, gpu_cd), 2e-4f);

  for (float* p : {d_x, d_mp, d_nw, d_ma, d_mb, d_g, d_dk, d_nx, d_tmp, d_out, d_ref}) HIP_OK(hipFree(p));
}

void TestLoraAndShared(std::mt19937& rng, int n_tok) {
  const int in_dim = kHidden, out_dim = 4096, rank = 32;
  LoopHostLora w;
  w.in_dim = in_dim; w.out_dim = out_dim; w.rank = rank;
  w.a = RandVec(rng, (size_t)rank * in_dim, 0.1f);
  w.b_eff = RandVec(rng, (size_t)out_dim * rank, 0.1f);

  auto x = RandVec(rng, (size_t)n_tok * in_dim);
  auto y0 = RandVec(rng, (size_t)n_tok * out_dim);
  std::vector<float> cpu_y = y0;
  LoopLoraAddRef(x.data(), in_dim, w, cpu_y.data(), out_dim, n_tok);

  float* d_x = DevUpload(x);
  float* d_a = DevUpload(w.a);
  float* d_b = DevUpload(w.b_eff);
  float* d_y = DevUpload(y0);
  float* d_tmp = nullptr;
  HIP_OK(hipMalloc(&d_tmp, (size_t)n_tok * rank * sizeof(float)));

  if (n_tok >= 16) {
    LoopLoraProjAF32TiledKernel<<<dim3((rank + 31) / 32, (n_tok + 63) / 64), 256>>>(d_x, in_dim, d_a, d_tmp, n_tok, in_dim, rank);
    LoopLoraProjBAddTiledKernel<<<dim3((out_dim + 31) / 32, (n_tok + 63) / 64), 256>>>(d_tmp, d_b, d_y, out_dim, n_tok, out_dim, rank);
  } else {
    LoopLoraProjAF32Kernel<<<dim3(rank, n_tok), 256>>>(d_x, in_dim, d_a, d_tmp, in_dim, rank);
    LoopLoraProjBAddKernel<<<dim3((out_dim + 255) / 256, n_tok), 256>>>(d_tmp, d_b, d_y, out_dim, out_dim, rank);
  }
  HIP_OK(hipDeviceSynchronize());
  auto gpu_y = DevDownload(d_y, cpu_y.size());
  char label[64];
  std::snprintf(label, sizeof(label), "LoraF32(R=%d,%dx%d,r=%d)", n_tok, in_dim, out_dim, rank);
  RequireClose(label, MaxAbsErr(cpu_y, gpu_y), 1e-4f);

  // FP16 input + EXL3 pre-rotation identity check + HC residual write.
  std::vector<float> suh(in_dim);
  for (int i = 0; i < in_dim; ++i) suh[i] = ((i % 2) ? 1.0f : -1.0f) * (0.8f + 0.4f * ((i * 17) % 13) / 13.f);
  LoopHostLora w_out;
  w_out.in_dim = in_dim; w_out.out_dim = kHidden; w_out.rank = rank;
  w_out.a = RandVec(rng, (size_t)rank * in_dim, 0.1f);
  w_out.b_eff = RandVec(rng, (size_t)kHidden * rank, 0.1f);
  auto a_rot = RotateLoraAForExl3Xh(w_out.a, rank, in_dim, suh.data());

  std::vector<__half> xh((size_t)n_tok * in_dim);
  const float inv_s = 1.f / std::sqrt(128.f);
  for (int t = 0; t < n_tok; ++t) {
    for (int blk = 0; blk < in_dim; blk += 128) {
      float buf[128];
      for (int i = 0; i < 128; ++i) {
        float xq = __half2float(__float2half(x[(size_t)t * in_dim + blk + i]));
        buf[i] = __half2float(__float2half(xq * suh[blk + i]));
      }
      Wht128Local(buf);
      for (int i = 0; i < 128; ++i) xh[(size_t)t * in_dim + blk + i] = __float2half(buf[i] * inv_s);
    }
  }
  auto post = RandVec(rng, (size_t)n_tok * kStreams, 0.5f);
  auto h0 = RandVec(rng, (size_t)n_tok * kWide);
  std::vector<float> delta((size_t)n_tok * kHidden, 0.f);
  LoopLoraAddRef(x.data(), in_dim, w_out, delta.data(), kHidden, n_tok);
  std::vector<float> cpu_h = h0;
  for (int t = 0; t < n_tok; ++t)
    for (int s = 0; s < kStreams; ++s)
      for (int o = 0; o < kHidden; ++o)
        cpu_h[(size_t)t * kWide + s * kHidden + o] += post[(size_t)t * kStreams + s] * delta[(size_t)t * kHidden + o];

  __half* d_xh = DevUpload(xh);
  float* d_arot = DevUpload(a_rot);
  float* d_bo = DevUpload(w_out.b_eff);
  float* d_post = DevUpload(post);
  float* d_h = DevUpload(h0);
  if (n_tok >= 16) {
    LoopLoraProjAF16TiledKernel<<<dim3((rank + 31) / 32, (n_tok + 63) / 64), 256>>>(d_xh, in_dim, d_arot, d_tmp, n_tok, in_dim, rank);
    LoopLoraProjBResidualTiledKernel<<<dim3((kHidden + 31) / 32, (n_tok + 63) / 64), 256>>>(d_tmp, d_bo, d_post, d_h, kWide, n_tok, rank);
  } else {
    LoopLoraProjAF16Kernel<<<dim3(rank, n_tok), 256>>>(d_xh, in_dim, d_arot, d_tmp, in_dim, rank);
    LoopLoraProjBResidualKernel<<<dim3((kHidden + 255) / 256, n_tok), 256>>>(d_tmp, d_bo, d_post, d_h, kWide, rank);
  }
  HIP_OK(hipDeviceSynchronize());
  auto gpu_h = DevDownload(d_h, cpu_h.size());
  std::snprintf(label, sizeof(label), "LoraExl3F16Residual(R=%d)", n_tok);
  RequireClose(label, MaxAbsErr(cpu_h, gpu_h), 5e-3f);

  // Shared expert helpers.
  const int sh_dim = 512;
  auto wts = RandVec(rng, (size_t)n_tok * kSlots, 0.5f);
  auto g = RandVec(rng, (size_t)n_tok * sh_dim, 0.5f);
  auto u = RandVec(rng, (size_t)n_tok * sh_dim, 0.5f);
  float* d_wts = DevUpload(wts);
  float* d_saved = nullptr;
  HIP_OK(hipMalloc(&d_saved, (size_t)n_tok * sizeof(float)));
  LoopZeroSharedWeightKernel<<<(n_tok + 255) / 256, 256>>>(d_wts, d_saved, n_tok);
  float* d_g = DevUpload(g);
  float* d_u = DevUpload(u);
  float* d_mid = nullptr;
  HIP_OK(hipMalloc(&d_mid, g.size() * sizeof(float)));
  LoopSharedSiluMulKernel<<<((int)g.size() + 255) / 256, 256>>>(d_g, d_u, d_mid, (int)g.size());
  HIP_OK(hipDeviceSynchronize());
  auto gpu_wts = DevDownload(d_wts, wts.size());
  auto gpu_saved = DevDownload(d_saved, n_tok);
  auto gpu_mid = DevDownload(d_mid, g.size());
  float err_w = 0.f;
  for (int r = 0; r < n_tok; ++r) {
    err_w = std::max(err_w, std::fabs(gpu_wts[(size_t)r * kSlots + kTopK]));
    err_w = std::max(err_w, std::fabs(gpu_saved[r] - wts[(size_t)r * kSlots + kTopK]));
  }
  float err_m = 0.f;
  for (size_t i = 0; i < g.size(); ++i) {
    float ref = (g[i] / (1.f + std::exp(-g[i]))) * u[i];
    err_m = std::max(err_m, std::fabs(gpu_mid[i] - ref));
  }
  RequireClose("LoopZeroSharedWeight", err_w, 1e-7f);
  RequireClose("LoopSharedSiluMul", err_m, 1e-5f);

  HIP_OK(hipFree(d_xh));
  for (float* p : {d_x, d_a, d_b, d_y, d_tmp, d_arot, d_bo, d_post, d_h, d_wts, d_saved, d_g, d_u, d_mid})
    HIP_OK(hipFree(p));
}

}  // namespace

int main(int argc, char** argv) {
  std::printf("loop_adapter_gpu_test: verifying gfx1151 loop adapter kernels\n");
  std::mt19937 rng(20261202);

  LoopHostWorkspaceEntry ws;
  const int syn_rank = 32;
  ws.norm_s_w = RandVec(rng, kWide, 0.5f);
  ws.norm_a_w = RandVec(rng, kWide, 0.5f);
  ws.entry_a = RandVec(rng, (size_t)syn_rank * 2 * kWide, 0.05f);
  ws.entry_b = RandVec(rng, (size_t)kWide * syn_rank, 0.05f);
  ws.gs_eff = {RandVec(rng, kWide, 0.5f)};
  ws.gm_eff = {RandVec(rng, kWide, 0.2f)};

  LoopHostMixer mx;
  mx.norm_w = RandVec(rng, kWide, 0.5f);
  mx.mix_a = RandVec(rng, (size_t)syn_rank * kWide, 0.05f);
  mx.mix_b = RandVec(rng, (size_t)kWide * syn_rank, 0.05f);
  mx.g_eff = {RandVec(rng, kWide, 0.2f)};
  mx.dk_eff = {RandVec(rng, kWide, 0.1f)};

  for (int n_tok : {1, 7, 16, 64, 257}) {
    TestWorkspaceEntry(rng, n_tok, ws, syn_rank, 0);
    TestMixerAndCd(rng, n_tok, mx, syn_rank, 0);
    TestLoraAndShared(rng, n_tok);
  }

  if (argc > 1) {
    std::printf("Loading real checkpoint: %s\n", argv[1]);
    LoopHostAdapter host = LoadLoopAdapterHost(argv[1], 4);
    std::printf("Loaded %d LoRA hooks, %zu mixers, %zu (T,p) slots (entry_rank=%d, mixer_rank=%d)\n",
                host.total_lora_hooks, host.mixers.size(), host.workspace_entry.gs_eff.size(),
                host.cfg.entry_rank, host.cfg.mixer_rank);
    for (int slot : {LoopPassSlot(2, 1), LoopPassSlot(3, 1), LoopPassSlot(3, 2), LoopPassSlot(4, 1), LoopPassSlot(4, 3)}) {
      TestWorkspaceEntry(rng, 16, host.workspace_entry, host.cfg.entry_rank, slot);
      if (!host.mixers.empty()) TestMixerAndCd(rng, 16, host.mixers[0], host.cfg.mixer_rank, slot);
    }
  }

  std::printf("ALL GPU PARITY CHECKS PASSED\n");
  return 0;
}
