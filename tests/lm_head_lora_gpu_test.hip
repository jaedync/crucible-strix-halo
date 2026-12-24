// GPU parity test for startup lm_head-only PEFT LoRA kernels (engine/layers/lm_head_lora_device.h).
// Verifies BF16 and FP32 B_T kernels against FP64 CPU reference across single-token decode (R=1),
// multi-token verify (R=4, 7, 8), packed verify (R=16, 32), rsLoRA scaling, non-aligned vocab/rank,
// row-count bit-exactness, and full disk LoadLmHeadLora -> GPU upload -> kernel -> D2H path.
#include "../engine/layers/lm_head_lora_device.h"
#include "../engine/model/flashnext/geometry.h"

#include <unistd.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace crucible;

namespace {

namespace fs = std::filesystem;

uint16_t F32ToBf16(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

std::vector<float> RandValues(size_t n, float scale, uint32_t seed) {
  std::vector<float> v(n);
  uint32_t x = seed * 2654435761u + 1u;
  for (float& f : v) {
    x = x * 1664525u + 1013904223u;
    f = scale * (float(x >> 8) / float(1u << 24) - 0.5f);
  }
  return v;
}

template <class T>
T* ToDevice(const std::vector<T>& h) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

void RunCase(const char* label, int H, int V, int rank, double alpha, bool use_rslora,
             bool b_is_bf16, const std::vector<int>& row_counts, int pad_x = 0, int pad_logits = 0) {
  const double scale_d = use_rslora ? (alpha / std::sqrt(double(rank))) : (alpha / double(rank));
  const float scale = static_cast<float>(scale_d);

  LmHeadLoraHost host;
  host.cfg.r = rank;
  host.cfg.lora_alpha = alpha;
  host.cfg.use_rslora = use_rslora;
  host.cfg.scale = scale;
  host.hidden = H;
  host.vocab = V;
  host.b_is_bf16 = b_is_bf16;
  host.a = RandValues(static_cast<size_t>(rank) * H, 0.25f, 17u + rank);

  std::vector<float> b_raw = RandValues(static_cast<size_t>(rank) * V, 0.20f, 91u + V);
  if (b_is_bf16) {
    host.b_bf16_t.resize(b_raw.size());
    for (size_t i = 0; i < b_raw.size(); ++i) host.b_bf16_t[i] = F32ToBf16(b_raw[i]);
  } else {
    host.b_f32_t = b_raw;
  }

  float* da = ToDevice(host.a);
  uint16_t* db16 = b_is_bf16 ? ToDevice(host.b_bf16_t) : nullptr;
  float* db32 = b_is_bf16 ? nullptr : ToDevice(host.b_f32_t);

  int max_R = 1;
  for (int R : row_counts) max_R = std::max(max_R, R);
  const int x_ld = H + pad_x;
  const int logits_ld = V + pad_logits;
  const std::vector<float> x_all = RandValues(static_cast<size_t>(max_R) * x_ld, 1.5f, 303u + H);
  const std::vector<float> base_all = RandValues(static_cast<size_t>(max_R) * logits_ld, 8.0f, 505u + V);

  float* dx = ToDevice(x_all);
  float* dlogits = nullptr;
  float* dmid = nullptr;
  HIP_OK(hipMalloc(&dlogits, base_all.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dmid, static_cast<size_t>(max_R) * rank * sizeof(float)));

  LmHeadLoraDev dev;
  dev.a = da;
  dev.b_bf16_t = db16;
  dev.b_f32_t = db32;
  dev.hidden = H;
  dev.vocab = V;
  dev.rank = rank;
  dev.scale = scale;

  std::vector<float> row0_ref_bits;
  double worst_abs = 0.0;
  double worst_rel = 0.0;

  for (int R : row_counts) {
    const size_t n_logits = static_cast<size_t>(R) * logits_ld;
    HIP_OK(hipMemcpy(dlogits, base_all.data(), n_logits * sizeof(float), hipMemcpyHostToDevice));
    LaunchLmHeadLoraAdd(dev, dx, x_ld, dlogits, logits_ld, dmid, R, 0);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());

    std::vector<float> gpu_out(n_logits);
    HIP_OK(hipMemcpy(gpu_out.data(), dlogits, n_logits * sizeof(float), hipMemcpyDeviceToHost));

    // Row-count bit-exactness: row 0 must be identical bit-for-bit across all R values.
    if (row0_ref_bits.empty()) {
      row0_ref_bits.assign(gpu_out.begin(), gpu_out.begin() + V);
    } else {
      if (std::memcmp(row0_ref_bits.data(), gpu_out.data(), static_cast<size_t>(V) * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: %s row 0 differs between R=%d and R=%d\n", label, row_counts[0], R);
        std::exit(1);
      }
    }

    // Check padding untouched and verify against FP64 reference (sample every element for small V,
    // and full check over all V for R=1 and strided spot-check + full max for larger R).
    std::vector<double> mid_f64(static_cast<size_t>(R) * rank, 0.0);
    for (int t = 0; t < R; ++t) {
      const float* xr = x_all.data() + static_cast<size_t>(t) * x_ld;
      for (int k = 0; k < rank; ++k) {
        const float* ar = host.a.data() + static_cast<size_t>(k) * H;
        double dot = 0.0;
        for (int d = 0; d < H; ++d) dot += double(xr[d]) * double(ar[d]);
        mid_f64[static_cast<size_t>(t) * rank + k] = scale_d * dot;
      }
    }

    for (int t = 0; t < R; ++t) {
      for (int v = V; v < logits_ld; ++v) {
        if (gpu_out[static_cast<size_t>(t) * logits_ld + v] != base_all[static_cast<size_t>(t) * logits_ld + v]) {
          std::fprintf(stderr, "FAIL: %s modified padding column v=%d at t=%d\n", label, v, t);
          std::exit(1);
        }
      }
      const int step_v = (V > 4096 && R > 4) ? 17 : 1;
      for (int v = 0; v < V; v += step_v) {
        double delta = 0.0;
        for (int k = 0; k < rank; ++k) {
          const double bv = b_is_bf16
                                ? double(lm_head_lora_detail::Bf16ToF32(host.b_bf16_t[static_cast<size_t>(k) * V + v]))
                                : double(host.b_f32_t[static_cast<size_t>(k) * V + v]);
          delta += mid_f64[static_cast<size_t>(t) * rank + k] * bv;
        }
        const double expected = double(base_all[static_cast<size_t>(t) * logits_ld + v]) + delta;
        const double got = double(gpu_out[static_cast<size_t>(t) * logits_ld + v]);
        const double err = std::fabs(got - expected);
        const double rel = err / std::max(1.0, std::fabs(expected));
        worst_abs = std::max(worst_abs, err);
        worst_rel = std::max(worst_rel, rel);
      }
    }
  }

  std::printf("PASS %-30s H=%-4d V=%-6d r=%-3d bf16=%d max_abs=%.3e max_rel=%.3e\n",
              label, H, V, rank, int(b_is_bf16), worst_abs, worst_rel);
  if (worst_abs > 1e-4 || worst_rel > 1e-5) {
    std::fprintf(stderr, "FAIL: %s parity error exceeded tolerance\n", label);
    std::exit(1);
  }

  HIP_OK(hipFree(da));
  if (db16) HIP_OK(hipFree(db16));
  if (db32) HIP_OK(hipFree(db32));
  HIP_OK(hipFree(dx));
  HIP_OK(hipFree(dlogits));
  HIP_OK(hipFree(dmid));
}

void RunDiskEndToEndCase() {
  // Full end-to-end test: write peft/adapter_config.json + peft/adapter_model.safetensors, load via LoadLmHeadLora,
  // upload to GPU, run LaunchLmHeadLoraAdd, verify against LmHeadLoraAddRef.
  constexpr int H = 256;
  constexpr int V = 1024;
  constexpr int rank = 37;
  const fs::path tmp = fs::temp_directory_path() / ("crucible_lora_gpu_e2e_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp / "peft");

  const std::string cfg_json =
      R"({"peft_type":"LORA","target_modules":["lm_head"],"r":37,"lora_alpha":37,"bias":"none","fan_in_fan_out":false})";
  {
    std::ofstream f(tmp / "peft" / "adapter_config.json", std::ios::binary);
    f.write(cfg_json.data(), static_cast<std::streamsize>(cfg_json.size()));
  }

  const std::vector<float> a_vals = RandValues(static_cast<size_t>(rank) * H, 0.2f, 11u);
  const std::vector<float> b_vals = RandValues(static_cast<size_t>(V) * rank, 0.2f, 22u);
  std::vector<uint8_t> payload((a_vals.size() + b_vals.size()) * 2);
  for (size_t i = 0; i < a_vals.size(); ++i) {
    const uint16_t u = F32ToBf16(a_vals[i]);
    std::memcpy(payload.data() + i * 2, &u, 2);
  }
  const size_t b_off = a_vals.size() * 2;
  for (size_t i = 0; i < b_vals.size(); ++i) {
    const uint16_t u = F32ToBf16(b_vals[i]);
    std::memcpy(payload.data() + b_off + i * 2, &u, 2);
  }
  const std::string hdr =
      "{\"base_model.model.lm_head.lora_A.weight\":{\"dtype\":\"BF16\",\"shape\":[37,256],\"data_offsets\":[0," +
      std::to_string(b_off) + "]},"
      "\"base_model.model.lm_head.lora_B.weight\":{\"dtype\":\"BF16\",\"shape\":[1024,37],\"data_offsets\":[" +
      std::to_string(b_off) + "," + std::to_string(payload.size()) + "]}}";
  {
    std::ofstream f(tmp / "peft" / "adapter_model.safetensors", std::ios::binary);
    const uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
  }

  const LmHeadLoraHost host = LoadLmHeadLora(tmp.string(), H, V);
  assert(host.Valid() && host.b_is_bf16 && host.sha256.size() == 64);
  fs::remove_all(tmp);

  constexpr int R = 5;
  const std::vector<float> x = RandValues(R * H, 1.0f, 33u);
  const std::vector<float> base = RandValues(R * V, 5.0f, 44u);
  std::vector<float> cpu_ref = base;
  LmHeadLoraAddRef(host, x.data(), H, cpu_ref.data(), V, R);

  float* da = ToDevice(host.a);
  uint16_t* db16 = ToDevice(host.b_bf16_t);
  float* dx = ToDevice(x);
  float* dlogits = ToDevice(base);
  float* dmid = nullptr;
  HIP_OK(hipMalloc(&dmid, static_cast<size_t>(R) * rank * sizeof(float)));

  LmHeadLoraDev dev{da, db16, nullptr, H, V, rank, host.cfg.scale};
  LaunchLmHeadLoraAdd(dev, dx, H, dlogits, V, dmid, R, 0);
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());

  std::vector<float> gpu_out(base.size());
  HIP_OK(hipMemcpy(gpu_out.data(), dlogits, gpu_out.size() * sizeof(float), hipMemcpyDeviceToHost));
  double max_err = 0.0;
  for (size_t i = 0; i < gpu_out.size(); ++i)
    max_err = std::max(max_err, std::fabs(double(gpu_out[i]) - double(cpu_ref[i])));
  std::printf("PASS %-30s max_abs_vs_cpu_ref=%.3e\n", "disk_peft_e2e_bf16", max_err);
  if (max_err > 1e-5) {
    std::fprintf(stderr, "FAIL: disk_peft_e2e_bf16 max_err=%.3e\n", max_err);
    std::exit(1);
  }

  HIP_OK(hipFree(da));
  HIP_OK(hipFree(db16));
  HIP_OK(hipFree(dx));
  HIP_OK(hipFree(dlogits));
  HIP_OK(hipFree(dmid));
}

}  // namespace

int main() {
  // Exact geometry of LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA (H=kHidden=2560, V=kVocab=248320, r=37).
  RunCase("flashnext_bf16_r37", kHidden, kVocab, 37, 37.0, false, true, {1, 4, 7, 8, 16, 32});
  RunCase("flashnext_f32_r37_rslora", kHidden, kVocab, 37, 74.0, true, false, {1, 5, 8});
  // Qwen4-style H=2048, V=kVocab, r=16.
  RunCase("qwen4_bf16_r16", 2048, kVocab, 16, 32.0, false, true, {1, 4, 8});
  // Non-aligned vocab + rank + non-trivial strides.
  RunCase("edge_unaligned_bf16", 768, 300, 13, 19.5, false, true, {1, 2, 3, 4, 5, 9}, 16, 12);
  RunCase("edge_unaligned_f32", 768, 300, 13, 19.5, true, false, {1, 2, 3, 4, 5, 9}, 16, 12);
  RunDiskEndToEndCase();
  std::printf("lm_head_lora_gpu_test: OK\n");
  return 0;
}
