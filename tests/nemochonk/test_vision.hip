// GPU vision parity check for NemoChonk Nano (gfx1151).
// Reads binary fixture emitted by `python3 tests/nemochonk/test_vision_parity.py --gpu-fixture`,
// runs GpuEncodeVisionImage, and checks cosine similarity > 0.9999 and relative max error < 2e-2.
#include "../../engine/model/nemochonk/vision_gpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>

using namespace crucible::nemochonk;

static void ReadExact(void* dst, size_t n) {
  if (std::fread(dst, 1, n, stdin) != n) {
    std::fprintf(stderr, "nemochonk_vision_gpu: short read on fixture\n");
    std::exit(2);
  }
}

int main() {
  int hdr[7];
  ReadExact(hdr, sizeof(hdr));
  const int height = hdr[0], width = hdr[1], num_layers = hdr[2];
  const int hidden = hdr[3], heads = hdr[4], inner = hdr[5], text_dim = hdr[6];
  std::vector<uint8_t> rgb(size_t(height) * size_t(width) * 3u);
  ReadExact(rgb.data(), rgb.size());

  std::deque<Buffer> bufs;
  auto upload_bf = [&](size_t count) -> const uint16_t* {
    std::vector<uint16_t> host(count);
    ReadExact(host.data(), count * 2u);
    auto& buf = bufs.emplace_back(count * 2u);
    Buffer::Upload(buf.Data(), host.data(), count * 2u);
    return reinterpret_cast<const uint16_t*>(buf.Data());
  };

  VisionWeightsPlan plan{};
  plan.loaded = true;
  plan.patch_conv = upload_bf(size_t(hidden) * 3u * 14u * 14u);
  plan.ln_pre = upload_bf(size_t(hidden));
  plan.pre_mm_projector_norm = upload_bf(size_t(hidden));
  plan.patch_merger = upload_bf(size_t(hidden) * size_t(hidden) * 4u);
  plan.adapter_w_in = upload_bf(size_t(text_dim) * size_t(hidden));
  plan.adapter_w_out = upload_bf(size_t(text_dim) * size_t(text_dim));
  for (int l = 0; l < num_layers; ++l) {
    auto* an = upload_bf(size_t(hidden));
    auto* fn = upload_bf(size_t(hidden));
    auto* wq = upload_bf(size_t(hidden) * size_t(hidden));
    auto* wk = upload_bf(size_t(hidden) * size_t(hidden));
    auto* wv = upload_bf(size_t(hidden) * size_t(hidden));
    auto* wo = upload_bf(size_t(hidden) * size_t(hidden));
    auto* w1 = upload_bf(size_t(inner) * size_t(hidden));
    auto* w2 = upload_bf(size_t(hidden) * size_t(inner));
    auto* w3 = upload_bf(size_t(inner) * size_t(hidden));
    plan.layers[l] = {an, fn, wq, wk, wv, wo, w1, w2, w3};
  }

  const int n_merged = (height / kVisionUnit) * (width / kVisionUnit);
  std::vector<float> expected(size_t(n_merged) * size_t(text_dim));
  ReadExact(expected.data(), expected.size() * sizeof(float));

  gpu::VisionGpuWorkspace ws;
  ws.Init();
  auto actual = gpu::GpuEncodeVisionImage(plan, ws, rgb.data(), height, width, num_layers, hidden, heads, inner, text_dim);
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "nemochonk_vision_gpu: size mismatch %zu vs %zu\n", actual.size(), expected.size());
    return 1;
  }
  double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double a = actual[i], b = expected[i];
    dot += a * b;
    na += a * a;
    nb += b * b;
    const double d = std::abs(a - b);
    if (d > max_abs) max_abs = d;
    if (std::abs(b) > max_ref) max_ref = std::abs(b);
  }
  const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
  const double rel_max = max_abs / (max_ref + 1e-12);
  std::printf("nemochonk_vision_gpu: %dx%d layers=%d tokens=%d max_abs=%.6f max_ref=%.6f rel_max=%.6f cosine=%.8f\n",
              height, width, num_layers, n_merged, max_abs, max_ref, rel_max, cos);
  if (!(cos > 0.9999 && rel_max < 2e-2)) {
    std::fprintf(stderr, "FAIL: parity threshold missed (cos=%.8f, max_abs=%.6f, rel_max=%.6f)\n",
                 cos, max_abs, rel_max);
    return 1;
  }
  if (!crucible::NumericsExact()) {
    // Check the fallback and repeatability on a shared workspace.
    if (setenv("CRUCIBLE_EXACT", "1", 1) != 0) return 1;
    auto exact = gpu::GpuEncodeVisionImage(plan, ws, rgb.data(), height, width, num_layers, hidden, heads, inner, text_dim);
    if (exact.size() != actual.size()) return 1;
    const int patches = (height / kVisionPatch) * (width / kVisionPatch);
    if ((patches < 64 || hidden / heads != 128) &&
        std::memcmp(actual.data(), exact.data(), actual.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL: fallback differs from exact mode\n");
      return 1;
    }
    if (setenv("CRUCIBLE_EXACT", "0", 1) != 0) return 1;
    // Test V packing directly. Running the encoder first would overwrite the poisoned tail.
    constexpr int n = 72, padded = 96;
    std::vector<float> values(n * 128, 1.f);
    Buffer::Upload(ws.v, values.data(), values.size() * sizeof(float));
    auto* vt = reinterpret_cast<uint16_t*>(ws.k);
    std::vector<uint16_t> panel(padded * 128);
    const size_t bytes = panel.size() * sizeof(uint16_t);
    if (hipMemset(vt, 0xff, bytes) != hipSuccess) return 1;
    gpu::vision_detail::PackPixtral<true><<<dim3(padded / 2, 1), 256>>>(ws.v, vt, n, padded);
    if (hipGetLastError() != hipSuccess) return 1;
    Buffer::Fetch(panel.data(), vt, bytes);
    for (size_t i = 0; i < panel.size(); ++i) {
      // BF16 1.0 in the valid rows, zero in every padded row.
      if (panel[i] != (i % padded < n ? 0x3f80 : 0)) {
        std::fprintf(stderr, "FAIL: packed V mismatch at %zu\n", i);
        return 1;
      }
    }
    auto repeat = gpu::GpuEncodeVisionImage(plan, ws, rgb.data(), height, width, num_layers, hidden, heads, inner, text_dim);
    if (repeat.size() != actual.size() ||
        std::memcmp(actual.data(), repeat.data(), actual.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL: repeated vision pass differs on reused workspace\n");
      return 1;
    }
  }
  return 0;
}
