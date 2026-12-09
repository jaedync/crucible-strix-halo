// Pure-host CPU reference tests for glm5_next_vision (patch embed + 24L ViT + 2x2 spatial merge + SwiGLU projector).
#include "../../engine/model/glm5next/geometry.h"
#include "../../engine/model/glm5next/vision_ref.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace crucible::glm5next;

static int g_failures = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

static std::vector<float> MakeRand(size_t n, uint32_t seed, float scale = 0.25f) {
  std::vector<float> v(n);
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    v[i] = (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * scale;
  }
  return v;
}

int main() {
  // 1. Verify full GLM-5.3-Flash vision geometry token reduction math:
  //    448x448 / patch 14 = 32x32 = 1024 patches -> 2x2 spatial merge = 16x16 = 256 tokens of dim 4096.
  const auto& full_v = kGlm5NextVision;
  CHECK(full_v.IsValid());
  CHECK(full_v.GridPatchesPerSide() == 32);
  const int full_merged = (full_v.GridPatchesPerSide() / full_v.spatial_merge_size) *
                          (full_v.GridPatchesPerSide() / full_v.spatial_merge_size);
  CHECK(full_merged == 256);
  CHECK(full_v.out_hidden_size == kGlm5NextFlash.hidden_size);

  // 2. Verify 2D RoPE norm preservation and distinct (h, w) sensitivity.
  std::vector<float> r0 = MakeRand(8, 701, 1.0f);
  std::vector<float> r_a = r0;
  std::vector<float> r_b = r0;
  ApplyVision2DRope(r_a.data(), 8, /*h_pos=*/1, /*w_pos=*/2);
  ApplyVision2DRope(r_b.data(), 8, /*h_pos=*/2, /*w_pos=*/1);
  double n0 = 0.0, na = 0.0, diff = 0.0;
  for (int i = 0; i < 8; ++i) {
    n0 += double(r0[size_t(i)]) * double(r0[size_t(i)]);
    na += double(r_a[size_t(i)]) * double(r_a[size_t(i)]);
    diff += std::fabs(double(r_a[size_t(i)]) - double(r_b[size_t(i)]));
  }
  CHECK(std::fabs(n0 - na) < 1e-5);
  CHECK(diff > 0.1);

  // 3. End-to-end VisionTowerForward on kGlm5NextVisionTiny (16x16 image -> 4x4=16 patches -> 2x2=4 visual tokens of dim 32).
  const auto& vg = kGlm5NextVisionTiny;
  const int grid_h = vg.GridPatchesPerSide();  // 4
  const int grid_w = vg.GridPatchesPerSide();  // 4
  const int H = vg.hidden_size;                // 16
  const int I = vg.intermediate_size;          // 32
  const int hd = vg.HeadDim();                 // 8
  const int D_out = vg.out_hidden_size;        // 32
  const int P_inter = vg.projection_intermediate_size;  // 48
  const int patch_dim = vg.in_channels * vg.temporal_patch_size * vg.patch_size * vg.patch_size;

  const auto pixels = MakeRand(size_t(vg.in_channels * vg.temporal_patch_size * vg.image_size * vg.image_size), 702, 1.0f);
  const auto pe_w = MakeRand(size_t(H * patch_dim), 703, 0.1f);
  const auto pe_b = MakeRand(size_t(H), 704, 0.05f);

  // Storage for each ViT block.
  struct BlockBuf {
    std::vector<float> norm1, qkv_w, qkv_b, q_norm, k_norm, proj_w, proj_b, norm2;
    std::vector<float> g_w, g_b, u_w, u_b, d_w, d_b;
  };
  std::vector<BlockBuf> bufs(size_t(vg.depth));
  VisionTowerWeightsRef tw;
  tw.patch_embed_w = pe_w.data();
  tw.patch_embed_b = pe_b.data();
  tw.blocks.resize(size_t(vg.depth));
  for (int l = 0; l < vg.depth; ++l) {
    auto& b = bufs[size_t(l)];
    const uint32_t s = uint32_t(800 + l * 30);
    b.norm1.assign(size_t(H), 1.0f);
    b.qkv_w = MakeRand(size_t(3 * H * H), s + 1, 0.2f);
    b.qkv_b = MakeRand(size_t(3 * H), s + 2, 0.05f);
    b.q_norm.assign(size_t(hd), 1.0f);
    b.k_norm.assign(size_t(hd), 1.0f);
    b.proj_w = MakeRand(size_t(H * H), s + 3, 0.2f);
    b.proj_b = MakeRand(size_t(H), s + 4, 0.05f);
    b.norm2.assign(size_t(H), 1.0f);
    b.g_w = MakeRand(size_t(I * H), s + 5, 0.2f);
    b.g_b = MakeRand(size_t(I), s + 6, 0.05f);
    b.u_w = MakeRand(size_t(I * H), s + 7, 0.2f);
    b.u_b = MakeRand(size_t(I), s + 8, 0.05f);
    b.d_w = MakeRand(size_t(H * I), s + 9, 0.2f);
    b.d_b = MakeRand(size_t(H), s + 10, 0.05f);
    tw.blocks[size_t(l)] = {
        b.norm1.data(), b.qkv_w.data(), b.qkv_b.data(), b.q_norm.data(), b.k_norm.data(),
        b.proj_w.data(), b.proj_b.data(), b.norm2.data(), b.g_w.data(), b.g_b.data(),
        b.u_w.data(), b.u_b.data(), b.d_w.data(), b.d_b.data(),
    };
  }
  const std::vector<float> post_ln(size_t(H), 1.0f);
  const auto ds_w = MakeRand(size_t(D_out * vg.MergedWidth()), 901, 0.15f);
  const auto ds_b = MakeRand(size_t(D_out), 902, 0.02f);
  const auto mp_w = MakeRand(size_t(D_out * D_out), 903, 0.15f);
  const std::vector<float> mpn_w(size_t(D_out), 1.0f);
  const std::vector<float> mpn_b(size_t(D_out), 0.0f);
  const auto mg_w = MakeRand(size_t(P_inter * D_out), 904, 0.15f);
  const auto mu_w = MakeRand(size_t(P_inter * D_out), 905, 0.15f);
  const auto md_w = MakeRand(size_t(D_out * P_inter), 906, 0.15f);
  tw.post_layernorm = post_ln.data();
  tw.downsample_w = ds_w.data();
  tw.downsample_b = ds_b.data();
  tw.merger_proj_w = mp_w.data();
  tw.merger_post_norm_w = mpn_w.data();
  tw.merger_post_norm_b = mpn_b.data();
  tw.merger_gate_w = mg_w.data();
  tw.merger_up_w = mu_w.data();
  tw.merger_down_w = md_w.data();

  const std::vector<float> vis_tokens = VisionTowerForward(vg, tw, pixels.data(), grid_h, grid_w);
  CHECK(vis_tokens.size() == size_t(4 * D_out));
  double norm_sq = 0.0;
  for (float v : vis_tokens) {
    CHECK(std::isfinite(v));
    norm_sq += double(v) * double(v);
  }
  CHECK(norm_sq > 1e-6);

  // Verify non-divisible grid fails closed.
  bool threw = false;
  try {
    (void)VisionPatchEmbed3D(vg, pixels.data(), /*grid_h=*/3, /*grid_w=*/4, pe_w.data(), pe_b.data());
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  if (g_failures != 0) {
    std::fprintf(stderr, "glm5next_vision_ref_test: %d failures\n", g_failures);
    return 1;
  }
  std::printf("glm5next_vision_ref_test: PASS (16 patches -> 4 merged visual tokens x 32, full 448x448 -> 256 x 4096)\n");
  return 0;
}
