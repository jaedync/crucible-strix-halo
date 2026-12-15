// Leaf descriptor for the inkling2_loop family (Inkling 2 Mini and Inkling 2 Tiny).
// Standard library headers only: may be included by any module rank.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

struct AppStep {
  int app = 0;         // logical visit index 0..LogicalApps()-1
  int phys = 0;        // physical decoder layer index 0..layers-1
  int pass = 0;        // loop pass 0..loop_passes-1 (0 for non-loop layers)
  int cache_slot = 0;  // independent KV and short-conv cache slot 0..LogicalApps()-1
  bool is_full = false;
  bool is_boundary = false;
  bool is_restart = false;
  bool has_msg = false;
  int loop_idx = -1;   // phys - loop_start when IsLoopLayer(phys), else -1
};

// Per-slot choice for the next target pass. Zero uses the loaded geometry.
struct Inkling2Route {
  int top_k = 0;
  bool alpha_norm = false;
  constexpr bool operator==(const Inkling2Route&) const = default;
};

struct Inkling2Geometry {
  int hidden = 0;
  int layers = 0;
  int loop_start = 0;
  int loop_end = 0;
  int loop_passes = 0;
  int loop_gate_rank = 0;
  int attn_res_block = 0;

  int vocab = 0;
  int unpadded_vocab = 0;
  int eos = 0;
  int pad = 0;

  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int d_rel = 0;
  int rel_extent = 0;
  int sliding_window = 0;
  int full_attn_stride = 0;  // full attention when (layer % full_attn_stride) == full_attn_stride - 1
  int sconv_kernel = 0;

  int n_experts = 0;
  int top_k = 0;
  int moe_inter = 0;
  float route_scale = 0.0f;
  float mlp_gate_softcap = 0.0f;
  float mlp_up_softcap = 0.0f;
  float final_logit_softcap = 0.0f;

  float rms_norm_eps = 1e-6f;
  float qk_l2_clip = 0.0f;
  float rel_l2_clip = 0.0f;
  float log_scale_n_floor = 0.0f;
  float log_scale_alpha = 0.0f;
  int max_context = 0;
  // Runtime MoE top_k override + Eq. 4 alpha_norm (0 native_top_k means native == top_k).
  int native_top_k = 0;
  bool moe_alpha_norm = false;

  constexpr int NativeTopK() const noexcept { return native_top_k > 0 ? native_top_k : top_k; }
  constexpr int MaxRouteK() const noexcept { return n_experts < 32 ? n_experts : 32; }

  Inkling2Geometry WithRoute(Inkling2Route route) const {
    if (route.top_k == 0) return *this;
    if (route.top_k < 1 || route.top_k > MaxRouteK()) {
      throw std::invalid_argument("inkling2: routed expert count exceeds geometry");
    }
    auto g = *this;
    g.native_top_k = NativeTopK();
    g.top_k = route.top_k;
    g.moe_alpha_norm = route.alpha_norm;
    return g;
  }

  constexpr int LoopLen() const noexcept { return loop_end - loop_start; }
  constexpr int LogicalApps() const noexcept { return layers + (loop_passes - 1) * LoopLen(); }
  constexpr bool IsLoopLayer(int phys) const noexcept { return phys >= loop_start && phys < loop_end; }
  constexpr bool IsFullAttn(int phys) const noexcept {
    return full_attn_stride > 0 && (phys % full_attn_stride) == (full_attn_stride - 1);
  }
  constexpr bool IsBlockBoundary(int phys) const noexcept {
    return attn_res_block > 0 && (phys % attn_res_block) == 0;
  }

  constexpr int CacheSlot(int phys, int pass) const noexcept {
    return pass == 0 ? phys : layers + (pass - 1) * LoopLen() + (phys - loop_start);
  }

  constexpr int TotalFullApps() const noexcept {
    int count = 0;
    for (int l = 0; l < layers; ++l) {
      if (IsFullAttn(l)) count += IsLoopLayer(l) ? loop_passes : 1;
    }
    return count;
  }

  constexpr int TotalSlidingApps() const noexcept { return LogicalApps() - TotalFullApps(); }

  constexpr int PreLoopBlocks() const noexcept {
    int nb = 0;
    for (int l = 0; l < loop_start; ++l) nb += IsBlockBoundary(l) ? 1 : 0;
    return nb;
  }

  constexpr int PrevPassBlocks() const noexcept {
    int loop_blocks = 0;
    for (int l = loop_start; l < loop_end; ++l) loop_blocks += IsBlockBoundary(l) ? 1 : 0;
    return loop_blocks > 0 ? loop_blocks - 1 : 0;
  }

  constexpr int MaxBlockStates() const noexcept {
    int nb = PreLoopBlocks();
    for (int l = loop_start; l < loop_end; ++l) nb += IsBlockBoundary(l) ? 1 : 0;
    for (int l = loop_end; l < layers; ++l) nb += IsBlockBoundary(l) ? 1 : 0;
    return nb;
  }

  constexpr int CarrySlots() const noexcept {
    const int base = 1 + MaxBlockStates();
    if (loop_passes <= 1) return base;
    return base + 1 + PreLoopBlocks() + PrevPassBlocks() + 1;
  }

  constexpr int CarryWidth() const noexcept { return CarrySlots() * hidden; }

  constexpr bool operator==(const Inkling2Geometry&) const = default;

  static constexpr bool IsFinite(float x) noexcept {
    return x == x && x != std::numeric_limits<float>::infinity() && x != -std::numeric_limits<float>::infinity();
  }

  constexpr bool IsValid() const noexcept {
    if (hidden <= 0 || layers <= 0 || attn_res_block <= 0) return false;
    if (loop_start <= 0 || loop_start >= loop_end || loop_end > layers) return false;
    if ((loop_start % attn_res_block) != 0 || (loop_end % attn_res_block) != 0) return false;
    if (loop_passes < 1 || loop_gate_rank <= 0) return false;
    if (vocab <= 0 || unpadded_vocab <= 0 || unpadded_vocab > vocab) return false;
    if (q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0 || head_dim <= 0) return false;
    if (d_rel <= 0 || rel_extent <= 0 || sliding_window <= 0 || sconv_kernel <= 0) return false;
    if (full_attn_stride < 0 || max_context <= 0) return false;
    if (!IsFinite(rms_norm_eps) || !(rms_norm_eps >= 0.0f)) return false;
    if (!IsFinite(log_scale_n_floor) || !(log_scale_n_floor > 0.0f)) return false;
    if (!IsFinite(log_scale_alpha) || !IsFinite(qk_l2_clip) || !IsFinite(rel_l2_clip)) return false;
    if (!IsFinite(route_scale) || !IsFinite(mlp_gate_softcap) || !IsFinite(mlp_up_softcap) ||
        !IsFinite(final_logit_softcap)) {
      return false;
    }
    if (n_experts <= 0 || top_k <= 0 || top_k > n_experts || moe_inter <= 0) return false;
    if (native_top_k < 0 || native_top_k > n_experts) return false;
    // Prevent signed int32 overflow in LogicalApps() and derived layer dimensions.
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    const int64_t loop_len = int64_t(loop_end) - int64_t(loop_start);
    if (loop_passes > 1 && loop_len > (kMaxInt - int64_t(layers)) / int64_t(loop_passes - 1)) {
      return false;
    }
    if (int64_t(q_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(kv_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(q_heads) * int64_t(d_rel) > kMaxInt) return false;
    if (int64_t(kv_heads) * int64_t(sconv_kernel) > kMaxInt) return false;
    if (hidden > kMaxInt / 2 || moe_inter > kMaxInt / 2 || loop_len > kMaxInt / 2) return false;
    if (int64_t(d_rel) * rel_extent > kMaxInt || int64_t(d_rel) * sliding_window > kMaxInt) return false;
    return true;
  }

  std::vector<AppStep> BuildSchedule() const {
    std::vector<AppStep> sched;
    sched.reserve(size_t(LogicalApps()));
    auto push = [&](int phys, int pass) {
      AppStep s;
      s.app = int(sched.size());
      s.phys = phys;
      s.pass = pass;
      s.cache_slot = CacheSlot(phys, pass);
      s.is_full = IsFullAttn(phys);
      s.is_boundary = IsBlockBoundary(phys);
      s.is_restart = (phys == loop_start && pass > 0);
      s.has_msg = (IsLoopLayer(phys) && pass > 0);
      s.loop_idx = IsLoopLayer(phys) ? (phys - loop_start) : -1;
      sched.push_back(s);
    };
    for (int l = 0; l < loop_start; ++l) push(l, 0);
    for (int p = 0; p < loop_passes; ++p) {
      for (int l = loop_start; l < loop_end; ++l) push(l, p);
    }
    for (int l = loop_end; l < layers; ++l) push(l, 0);
    return sched;
  }
};

// Upstream thinkingmachines/Inkling-2-Mini (config.json, sha fcd43a4241eb).
inline constexpr Inkling2Geometry kInkling2Mini = {
    .hidden = 2304,
    .layers = 24,
    .loop_start = 6,
    .loop_end = 18,
    .loop_passes = 3,
    .loop_gate_rank = 64,
    .attn_res_block = 6,
    .vocab = 201024,
    .unpadded_vocab = 200058,
    .eos = 200006,
    .pad = 199999,
    .q_heads = 24,
    .kv_heads = 8,
    .head_dim = 128,
    .d_rel = 16,
    .rel_extent = 1024,
    .sliding_window = 1024,
    .full_attn_stride = 6,
    .sconv_kernel = 4,
    .n_experts = 128,
    .top_k = 8,
    .moe_inter = 1152,
    .route_scale = 8.0f,
    .mlp_gate_softcap = 4.0f,
    .mlp_up_softcap = 25.0f,
    .final_logit_softcap = 30.0f,
    .rms_norm_eps = 1e-6f,
    .qk_l2_clip = 22.627416997969522f,
    .rel_l2_clip = 8.0f,
    .log_scale_n_floor = 8192.0f,
    .log_scale_alpha = 0.1f,
    .max_context = 1048576,
};

// Synthetic oracle geometry: identical AttnRes carry topology (9 slots, 3 passes, all 4 layer types).
inline constexpr Inkling2Geometry kInkling2Tiny = {
    .hidden = 32,
    .layers = 8,
    .loop_start = 2,
    .loop_end = 6,
    .loop_passes = 3,
    .loop_gate_rank = 8,
    .attn_res_block = 2,
    .vocab = 48,
    .unpadded_vocab = 40,
    .eos = 2,
    .pad = 0,
    .q_heads = 4,
    .kv_heads = 2,
    .head_dim = 8,
    .d_rel = 4,
    .rel_extent = 8,
    .sliding_window = 6,
    .full_attn_stride = 2,
    .sconv_kernel = 4,
    .n_experts = 4,
    .top_k = 2,
    .moe_inter = 16,
    .route_scale = 8.0f,
    .mlp_gate_softcap = 4.0f,
    .mlp_up_softcap = 25.0f,
    .final_logit_softcap = 30.0f,
    .rms_norm_eps = 1e-6f,
    .qk_l2_clip = 22.627416997969522f,
    .rel_l2_clip = 8.0f,
    .log_scale_n_floor = 4.0f,
    .log_scale_alpha = 0.1f,
    .max_context = 64,
};

}  // namespace crucible::inkling2
