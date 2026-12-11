// Lossless, session-local host checkpoint at a completed text prefill chunk.
#pragma once
#include "gpu_state.h"

#include <memory>

namespace crucible::glm5next {
struct PrefixSnapshot {
  int position, mtp_warmed;
  std::unique_ptr<uint8_t[]> data;

  // Use only the occupied MLA rows. The recurrent matrix, convolution tail, rolling index and
  // last hidden row do not grow with context. A shared MTP index has null buffers of its own.
  template<class Visit>
  static void Regions(const Glm5NextDeviceState& s, int position, Visit visit) {
    const auto& g = s.cfg.geom;
    const auto region = [&](auto* p, size_t count) {
      if (p && count) visit(static_cast<void*>(p), count * sizeof(*p));
    };
    for (const auto& layer : s.kda) {
      region(layer.conv_state, size_t(g.kda_short_conv_kernel - 1) * 3 * g.KdaProjWidth());
      region(layer.recurrent_state_bf16, size_t(g.kda_num_heads) * g.kda_head_dim * g.kda_head_dim);
    }
    const auto mla = [&](const auto& layers) {
      for (const auto& layer : layers) {
        region(layer.latent_kv_fp8, size_t(position) * g.kv_lora_rank);
        region(layer.latent_kv_scale, size_t(position));
        region(layer.idx_kpool_bf16, CeilDiv(size_t(position), size_t(g.index_kpool)) * g.index_head_dim);
        region(layer.idx_tail_k, size_t(g.index_kpool) * g.index_head_dim);
        region(layer.idx_tail_gate, size_t(g.index_kpool) * g.index_head_dim);
      }
    };
    mla(s.mla);
    mla(s.mtp_mla);
    region(s.last_hidden, size_t(g.hidden_size));
  }

  static size_t Bytes(const Glm5NextDeviceState& state) {
    size_t bytes = 0;
    Regions(state, state.pos, [&](void*, size_t n) { bytes = CheckedAddBytes(bytes, n); });
    return bytes;
  }

  PrefixSnapshot(const Glm5NextDeviceState& state, size_t bytes)
      : position(state.pos), mtp_warmed(state.mtp_warmed_pos), data(std::make_unique_for_overwrite<uint8_t[]>(bytes)) {
    SaveTo(state, data.get());
  }

  static void SaveTo(const Glm5NextDeviceState& state, uint8_t* dest) {
    size_t off = 0;
    Regions(state, state.pos, [&](void* ptr, size_t n) {
      HIP_OK(hipMemcpy(dest + off, ptr, n, hipMemcpyDeviceToHost));
      off += n;
    });
  }

  static void RestoreFrom(Glm5NextDeviceState& state, int position, int mtp_warmed, const uint8_t* source) {
    size_t off = 0;
    Regions(state, position, [&](void* ptr, size_t n) {
      HIP_OK(hipMemcpy(ptr, source + off, n, hipMemcpyHostToDevice));
      off += n;
    });
    state.pos = position;
    state.mtp_warmed_pos = mtp_warmed;
  }

  void Restore(Glm5NextDeviceState& state) const {
    RestoreFrom(state, position, mtp_warmed, data.get());
  }
};
}  // namespace crucible::glm5next
