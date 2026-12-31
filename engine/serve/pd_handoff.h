// Same-build, native-endian metadata and immutable KV block layout.
#pragma once
#include "pd_options.h"
#include "../gfx1151/limits.h"
#include "../layers/gdn_state_bf16.h"
#include "../layers/numerics.h"
#include "../runtime/state_blocks.h"

namespace crucible::pd {
static_assert(sizeof(size_t) == 8 && sizeof(float) == 4 && sizeof(int) == 4);
// Only the pre-sampling boundary is transferable. Chunk has warmed the available
// pairs and holds the final stack in carry. There are no unverified draft rows.
// An earlier cache hit may shorten the warm-up. The origin is length-1-mpos.
inline void CheckPairs(int spec, int window, size_t length, int mpos, bool carry, bool layer, bool mtp) {
  if (!length || spec < 0 || spec > 7 || window < 0 || window > 262144 ||
      (spec && !mtp) || carry != bool(spec) || mpos < 0 || size_t(mpos) >= length ||
      (mpos && (!layer || !spec)) || (spec && window && mpos >= window))
    throw std::runtime_error("PD invalid MTP prompt boundary");
}
inline void Check(const ServeRequest& r, bool mtp, bool sampled = false) {
  if ((r.spec && (!mtp || r.max_tokens <= 1)) || !r.images.empty() || !r.addons.IsStock() || r.constraint || r.rope != RopeMode::Plain ||
      r.output_sampling || r.tool_sampling || r.think_moe_top_k ||
      (!sampled && (r.sampling.HostDraw() || r.thinking_sampling)))
    throw std::runtime_error("PD supports single-policy text only; sampling requires --pd-sampled and speculation requires --pd-mtp");
}
inline bool PdDefaultGdnStateBf16() {
  return GdnStateBf16On(NumericsOn("CRUCIBLE_PERSISTENT_GDN"));
}
// The metadata of a prompt of `rows` tokens before its token IDs.
inline std::string PrefixHead(const StateTenant& tenant, size_t rows, const ConversationSnapshot& s, int prefill,
                              const std::string& identity, bool numerics_exact, bool gdn_state_bf16,
                              std::string_view lora_sha256) {
  // Version the binary metadata layout independently of the release number.
  std::string out = "PD_META4" + identity;
  if (!lora_sha256.empty()) {
    out.append("|lora_sha=");
    out.append(lora_sha256);
  }
  const auto word = [&](uint64_t value) { out.append(reinterpret_cast<const char*>(&value), sizeof(value)); };
  word(kLayers);
  word(kVocab);
  word(prefill);
  word(numerics_exact);
  word(gdn_state_bf16);
  word(s.qsa_pool_bf16);
  word(s.kv_layout);
  word(s.bytes.size());
  word(s.qsa_layout.size());
  for (const auto& [layer, raw] : s.qsa_layout) { word(layer); word(raw); }
  out.append(reinterpret_cast<const char*>(tenant.data()), tenant.size());
  word(rows);
  return out;
}
inline std::string Prefix(const ServeRequest& r, const ConversationSnapshot& s, int prefill, const std::string& identity,
                          bool numerics_exact = NumericsExact(), bool gdn_state_bf16 = PdDefaultGdnStateBf16(),
                          std::string_view lora_sha256 = {}) {
  auto out = PrefixHead(r.tenant, r.ids.size(), s, prefill, identity, numerics_exact, gdn_state_bf16, lora_sha256);
  out.append(reinterpret_cast<const char*>(r.ids.data()), r.ids.size() * sizeof(int));
  return out;
}
inline BlockPlan Plan(const ConversationSnapshot& s, uint64_t head) {
  auto plan = PlanBlocks({s.qsa_layout, s.kv_layout, s.hist.size(), size_t(s.resume.mpos), head, ConversationStateIO::kTailBytes,
                          s.bytes.size(), kLayers, s.qsa_pool_bf16}, kStateBlockRows);
  if (plan.whole || plan.blocks.size() != s.hist.size() / kStateBlockRows + size_t(s.resume.mpos) / kStateBlockRows)
    throw std::runtime_error("PD snapshot geometry mismatch");
  return plan;
}
template<class Operation>
void Pieces(const ConversationSnapshot& s, const std::vector<StreamRange>& ranges, Operation op) {
  for (const auto& range : ranges)
    s.bytes.ForEachPiece(range.offset, range.bytes, [&](const SnapshotChunk& chunk, size_t offset, size_t n, size_t) {
      op(reinterpret_cast<char*>(chunk.host + offset), n);
    });
}
}  // namespace crucible::pd
