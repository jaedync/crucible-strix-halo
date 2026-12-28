// Runtime identity key for the unified paged KV SSD spill store.
// Pure host C++ header so CPU unit tests verify identity isolation against StateEpoch,
// CheckpointSha256, and StateDiskSettings without duplicating hashing logic.
#pragma once

#include "../gfx1151/limits.h"
#include "rope_mode.h"
#include "state_disk_types.h"

#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace crucible {

struct PagedSpillIdentityInput {
  std::string_view arch;
  int layers = 0;
  int hidden = 0;
  std::filesystem::path checkpoint;
  std::string checkpoint_sha;  // Optional override for tests; computed via CheckpointSha256 when empty.
  std::string state_epoch;     // Optional override for tests; resolved via CurrentStateEpoch when empty.
  char** environ_list = nullptr;
  int prefill_rows = 0;
  bool native_fp8_bf16 = false;
  bool numerics_exact = false;
  int qsa_kv_layout = 0;
  bool qsa_pool_bf16 = false;
  bool gdn_state_bf16 = false;
  RopeMode rope_start = RopeMode::Plain;
  bool rope_forced = false;
  int moe_top_k = 0;
  bool moe_alpha_norm = false;
  bool abl_request = false;
  std::string_view lm_head_lora_sha256;
  bool vision = false;
  bool qsa_union_long = false;
};

// Resolves the binary state epoch (stamped slot when present, else SHA-256 of the running executable).
inline std::string CurrentStateEpoch(const std::filesystem::path& exe_path = "/proc/self/exe",
                                     bool* stamped_out = nullptr) {
  bool stamped = false;
  const std::string epoch = StateEpoch(std::string{}, &stamped);
  if (stamped_out) *stamped_out = stamped;
  if (stamped) return epoch;
  const std::string binary = FileSha256(exe_path);
  if (binary.empty()) throw std::runtime_error("paged spill identity: cannot read the engine binary");
  return StateEpoch(binary, stamped_out);
}

// Builds the spill runtime identity string covering the binary epoch, checkpoint content hash,
// all StateSwitchInIdentity switches (including CRUCIBLE_ABLATE hash and CRUCIBLE_PLE_BF16 metadata),
// and all resolved engine/model runtime modes.
inline std::string BuildPagedSpillIdentityKey(const PagedSpillIdentityInput& in) {
  const std::string epoch = in.state_epoch.empty() ? CurrentStateEpoch() : in.state_epoch;
  const std::string ckpt_sha = in.checkpoint_sha.empty() ? CheckpointSha256(in.checkpoint) : in.checkpoint_sha;
  auto settings = StateDiskSettings(in.environ_list, in.prefill_rows, in.vision);
  const StateDiskIdentity state_id = StateDiskIdentityFor(epoch, ckpt_sha, std::move(settings));

  std::ostringstream oss;
  oss << "qwen4-kv-v2|arch=" << in.arch
      << "|layers=" << in.layers
      << "|hidden=" << in.hidden
      << "|epoch=" << epoch
      << "|ckpt_sha=" << ckpt_sha
      << "|state_id=" << state_id.sha
      << "|fp8=" << (in.native_fp8_bf16 ? 1 : 0)
      << "|exact=" << (in.numerics_exact ? 1 : 0)
      << "|kvl=" << in.qsa_kv_layout
      << "|pool_bf16=" << (in.qsa_pool_bf16 ? 1 : 0)
      << "|gdn_bf16=" << (in.gdn_state_bf16 ? 1 : 0)
      << "|rope_start=" << RopeModeName(in.rope_start)
      << "|rope_forced=" << (in.rope_forced ? 1 : 0)
      << "|moe_k=" << in.moe_top_k
      << "|moe_anorm=" << (in.moe_alpha_norm ? 1 : 0)
      << "|abl_req=" << (in.abl_request ? 1 : 0)
      << "|lora_sha=" << in.lm_head_lora_sha256
      << "|vision=" << (in.vision ? 1 : 0);
  // A long union uses 32-key steps, not the old per-row reduction. Never
  // restore its recurrent state or K/V across that arithmetic change.
  if (in.qsa_union_long && !in.numerics_exact) oss << "|qsa_union=long";
  return oss.str();
}

}  // namespace crucible
