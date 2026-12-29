// Runtime identity key for the unified paged KV SSD spill store.
// Pure host C++ header so CPU unit tests verify identity isolation against StateEpoch,
// CheckpointSha256, and StateDiskSettings without duplicating hashing logic.
#pragma once

#include "../gfx1151/limits.h"
#include "rope_mode.h"
#include "state_disk_types.h"

#include <array>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <sys/stat.h>
#include <unistd.h>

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

// Computes SHA-256 of a regular file using a fixed 64 KiB streaming buffer (avoids loading large HIP .so files into RAM).
// Returns an empty string if the file cannot be opened, is not a regular file, or hits a read error.
inline std::string StreamFileSha256(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) return {};
  struct FdGuard {
    int fd;
    ~FdGuard() {
      if (fd >= 0) ::close(fd);
    }
  } guard{fd};
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return {};
  Sha256 sha;
  std::array<uint8_t, 65536> buf{};
  for (;;) {
    const ssize_t n = ::read(fd, buf.data(), buf.size());
    if (n > 0) {
      sha.Update(buf.data(), static_cast<size_t>(n));
      continue;
    }
    if (n == 0) break;
    if (errno == EINTR) continue;
    return {};
  }
  return sha.HexDigest();
}

namespace detail {
// Hidden per-ELF-object anchor so dlopen()ed engine plugins always resolve their own .so rather than the host binary.
__attribute__((visibility("hidden"))) inline const void* CurrentStateEpochAnchor() noexcept {
  return reinterpret_cast<const void*>(&CurrentStateEpochAnchor);
}

// Resolves the backing ELF file for `anchor`: "/proc/self/exe" when inside the main executable,
// or the shared library pathname when inside a dlopen()ed / linked .so. Fails closed on error.
inline std::filesystem::path ResolveContainingObjectPath(const void* anchor) {
  Dl_info dl_info{};
  const bool have_dladdr = ::dladdr(anchor, &dl_info) != 0 && dl_info.dli_fbase != nullptr;

  struct PhdrMatch {
    uintptr_t addr = 0;
    bool found_main = false;
    bool found_obj = false;
    bool obj_is_main = false;
    const void* main_base = nullptr;
    std::string obj_name;
  } match;
  match.addr = reinterpret_cast<uintptr_t>(anchor);

  ::dl_iterate_phdr(
      [](struct dl_phdr_info* info, size_t, void* data) -> int {
        auto* m = static_cast<PhdrMatch*>(data);
        const bool is_main = (info->dlpi_name == nullptr || info->dlpi_name[0] == '\0');
        if (is_main && !m->found_main) {
          m->found_main = true;
          m->main_base = reinterpret_cast<const void*>(info->dlpi_addr);
        }
        for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
          const auto& seg = info->dlpi_phdr[i];
          if (seg.p_type != PT_LOAD || seg.p_memsz == 0) continue;
          const uintptr_t start = static_cast<uintptr_t>(info->dlpi_addr) + static_cast<uintptr_t>(seg.p_vaddr);
          const uintptr_t end = start + static_cast<uintptr_t>(seg.p_memsz);
          if (m->addr >= start && m->addr < end) {
            m->found_obj = true;
            m->obj_is_main = is_main;
            if (!is_main) m->obj_name = info->dlpi_name;
            return 1;
          }
        }
        return 0;
      },
      &match);

  if (match.found_obj) {
    if (match.obj_is_main) return "/proc/self/exe";
    if (have_dladdr && dl_info.dli_fname && dl_info.dli_fname[0] != '\0') {
      return std::filesystem::path(dl_info.dli_fname);
    }
    if (!match.obj_name.empty()) return std::filesystem::path(match.obj_name);
    throw std::runtime_error("paged spill identity: shared library path is empty");
  }
  if (have_dladdr) {
    if (match.found_main && dl_info.dli_fbase == match.main_base) return "/proc/self/exe";
    if (dl_info.dli_fname && dl_info.dli_fname[0] != '\0') return std::filesystem::path(dl_info.dli_fname);
  }
  throw std::runtime_error("paged spill identity: cannot resolve containing ELF object");
}
}  // namespace detail

// Resolves the binary state epoch (stamped slot when present, else streaming SHA-256 of the containing
// engine binary or shared library plugin).
inline std::string CurrentStateEpoch(const std::filesystem::path& override_path = {},
                                     bool* stamped_out = nullptr) {
  bool stamped = false;
  const std::string epoch = StateEpoch(std::string{}, &stamped);
  if (stamped_out) *stamped_out = stamped;
  if (stamped) return epoch;
  const std::filesystem::path object_path =
      override_path.empty() ? detail::ResolveContainingObjectPath(detail::CurrentStateEpochAnchor()) : override_path;
  const std::string binary = StreamFileSha256(object_path);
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
