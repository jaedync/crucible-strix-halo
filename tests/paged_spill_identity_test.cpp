// CPU unit test for BuildPagedSpillIdentityKey (engine/runtime/paged_spill_identity.h).
// Proves every state-affecting field, checkpoint content hash, StateEpoch, CRUCIBLE_PLE_BF16,
// CRUCIBLE_ABLATE file content, and StateSwitchInIdentity kNumerics switch changes the key,
// while neutral switches do not invalidate cached pages.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

// Host stubs for snapshot_bytes.h included transitively by state_disk_types.h (matching batch_state_disk_test.cpp).
template <class T>
int hipHostMalloc(T** out, size_t n) {
  *out = static_cast<T*>(std::malloc(n));
  return *out ? 0 : 1;
}
int hipHostFree(void* p) {
  std::free(p);
  return 0;
}
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
int hipMemcpy(void* out, const void* in, size_t n, int) {
  std::memcpy(out, in, n);
  return 0;
}
int hipStreamSynchronize(int) { return 0; }
#define HIP_OK(expr) assert((expr) == 0)
#define HIP_OK_CLEANUP(x) HIP_OK(x)

#include "../engine/runtime/paged_spill_identity.h"

namespace {
namespace fs = std::filesystem;

struct TempDir {
  fs::path path;
  explicit TempDir(const char* tag) {
    path = fs::temp_directory_path() /
           ("crucible-paged-spill-id-" + std::string(tag) + "-" + std::to_string(::getpid()));
    fs::remove_all(path);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void WriteFile(const fs::path& path, const std::string& content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  assert(out.good());
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  out.flush();
  assert(out.good());
}

struct EnvList {
  std::vector<std::string> storage;
  std::vector<char*> ptrs;

  explicit EnvList(std::vector<std::string> entries) : storage(std::move(entries)) {
    ptrs.reserve(storage.size() + 1);
    for (std::string& entry : storage) ptrs.push_back(entry.data());
    ptrs.push_back(nullptr);
  }
  char** data() { return ptrs.data(); }
};

crucible::PagedSpillIdentityInput BaseInput(const fs::path& ckpt, char** env) {
  crucible::PagedSpillIdentityInput in;
  in.arch = "qwen4";
  in.layers = 48;
  in.hidden = 2560;
  in.checkpoint = ckpt;
  in.state_epoch = std::string(64, 'a');
  in.environ_list = env;
  in.prefill_rows = 4096;
  in.native_fp8_bf16 = true;
  in.numerics_exact = false;
  in.qsa_kv_layout = 0;
  in.qsa_pool_bf16 = true;
  in.gdn_state_bf16 = true;
  in.rope_start = crucible::RopeMode::Plain;
  in.rope_forced = false;
  in.moe_top_k = 8;
  in.moe_alpha_norm = false;
  in.abl_request = false;
  in.lm_head_lora_sha256 = "";
  in.vision = false;
  in.qsa_union_long = false;
  return in;
}
}  // namespace

int main() {
  using crucible::BuildPagedSpillIdentityKey;
  using crucible::CurrentStateEpoch;
  using crucible::PagedSpillIdentityInput;
  using crucible::RopeMode;
  using crucible::StateSwitchInIdentity;
  using crucible::SwitchInfo;
  using crucible::SwitchKind;
  using crucible::kSwitches;

  TempDir tmp("main");
  const fs::path ckpt = tmp.path / "ckpt";
  fs::create_directories(ckpt);
  WriteFile(ckpt / "config.json", R"({"hidden_size":2560})");
  WriteFile(ckpt / "model-00001.safetensors", "weights-v1");

  EnvList empty_env({});
  const PagedSpillIdentityInput base = BaseInput(ckpt, empty_env.data());
  const std::string base_key = BuildPagedSpillIdentityKey(base);
  assert(!base_key.empty());
  assert(BuildPagedSpillIdentityKey(base) == base_key);

  // 1. StateEpoch changes the key; CurrentStateEpoch resolves a 64-hex epoch and default matches it.
  {
    const std::string live_epoch = CurrentStateEpoch();
    assert(live_epoch.size() == 64);
    for (const char c : live_epoch) assert((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));

    auto default_epoch = base;
    default_epoch.state_epoch.clear();
    auto explicit_live = base;
    explicit_live.state_epoch = live_epoch;
    assert(BuildPagedSpillIdentityKey(default_epoch) == BuildPagedSpillIdentityKey(explicit_live));

    auto other_epoch = base;
    other_epoch.state_epoch = std::string(64, 'b');
    assert(BuildPagedSpillIdentityKey(other_epoch) != base_key);
  }

  // 2. Checkpoint content changes the key at the same path (CheckpointSha256, not path string alone).
  {
    const fs::path ckpt_link = tmp.path / "ckpt_alias";
    fs::create_directory_symlink(ckpt, ckpt_link);
    auto via_alias = base;
    via_alias.checkpoint = ckpt_link;
    assert(BuildPagedSpillIdentityKey(via_alias) == base_key);
    assert(base_key.find(ckpt.string()) == std::string::npos);

    WriteFile(ckpt / "config.json", R"({"hidden_size":2560,"rev":2})");
    const std::string after_config = BuildPagedSpillIdentityKey(base);
    assert(after_config != base_key);

    WriteFile(ckpt / "model-00001.safetensors", "weights-v2-longer");
    const std::string after_weights = BuildPagedSpillIdentityKey(base);
    assert(after_weights != after_config);

    // Restore original checkpoint content for remaining checks.
    WriteFile(ckpt / "config.json", R"({"hidden_size":2560})");
    WriteFile(ckpt / "model-00001.safetensors", "weights-v1");
  }
  const std::string restored_base = BuildPagedSpillIdentityKey(base);

  // 3. CRUCIBLE_PLE_BF16 path and file change alter the key.
  {
    const fs::path ple = tmp.path / "ple_bf16.safetensors";
    WriteFile(ple, "ple-v1");
    EnvList ple_env({"CRUCIBLE_PLE_BF16=" + ple.string()});
    auto with_ple = base;
    with_ple.environ_list = ple_env.data();
    const std::string key_ple_v1 = BuildPagedSpillIdentityKey(with_ple);
    assert(key_ple_v1 != restored_base);

    WriteFile(ple, "ple-v2-updated-size");
    const std::string key_ple_v2 = BuildPagedSpillIdentityKey(with_ple);
    assert(key_ple_v2 != key_ple_v1);
  }

  // 4. Every kNumerics switch in the registry (all have StateSwitchInIdentity == true) changes the key.
  {
    int numerics_checked = 0;
    for (const SwitchInfo& info : kSwitches) {
      if (info.kind != SwitchKind::kNumerics) continue;
      assert(StateSwitchInIdentity(info.name));
      EnvList sw_env({std::string(info.name) + "=1"});
      auto toggled = base;
      toggled.environ_list = sw_env.data();
      const std::string toggled_key = BuildPagedSpillIdentityKey(toggled);
      assert(toggled_key != restored_base);
      ++numerics_checked;
    }
    assert(numerics_checked >= 10);
  }

  // 5. CRUCIBLE_ABLATE file content changes the key.
  {
    const fs::path abl = tmp.path / "ablate.bin";
    WriteFile(abl, "ablate-direction-v1");
    EnvList abl_env({"CRUCIBLE_ABLATE=" + abl.string()});
    auto with_abl = base;
    with_abl.environ_list = abl_env.data();
    const std::string key_abl_v1 = BuildPagedSpillIdentityKey(with_abl);
    assert(key_abl_v1 != restored_base);

    WriteFile(abl, "ablate-direction-v2");
    const std::string key_abl_v2 = BuildPagedSpillIdentityKey(with_abl);
    assert(key_abl_v2 != key_abl_v1);
  }

  // 6. Neutral switches (StateSwitchInIdentity == false) keep the key unchanged.
  {
    EnvList neutral_env({"CRUCIBLE_WARMUP=0", "CRUCIBLE_PLE_FETCH=1", "CRUCIBLE_PROFILE=1"});
    auto neutral = base;
    neutral.environ_list = neutral_env.data();
    assert(BuildPagedSpillIdentityKey(neutral) == restored_base);
  }

  // 7. Every explicit runtime / model field changes the key.
  {
    auto changed = base;
    changed.arch = "qwen4_exp";
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.layers = 64;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.hidden = 3072;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.prefill_rows = 8192;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.native_fp8_bf16 = !base.native_fp8_bf16;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.numerics_exact = !base.numerics_exact;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.qsa_kv_layout = 1;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.qsa_pool_bf16 = !base.qsa_pool_bf16;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.gdn_state_bf16 = !base.gdn_state_bf16;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.rope_start = RopeMode::Yarn2;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.rope_forced = !base.rope_forced;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.moe_top_k = 4;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.moe_alpha_norm = !base.moe_alpha_norm;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.abl_request = !base.abl_request;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.lm_head_lora_sha256 = "deadbeef";
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.vision = !base.vision;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    changed = base;
    changed.qsa_union_long = true;
    assert(BuildPagedSpillIdentityKey(changed) != restored_base);

    // Under numerics_exact=true, qsa_union_long does not activate the long union reduction.
    auto exact_a = base;
    exact_a.numerics_exact = true;
    exact_a.qsa_union_long = false;
    auto exact_b = exact_a;
    exact_b.qsa_union_long = true;
    assert(BuildPagedSpillIdentityKey(exact_a) == BuildPagedSpillIdentityKey(exact_b));
  }

  std::puts("paged_spill_identity_test: ok");
  return 0;
}
