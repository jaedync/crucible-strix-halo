// CPU unit test for BuildPagedSpillIdentityKey (engine/runtime/paged_spill_identity.h).
// Proves every state-affecting field, checkpoint content hash, StateEpoch, CRUCIBLE_PLE_BF16,
// CRUCIBLE_ABLATE file content, and StateSwitchInIdentity kNumerics switch changes the key,
// while neutral switches do not invalidate cached pages.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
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
  in.lora_sha256 = "";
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

    // CRU-M9: symlink, FIFO, oversized, and unreadable sidecars must never follow links, hang, or collide onto "".
    const fs::path abl_link = tmp.path / "ablate_link.bin";
    fs::create_symlink(abl, abl_link);
    EnvList link_env({"CRUCIBLE_ABLATE=" + abl_link.string()});
    auto with_link = base;
    with_link.environ_list = link_env.data();
    const std::string key_link = BuildPagedSpillIdentityKey(with_link);
    assert(key_link != key_abl_v2 && key_link != restored_base);
    // Also verify StateDiskSettings directly does not follow the symlink or emit empty ablate_sha256=.
    const auto link_settings = crucible::StateDiskSettings(link_env.data(), base.prefill_rows, base.vision);
    const std::string abl_sha = crucible::FileSha256(abl);
    bool saw_ablate_tag = false;
    for (const auto& s : link_settings) {
      if (s.rfind("ablate_sha256=", 0) == 0) {
        saw_ablate_tag = true;
        assert(s != "ablate_sha256=" && s != "ablate_sha256=" + abl_sha);
      }
    }
    assert(saw_ablate_tag);

    const fs::path abl_fifo = tmp.path / "ablate_pipe.bin";
    assert(::mkfifo(abl_fifo.c_str(), 0600) == 0);
    ::alarm(5);
    EnvList fifo_env({"CRUCIBLE_ABLATE=" + abl_fifo.string()});
    auto with_fifo = base;
    with_fifo.environ_list = fifo_env.data();
    const std::string key_fifo = BuildPagedSpillIdentityKey(with_fifo);
    ::alarm(0);
    assert(key_fifo != key_link && key_fifo != key_abl_v2 && key_fifo != restored_base);

    const fs::path big_bias = tmp.path / "oversized_bias.safetensors";
    WriteFile(big_bias, std::string((256u << 10) + 1u, 'R'));
    EnvList bias_env({"CRUCIBLE_ROUTER_BIAS=" + big_bias.string()});
    const auto bias_settings = crucible::StateDiskSettings(bias_env.data(), base.prefill_rows, base.vision);
    const std::string raw_big_sha = crucible::FileSha256(big_bias);
    bool saw_bias_tag = false;
    for (const auto& s : bias_settings) {
      if (s.rfind("router_bias_sha256=", 0) == 0) {
        saw_bias_tag = true;
        assert(s != "router_bias_sha256=" && s != "router_bias_sha256=" + raw_big_sha);
      }
    }
    assert(saw_bias_tag);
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
    changed.lora_sha256 = "deadbeef";
    const std::string key_lora_a = BuildPagedSpillIdentityKey(changed);
    assert(key_lora_a != restored_base);
    assert(key_lora_a.find("|lora_sha=deadbeef|") != std::string::npos);
    assert(restored_base.find("|lora_sha=|") != std::string::npos);

    auto changed_b = base;
    changed_b.lora_sha256 = "cafebabe";
    assert(BuildPagedSpillIdentityKey(changed_b) != key_lora_a);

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

  // 8. dlopen()ed shared library plugins resolve and hash their own .so rather than /proc/self/exe,
  //    and fail closed when the backing file is unreadable or not a regular file.
  {
    const fs::path from_file = fs::path(__FILE__).parent_path().parent_path();
    const fs::path repo_root = fs::exists(from_file / "engine/runtime/paged_spill_identity.h") ? from_file : fs::current_path();
    const fs::path header = fs::weakly_canonical(repo_root / "engine/runtime/paged_spill_identity.h");
    assert(fs::exists(header));

    auto compile_plugin = [&](const fs::path& src, const fs::path& out_so, const char* tag) {
      std::ostringstream code;
      code << "#include <cassert>\n"
           << "#include <cstdint>\n"
           << "#include <cstdlib>\n"
           << "#include <cstring>\n"
           << "#include <exception>\n"
           << "#include <string>\n"
           << "template <class T> int hipHostMalloc(T** out, size_t n) { *out = static_cast<T*>(std::malloc(n)); return *out ? 0 : 1; }\n"
           << "int hipHostFree(void* p) { std::free(p); return 0; }\n"
           << "constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;\n"
           << "int hipMemcpy(void* out, const void* in, size_t n, int) { std::memcpy(out, in, n); return 0; }\n"
           << "int hipStreamSynchronize(int) { return 0; }\n"
           << "#define HIP_OK(expr) assert((expr) == 0)\n"
           << "#define HIP_OK_CLEANUP(x) HIP_OK(x)\n"
           << "#include \"" << header.string() << "\"\n"
           << "static const char kPluginPayload[] = \"" << tag << "\";\n"
           << "extern \"C\" __attribute__((visibility(\"default\"))) int plugin_epoch(char* out, size_t cap) {\n"
           << "  try {\n"
           << "    if (kPluginPayload[0] == '\\0') return -2;\n"
           << "    const std::string ep = crucible::CurrentStateEpoch();\n"
           << "    if (ep.size() + 1 > cap) return -3;\n"
           << "    std::memcpy(out, ep.c_str(), ep.size() + 1);\n"
           << "    return static_cast<int>(ep.size());\n"
           << "  } catch (const std::exception&) {\n"
           << "    return -1;\n"
           << "  }\n"
           << "}\n"
           << "extern \"C\" __attribute__((visibility(\"default\"))) int plugin_identity_key(const char* ckpt_path, char* out, size_t cap) {\n"
           << "  try {\n"
           << "    crucible::PagedSpillIdentityInput in;\n"
           << "    in.arch = \"qwen4\";\n"
           << "    in.layers = 48;\n"
           << "    in.hidden = 2560;\n"
           << "    in.checkpoint = ckpt_path;\n"
           << "    in.prefill_rows = 4096;\n"
           << "    const std::string key = crucible::BuildPagedSpillIdentityKey(in);\n"
           << "    if (key.size() + 1 > cap) return -3;\n"
           << "    std::memcpy(out, key.c_str(), key.size() + 1);\n"
           << "    return static_cast<int>(key.size());\n"
           << "  } catch (const std::exception&) {\n"
           << "    return -1;\n"
           << "  }\n"
           << "}\n";
      WriteFile(src, code.str());

      std::vector<std::string> cmd;
      const char* env_cxx = std::getenv("CXX");
      if (env_cxx && *env_cxx) {
        std::istringstream iss(env_cxx);
        for (std::string tok; iss >> tok;) cmd.push_back(std::move(tok));
      }
      if (cmd.empty()) cmd.push_back("g++");
      cmd.insert(cmd.end(), {"-std=c++20", "-O1", "-fPIC", "-shared", "-fvisibility=hidden",
                             src.string(), "-o", out_so.string()});
      std::vector<char*> argv;
      argv.reserve(cmd.size() + 1);
      for (std::string& arg : cmd) argv.push_back(arg.data());
      argv.push_back(nullptr);

      pid_t pid = -1;
      const int spawn_rc = ::posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), ::environ);
      assert(spawn_rc == 0);
      int status = 0;
      while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
      assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    };

    const fs::path so_a = tmp.path / "libprobe_plugin_a.so";
    const fs::path so_b = tmp.path / "libprobe_plugin_b.so";
    compile_plugin(tmp.path / "plugin_a.cpp", so_a, "plugin-alpha-payload-v1");
    compile_plugin(tmp.path / "plugin_b.cpp", so_b, "plugin-beta-payload-v2-different-bytes");

    const std::string host_epoch = CurrentStateEpoch();
    assert(host_epoch == crucible::FileSha256("/proc/self/exe"));

    void* handle_a = ::dlopen(so_a.c_str(), RTLD_NOW | RTLD_LOCAL);
    assert(handle_a != nullptr);
    void* handle_b = ::dlopen(so_b.c_str(), RTLD_NOW | RTLD_LOCAL);
    assert(handle_b != nullptr);

    using EpochFn = int (*)(char*, size_t);
    using KeyFn = int (*)(const char*, char*, size_t);
    const auto epoch_fn_a = reinterpret_cast<EpochFn>(::dlsym(handle_a, "plugin_epoch"));
    const auto epoch_fn_b = reinterpret_cast<EpochFn>(::dlsym(handle_b, "plugin_epoch"));
    const auto key_fn_a = reinterpret_cast<KeyFn>(::dlsym(handle_a, "plugin_identity_key"));
    const auto key_fn_b = reinterpret_cast<KeyFn>(::dlsym(handle_b, "plugin_identity_key"));
    assert(epoch_fn_a && epoch_fn_b && key_fn_a && key_fn_b);

    char buf_a[512]{}, buf_b[512]{};
    const int len_a = epoch_fn_a(buf_a, sizeof(buf_a));
    const int len_b = epoch_fn_b(buf_b, sizeof(buf_b));
    assert(len_a == 64 && len_b == 64);
    const std::string epoch_a(buf_a, static_cast<size_t>(len_a));
    const std::string epoch_b(buf_b, static_cast<size_t>(len_b));

    assert(epoch_a == crucible::FileSha256(so_a));
    assert(epoch_b == crucible::FileSha256(so_b));
    assert(epoch_a != host_epoch);
    assert(epoch_b != host_epoch);
    assert(epoch_a != epoch_b);

    char key_buf_a[2048]{}, key_buf_b[2048]{};
    const int klen_a = key_fn_a(ckpt.c_str(), key_buf_a, sizeof(key_buf_a));
    const int klen_b = key_fn_b(ckpt.c_str(), key_buf_b, sizeof(key_buf_b));
    assert(klen_a > 0 && klen_b > 0);
    assert(std::string(key_buf_a, static_cast<size_t>(klen_a)) !=
           std::string(key_buf_b, static_cast<size_t>(klen_b)));

    // Fail closed if the backing shared library file disappears after dlopen.
    fs::remove(so_b);
    assert(epoch_fn_b(buf_b, sizeof(buf_b)) == -1);

    assert(::dlclose(handle_b) == 0);
    assert(::dlclose(handle_a) == 0);

    // Fail closed on missing path or directory override.
    bool threw_missing = false;
    try { (void)CurrentStateEpoch(tmp.path / "does_not_exist.so"); } catch (const std::runtime_error&) { threw_missing = true; }
    assert(threw_missing);

    bool threw_dir = false;
    try { (void)CurrentStateEpoch(tmp.path); } catch (const std::runtime_error&) { threw_dir = true; }
    assert(threw_dir);

    // FIFO (named pipe) must fail fast without blocking in StreamFileSha256 (O_NONBLOCK + S_ISREG).
    const fs::path fifo = tmp.path / "engine_pipe.so";
    assert(::mkfifo(fifo.c_str(), 0600) == 0);
    ::alarm(5);
    assert(crucible::StreamFileSha256(fifo).empty());
    bool threw_fifo = false;
    try { (void)CurrentStateEpoch(fifo); } catch (const std::runtime_error&) { threw_fifo = true; }
    assert(threw_fifo);
    ::alarm(0);
  }

  std::puts("paged_spill_identity_test: ok");
  return 0;
}
