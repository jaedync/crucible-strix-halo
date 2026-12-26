// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>

#include "../../engine/ffi/hy4flash_backend.h"

namespace hf = crucible::ffi::hy4flash;
namespace h = crucible::hy4flash;

static void Refused(std::vector<std::string> flags) {
  try {
    (void)hf::ParseFlags({"model", std::move(flags)});
    assert(false);
  } catch (const crucible::ffi::Failure& e) {
    assert(e.Status() == CRUCIBLE_E_INVALID_ARGUMENT || e.Status() == CRUCIBLE_E_CONFIG);
  }
}

static void Flags() {
  const auto o = hf::ParseFlags({"model", {"--ctx", "1048576", "--streams", "16", "--prefill", "0", "--batched",
      "--mtp", "draft.safetensors", "--engram-dir", "tables", "--kv-tier", "fp8", "--kv-pages-per-segment", "1024",
      "--short-streams", "3", "--short-ctx", "8192", "--vision", "1", "--fit", "off"}});
  assert(o.mtp == "draft.safetensors" && o.engram_dir == "tables" && o.vision);
  assert(o.session.slots == 16 && o.session.slot_contexts[12] == h::kMaxContext);
  assert(o.session.slot_contexts[13] == 8192 && o.session.kv_pages_per_segment == 1024);
  assert(o.load.prefill_rows == 4096 && o.load.mtp_window == 4096 && o.tier == h::Hy4KvTier::kFp8Latent);
  Refused({"--streams", "17"});
  Refused({"--kv-tier", "int2"});
  Refused({"--kv-pages-per-segment", "1025"});
  Refused({"--kv-pages-per-segment", "3"});
  Refused({"--mtp", "--vision"});
  Refused({"--mtp", "a", "--mtp", "b"});
  Refused({"--mtp", "override.safetensors", "--mtp-window", "0"});
  Refused({"--mtp-window", "0", "--mtp", "override.safetensors"});
  Refused({"--engram-dir", ""});
  Refused({"--ctx", "64", "--kv-pool-tokens", "65"});
  Refused({"--short-streams", "1"});
  Refused({"--bad-option"});
  setenv("CRUCIBLE_EXACT", "1", 1);
  assert(hf::ParseFlags({"model", {"--kv-tier", "q8"}}).tier == h::Hy4KvTier::kBf16);
  Refused({"--prefill-checkpoint-interval", "64"});
  setenv("CRUCIBLE_HEAD_SCREEN", "yes", 1);
  Refused({});
  setenv("CRUCIBLE_HEAD_SCREEN", "auto", 1);
  setenv("CRUCIBLE_EXACT", "yes", 1);
  Refused({});
  setenv("CRUCIBLE_EXACT", "0", 1);
}

static void Collect(const char* p, size_t n, void* user) {
  static_cast<std::vector<std::string>*>(user)->emplace_back(p, n);
}

static void Abi(const char* library, const char* model) {
  void* so = dlopen(library, RTLD_NOW | RTLD_LOCAL);
  if (!so) std::cerr << dlerror() << '\n';
  assert(so);
  const auto entry = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(so, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
  crucible_plugin_v1_t p{};
  assert(entry && entry(nullptr) == CRUCIBLE_E_INVALID_ARGUMENT && entry(&p) == CRUCIBLE_E_ABI);
  p.struct_size = sizeof p;
  assert(entry(&p) == CRUCIBLE_OK && p.abi_version == CRUCIBLE_PLUGIN_ABI_VERSION);
  assert(!std::strcmp(p.family_name, CRUCIBLE_PLUGIN_FAMILY_HY4FLASH) && p.c_abi_version() == CRUCIBLE_ABI_VERSION);
  crucible_engine_t* engine = nullptr;
  crucible_load_cfg_t load{sizeof load, model, 65536, 128, 0, 0};
  assert(p.engine_load(&load, &engine) == CRUCIBLE_OK);
  crucible_engine_info_t info{sizeof info};
  assert(p.engine_get_info(engine, &info) == 0 && info.layers == h::kLayers && info.vocab == h::kVocab);
  crucible_session_cfg_t cfg{sizeof cfg, 16, 0, 0};
  crucible_session_t* session = nullptr;
  assert(p.session_create(engine, &cfg, &session) == 0);
  crucible_session_info_t si{sizeof si};
  assert(p.session_get_info(session, &si) == 0 && si.slots == 16 && si.pass_rows == 128);
  assert(p.session_free(session) == 0 && p.engine_free(engine) == 0);
  std::vector<std::string> lines;
  const char* args[] = {"--streams", "16", "--ctx", "65536", "--mtp-window", "0"};
  crucible_serve_cfg_t start{sizeof start, model, args, std::size(args)};
  crucible_serve_t* serve = nullptr;
  int32_t status = -1;
  assert(p.serve_start(&start, Collect, &lines, &serve, &status) == CRUCIBLE_OK && status == 0);
  assert(lines.front().find(R"("family":"hy4flash")") != std::string::npos);
  for (auto command : {R"({"op":"ping"})", R"({"op":"shutdown"})"})
    assert(p.serve_command(serve, command, std::strlen(command)) == CRUCIBLE_OK);
  assert(lines.size() == 3 && p.serve_stop(serve, &status) == 0 && status == 0);
  setenv("CRUCIBLE_EXACT", "oops", 1);
  assert(p.serve_start(&start, Collect, &lines, &serve, &status) == CRUCIBLE_E_CONFIG && !serve);
  assert(dlclose(so) == 0);
}

int main(int argc, char** argv) {
  assert(argc == 3);
  setenv("CRUCIBLE_EXACT", "0", 1);
  Flags();
  Abi(argv[1], argv[2]);
  std::cout << "Hy4.1 flags and plugin v1 ABI passed\n";
}
