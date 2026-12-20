#include "../engine/serve/serve_settings.h"
#include <cassert>
#include <string>
#include <vector>
using namespace crucible;

static ServeSettings Settings(std::initializer_list<const char*> args) {
  std::vector<std::string_view> options;
  for (const char* value : args) options.emplace_back(value);
  return ParseServeSettings(options);
}

static void Rejected(std::initializer_list<const char*> args) {
  try { Settings(args); assert(false); }
  catch (const std::runtime_error&) {}
}

int main() {
  const auto defaults = Settings({});
  assert(defaults.ctx == 32768 && defaults.cache_mib == 2048 && defaults.prefill_rows == kServePrefillAuto);
  assert(Settings({"--conversation-cache-mib", "0"}).cache_mib == 0);
  const auto cached = Settings({"--conversation-cache-mib", "1024", "--prefill", "24", "--mtp-prefix", "8"});
  assert(cached.cache_mib == 1024 && cached.prefill_rows == 24 && cached.policy.mtp_prefix == 8);
  assert(Settings({"--conversation-cache-mib", "28672"}).cache_mib == 28672);
  assert(defaults.policy.spec == 7 && defaults.policy.draft_q == 0.3f);
  assert(defaults.policy.draft_head == "64k" && defaults.policy.mtp_prefix == kDefaultMtpPrefix);
  assert(defaults.policy.draft_adapt == -1 && !defaults.exact_retry);
  assert(Settings({"--conversation-cache-exact-retry", "1"}).exact_retry);
  assert(!Settings({"--conversation-cache-exact-retry", "0"}).exact_retry);
  assert(!defaults.session_replay && Settings({"--session-replay", "1"}).session_replay);
  assert(!Settings({"--session-replay", "0"}).session_replay);
  Rejected({"--session-replay", "2"});
  assert(defaults.host_reserve_mib == 8192);
  assert(Settings({"--conversation-cache-mib", "64", "--host-reserve-mib", "2048"}).host_reserve_mib == 2048);
  Rejected({"--conversation-cache-mib", "64", "--host-reserve-mib", "1023"});
  Rejected({"--conversation-cache-mib", "64", "--host-reserve-mib", "131073"});
  const auto serial = Settings({"--spec", "0", "--draft-q", "0", "--draft-head", "full", "--mtp-prefix", "0",
                               "--draft-adapt", "0", "--ctx", "32"});
  assert(serial.ctx == 32 && serial.policy.spec == 0 && serial.policy.draft_q == 0 && serial.draft_q_set);
  assert(serial.policy.draft_head == "full" && serial.policy.mtp_prefix == 0 && serial.policy.draft_adapt == 0);
  Rejected({"--dflash", "bad\npath"});
  const std::string longest(4096, 'x');
  assert(Settings({"--dflash", longest.c_str()}).dflash == longest);
  Rejected({"--dflash", (longest + "x").c_str()});
  // Adaptive DFlash2 trimming uses the calibrated default (0.15) unless --draft-q is explicitly passed.
  const auto df_default = Settings({"--dflash", "/tmp/dflash"});
  assert(df_default.dflash == "/tmp/dflash" && !df_default.draft_q_set &&
         df_default.policy.draft_q == kDFlashDefaultDraftQ);
  const auto df_opt_out = Settings({"--dflash", "/tmp/dflash", "--draft-q", "0"});
  assert(df_opt_out.draft_q_set && df_opt_out.policy.draft_q == 0.0);
  const auto df_opt_in = Settings({"--dflash", "/tmp/dflash", "--draft-q", "0.2"});
  assert(df_opt_in.draft_q_set && df_opt_in.policy.draft_q == 0.2);
  assert(!defaults.draft_q_set && defaults.policy.draft_q == 0.3f);
  const auto request = ParseServeRequest(R"({"ids":[1],"max_tokens":1})", 32);
  assert(request.spec == 7 && request.draft_q == 0.3f && request.draft_head == "64k" &&
         request.mtp_prefix == kDefaultMtpPrefix);
#ifdef QWEN4_MODEL_TARGET
  assert(request.draft_value == 1);
#else
  assert(request.draft_value == 0);
#endif
  const auto inherited = ParseServeRequest(R"({"ids":[1],"max_tokens":1})", 32, serial.policy);
  assert(inherited.spec == 0 && inherited.mtp_prefix == 0 && inherited.draft_head == "full" &&
         inherited.draft_value == 0);
  const auto override = ParseServeRequest(R"({"ids":[1],"max_tokens":1,"spec":2,"draft_head":"full","draft_q":0,"mtp_prefix":0,"draft_adapt":0})", 32);
  assert(override.spec == 2 && override.draft_head == "full" && override.draft_q == 0 && override.mtp_prefix == 0 &&
         override.draft_value == 0);
  const auto q_override = ParseServeRequest(R"({"ids":[1],"max_tokens":1,"draft_q":0.45})", 32);
  assert(q_override.draft_q == 0.45 && q_override.draft_value == 0);
  const auto val_keep = ParseServeRequest(R"({"ids":[1],"max_tokens":1,"draft_q":0.3,"draft_value":1})", 32);
  assert(val_keep.draft_q == 0.3 && val_keep.draft_value == 1);
  for (auto args : {std::initializer_list<const char*>{"--spec", "8"}, {"--ctx", "32junk"}, {"--spec", "-1"},
                    {"--draft-q", "nan"}, {"--draft-q", "1.1"}, {"--draft-head", "bad"}, {"--mtp-prefix", "262145"},
                    {"--mtp-prefix", "-1"}, {"--draft-adapt", "2"}, {"--draft-head", "full", "--draft-adapt", "1"},
                    {"--spec"}, {"--unknown", "0"}, {"--spec", "2", "--spec", "3"},
                    {"--conversation-cache-mib", "-1"}, {"--conversation-cache-mib", "131073"},
                    {"--prefill", "-2"}, {"--prefill", "4097"},
                    {"--conversation-cache-exact-retry", "-1"}, {"--conversation-cache-exact-retry", "2"},
                    {"--conversation-cache-exact-retry", "1.0"}, {"--conversation-cache-exact-retry"},
                    {"--conversation-cache-exact-retry", "0", "--conversation-cache-exact-retry", "1"}}) Rejected(args);
  for (const char* field : {"\"draft_q\":1.1", "\"draft_q\":-1", "\"draft_head\":\"bad\"", "\"mtp_prefix\":-1",
                           "\"mtp_prefix\":262145", "\"draft_adapt\":2", "\"draft_head\":\"full\",\"draft_adapt\":1"}) {
    try { ParseServeRequest(std::string("{\"ids\":[1],\"max_tokens\":1,") + field + "}", 32); assert(false); }
    catch (const std::runtime_error&) {}
  }
}
