#include "../engine/serve/batched_serve_settings.h"
#include <array>
#include <cassert>
#include <vector>
#include <random>

static void GeneratedSettings() {
  std::mt19937 rng(9223);
  for (int trial = 0; trial < 2048; ++trial) {
    const int rows = int(rng() % (crucible::kServeMaxPrefillRows + 2)) - 1;
    const int reserve = 1024 + int(rng() % (crucible::kServeMaxCacheMib - 1023));
    const auto r = std::to_string(rows), m = std::to_string(reserve);
    const std::string_view args[] = {"--host-reserve-mib", m, "--prefill", r, "--streams", "1"};
    const auto batch = crucible::ParseBatchedServeSettings(args);
    const auto serial = crucible::ParseServeSettings(std::span(args).first(4));
    assert(batch.prefill_rows == rows && serial.prefill_rows == rows);
    assert(batch.host_reserve_mib == reserve && serial.host_reserve_mib == reserve);
    const auto bad = r + (trial % 2 ? "e0" : ".0");
    const std::string_view malformed[] = {"--prefill", bad, "--streams", "1"};
    try {
      crucible::ParseBatchedServeSettings(malformed);
      assert(false);
    } catch (const std::runtime_error&) {}
    try {
      crucible::ParseServeSettings(std::span(malformed).first(2));
      assert(false);
    } catch (const std::runtime_error&) {}
  }
}

int main() {
  GeneratedSettings();
  using namespace crucible;
  const auto parse=[](std::initializer_list<std::string_view> args) {
    const std::vector<std::string_view> values(args); return ParseBatchedServeSettings(values);
  };
  const auto pd_args = std::vector<std::string_view>{
      "--streams", "2", "--pd-native", "recv", "--pd-key-file", "key", "--pd-bind", "127.0.0.1,127.0.0.2",
      "--pd-peer", "127.0.0.3,127.0.0.4", "--pd-port", "35880", "--pd-identity",
      "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef"};
  const auto pd = ParseBatchedServeSettings(pd_args).pd;
  assert(pd.role == "recv" && !pd.mtp && pd.max_rows == 23552 && pd.port == 35880);
  assert(!pd.sampled);
  auto sampled = pd_args;
  sampled.push_back("--pd-sampled");
  assert(ParseBatchedServeSettings(sampled).pd.sampled);
  auto extended = pd_args;
  extended.insert(extended.end(), {"--pd-mtp", "--pd-max-rows", "4096"});
  const auto mtp = ParseBatchedServeSettings(extended).pd;
  assert(mtp.mtp && mtp.max_rows == 4096);
  const auto reject_pd = [](std::vector<std::string_view> args) {
    try {
      ParseBatchedServeSettings(args);
      assert(false);
    } catch (const std::invalid_argument&) {}
  };
  sampled[3] = "send";
  reject_pd(sampled);
  reject_pd({"--streams", "2", "--pd-mtp"});
  extended.push_back("--pd-mtp");
  reject_pd(extended);
  for (auto bad : {"0", "262145", "8192bad", "-1", ""}) {
    auto args = pd_args;
    args.insert(args.end(), {"--pd-max-rows", bad});
    reject_pd(args);
  }
  for (size_t i : {3, 5, 7, 9, 11, 13}) {
    auto args = pd_args;
    args[i] = "";
    reject_pd(args);
  }
  for (const char* option : {"--host", "--port", "--api-key-file"}) {
    bool rejected=false;
    try { parse({option, "value"}); }
    catch (const std::invalid_argument& error) {
      rejected=true;
      assert(std::string(error.what()) == std::string(option) +
             " is an option of python -m server, not of the engine. Run the server from the install folder.");
    }
    assert(rejected);
  }
  // --admission-reserve-mib: unset keeps the default, in range is taken, out of range is refused.
  assert(parse({"--streams","2"}).admission_reserve_mib==0);
  assert(parse({"--streams","2","--admission-reserve-mib","4096"}).admission_reserve_mib==4096);
  assert(parse({"--streams","2","--admission-reserve-mib","1024"}).admission_reserve_mib==1024);
  for (const char* bad : {"0", "1023", "1048577"}) {
    bool rejected=false;
    try { parse({"--streams","2","--admission-reserve-mib", bad}); }
    catch (const std::invalid_argument& error) { rejected=std::string(error.what())=="admission-reserve-mib must be an integer in [1024,1048576]"; }
    assert(rejected);
  }
  assert(parse({"--streams","2"}).prefill_rows==kServePrefillAuto);
  assert(parse({"--streams","8","--prefill","4096"}).prefill_rows==4096);
  assert(parse({"--streams","12","--prefill","4096"}).streams==12);
  assert(parse({"--streams","16","--prefill","4096"}).streams==16);
  assert(parse({"--streams","1","--prefill","1024"}).prefill_rows==1024);
  assert(parse({"--streams","1","--prefill","0"}).prefill_rows==0);
  assert(parse({"--streams","1","--prefill","-1"}).prefill_rows==kServePrefillAuto);
  assert(parse({"--streams","2"}).cache_mib==0);
  assert(parse({"--streams","2","--short-streams","1","--short-ctx","8192"}).cache_mib==2048);
  assert(parse({"--streams","2","--short-streams","1","--short-ctx","8192","--conversation-cache-mib","0"}).cache_mib==0);
  assert(parse({"--streams","2","--conversation-cache-mib","4096"}).cache_mib==4096);
  const auto classed=parse({"--streams","8","--ctx","131072","--short-streams","5","--short-ctx","32768"});
  assert(classed.short_streams==5 && classed.short_ctx==32768);
  assert(parse({"--streams","8"}).short_streams==0 && parse({"--streams","8"}).short_ctx==0);
  assert(!parse({"--streams","8"}).session_replay);
  assert(parse({"--streams","8","--conversation-cache-mib","64","--session-replay","1"}).session_replay);
  // The cache limit is the host's memory; startup admission checks the real fit (after ple-offload).
  assert(parse({"--streams","4","--conversation-cache-mib","28672"}).cache_mib==28672);
  assert(parse({"--streams","4","--conversation-cache-mib","131072"}).cache_mib==131072);
  assert(parse({"--streams","8"}).slot_resume && !parse({"--streams","8","--slot-resume","0"}).slot_resume);
  assert(parse({"--streams","8"}).slot_checkpoints && !parse({"--streams","8","--slot-checkpoints","0"}).slot_checkpoints);
  // The free host memory that each cache save keeps (BatchConversationCache::Admit): 8 GiB unless set.
  assert(parse({"--streams","4"}).host_reserve_mib==8192);
  assert(parse({"--streams","4","--conversation-cache-mib","64","--host-reserve-mib","4096"}).host_reserve_mib==4096);
  for (const auto value:{"1023","131073","-1"}) {
    bool rejected=false;
    try {parse({"--streams","4","--conversation-cache-mib","64","--host-reserve-mib",value});}catch(const std::exception&){rejected=true;}
    assert(rejected);
  }
  assert(parse({"--streams","4","--dflash","/model"}).dflash == "/model");
  assert(parse({"--streams","4"}).dflash.empty());
  for (auto path : {"", "bad\npath"}) {
    bool rejected = false;
    try { parse({"--streams","4","--dflash",path}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  // serve --draft-blocks FILE replaces the embedded draft head; the path is absolute, empty means the default.
  assert(parse({"--streams","4"}).draft_blocks.empty());
  assert(parse({"--streams","4","--draft-blocks","/x/heads/a.txt"}).draft_blocks=="/x/heads/a.txt");
  for (const char* bad : {"","heads/a.txt","/x/a\nb"}) {
    bool threw=false;
    try { parse({"--streams","4","--draft-blocks",bad}); } catch (const std::exception&) { threw=true; }
    assert(threw);
  }
  // the server's default MTP window sizes the slot MTP caches (draft_warmup.h MtpSlotRows); 4096 unless set.
  assert(parse({"--streams","4"}).mtp_window==kDefaultMtpPrefix);
  assert(parse({"--streams","4","--mtp-window","0"}).mtp_window==0);
  assert(parse({"--streams","4","--mtp-window","262144"}).mtp_window==262144);
  for (const char* bad : {"-1","262145","x"}) {
    bool threw=false;
    try { parse({"--streams","4","--mtp-window",bad}); } catch (const std::exception&) { threw=true; }
    assert(threw);
  }
  // Memory stage 2: the start-time fit is on unless --fit off; any other word is refused.
  assert(parse({"--streams","4"}).fit && parse({"--streams","4","--fit","auto"}).fit);
  assert(!parse({"--streams","4","--fit","off"}).fit);
  for (const char* bad : {"on","0","","OFF"}) {
    bool threw=false;
    try { parse({"--streams","4","--fit",bad}); }
    catch (const std::invalid_argument& error) { threw=std::string(error.what())=="fit must be auto or off"; }
    assert(threw);
  }
  const auto kv = parse({"--streams", "1", "--kv-min-segments", "4", "--kv-idle-shrink-seconds", "0.25"});
  assert(kv.kv_min_segments == 4 && kv.kv_idle_shrink_seconds == 0.25 && kv.kv_cold_max_idle_seconds == 0.0);
  assert(kv.prefill_checkpoint_interval == 0);
  assert(parse({"--streams", "1", "--prefill-checkpoint-interval", "0"}).prefill_checkpoint_interval == 0);
  assert(parse({"--streams", "1", "--prefill-checkpoint-interval", "4096"}).prefill_checkpoint_interval == 4096);
  for (const char* bad : {"-64", "1", "63", "65", "100", "1048640"}) {
    bool threw = false;
    try { parse({"--streams", "1", "--prefill-checkpoint-interval", bad}); } catch (const std::exception&) { threw = true; }
    assert(threw);
  }
  {
    // Non-paged short-streams config rejects positive --prefill-checkpoint-interval.
    bool threw = false;
    try { parse({"--streams", "2", "--short-streams", "1", "--short-ctx", "8192", "--prefill-checkpoint-interval", "4096"}); }
    catch (const std::exception&) { threw = true; }
    assert(threw);
  }
  {
    // CRUCIBLE_EXACT=1 rejects positive --prefill-checkpoint-interval, allows 0.
    setenv("CRUCIBLE_EXACT", "1", 1);
    assert(parse({"--streams", "1", "--prefill-checkpoint-interval", "0"}).prefill_checkpoint_interval == 0);
    bool threw = false;
    try { parse({"--streams", "1", "--prefill-checkpoint-interval", "4096"}); }
    catch (const std::exception&) { threw = true; }
    unsetenv("CRUCIBLE_EXACT");
    assert(threw);
  }
  {
    // Serial ParseServeSettings allows 0 and rejects positive --prefill-checkpoint-interval.
    const std::string_view ok_serial[] = {"--prefill-checkpoint-interval", "0"};
    assert(ParseServeSettings(ok_serial).prefill_checkpoint_interval == 0);
    const std::string_view bad_serial[] = {"--prefill-checkpoint-interval", "4096"};
    bool threw = false;
    try { ParseServeSettings(bad_serial); } catch (const std::exception&) { threw = true; }
    assert(threw);
  }
  assert(parse({"--streams", "1", "--kv-cold-max-idle-seconds", "600"}).kv_cold_max_idle_seconds == 600.0);
  for (const char* bad : {"-1", "nan", "inf", "1.0x"}) {
    bool threw = false;
    try { parse({"--streams", "1", "--kv-idle-shrink-seconds", bad}); } catch (const std::exception&) { threw = true; }
    assert(threw);
    threw = false;
    try { parse({"--streams", "1", "--kv-cold-max-idle-seconds", bad}); } catch (const std::exception&) { threw = true; }
    assert(threw);
  }
  // The age limit needs idle contraction, in either flag order. A limit of 0 is off, so it needs nothing.
  for (const auto& pair : {std::array{"--kv-idle-shrink-seconds", "0", "--kv-cold-max-idle-seconds", "600"},
                           std::array{"--kv-cold-max-idle-seconds", "600", "--kv-idle-shrink-seconds", "0"}}) {
    bool threw = false;
    try { parse({"--streams", "1", pair[0], pair[1], pair[2], pair[3]}); }
    catch (const std::invalid_argument& error) { threw = std::string(error.what()).starts_with("--kv-cold-max-idle-seconds needs"); }
    assert(threw);
  }
  assert(parse({"--streams", "1", "--kv-idle-shrink-seconds", "0", "--kv-cold-max-idle-seconds", "0"}).kv_idle_shrink_seconds == 0.0);
  // Cache probation (batch_conversation_cache.h): on unless turned off.
  assert(parse({"--streams","4"}).cache_probation && !parse({"--streams","4","--cache-probation","0"}).cache_probation);
  assert(parse({"--streams","4"}).cache_idle_minutes==0 &&
         parse({"--streams","4","--cache-idle-minutes","0"}).cache_idle_minutes==0 &&
         parse({"--streams","4","--cache-idle-minutes","5"}).cache_idle_minutes==5);
  for (const char* bad : {"-1","10081","x"}) {
    bool threw=false;
    try { parse({"--streams","4","--cache-idle-minutes",bad}); } catch (const std::exception&) { threw=true; }
    assert(threw);
  }
  // The disk tier (state_disk.h): off unless --state-dir names an absolute directory; it needs session replay.
  assert(parse({"--streams","4"}).state_dir.empty());
  const auto disk=parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1",
                         "--state-dir","/home/u/.cache/crucible/states","--state-disk-gib","200"});
  assert(parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
                "--state-disk-write-gib-per-day","UnLiMiTeD","--state-disk-max-temp-c","75"}).state_write_gib_per_day==-1);
  assert(disk.state_disk_max_temp_c==0);
  assert(parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
                "--state-disk-max-temp-c","75"}).state_disk_max_temp_c==75);
  assert(disk.state_dir=="/home/u/.cache/crucible/states" && disk.state_disk_gib==200 && disk.state_write_gib_per_day==300);
  assert(parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
                "--state-disk-write-gib-per-day","0"}).state_write_gib_per_day==0);
  assert(parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x"}).state_disk_gib==64);
  // Fix 2 of an earlier change: the same-second GPU test delays each state write (default 0: no wait).
  assert(parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x"}).state_write_delay_ms==0);
  assert(parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
                "--state-disk-write-delay-ms","3000"}).state_write_delay_ms==3000);
  // The branch ladder: off by default (the default path
  // equals the earlier one); 1 turns it on.
  assert(!parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x"}).state_disk_ladder);
  assert(parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
                "--state-disk-ladder","1"}).state_disk_ladder);
  assert(!parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
                 "--state-disk-ladder","0"}).state_disk_ladder);
  // The fork point (Part B): off by default.
  assert(!parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x"}).state_disk_fork);
  assert(parse({"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
                "--state-disk-fork","1"}).state_disk_fork);
  for (const auto& args:std::vector<std::vector<std::string_view>>{
      {"--streams","4","--state-dir","/x"},
      {"--streams","4","--state-disk-max-temp-c","75"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
       "--state-disk-max-temp-c","-1"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
       "--state-disk-write-gib-per-day","unlimited!"},
      {"--streams","4","--conversation-cache-mib","64","--state-dir","/x"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","x"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir",""},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x\n"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x","--state-disk-gib","0"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x","--state-disk-gib","65537"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-disk-gib","10"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-disk-write-gib-per-day","10"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-disk-write-delay-ms","10"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-disk-ladder","1"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-disk-fork","1"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
       "--state-disk-fork","2"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
       "--state-disk-ladder","2"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
       "--state-disk-write-delay-ms","60001"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
       "--state-disk-write-delay-ms","-1"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
       "--state-disk-write-gib-per-day","-1"},
      {"--streams","4","--conversation-cache-mib","64","--session-replay","1","--state-dir","/x",
       "--state-disk-write-gib-per-day","65537"}}) {
    bool rejected=false;try {ParseBatchedServeSettings(args);}catch(const std::exception&){rejected=true;}assert(rejected);
  }
  for (const auto value:{"-2","4097","1_0","1x"}) {
    bool rejected=false;try {parse({"--streams","1","--prefill",value});}catch(const std::exception&){rejected=true;}
    assert(rejected);
  }
  for (const auto& args:std::vector<std::vector<std::string_view>>{{"--streams","0"},{"--streams","17"},{"--streams","1","--prefill"},{"--streams","1","--prefill","0","--prefill","1024"},{"--streams","1","--conversation-cache-mib","-1"},{"--streams","1","--conversation-cache-mib","131073"},{"--streams","1","--conversation-cache-mib","0","--conversation-cache-mib","0"},
      {"--streams","2","--short-streams","2","--short-ctx","64"},{"--streams","2","--short-streams","1"},
      {"--streams","2","--short-streams","1","--short-ctx","32768"},{"--streams","2","--short-ctx","64"},
      {"--streams","2","--short-streams","-1","--short-ctx","64"},{"--streams","2","--short-streams","1","--short-ctx","0"},
      {"--streams","2","--short-streams","1","--short-ctx","8192","--conversation-cache-mib","0","--session-replay","1"},{"--streams","2","--conversation-cache-mib","64","--session-replay","2"}}) {
    bool rejected=false;try {ParseBatchedServeSettings(args);}catch(const std::exception&){rejected=true;}assert(rejected);
  }
}
