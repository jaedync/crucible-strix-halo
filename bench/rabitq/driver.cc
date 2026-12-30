// SPDX-License-Identifier: Apache-2.0
// A resident, fixed-length, single-slot C ABI decode. The driver is the
// only binary that can collect calibration data or force a dense audit.
#include "../../engine/ffi/crucible_c_api.h"
#include "../../engine/exl3/rabitq_policy.h"
#include "audit.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>

namespace crucible::rabitq::bench {
Mode mode = Mode::Idle;
static std::ofstream rows;
static int captures = 0;
static std::vector<int> coarse, refined;
static int failures = 0;
int uncertified = 0, baseline_calls = 0;
void Capture(const uint8_t* digest, int width, const float* input) {
  if (captures++ == 0) {
    rows.write(reinterpret_cast<const char*>(digest), 32);
    rows.write(reinterpret_cast<const char*>(&width), 4);
  }
  rows.write(reinterpret_cast<const char*>(input), sizeof(float) * width);
  if (!rows) throw std::runtime_error("calibration write failed");
}
void Observe(const Packet& pkt) {
  coarse.push_back(pkt.stage0);
  refined.push_back(pkt.stage2);
  failures += pkt.bad != 0;
}

static void Require(int rc) {
  if (rc == CRUCIBLE_OK) return;
  char message[512]{};
  crucible_last_error(message, sizeof(message));
  throw std::runtime_error(message);
}
struct Result {
  std::vector<int> ids;
  bool done = false, error = false;
  static void OnEvent(const crucible_event_t* event, void* data) {
    auto& out = *static_cast<Result*>(data);
    if (event->kind == CRUCIBLE_EVENT_TOKEN) out.ids.push_back(event->token);
    if (event->kind == CRUCIBLE_EVENT_DONE) out.done = true;
    if (event->kind == CRUCIBLE_EVENT_ERROR) {
      out.error = true;
      std::cerr << (event->message ? event->message : "request failed") << '\n';
    }
  }
};

struct Run {
  crucible_session_t* session;
  bool nano;
  uint64_t serial = 0;
  int steps;
  std::vector<std::vector<int>> prompts{};
  std::string power{}, clock{};

  static double Meter(const std::string& path) {
    double v;
    if (!(std::ifstream(path) >> v)) throw std::runtime_error("missing telemetry: " + path);
    return v;
  }
  std::vector<int> Decode(int which, const std::string& preset, Mode arm, int count, int pair) {
    mode = arm;
    const auto& prompt = prompts.at(which % prompts.size());
    const uint64_t id = ++serial;
    crucible_open_req_t req{};
    req.struct_size = sizeof(req);
    req.ids = prompt.data();
    req.n_ids = prompt.size();
    req.max_tokens = count + 1;
    req.stop_mode = CRUCIBLE_STOP_LIST;
    req.top_p = req.repetition_penalty = 1;
    req.seed = 371 + which;
    if (preset != "greedy") {
      req.temperature = nano ? 1 : .6;
      req.min_p = nano ? .005 : 0;
      req.top_k = nano ? 0 : 20;
      req.top_p = nano ? 1 : .95;
    }
    if (preset == "nucleus") { req.temperature = 1; req.min_p = 0; req.top_k = 0; req.top_p = .95; }
    if (preset == "penalty") { req.repetition_penalty = 1.1; req.presence_penalty = .1; req.frequency_penalty = .05; }
    Result result;
    result.ids.reserve(count + 1);
    Require(crucible_session_open(session, id, &req, Result::OnEvent, &result));
    for (int i = 0; result.ids.empty() && !result.error && i <= int(prompt.size()); ++i)
      Require(crucible_session_prefill(session, id, nullptr, 0, 0, Result::OnEvent, &result));
    if (result.ids.size() != 1 || result.error) throw std::runtime_error("prefill failed");
    coarse.clear(); refined.clear(); failures = uncertified = baseline_calls = 0;
    double watts = 0, mhz = 0;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < count; ++i) {
      Require(crucible_session_step(session, &id, 1, Result::OnEvent, &result));
      if (result.error || result.ids.size() != size_t(i + 2)) throw std::runtime_error("decode failed");
      if (pair && !(i % 8)) { watts += Meter(power) / 1e6; mhz += Meter(clock) / 1e6; }
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    if (!result.done || result.error) throw std::runtime_error("incomplete request");
    Require(crucible_session_close(session, id));
    if ((arm == Mode::Screen || arm == Mode::Audit) && coarse.size() != size_t(count))
      throw std::runtime_error("incomplete screen coverage: " + std::to_string(coarse.size()));
    if (arm == Mode::Baseline && baseline_calls != count) throw std::runtime_error("v1 was inactive");
    if (pair) {
      const int samples = (count + 7) / 8;
      std::printf("preset=%s pair=%d arm=%s tokens=%d seconds=%.6f tps=%.4f W=%.2f MHz=%.1f calls=%d s0=%d s2=%d bad=%d uncertified=%d\n",
                  preset.c_str(), pair, arm == Mode::Baseline ? "v1" : "v2", count, seconds, count / seconds,
                  watts / samples, mhz / samples, arm == Mode::Baseline ? baseline_calls : int(coarse.size()), Median(coarse), Median(refined), failures, uncertified);
      std::fflush(stdout);
    }
    return result.ids;
  }
  void Measure(int pairs) {
    for (const std::string preset : {"sampled", "greedy"}) {
      Decode(0, preset, Mode::Baseline, 8, 0);
      Decode(0, preset, Mode::Screen, 8, 0);
      const auto reference = Decode(0, preset, Mode::Full, steps, 0);
      for (int pair = 1; pair <= pairs; ++pair) {
        const auto a = Decode(0, preset, Mode::Baseline, steps, pair);
        const auto b = Decode(0, preset, Mode::Screen, steps, pair);
        if (b != reference) throw std::runtime_error("v2 differs from dense decode");
        if (a != reference) throw std::runtime_error("v1 differs from dense decode");
      }
    }
  }
  void Audit() {
    for (const std::string preset : {"sampled", "penalty", "nucleus"}) {
      const int n = preset == "sampled" ? steps : std::min(steps, 16);
      for (int j = 0; j < int(prompts.size()); ++j) {
        auto reference = Decode(j, preset, Mode::Audit, n, 0);
        auto trial = Decode(j, preset, Mode::Screen, n, 0);
        if (reference != trial) throw std::runtime_error(preset + " differs from dense decode");
        std::printf("audit=%s prompt=%d steps=%d s0=%d s2=%d bad=%d uncertified=%d\n", preset.c_str(), j, n,
                    Median(coarse), Median(refined), failures, uncertified);
        std::fflush(stdout);
      }
    }
    Report();
  }
};

static int Main(int argc, char** argv) {
  if (argc < 6) throw std::invalid_argument("checkpoint collect|audit|measure PCA-or-rows steps prompt-file [pairs power clock]");
  const std::string action = argv[2];
  const bool collect = action == "collect";
  mode = collect ? Mode::Calibrate : Mode::Idle;
  const std::string option = std::string("v2:") + argv[3];
  if (setenv("CRUCIBLE_HEAD_SCREEN", option.c_str(), 1)) throw std::runtime_error("setenv");
  crucible_load_cfg_t cfg{sizeof(cfg), argv[1], 4096, -1, -1, 0};
  crucible_engine_t* engine = nullptr;
  Require(crucible_engine_load(&cfg, &engine));
  crucible_engine_info_t info{};
  info.struct_size = sizeof(info);
  Require(crucible_engine_get_info(engine, &info));
  if (info.is_fake) throw std::runtime_error("real weights required");
  crucible_session_cfg_t sc{sizeof(sc), 1, 0, 0};
  crucible_session_t* session = nullptr;
  Require(crucible_session_create(engine, &sc, &session));
  Run run{.session = session, .nano = info.vocab == 262144, .steps = std::stoi(argv[4])};
  std::ifstream source(argv[5]);
  for (std::string line; std::getline(source, line);) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream stream(line);
    std::vector<int> prompt;
    for (int i; stream >> i;) prompt.push_back(i);
    if (!prompt.empty()) run.prompts.push_back(prompt);
  }
  if (run.prompts.empty() || run.steps < 1 || run.steps > 2048) throw std::invalid_argument("invalid prompt or step count");
  if (collect) {
    rows.open(argv[3], std::ios::binary);
    for (int i = 0; i < int(run.prompts.size()); ++i) run.Decode(i, "sampled", Mode::Calibrate, run.steps, 0);
    rows.close();
    std::printf("calibration rows=%d\n", captures);
    if (!rows || captures != int(run.prompts.size()) * run.steps) throw std::runtime_error("incomplete calibration");
  } else if (action == "audit") run.Audit();
  else if (action == "measure" && argc == 9 && std::stoi(argv[6]) >= 5) {
    run.power = argv[7]; run.clock = argv[8];
    run.Measure(std::stoi(argv[6]));
  } else throw std::invalid_argument("invalid benchmark arguments");
  Require(crucible_session_free(session));
  Require(crucible_engine_free(engine));
  return 0;
}
}  // namespace crucible::rabitq::bench

int main(int argc, char** argv) {
  try { return crucible::rabitq::bench::Main(argc, argv); }
  catch (const std::exception& error) { std::fprintf(stderr, "RaBitQ: %s\n", error.what()); return 1; }
}
