// GPU regression with synthetic requests. Build against the Flash-Next plugin:
// c++ -std=c++20 tests/flashnext/loop_spec_test.cpp -Lbuild/lib -lcrucible_flashnext -o loop_spec_test
// LD_LIBRARY_PATH=build/lib:$LD_LIBRARY_PATH ./loop_spec_test CHECKPOINT ADAPTER 0  (repeat with 0.25)
#include "../../engine/exl3/safetensors.h"
#include "../../engine/ffi/crucible_plugin_v1.h"

#include <array>
#include <set>

namespace {
constexpr int kRequests = 8;
constexpr int kTokens = 3;  // One prompt prediction leaves room for exactly one draft per request.

struct Result {
  std::array<std::vector<int>, kRequests> tokens;
  std::multiset<std::string> rows;
  int drafts = 0;

  static void Record(const char* line, size_t size, void* data) {
    auto& result = *static_cast<Result*>(data);
    st::Scanner in(std::string_view(line, size));
    std::string event;
    int request = 0, token = -1, proposed = 0;
    in.Expect('{');
    while (!in.Peek('}')) {
      const auto key = in.Str();
      in.Expect(':');
      if (key == "event") event = in.Str();
      else if (key == "request_id") request = int(in.Uint());
      else if (key == "id") token = int(in.Uint());
      else if (key == "draft_proposed") proposed = int(in.Uint());
      else in.Skip();
      in.Separator('}');
    }
    if (event == "error") { std::fprintf(stderr, "%s\n", line); std::exit(2); }
    if (event == "token") result.tokens.at(request - 1).push_back(token);
    if (event == "done") result.drafts += proposed;
  }
};

void Check(const crucible_plugin_v1_t& api, int rc) {
  if (rc == CRUCIBLE_OK) return;
  char message[512];
  api.last_error(message, sizeof message);
  std::fprintf(stderr, "engine error %d: %s\n", rc, message);
  std::exit(2);
}

Result Run(const crucible_plugin_v1_t& api, crucible_serve_t* server, Result& result, std::ifstream& log, int spec) {
  result = {};
  auto send = [&](const std::string& line) { Check(api, api.serve_command(server, line.data(), line.size())); };
  for (int i = 0; i < kRequests; ++i) {
    const auto id = std::to_string(i + 1);
    send(R"({"op":"open","request_id":)" + id + R"(,"request":{"ids":[)" + std::to_string(17 + i) +
         ",43,79," + std::to_string(31 + i) + R"(],"loop_passes":2,"draft_adapt":0,"stop_ids":[],"cache_control":"bypass",)"
         R"("temperature":1,"top_k":20,"top_p":0.95,"max_tokens":)" + std::to_string(kTokens) +
         R"(,"seed":)" + std::to_string(10000 + i) + R"(,"spec":)" + std::to_string(spec) + "}}");
    send(R"({"op":"prefill","request_id":)" + id + "}");
  }
  for (int step = 1; step < kTokens; ++step) {
    std::string ids;
    for (int i = 0; i < kRequests; ++i)
      if (result.tokens[i].size() < kTokens) ids += (ids.empty() ? "" : ",") + std::to_string(i + 1);
    if (!ids.empty()) send(R"({"op":"verify_step","request_ids":[)" + ids + "]}");
  }
  // CheckRows records the input and full FP32 logit hash only for accepted prefixes. Order differs after rejection.
  log.clear();
  for (std::string line; std::getline(log, line);)
    if (line.starts_with("row ")) result.rows.insert(line);
  for (const auto& tokens : result.tokens) if (tokens.size() != kTokens) std::exit(2);
  if (result.rows.size() != kRequests * (kTokens - 1) || result.drafts != (spec ? kRequests : 0)) {
    std::fprintf(stderr, "unexpected rows=%zu drafts=%d\n", result.rows.size(), result.drafts);
    std::exit(2);
  }
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const std::string adapter = std::string(argv[2]) + ",mode=request,passes=2,banks=8,omega=" + argv[3];
  FILE* file = std::tmpfile();
  if (!file) return 2;
  const auto path = "/proc/self/fd/" + std::to_string(fileno(file));
  std::ifstream log(path);
  if (!log || setenv("CRUCIBLE_LOOP_ADAPTER", adapter.c_str(), 1) || setenv("CRUCIBLE_PACKED_ROWS", "16", 1) ||
      setenv("CRUCIBLE_INTERLEAVE_CHECK", path.c_str(), 1) || setenv("CRUCIBLE_EXACT", "1", 1) ||
      setenv("CRUCIBLE_PLE_HOST", "1", 1)) return 2;
  crucible_plugin_v1_t api{};
  api.struct_size = sizeof api;
  if (crucible_plugin_v1(&api) != CRUCIBLE_OK || std::string_view(api.family_name) != "flashnext") return 2;
  const char* args[] = {"--streams", "8", "--ctx", "512", "--conversation-cache-mib", "0", "--fit", "off"};
  const crucible_serve_cfg_t cfg{sizeof cfg, argv[1], args, std::size(args)};
  crucible_serve_t* server = nullptr;
  Result events;
  Check(api, api.serve_start(&cfg, Result::Record, &events, &server, nullptr));
  const Result ar = Run(api, server, events, log, 0);
  const Result packed = Run(api, server, events, log, 7);
  Check(api, api.serve_stop(server, nullptr));
  if (std::fclose(file)) return 2;
  std::printf("T=2 omega=%s spec=0/7: %zu logit rows %s, token IDs %s\n", argv[3], ar.rows.size(),
              ar.rows == packed.rows ? "equal" : "different", ar.tokens == packed.tokens ? "equal" : "different");
  return ar.rows != packed.rows || ar.tokens != packed.tokens;
}
