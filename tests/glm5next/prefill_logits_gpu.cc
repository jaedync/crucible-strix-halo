// Writes every last-row logit after a cold prefill and after some decode steps, for a list of prompt lengths.
// Link it to the kernels of two builds and compare the two files of one prefill grid byte for byte.
// The files of two grids can differ at long prompts: 2,048 and 4,096 rows differ at 16,384 tokens.
//
// Usage: prefill_logits CKPT IDS_FILE OUT ROWS[,ROWS...] LENGTH[,LENGTH...] [steps=4]
// IDS_FILE holds decimal token IDs with any separator.
#include "../../engine/ffi/crucible_c_api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
void Check(int32_t status, const char* what) {
  if (status == CRUCIBLE_OK) return;
  char text[2048];
  crucible_last_error(text, sizeof(text));
  std::fprintf(stderr, "%s: %d %s\n", what, status, text);
  std::exit(1);
}
std::vector<int32_t> Numbers(const std::string& text) {
  std::vector<int32_t> out;
  for (const char* p = text.c_str(); *p;) {
    char* end = nullptr;
    const long value = std::strtol(p, &end, 10);
    if (end == p) {
      ++p;
      continue;
    }
    out.push_back(int32_t(value));
    p = end;
  }
  return out;
}
struct Progress {
  int token = -1;
  bool failed = false;
};
void OnEvent(const crucible_event_t* event, void* user) {
  auto& progress = *static_cast<Progress*>(user);
  if (event->kind == CRUCIBLE_EVENT_TOKEN) progress.token = event->token;
  if (event->kind != CRUCIBLE_EVENT_ERROR) return;
  progress.failed = true;
  std::fprintf(stderr, "request error: %s\n", event->message ? event->message : "");
}
uint64_t Hash(const std::vector<float>& row) {
  uint64_t h = 14695981039346656037ull;
  for (const float v : row) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    h = (h ^ bits) * 1099511628211ull;
  }
  return h;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: prefill_logits CKPT IDS_FILE OUT ROWS[,ROWS...] LENGTH[,LENGTH...] [steps]\n");
    return 2;
  }
  std::ifstream file(argv[2]);
  const auto ids = Numbers({std::istreambuf_iterator<char>(file), {}});
  const auto grids = Numbers(argv[4]), lengths = Numbers(argv[5]);
  const int steps = argc > 6 ? std::atoi(argv[6]) : 4;
  uint64_t request = 0;
  for (const int32_t grid : grids) {
    std::ofstream out(std::string(argv[3]) + "." + std::to_string(grid), std::ios::binary);
    const crucible_load_cfg_t load{sizeof(load), argv[1], 32768, grid, -1, 0};
    crucible_engine_t* engine = nullptr;
    Check(crucible_engine_load(&load, &engine), "load");
    crucible_engine_info_t info{};
    info.struct_size = sizeof(info);
    Check(crucible_engine_get_info(engine, &info), "info");
    const crucible_session_cfg_t shape{sizeof(shape), 1, 0, 0};
    crucible_session_t* session = nullptr;
    Check(crucible_session_create(engine, &shape, &session), "session");
    std::vector<float> row(size_t(info.vocab));
    const auto keep = [&](int length, int step, int token) {
      Check(crucible_engine_copy_logits(engine, 0, 1, row.data(), row.size()), "logits");
      out.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * sizeof(float)));
      std::printf("rows=%d length=%d step=%d token=%d hash=%016llx\n", grid, length, step, token,
                  static_cast<unsigned long long>(Hash(row)));
      std::fflush(stdout);
    };
    for (const int32_t length : lengths) {
      if (size_t(length) > ids.size()) return std::fprintf(stderr, "the ID file is too short\n"), 1;
      crucible_open_req_t open{};
      open.struct_size = sizeof(open);
      open.ids = ids.data();
      open.n_ids = size_t(length);
      open.max_tokens = steps + 2;
      open.stop_mode = CRUCIBLE_STOP_LIST;
      open.top_p = open.repetition_penalty = 1;
      Progress progress;
      ++request;
      Check(crucible_session_open(session, request, &open, OnEvent, &progress), "open");
      while (progress.token < 0 && !progress.failed)
        Check(crucible_session_prefill(session, request, nullptr, 0, 0, OnEvent, &progress), "prefill");
      if (progress.failed) return 1;
      keep(length, 0, progress.token);
      for (int step = 1; step <= steps; ++step) {
        Check(crucible_session_step(session, &request, 1, OnEvent, &progress), "step");
        if (progress.failed) return 1;
        keep(length, step, progress.token);
      }
      Check(crucible_session_close(session, request), "close");
    }
    Check(crucible_session_free(session), "free session");
    Check(crucible_engine_free(engine), "free engine");
  }
  return 0;
}
