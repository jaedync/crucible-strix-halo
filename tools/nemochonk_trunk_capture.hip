// SPDX-License-Identifier: Apache-2.0
// Exact target only. No draft, logits, ablation, sampling or flashback between chunks.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#define NEMOCHONK_TRUNK_CAPTURE
#include "../engine/gfx1151/runtime_memory_policy.h"
#include "../engine/model/nemochonk/forward.h"
#include "nemochonk_trunk_common.h"
#include <deque>

namespace crucible::nemochonk::capture {
using namespace trunk;
struct Tap {
  CaptureTap spec;
  Buffer gram, validation;
  int train_rows = 0, validation_rows = 0;
  explicit Tap(const CaptureTap& s) : spec(s), gram(4 * s.in * s.in), validation(4 * s.in * kValidation) {}
  float* G() const { return reinterpret_cast<float*>(gram.Data()); }
  void Save(const fs::path& dir, int expected_train) const {
    Require(train_rows == expected_train && validation_rows == kValidation, "missing calibration or validation rows");
    int d = spec.in;
    std::vector<float> host(size_t(d) * d);
    Buffer::Fetch(host.data(), G(), 4 * host.size());
    double trace = 0;
    for (int j = 0; j < d; ++j) trace += host[j * (d + 1)];
    Require(std::isfinite(trace) && trace > 0, "invalid Gram matrix");
    WriteFile(dir / (spec.prefix + ".gram"), host.data(), 4 * host.size());
    host.resize(kValidation * d);
    Buffer::Fetch(host.data(), validation.Data(), 4 * host.size());
    WriteFile(dir / (spec.prefix + ".val"), host.data(), 4 * host.size());
    std::printf("%s rows=%d validation=%d trace=%.9g\n", spec.prefix.c_str(), train_rows, validation_rows, trace);
  }
};

struct Pass {
  Blas blas;
  std::deque<Tap> taps;
  size_t current = 0;
  bool validation = false;
};
static Pass* pass;
bool Complete() { return pass->current == pass->taps.size(); }
void Input(const float* x, int rows, int d) {
  auto& t = pass->taps.at(pass->current++);
  Require(d == t.spec.in && rows == kExactChunk, "wrong trunk tap geometry");
  if (pass->validation) {
    Buffer::Copy(t.validation.Data() + 4 * d * t.validation_rows, x, 4 * d * rows);
    t.validation_rows += rows;
  } else {
    // Default stream, column-major X^T[d,rows]. Do not normalize until encoding.
    const float one = 1, beta = t.train_rows ? 1 : 0;
    Check(rocblas_sgemm(pass->blas.handle, rocblas_operation_none, rocblas_operation_transpose,
                        d, d, rows, &one, x, d, x, d, &beta, t.G(), d));
    t.train_rows += rows;
  }
}

void Run(const char* checkpoint, const char* input, const fs::path& dir, bool pilot,
         int n_train_win = 16, int win_len = 4096, bool check_canonical = true) {
  Require(n_train_win > 0 && win_len > 0 && win_len % kExactChunk == 0, "invalid window geometry");
  const int expected_train = n_train_win * win_len;
  std::vector<int> tokens(size_t(expected_train) + kValidation);
  File file(input);
  Require(file.size == tokens.size() * 4, "bad window size");
  file.Read(0, tokens.data(), file.size);
  Sha256 digest;
  digest.Update(reinterpret_cast<const uint8_t*>(tokens.data()), file.size);
  const std::string hex = digest.HexDigest();
  if (check_canonical) Require(hex == kCalibration, "wrong window digest");
  fs::create_directories(dir);
  const auto ready = dir / "complete";
  Require(!fs::exists(ready), "capture already complete");
  Pass p;
  pass = &p;
  auto specs = CaptureSchedule();
  if (pilot) specs.resize(4);
  for (const auto& s : specs) p.taps.emplace_back(s);
  auto load = Clock::now();
  Network net(checkpoint, std::max(win_len, kExactChunk));
  net.Configure(1, false);
  net.Synchronize();
  std::printf("loaded seconds=%.3f taps=%zu train=%d sha256=%s\n", Seconds(load), p.taps.size(), expected_train, hex.c_str());
  auto start = Clock::now();
  const int total_win = n_train_win + 4;
  for (int w = 0, offset = 0; w < total_win; ++w) {
    p.validation = w >= n_train_win;
    int length = p.validation ? kExactChunk : win_len;
    net.Reset();
    for (int pos = 0; pos < length; pos += kExactChunk) {
      p.current = 0;
      net.Target({tokens.data() + offset + pos, kExactChunk}, pos, 0);
      Require(Complete(), "missing trunk input");
      net.Synchronize();
    }
    offset += length;
    std::printf("window=%d rows=%d seconds=%.3f rows/s=%.2f\n", w, offset, Seconds(start), offset / Seconds(start));
  }
  for (const auto& t : p.taps) t.Save(dir, expected_train);
  if (!check_canonical) {
    const std::string rows_s = std::to_string(expected_train);
    WriteFile(dir / "train_rows", rows_s.data(), rows_s.size());
  }
  const std::string marker = pilot ? (hex + ":pilot") : hex;
  WriteFile(ready, marker.data(), marker.size());
}
}  // namespace crucible::nemochonk::capture

int main(int argc, char** argv) try {
  using namespace crucible::nemochonk;
  bool pilot = argc == 5 && std::string_view(argv[4]) == "--pilot";
  bool custom = argc == 7 && std::string_view(argv[4]) == "--windows";
  Require(argc == 4 || pilot || custom,
          "usage: nemochonk_trunk_capture CHECKPOINT windows.i32 OUT [--pilot | --windows N LEN]");
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  Require(crucible::SetRuntimeMemoryDefaults() && setenv("CRUCIBLE_EXACT", "1", 1) == 0 &&
          unsetenv("CRUCIBLE_ABLATE") == 0 && unsetenv("CRUCIBLE_ABLATE_MODE") == 0 &&
          unsetenv("CRUCIBLE_NEMO_TRUNK") == 0 && crucible::NumericsExact(),
          "cannot select exact mode");
  trunk::MemoryLimit limit;
  if (custom) capture::Run(argv[1], argv[2], argv[3], false, std::stoi(argv[5]), std::stoi(argv[6]), false);
  else capture::Run(argv[1], argv[2], argv[3], pilot);
} catch (const std::exception& e) {
  std::fprintf(stderr, "capture: %s\n", e.what());
  return 1;
}
