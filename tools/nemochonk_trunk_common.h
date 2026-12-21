// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../engine/model/nemochonk/trunk_pack.h"
#include <rocblas/rocblas.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>

namespace crucible::nemochonk::trunk {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
inline constexpr int kTrain = 16 * 4096, kValidation = 4 * 256;
inline double Seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// Unique input taps in exact forward order: two inputs per sublayer (144 total).
// GDP layers share one attention.input tap across wq, wk, wv, and wo_gate.
struct CaptureTap {
  std::string prefix;
  int in;
};
inline std::vector<CaptureTap> CaptureSchedule() {
  std::vector<CaptureTap> result;
  for (size_t i = 0; i < kPattern.size(); ++i) {
    char kind = kPattern[i];
    auto base = "layers." + std::to_string(kind == 'E' ? i - 1 : i) + ".";
    if (kind == 'M') {
      result.push_back({base + "attention.input", kWidth});
      result.push_back({base + "attention.wo", 1536});
    } else if (kind == '*') {
      result.push_back({base + "attention.qkv", kWidth});
      result.push_back({base + "attention.wo", 4096});
    } else {
      const bool shared = kind == 'E';
      base += shared ? "shared_experts." : "ffn.ffn.";
      int width = shared ? kInner : kDenseWidth;
      result.push_back({base + "w1", kWidth});
      result.push_back({base + "w2", width});
    }
  }
  return result;
}

inline void Check(rocblas_status rc) {
  if (rc != rocblas_status_success) throw std::runtime_error(rocblas_status_to_string(rc));
}
struct Blas {
  rocblas_handle handle{};
  Blas() { Check(rocblas_create_handle(&handle)); }
  ~Blas() { rocblas_destroy_handle(handle); }
};

// System use includes all GPU allocations on UMA. Do not add process RSS to it.
class MemoryLimit {
  std::jthread monitor_{[](std::stop_token stop) {
    long peak = 0;
    do {
      std::ifstream f("/proc/meminfo");
      long total = 0, available = 0, value;
      std::string key, unit;
      while (f >> key >> value >> unit) {
        if (key == "MemTotal:") total = value;
        if (key == "MemAvailable:") { available = value; break; }
      }
      peak = std::max(peak, total - available);
      if (!available || !total || peak > (100L << 20)) {
        std::fprintf(stderr, "system memory limit: %ld KiB\n", peak);
        std::_Exit(1);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } while (!stop.stop_requested());
    std::printf("peak_system_GiB=%.3f\n", peak / 1048576.);
  }};
};

inline void WriteFile(const fs::path& path, const void* data, size_t bytes) {
  fs::path tmp = path;
  tmp += ".tmp";
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.write(static_cast<const char*>(data), bytes);
  out.flush();
  out.close();
  fs::rename(tmp, path);
}
}  // namespace crucible::nemochonk::trunk
