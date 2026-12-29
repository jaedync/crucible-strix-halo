// Shared host CLI, preemption signal, resume verification, and LBHNC BF16 packing helpers
// for bench/qwen4_tap_dump.hip and bench/dsv41_tap_dump.hip. Pure host C++20 (zero HIP).
#pragma once

#include "../engine/runtime/tap_segment_writer.h"
#include "mtp_taint.h"

#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::tap_dump {

struct TapDumpOptions {
  std::string ckpt_dir;
  std::string spool_path;
  std::string out_dir;
  int ctx = 32768;
  uint32_t window = 2048;
  int prefill_rows = 1024;
  size_t sync_group = 8;
  double max_store_gib = 320.0;
  double segment_gib = 4.0;
  size_t limit = 0;  // 0 = all traces
  bool resume = false;
  bool exact = false;
  bool no_skip = false;
};

inline std::string BaseFileName(const std::string& path) {
  const size_t pos = path.find_last_of('/');
  return pos == std::string::npos ? path : path.substr(pos + 1);
}

inline volatile std::sig_atomic_t& StopSignalState() noexcept {
  static volatile std::sig_atomic_t sig = 0;
  return sig;
}

inline void HandleStopSignal(int signum) noexcept {
  if (StopSignalState() == 0) StopSignalState() = signum;
}

inline void InstallStopSignalHandlers() noexcept {
  StopSignalState() = 0;
  struct sigaction sa {};
  sa.sa_handler = &HandleStopSignal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGTERM, &sa, nullptr);
  ::sigaction(SIGINT, &sa, nullptr);
}

inline int StopSignalRequested() noexcept {
  return static_cast<int>(StopSignalState());
}

inline bool ParsePositiveInt(const char* s, int* out) {
  if (!s || *s == '\0' || !out) return false;
  errno = 0;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (errno == ERANGE || !end || *end != '\0' || v <= 0 || v > std::numeric_limits<int>::max()) return false;
  *out = static_cast<int>(v);
  return true;
}

inline bool ParseNonNegativeDouble(const char* s, double* out) {
  if (!s || *s == '\0' || !out) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (errno == ERANGE || !end || *end != '\0' || !std::isfinite(v) || v < 0.0) return false;
  *out = v;
  return true;
}

inline bool ParseTapDumpArgs(int argc, char** argv, TapDumpOptions* opts, bool allow_dsv41_flags,
                             std::string* err_out) {
  if (argc < 4) {
    *err_out = "need CKPT SPOOL OUTDIR";
    return false;
  }
  opts->ckpt_dir = argv[1];
  opts->spool_path = argv[2];
  opts->out_dir = argv[3];
  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        *err_out = std::string("missing value for ") + flag;
        return nullptr;
      }
      return argv[++i];
    };
    if (arg == "--resume") {
      opts->resume = true;
    } else if (arg == "--exact" && allow_dsv41_flags) {
      opts->exact = true;
    } else if (arg == "--no-skip" && allow_dsv41_flags) {
      opts->no_skip = true;
    } else if (arg == "--ctx") {
      const char* v = need_val("--ctx");
      if (!v || !ParsePositiveInt(v, &opts->ctx)) {
        if (err_out->empty()) *err_out = "--ctx must be a positive integer";
        return false;
      }
    } else if (arg == "--window") {
      const char* v = need_val("--window");
      int w = 0;
      if (!v || !ParsePositiveInt(v, &w)) {
        if (err_out->empty()) *err_out = "--window must be a positive integer";
        return false;
      }
      opts->window = static_cast<uint32_t>(w);
    } else if (arg == "--sync-group") {
      const char* v = need_val("--sync-group");
      int g = 0;
      if (!v || !ParsePositiveInt(v, &g)) {
        if (err_out->empty()) *err_out = "--sync-group must be a positive integer";
        return false;
      }
      opts->sync_group = static_cast<size_t>(g);
    } else if (arg == "--limit") {
      const char* v = need_val("--limit");
      int lim = 0;
      if (!v || !ParsePositiveInt(v, &lim)) {
        if (err_out->empty()) *err_out = "--limit must be a positive integer";
        return false;
      }
      opts->limit = static_cast<size_t>(lim);
    } else if (arg == "--prefill-rows" && allow_dsv41_flags) {
      const char* v = need_val("--prefill-rows");
      if (!v || !ParsePositiveInt(v, &opts->prefill_rows)) {
        if (err_out->empty()) *err_out = "--prefill-rows must be a positive integer";
        return false;
      }
    } else if (arg == "--max-store-gib") {
      const char* v = need_val("--max-store-gib");
      if (!v || !ParseNonNegativeDouble(v, &opts->max_store_gib)) {
        if (err_out->empty()) *err_out = "--max-store-gib must be a non-negative number";
        return false;
      }
    } else if (arg == "--segment-gib") {
      const char* v = need_val("--segment-gib");
      if (!v || !ParseNonNegativeDouble(v, &opts->segment_gib) || opts->segment_gib <= 0.0 ||
          opts->segment_gib > 4.0) {
        if (err_out->empty()) *err_out = "--segment-gib must be in (0, 4]";
        return false;
      }
    } else {
      *err_out = "unknown option " + arg;
      return false;
    }
  }
  if (opts->window == 0 || opts->window > spec_train::kMaxTokens) {
    *err_out = "--window out of TSV2 range";
    return false;
  }
  return true;
}

inline spec_train::TapSegmentWriterOptions BuildWriterOptions(const TapDumpOptions& opts) {
  spec_train::TapSegmentWriterOptions w;
  constexpr double kGiB = static_cast<double>(uint64_t{1} << 30);
  const double seg_bytes_d = opts.segment_gib * kGiB;
  const uint64_t seg_bytes = (seg_bytes_d >= static_cast<double>(spec_train::kDefaultSegmentCapBytes))
                                 ? spec_train::kDefaultSegmentCapBytes
                                 : std::max<uint64_t>(spec_train::kMinTsv2RecordBytes,
                                                      static_cast<uint64_t>(seg_bytes_d));
  w.max_segment_bytes = seg_bytes;
  if (opts.max_store_gib > 0.0) {
    const double cap_d = opts.max_store_gib * kGiB;
    w.max_store_bytes = (cap_d >= static_cast<double>(std::numeric_limits<uint64_t>::max()))
                            ? std::numeric_limits<uint64_t>::max()
                            : static_cast<uint64_t>(cap_d);
  }
  w.sync_group_records = opts.sync_group;
  return w;
}

inline void ValidateTracesForModel(std::span<const spec_train::Dct3Trace> traces, uint32_t model_vocab, int ctx) {
  if (traces.empty()) throw std::invalid_argument("input DCT3 spool has zero traces");
  for (size_t i = 0; i < traces.size(); ++i) {
    const auto& t = traces[i];
    if (!t.is_public) throw std::invalid_argument("refuse non-public trace at index " + std::to_string(i));
    if (t.vocab_size != model_vocab) {
      throw std::invalid_argument("trace " + std::to_string(i) + " vocab_size " + std::to_string(t.vocab_size) +
                                  " differs from model vocab " + std::to_string(model_vocab));
    }
    const uint32_t n = t.TokenCount();
    if (n < 2 || n > static_cast<uint32_t>(ctx)) {
      throw std::invalid_argument("trace " + std::to_string(i) + " length " + std::to_string(n) +
                                  " outside 2.." + std::to_string(ctx));
    }
    if (!t.HasTargets()) {
      throw std::invalid_argument("trace " + std::to_string(i) + " has no supervised target after the seed");
    }
  }
}

struct ExpectedTapShape {
  uint32_t layers = 0;
  uint32_t streams = 1;
  uint32_t channels = 0;
  uint32_t window = 0;
};

// Recovers uncommitted tail bytes and validates committed prefix (trace, window, L, H, C) on --resume.
inline size_t PrepareResumeStartIndex(spec_train::TapSegmentWriter& writer,
                                      std::span<const spec_train::Dct3Trace> traces, bool resume,
                                      const ExpectedTapShape& expected) {
  writer.Recover();
  const auto& committed = writer.CommittedEntries();
  if (committed.empty()) return 0;
  if (!resume) {
    throw std::runtime_error("output store already has " + std::to_string(committed.size()) +
                             " committed records; pass --resume to continue or use an empty folder");
  }
  if (committed.size() > traces.size()) {
    throw std::runtime_error("output store has more committed records (" + std::to_string(committed.size()) +
                             ") than input spool (" + std::to_string(traces.size()) + ")");
  }
  for (size_t i = 0; i < committed.size(); ++i) {
    spec_train::Tsv2RecordMeta meta{};
    const spec_train::Dct3Trace existing = spec_train::ReadTsv2TraceOnly(writer.Folder(), committed[i], &meta);
    if (!(existing == traces[i])) {
      throw std::runtime_error("resume mismatch at record " + std::to_string(i) +
                               ": input spool differs from committed store");
    }
    if (meta.window != expected.window || meta.layers != expected.layers || meta.batch != 1u ||
        meta.streams != expected.streams || meta.channels != expected.channels) {
      throw std::runtime_error("resume metadata mismatch at record " + std::to_string(i) +
                               ": committed (window=" + std::to_string(meta.window) +
                               ", L=" + std::to_string(meta.layers) + ", H=" + std::to_string(meta.streams) +
                               ", C=" + std::to_string(meta.channels) + ") differs from current run");
    }
  }
  return committed.size();
}

// Transposes interleaved [rows, L, C] FP32 taps into row-major [L, 1, 1, total_N, C] LE BF16 bits
// at token offset dst_row0. Returns false on any non-finite element.
inline bool PackInterleavedFloatChunkToLbhncBf16(const float* src, uint32_t rows, uint32_t L, uint32_t C,
                                                 uint32_t total_N, uint32_t dst_row0, uint16_t* dst_lbhnc,
                                                 float* max_abs_out = nullptr) {
  if (dst_row0 > total_N || rows > total_N - dst_row0) {
    throw std::out_of_range("PackInterleavedFloatChunkToLbhncBf16: row slice exceeds total_N");
  }
  float max_abs = max_abs_out ? *max_abs_out : 0.0f;
  const size_t row_stride = static_cast<size_t>(L) * static_cast<size_t>(C);
  for (uint32_t r = 0; r < rows; ++r) {
    const float* row_ptr = src + static_cast<size_t>(r) * row_stride;
    const size_t dst_n = static_cast<size_t>(dst_row0) + r;
    for (uint32_t l = 0; l < L; ++l) {
      const float* layer_src = row_ptr + static_cast<size_t>(l) * C;
      uint16_t* layer_dst = dst_lbhnc + (static_cast<size_t>(l) * total_N + dst_n) * C;
      for (uint32_t c = 0; c < C; ++c) {
        const float v = layer_src[c];
        if (!std::isfinite(v)) return false;
        const float a = std::fabs(v);
        if (a > max_abs) max_abs = a;
        layer_dst[c] = spec_train::FloatToBf16Rne(v);
      }
    }
  }
  if (max_abs_out) *max_abs_out = max_abs;
  return true;
}

}  // namespace crucible::tap_dump
