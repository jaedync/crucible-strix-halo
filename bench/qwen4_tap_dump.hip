// Offline TorchSpec v2 TSV2 tap dumper for Qwen4-35B-A3B DFlash2.
//
//   qwen4_tap_dump CKPT SPOOL OUTDIR [--ctx N] [--window W] [--resume]
//                  [--max-store-gib G] [--sync-group K] [--segment-gib S] [--limit N]
//
// Reads a public DCT3 spool (DCT3PUB1, deduplicated via tools/spec_train/dedup.py), runs the
// Qwen4-35B-A3B target trunk, captures exact DFlash2 post-HC mixed attention inputs
// layer[li + 1].hca for kDFlashTargetLayers = {19, 23, 27, 31, 35} (5 * 2048 = 10240, BF16-rounded
// via DFlashCaptureMixedKernel) over the window-bounded span [max(0, first_sup - W), seq_len) with
// W = 2048 default, and streams crash-safe 4 GiB TSV2/TSI2 segments with grouped fdatasync().
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif
#define ENGINE_LIBRARY
#include "../engine/engine.hip"
#include "tap_dump_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ScopedDeviceFloats {
  float* ptr = nullptr;
  explicit ScopedDeviceFloats(size_t count) {
    if (count > 0) HIP_OK(hipMalloc(&ptr, count * sizeof(float)));
  }
  ~ScopedDeviceFloats() {
    if (ptr) HIP_OK_CLEANUP(hipFree(ptr));
  }
  ScopedDeviceFloats(const ScopedDeviceFloats&) = delete;
  ScopedDeviceFloats& operator=(const ScopedDeviceFloats&) = delete;
};

struct TapSinkGuard {
  Engine& eng;
  ~TapSinkGuard() { eng.ClearDFlashTapSink(); }
};

void PrintUsage() {
  std::fprintf(stderr,
               "usage: qwen4_tap_dump CKPT SPOOL OUTDIR [--ctx N] [--window W] [--resume] "
               "[--max-store-gib G] [--sync-group K] [--segment-gib S] [--limit N]\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (const char* bad = mtp_taint::DiagnosticSwitchInEnvironment()) {
    std::fprintf(stderr, "qwen4_tap_dump: %s is a diagnostic switch that writes files; unset it\n", bad);
    return 2;
  }
  crucible::tap_dump::TapDumpOptions opts;
  opts.window = static_cast<uint32_t>(crucible::qwen4::kDFlashWindow);
  std::string err;
  if (!crucible::tap_dump::ParseTapDumpArgs(argc, argv, &opts, /*allow_dsv41_flags=*/false, &err)) {
    std::fprintf(stderr, "qwen4_tap_dump: %s\n", err.c_str());
    PrintUsage();
    return 2;
  }
  crucible::tap_dump::InstallStopSignalHandlers();
  if (!SetRuntimeMemoryDefaults()) {
    std::fprintf(stderr, "qwen4_tap_dump: failed to set runtime memory defaults\n");
    return 1;
  }

  try {
    auto traces = crucible::spec_train::ReadDct3Spool(opts.spool_path);
    if (opts.limit > 0 && traces.size() > opts.limit) traces.resize(opts.limit);
    crucible::tap_dump::ValidateTracesForModel(traces, static_cast<uint32_t>(kVocab), opts.ctx);

    constexpr uint32_t kL = static_cast<uint32_t>(crucible::qwen4::kDFlashAuxCount);
    constexpr uint32_t kC = static_cast<uint32_t>(crucible::qwen4::kDFlashHidden);
    crucible::spec_train::TapSegmentWriter writer(opts.out_dir, crucible::tap_dump::BuildWriterOptions(opts));
    const crucible::tap_dump::ExpectedTapShape expected{kL, 1u, kC, opts.window};
    const size_t start_idx = crucible::tap_dump::PrepareResumeStartIndex(writer, traces, opts.resume, expected);
    if (start_idx == traces.size()) {
      std::fprintf(stderr, "qwen4_tap_dump: all %zu traces are already committed\n", traces.size());
      return 0;
    }

    Engine eng(opts.ckpt_dir, opts.ctx, kPrefillAuto);
    TapSinkGuard sink_guard{eng};
    const int step = eng.PrefillRows() > 0 ? eng.PrefillRows() : kMaxRows;
    ScopedDeviceFloats d_taps(static_cast<size_t>(step) * crucible::qwen4::kDFlashAuxWidth);
    std::vector<float> host_chunk(static_cast<size_t>(step) * crucible::qwen4::kDFlashAuxWidth);

    double prefill_s = 0.0;
    uint64_t total_tokens = 0;
    uint64_t captured_tokens = 0;
    std::vector<int> ids;
    std::vector<uint16_t> taps_lbhnc;

    for (size_t idx = start_idx; idx < traces.size(); ++idx) {
      if (const int sig = crucible::tap_dump::StopSignalRequested(); sig != 0) {
        writer.Flush();
        std::fprintf(stderr, "qwen4_tap_dump: signal %d received; committed %zu/%zu traces\n",
                     sig, writer.CommittedEntries().size(), traces.size());
        return 128 + sig;
      }

      const auto& trace = traces[idx];
      const uint32_t seq = trace.TokenCount();
      const uint32_t first_sup = trace.FirstSupervised();
      const uint32_t start = first_sup > opts.window ? (first_sup - opts.window) : 0u;
      const uint32_t N = seq - start;
      const auto raw_tokens = trace.Tokens();
      ids.resize(seq);
      for (uint32_t t = 0; t < seq; ++t) ids[t] = static_cast<int>(raw_tokens[t]);
      taps_lbhnc.resize(static_cast<size_t>(kL) * N * kC);

      eng.Reset();
      const double t0 = Now();
      float max_abs = 0.0f;
      for (uint32_t pos = 0; pos < seq; pos += static_cast<uint32_t>(step)) {
        const int R = static_cast<int>(std::min<uint32_t>(static_cast<uint32_t>(step), seq - pos));
        const uint32_t chunk_end = pos + static_cast<uint32_t>(R);
        const bool overlaps = chunk_end > start;
        const int skip = overlaps && pos < start ? static_cast<int>(start - pos) : 0;
        const int live = overlaps ? (R - skip) : 0;
        if (overlaps) eng.SetDFlashTapSink(d_taps.ptr, step, skip);
        else eng.ClearDFlashTapSink();

        if (eng.PrefillRows() > 0) eng.Prefill(ids.data() + pos, R, "", false);
        else eng.Forward(ids.data() + pos, R, 0, R);

        if (overlaps) {
          HIP_OK(hipDeviceSynchronize());
          const size_t copy_elems = static_cast<size_t>(live) * crucible::qwen4::kDFlashAuxWidth;
          HIP_OK(hipMemcpy(host_chunk.data(), d_taps.ptr, copy_elems * sizeof(float), hipMemcpyDeviceToHost));
          const uint32_t dst_row0 = (pos + static_cast<uint32_t>(skip)) - start;
          if (!crucible::tap_dump::PackInterleavedFloatChunkToLbhncBf16(
                  host_chunk.data(), static_cast<uint32_t>(live), kL, kC, N, dst_row0, taps_lbhnc.data(), &max_abs)) {
            eng.ClearDFlashTapSink();
            writer.Flush();
            std::fprintf(stderr, "qwen4_tap_dump: trace %zu produced non-finite tap\n", idx);
            return 3;
          }
        }
      }
      eng.ClearDFlashTapSink();
      prefill_s += Now() - t0;
      total_tokens += seq;
      captured_tokens += N;

      const crucible::spec_train::Tsv2Geometry geom{kL, 1u, 1u, N, kC};
      try {
        writer.Append(trace, taps_lbhnc, geom, opts.window);
      } catch (const crucible::spec_train::StoreBudgetExceededError&) {
        std::fprintf(stderr, "qwen4_tap_dump: store budget reached before trace %zu; committed %zu/%zu traces\n",
                     idx, writer.CommittedEntries().size(), traces.size());
        return 0;
      }
      std::fprintf(stderr, "trace %zu/%zu: seq=%u window_N=%u start=%u max|tap|=%.2f\n",
                   idx + 1, traces.size(), seq, N, start, max_abs);
    }

    writer.Close();
    const auto st = writer.Stats();
    std::fprintf(stderr,
                 "qwen4_tap_dump: done committed=%zu tokens=%llu captured=%llu prefill=%.1fs (%.0f tok/s) "
                 "fdatasyncs=%llu bytes=%.2f GiB\n",
                 writer.CommittedEntries().size(), static_cast<unsigned long long>(total_tokens),
                 static_cast<unsigned long long>(captured_tokens), prefill_s,
                 static_cast<double>(total_tokens) / std::max(prefill_s, 1e-9),
                 static_cast<unsigned long long>(st.fdatasync_calls),
                 static_cast<double>(st.committed_segment_bytes) / static_cast<double>(uint64_t{1} << 30));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "qwen4_tap_dump: %s\n", e.what());
    return 1;
  }
}
