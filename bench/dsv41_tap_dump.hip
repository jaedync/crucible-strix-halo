// Offline TorchSpec v2 TSV2 tap dumper for DeepSeek-V4.1-Flash DSpark.
//
//   dsv41_tap_dump CKPT SPOOL OUTDIR [--ctx N] [--window W] [--resume]
//                  [--max-store-gib G] [--sync-group K] [--segment-gib S]
//                  [--prefill-rows R] [--exact] [--no-skip] [--limit N]
//
// Reads a public DCT3 spool (DCT3PUB1, deduplicated via tools/spec_train/dedup.py), runs the
// DeepSeek-V4.1-Flash 40-layer trunk without loading MTP weights, captures exact DSpark 4-stream
// mean taps h.mean(dim=2) at kDeepseekV41FlashDsparkTargets = {37, 38, 39} (3 * 5120 = 15360,
// BF16-rounded via Dsv41CaptureStreamMeanKernel) over [max(0, first_sup - W), seq_len) with
// W = 128 default and prefill layer-skip disabled from max(0, first_sup - W) onward, and streams
// crash-safe 4 GiB TSV2/TSI2 segments with grouped fdatasync().
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../engine/gfx1151/runtime_memory_policy.h"
#include "../engine/model/deepseekv41/gpu_model.h"
#include "../engine/model/deepseekv41/gpu_weights.h"
#include "tap_dump_common.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef DSV41_TAP_DUMP_LINK_VISION
namespace crucible::deepseekv41 {
void LaunchDsv41ScatterImageEmbedsTu(const int*, const float*, int, int, int, bool, float*, hipStream_t) {
  throw std::logic_error("dsv41_tap_dump: vision overrides are not supported in text tap dumper");
}
}  // namespace crucible::deepseekv41
#endif

namespace {

struct ScopedHipStream {
  hipStream_t handle = nullptr;
  ScopedHipStream() { HIP_OK(hipStreamCreate(&handle)); }
  ~ScopedHipStream() {
    if (handle) HIP_OK_CLEANUP(hipStreamDestroy(handle));
  }
  ScopedHipStream(const ScopedHipStream&) = delete;
  ScopedHipStream& operator=(const ScopedHipStream&) = delete;
};

double WallSeconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void PrintUsage() {
  std::fprintf(stderr,
               "usage: dsv41_tap_dump CKPT SPOOL OUTDIR [--ctx N] [--window W] [--resume] "
               "[--max-store-gib G] [--sync-group K] [--segment-gib S] [--prefill-rows R] "
               "[--exact] [--no-skip] [--limit N]\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (const char* bad = mtp_taint::DiagnosticSwitchInEnvironment()) {
    std::fprintf(stderr, "dsv41_tap_dump: %s is a diagnostic switch that writes files; unset it\n", bad);
    return 2;
  }
  crucible::tap_dump::TapDumpOptions opts;
  opts.window = static_cast<uint32_t>(crucible::deepseekv41::kDeepseekV41Flash.sliding_window);
  opts.prefill_rows = 1024;
  std::string err;
  if (!crucible::tap_dump::ParseTapDumpArgs(argc, argv, &opts, /*allow_dsv41_flags=*/true, &err)) {
    std::fprintf(stderr, "dsv41_tap_dump: %s\n", err.c_str());
    PrintUsage();
    return 2;
  }
  crucible::tap_dump::InstallStopSignalHandlers();
  if (!crucible::SetRuntimeMemoryDefaults() || !crucible::DisableFragmentAllocator()) {
    std::fprintf(stderr, "dsv41_tap_dump: failed to set runtime memory defaults\n");
    return 1;
  }

  try {
    using namespace crucible::deepseekv41;

    auto traces = crucible::spec_train::ReadDct3Spool(opts.spool_path);
    if (opts.limit > 0 && traces.size() > opts.limit) traces.resize(opts.limit);

    // Validate config, traces, and resume state before loading GPU weights.
    const DeepseekV41Config cfg_pre = LoadDeepseekV41Config(opts.ckpt_dir);
    if (cfg_pre.dspark_target_layer_ids.empty()) {
      throw std::invalid_argument("dsv41_tap_dump: checkpoint defines zero dspark_target_layer_ids");
    }
    crucible::tap_dump::ValidateTracesForModel(traces, static_cast<uint32_t>(cfg_pre.geom.vocab_size), opts.ctx);

    crucible::spec_train::TapSegmentWriter writer(opts.out_dir, crucible::tap_dump::BuildWriterOptions(opts));
    const crucible::tap_dump::ExpectedTapShape expected{
        static_cast<uint32_t>(cfg_pre.dspark_target_layer_ids.size()),
        1u,
        static_cast<uint32_t>(cfg_pre.geom.hidden_size),
        opts.window,
    };
    const size_t start_idx = crucible::tap_dump::PrepareResumeStartIndex(writer, traces, opts.resume, expected);
    if (start_idx == traces.size()) {
      std::fprintf(stderr, "dsv41_tap_dump: all %zu traces are already committed\n", traces.size());
      return 0;
    }

    const Dsv41DeviceWeights weights = LoadDeepseekV41GpuWeights(opts.ckpt_dir, /*include_mtp=*/false);
    const DeepseekV41Config& cfg = weights.cfg;
    const DeepseekV41Geometry& g = cfg.geom;
    const uint32_t kL = static_cast<uint32_t>(cfg.dspark_target_layer_ids.size());
    const uint32_t kC = static_cast<uint32_t>(g.hidden_size);

    const int prefill_rows = std::min(opts.prefill_rows, opts.ctx);
    DeepseekV41GpuModel model(&weights, prefill_rows, opts.ctx, /*simulate_act_quant=*/true);
    Dsv41DeviceState state = model.CreateState(opts.ctx, /*include_mtp=*/false);
    ScopedHipStream stream;

    const int tap_chunk = std::max(1, std::min(prefill_rows, model.Workspace().dspark_tap_max_rows));
    std::vector<float> host_chunk(static_cast<size_t>(tap_chunk) * kL * kC);
    std::vector<int> ids;
    std::vector<int> chunk_ids;
    std::vector<uint16_t> taps_lbhnc;

    double prefill_s = 0.0;
    uint64_t total_tokens = 0;
    uint64_t captured_tokens = 0;

    for (size_t idx = start_idx; idx < traces.size(); ++idx) {
      if (const int sig = crucible::tap_dump::StopSignalRequested(); sig != 0) {
        writer.Flush();
        std::fprintf(stderr, "dsv41_tap_dump: signal %d received; committed %zu/%zu traces\n",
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

      state.Reset(stream.handle);
      const double t0 = WallSeconds();

      // Phase 1: prefill [0, start) before the capture window. Use decoder layer-skip only for tokens
      // well ahead of start so the 128-token decoder sliding window is fully warm at position `start`.
      const int prefix_prompt_tokens =
          (!opts.exact && !opts.no_skip && start > static_cast<uint32_t>(Dsv41PrefillPlan::kTail))
              ? static_cast<int>(start)
              : 0;
      for (uint32_t pos = 0; pos < start; pos += static_cast<uint32_t>(prefill_rows)) {
        const uint32_t R = std::min<uint32_t>(static_cast<uint32_t>(prefill_rows), start - pos);
        chunk_ids.assign(ids.begin() + static_cast<ptrdiff_t>(pos),
                         ids.begin() + static_cast<ptrdiff_t>(pos + R));
        model.Forward(chunk_ids, state, /*full_logits=*/false, opts.exact, stream.handle,
                      /*image_mask=*/nullptr, /*capture_dspark_taps=*/false, /*rb=*/nullptr,
                      /*compute_logits=*/false, crucible::HeadScreenHint::kExact, prefix_prompt_tokens);
      }

      // Phase 2: prefill [start, seq) with prefill layer-skip disabled (prompt_tokens=0) and
      // capture DSpark 4-stream mean taps at target layers {37, 38, 39}.
      float max_abs = 0.0f;
      for (uint32_t pos = start; pos < seq; pos += static_cast<uint32_t>(tap_chunk)) {
        const uint32_t R = std::min<uint32_t>(static_cast<uint32_t>(tap_chunk), seq - pos);
        chunk_ids.assign(ids.begin() + static_cast<ptrdiff_t>(pos),
                         ids.begin() + static_cast<ptrdiff_t>(pos + R));
        model.Forward(chunk_ids, state, /*full_logits=*/false, opts.exact, stream.handle,
                      /*image_mask=*/nullptr, /*capture_dspark_taps=*/true, /*rb=*/nullptr,
                      /*compute_logits=*/false, crucible::HeadScreenHint::kExact, /*prompt_tokens=*/0);
        const size_t copy_elems = static_cast<size_t>(R) * kL * kC;
        HIP_OK(hipMemcpyAsync(host_chunk.data(), model.Workspace().dspark_taps,
                              copy_elems * sizeof(float), hipMemcpyDeviceToHost, stream.handle));
        HIP_OK(hipStreamSynchronize(stream.handle));
        if (!crucible::tap_dump::PackInterleavedFloatChunkToLbhncBf16(
                host_chunk.data(), R, kL, kC, N, pos - start, taps_lbhnc.data(), &max_abs)) {
          writer.Flush();
          std::fprintf(stderr, "dsv41_tap_dump: trace %zu produced non-finite tap\n", idx);
          return 3;
        }
      }

      prefill_s += WallSeconds() - t0;
      total_tokens += seq;
      captured_tokens += N;

      const crucible::spec_train::Tsv2Geometry geom{kL, 1u, 1u, N, kC};
      try {
        writer.Append(trace, taps_lbhnc, geom, opts.window);
      } catch (const crucible::spec_train::StoreBudgetExceededError&) {
        std::fprintf(stderr, "dsv41_tap_dump: store budget reached before trace %zu; committed %zu/%zu traces\n",
                     idx, writer.CommittedEntries().size(), traces.size());
        return 0;
      }
      std::fprintf(stderr, "trace %zu/%zu: seq=%u window_N=%u start=%u max|tap|=%.2f\n",
                   idx + 1, traces.size(), seq, N, start, max_abs);
    }

    writer.Close();
    const auto st = writer.Stats();
    std::fprintf(stderr,
                 "dsv41_tap_dump: done committed=%zu tokens=%llu captured=%llu prefill=%.1fs (%.0f tok/s) "
                 "fdatasyncs=%llu bytes=%.2f GiB\n",
                 writer.CommittedEntries().size(), static_cast<unsigned long long>(total_tokens),
                 static_cast<unsigned long long>(captured_tokens), prefill_s,
                 static_cast<double>(total_tokens) / std::max(prefill_s, 1e-9),
                 static_cast<unsigned long long>(st.fdatasync_calls),
                 static_cast<double>(st.committed_segment_bytes) / static_cast<double>(uint64_t{1} << 30));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "dsv41_tap_dump: %s\n", e.what());
    return 1;
  }
}
