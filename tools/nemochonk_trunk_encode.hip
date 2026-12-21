// SPDX-License-Identifier: Apache-2.0
// Offline full-k54 EXL3 mul1 encoder (beam=64, sigma_reg=0.30). See NOTICE.
#include "../engine/gfx1151/runtime_memory_policy.h"
#include "nemochonk_trunk_ldl.h"
#include <numeric>
#include <optional>
#include <unordered_map>

namespace crucible::nemochonk::trunk {
// Check the stored words against the exact host decoder, not the symbol stream used to pack them.
template<int K>
void Verify(const Device<uint32_t>& trellis, const Device<>& decoded, int in, int out) {
  constexpr int words = TileDwords(K);
  auto q = decoded.Get();
  auto tiles = trellis.Get();
  int count = in * out / 256;
  for (int sample = 0; sample < 64; ++sample) {
    int t = (count - 1) * sample / 63;
    auto* tile = tiles.data() + words * t;
    int offset = 16 * (t % (out / 16)) + 16 * out * (t / (out / 16));
    for (int lane = 0; lane < 32; ++lane) {
      LaneWindow<K> win(lane);
      uint32_t state[8];
      LaneStates<K>(tile[win.d0], tile[(win.d0 + 1) % words], tile[(win.d0 + 2) % words], win.shift, state);
      for (int j = 0; j < 8; ++j) {
        int r, c;
        TilePos(kCbMul1, lane * 8 + j, &r, &c);
        Require(q[offset + r * out + c] == exl3_host::DecodeMul1State(state[j]), "tile round trip failed");
      }
    }
  }
}

template<int K> void TestBeam() {
  constexpr int n = 128;
  std::vector<float> input(n * n);
  std::mt19937 rng(463);
  for (auto& x : input) x = std::normal_distribution<float>()(rng);
  Device<> w(n * n), q(n * n), error(n * n);
  Device<uint32_t> trellis(64 * TileDwords(K));
  w.Put(input);
  for (int j = 0; j < n; j += 16) {
    int i = j * n;
    Beam<K><<<n / 16, kThreads>>>(w.data + i, w.data + i, nullptr, n, q.data + i, error.data + i,
                                  trellis.data + i / 256 * TileDwords(K));
  }
  HIP_OK(hipGetLastError());
  Verify<K>(trellis, q, n, n);
  double mse = 0;
  for (float x : error.Get()) mse += double(x) * x / input.size();
  Require(mse > 0 && mse < (K == 5 ? .0025 : .009), "poor Gaussian trellis search");
  std::printf("self-test K=%d exact_tiles=64 mse=%.8f\n", K, mse);
}

template<int K> float Search(const Weights& w) {
  float best = 1, minimum = INFINITY;
  auto search = [&](const std::vector<float>& scales) {
    Device<> grid(scales.size()), loss(scales.size() * 16);
    grid.Put(scales);
    Beam<K, true><<<dim3(16, scales.size()), kThreads>>>(w.target.data, nullptr, nullptr, w.out, nullptr,
                                                         nullptr, nullptr, w.in / 16, grid.data, loss.data);
    HIP_OK(hipGetLastError());
    auto h = loss.Get();
    for (size_t j = 0; j < scales.size(); ++j) {
      float sum = std::accumulate(h.begin() + 16 * j, h.begin() + 16 * (j + 1), 0.f);
      if (sum < minimum) { minimum = sum; best = scales[j]; }
    }
  };
  search({.75f, .88f, 1.f, 1.12f, 1.25f});
  search({best - .06f, best - .03f, best + .03f, best + .06f});
  Require(std::isfinite(minimum), "nonfinite scale search");
  return best;
}

std::vector<uint16_t> Cast(Device<>& scale, float divisor) {
  auto host = scale.Get();
  std::vector<uint16_t> half;
  for (float& x : host) {
    uint16_t v = exl3_host::F32ToHalfBits(x / divisor);
    x = exl3_host::HalfBitsToF32(v);
    Require(x != 0 && std::isfinite(x), "invalid FP16 scale");
    half.push_back(v);
  }
  scale.Put(host);
  return half;
}

struct Result { double seconds, sse; };
template<int K>
Result Encode(rocblas_handle h, st::Checkpoint& ck, const Layout& layout, const Matrix& m, uint32_t seed,
              const fs::path& capture, const fs::path& dest, bool calibrated, float sigma_reg, int train_rows) {
  const auto start = Clock::now();
  int in = m.in, out = m.out, tiles = in * out / 256;
  constexpr int words = TileDwords(K);
  Weights w(ck, layout, m, seed);
  float scale = Search<K>(w);
  std::string gram_prefix = m.prefix;
  if (gram_prefix.ends_with(".wq") || gram_prefix.ends_with(".wk") ||
      gram_prefix.ends_with(".wv") || gram_prefix.ends_with(".wo_gate")) {
    gram_prefix = gram_prefix.substr(0, gram_prefix.rfind('.')) + ".input";
  }
  std::optional<Factors> factors;
  if (calibrated) factors.emplace(h, capture / (gram_prefix + ".gram"), w, sigma_reg, train_rows);
  Scale<<<in * out / 256, 256>>>(w.target.data, scale);
  auto suh = Cast(w.u, scale), svh = Cast(w.v, 1);
  Device<> y(in * out), q(in * out), error(in * out);
  Device<uint32_t> trellis(tiles * words);
  HIP_OK(hipMemcpyAsync(y.data, w.target.data, 4 * in * out, hipMemcpyDeviceToDevice));
  const float one = 1, zero = 0;
  for (int j = in - 16; j >= 0; j -= 16) {
    int offset = j * out, next = j + 16;
    if (factors && next < in) {
      Check(rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, out, 16, in - next, &one,
                          error.data + next * out, out, factors->lower.data + j * in + next, in, &one,
                          y.data + offset, out));
    }
    Beam<K><<<out / 16, kThreads>>>(y.data + offset, w.target.data + offset,
                                    factors ? factors->d.data + j * 16 : nullptr, out,
                                    q.data + offset, error.data + offset, trellis.data + offset / 256 * words);
  }
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  double encoded = Seconds(start);
  Verify<K>(trellis, q, in, out);
  // Undo the orthogonal transforms, then use the stored FP16 scales in the disjoint validation loss.
  Rotate(q.data, in, out);
  Residual<<<in * out / 256, 256>>>(q.data, w.original.data, w.u.data, w.v.data, out);
  Device<> x(kValidation * in), diff(kValidation * out);
  x.Load(capture / (gram_prefix + ".val"));
  Check(rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, out, kValidation, in, &one,
                      q.data, out, x.data, in, &zero, diff.data, out));
  double sse = 0;
  for (float e : diff.Get()) sse += double(e) * e;
  Require(sse > 0 && std::isfinite(sse), "invalid weighted error");
  if (calibrated && !dest.empty()) {
    // Unlink any prior trellis before replacing scales so .trellis is the atomic commit marker.
    std::error_code ec;
    fs::remove(dest / (m.prefix + ".trellis"), ec);
    WriteFile(dest / (m.prefix + ".suh"), suh.data(), 2 * in);
    WriteFile(dest / (m.prefix + ".svh"), svh.data(), 2 * out);
    WriteFile(dest / (m.prefix + ".trellis"), trellis.Get().data(), 4 * trellis.n);
  }
  double seconds = Seconds(start);
  std::printf("K=%d %s %s scale=%.4f tiles=%d encode_s=%.5f total_s=%.5f tiles/s=%.1f sse=%.12g\n",
              K, m.prefix.c_str(), calibrated ? "LDLQ" : "identity", scale, tiles, encoded, seconds,
              tiles / seconds, sse);
  return {seconds, sse};
}

// Reproduces the exact per-group seed indexing of the canonical full-k54 build.
std::vector<uint32_t> Seeds(const std::vector<Matrix>& schedule) {
  std::unordered_map<std::string, uint32_t> logical;
  auto taps = CaptureSchedule();
  for (uint32_t i = 0; i < taps.size(); ++i) logical[taps[i].prefix] = i;
  uint32_t qvg = 0, wk = 0;
  std::vector<uint32_t> seeds;
  seeds.reserve(schedule.size());
  for (const auto& m : schedule) {
    if (m.prefix.ends_with(".wk")) seeds.push_back(463 + wk++);
    else if (m.prefix.ends_with(".wq") || m.prefix.ends_with(".wv") || m.prefix.ends_with(".wo_gate"))
      seeds.push_back(463 + qvg++);
    else seeds.push_back(463 + logical.at(m.prefix));
  }
  return seeds;
}

void RunFullK54(const std::string& root, const fs::path& capture, const fs::path& out_root, bool pilot,
                double sigma_reg, bool run_control) {
  const std::string raw_marker = ReadText(capture / "complete");
  const std::string pilot_marker = std::string(kCalibration) + ":pilot";
  const bool valid_marker = raw_marker == kCalibration || (pilot && raw_marker == pilot_marker);
  Require(valid_marker, "full-k54 requires canonical calibration capture digest");
  const std::string cal_sha(kCalibration);
  VerifyBase(root);
  const int train_rows = kTrain;
  Blas blas;
  st::Checkpoint ck(root, "consolidated.safetensors.index.json");
  auto layout = Schema();
  auto schedule = Schedule();
  auto seeds = Seeds(schedule);
  const fs::path raw4 = out_root.empty() ? fs::path{} : out_root / "raw4";
  const fs::path raw5 = out_root.empty() ? fs::path{} : out_root / "raw5";
  const std::string prov_expected = cal_sha + ":full-k54:64:0.3";
  if (!out_root.empty()) {
    fs::create_directories(raw4);
    fs::create_directories(raw5);
    Require(!fs::exists(raw4 / "complete") && !fs::exists(raw5 / "complete"), "raw output already complete");
    const fs::path prov_path = out_root / "provenance";
    const bool has_existing = !fs::is_empty(raw4) || !fs::is_empty(raw5);
    if (fs::exists(prov_path)) {
      Require(ReadText(prov_path) == prov_expected, "existing raw output provenance mismatch");
    } else {
      Require(!has_existing, "existing raw output lacks provenance marker");
      WriteFile(prov_path, prov_expected.data(), prov_expected.size());
    }
  }
  double ldl = 0, control = 0, seconds = 0;
  for (size_t i = 0; i < schedule.size(); ++i) {
    if (pilot && i != 0 && i != 1) continue;
    const auto& m = schedule[i];
    const int k = Pack::Width(m);
    const fs::path dest = k == 4 ? raw4 : raw5;
    if (!run_control && !dest.empty()) {
      const size_t want_trellis = size_t(m.in) * m.out / 256 * TileDwords(k) * 4;
      const size_t want_suh = size_t(2) * m.in;
      const size_t want_svh = size_t(2) * m.out;
      const auto tp = dest / (m.prefix + ".trellis");
      const auto sp = dest / (m.prefix + ".suh");
      const auto vp = dest / (m.prefix + ".svh");
      if (fs::exists(tp) && fs::file_size(tp) == want_trellis &&
          fs::exists(sp) && fs::file_size(sp) == want_suh &&
          fs::exists(vp) && fs::file_size(vp) == want_svh) {
        std::printf("K=%d %s resumed (cached on disk)\n", k, m.prefix.c_str());
        continue;
      }
    }
    auto run_one = [&](bool cal) {
      return k == 4 ? Encode<4>(blas.handle, ck, layout, m, seeds[i], capture, cal ? dest : fs::path{}, cal,
                                float(sigma_reg), train_rows)
                    : Encode<5>(blas.handle, ck, layout, m, seeds[i], capture, cal ? dest : fs::path{}, cal,
                                float(sigma_reg), train_rows);
    };
    auto a = run_one(true);
    ldl += a.sse;
    seconds += a.seconds;
    if (run_control) {
      auto b = run_one(false);
      control += b.sse;
      seconds += b.seconds;
      std::printf("K=%d %s ratio=%.9g\n", k, m.prefix.c_str(), a.sse / b.sse);
    }
  }
  if (run_control) {
    std::printf("full-k54 sigma_reg=%g total_ldl=%.12g total_control=%.12g ratio=%.9g total_s=%.2f\n",
                sigma_reg, ldl, control, ldl / control, seconds);
    Require(ldl < control, "no weighted error benefit");
  } else {
    std::printf("full-k54 sigma_reg=%g total_ldl=%.12g total_s=%.2f\n", sigma_reg, ldl, seconds);
  }
  if (!out_root.empty() && !pilot) {
    const std::string m4 = cal_sha + ":4:64:full-k54:0.3";
    const std::string m5 = cal_sha + ":5:64:full-k54:0.3";
    WriteFile(raw4 / "complete", m4.data(), m4.size());
    WriteFile(raw5 / "complete", m5.data(), m5.size());
  }
}
}  // namespace crucible::nemochonk::trunk

int main(int argc, char** argv) try {
  using namespace crucible::nemochonk;
  using namespace trunk;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  Require(crucible::SetRuntimeMemoryDefaults(), "cannot configure HIP memory defaults");
  MemoryLimit limit;
  if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
    TestBeam<4>();
    TestBeam<5>();
    return 0;
  }
  Require(argc >= 4,
          "usage: nemochonk_trunk_encode --self-test | CHECKPOINT CAPTURE --pilot|OUT [--sigma-reg 0.3] [--no-control]");
  double sigma_reg = 0.3;
  bool run_control = true;
  for (int i = 4; i < argc; ++i) {
    std::string_view arg = argv[i];
    if (arg == "--sigma-reg") {
      Require(i + 1 < argc, "missing --sigma-reg value");
      sigma_reg = std::stod(argv[++i]);
      Require(std::abs(sigma_reg - 0.3) < 1e-9, "full-k54 provenance fixes sigma_reg=0.3");
    } else if (arg == "--no-control") {
      run_control = false;
    } else {
      throw std::invalid_argument("unknown argument");
    }
  }
  const std::string_view out_arg = argv[3];
  const bool pilot = out_arg == "--pilot";
  Require(pilot || !out_arg.starts_with("--"), "OUT must be a directory path or --pilot");
  RunFullK54(argv[1], argv[2], pilot ? fs::path{} : fs::path(out_arg), pilot, sigma_reg, run_control);
} catch (const std::exception& e) {
  std::fprintf(stderr, "encode: %s\n", e.what());
  return 1;
}
