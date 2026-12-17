// Full-size synthetic K=6 head. Compare the screened logits with the native, staggered FP32 head.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/model/deepseekv41/head_screen.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace crucible::deepseekv41;

namespace {
constexpr int H = kDeepseekV41Flash.hidden_size;
constexpr int V = kDeepseekV41Flash.vocab_size;
constexpr int R = 6;
constexpr int T = crucible::TileDwords(6);
constexpr size_t kTileBytes = size_t(V / 16) * (H / 16) * T * sizeof(uint32_t);
constexpr size_t kLimit = Dsv41HeadScreen::Bytes() + (size_t{1} << 30);
static_assert(Dsv41HeadScreen::FitsMemory(kLimit, kLimit));
static_assert(!Dsv41HeadScreen::FitsMemory(kLimit - 1, kLimit));
static_assert(!Dsv41HeadScreen::FitsMemory(kLimit, kLimit - 1));

void Check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

// Each input chunk excites a different set of 64 output blocks. Within each set, the first
// 32 use much larger scales. Constant trellises have no output except at the DC coefficient,
// whose scale is zero. Use the last input chunk and the last output block to cover both tails.
constexpr int Chunk(int r) { return r * (H / 128 - 1) / (R - 1); }

Dsv41DeviceLinear MakeHead(Dsv41DeviceArena& arena) {
  auto* tiles = reinterpret_cast<uint32_t*>(arena.AllocBytes(kTileBytes));
  HIP_OK(hipMemset(tiles, 0, kTileBytes));
  std::mt19937 rng(722914u);
  std::vector<uint32_t> patch(8 * 8 * T);
  std::vector<__half> in(H), out(V);
  for (int i = 0; i < H; ++i) in[i] = __float2half((i % 3) ? 0.25f : -0.125f);
  for (int g = 0; g < V / 128; ++g) {
    const int id = V / 128 - 1 - g;
    for (int j = 0; j < 128; ++j) {
      const float scale = id < 32 * R ? 0.5f : 0.00390625f;
      out[g * 128 + j] = __float2half(j == 0 ? 0.f : (j & 1) ? scale : -scale);
    }
    if (id >= 64 * R) continue;
    for (auto& word : patch) word = rng();
    // Native trellis: [output tile][input tile][48 dwords], not front-ordered.
    uint32_t* start = tiles + (g * 8 * (H / 16) + Chunk(id % R) * 8) * T;
    constexpr size_t width = 8 * T * sizeof(uint32_t);
    HIP_OK(hipMemcpy2D(start, (H / 16) * T * sizeof(uint32_t), patch.data(), width, width, 8, hipMemcpyHostToDevice));
  }
  return {.in_dim = H, .out_dim = V, .exl3_k = 6, .tiles = tiles,
          .in_scale = arena.UploadVector(in), .out_scale = arena.UploadVector(out)};
}

// A suppressed token must not use a bias left over from a previous step.
// Unsorted block IDs also test the lowest-token tie break across blocks.
void CheckSparseBias(hipStream_t stream) {
  constexpr int rank = 256, vocab = 4 * 128;
  Dsv41DeviceArena arena(1u << 20);
  auto* weights = arena.UploadVector(std::vector<__half>(rank * vocab, __float2half(0.25f)));
  auto* x = arena.UploadVector(std::vector<float>(rank, 0.125f));
  auto* blocks = arena.UploadVector(std::vector<int>{3, 1});
  auto* bias = arena.UploadVector(std::vector<float>(vocab, 1234.f));
  auto* logits = arena.UploadVector(std::vector<float>(vocab, 1.f));
  auto* result = reinterpret_cast<int*>(arena.AllocBytes(sizeof(int)));
  HIP_OK(hipStreamSynchronize(nullptr));
  hipLaunchKernelGGL((Dsv41DenseLinearF16TiledKernel<1, true>), dim3(32), dim3(256), 0, stream,
                     x, weights, 1, rank, vocab, 0, bias, blocks);
  hipLaunchKernelGGL(Dsv41AddBiasArgmaxKernel, dim3(1), dim3(256), 0, stream, logits, bias, vocab,
                     result, blocks, 2);
  HIP_OK(hipGetLastError());
  std::vector<float> host(vocab);
  int id = -1;
  HIP_OK(hipMemcpyWithStream(&id, result, sizeof(int), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemcpyWithStream(host.data(), bias, vocab * sizeof(float), hipMemcpyDeviceToHost, stream));
  Check(id == 128, "sparse Markov bias used a masked token or broke a tie incorrectly");
  for (int i = 0; i < vocab; ++i) Check(host[i] == ((i / 128) % 2 ? 8.f : 1234.f), "wrong Markov row");
}

void Run(hipStream_t stream) {
  CheckSparseBias(stream);
  Dsv41DeviceArena arena(kTileBytes + 2 * (H + V) + 6 * R * H + 8 * R * V);
  const Dsv41DeviceLinear head = MakeHead(arena);
  HIP_OK(hipStreamSynchronize(nullptr));  // Upload on the default stream precedes the nonblocking test stream.
  auto* x = reinterpret_cast<float*>(arena.AllocBytes(R * H * sizeof(float)));
  auto* xh = reinterpret_cast<__half*>(arena.AllocBytes(R * H * sizeof(__half)));
  auto* exact = reinterpret_cast<float*>(arena.AllocBytes(R * V * sizeof(float)));
  auto* logits = reinterpret_cast<float*>(arena.AllocBytes(R * V * sizeof(float)));
  Dsv41HeadScreen screen;
  auto wrong = head;
  wrong.exl3_k = 5;
  Check(!screen.Init(wrong, stream) && !screen.Ready(), "K=5 not rejected");
  wrong = head;
  wrong.out_dim -= 128;
  Check(!screen.Init(wrong, stream) && !screen.Ready(), "wrong vocabulary not rejected");
  // A NaN in a block outside the shortlist must still reach the native
  // sampler's nonfinite-logit check. Never screen that head.
  auto* last_scale = const_cast<__half*>(head.out_scale) + (V - 1);
  __half saved;
  const __half nan = __float2half(NAN);
  HIP_OK(hipMemcpyWithStream(&saved, last_scale, sizeof(saved), hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemcpyWithStream(last_scale, &nan, sizeof(nan), hipMemcpyHostToDevice, stream));
  Check(!screen.Init(head, stream) && !screen.Ready(), "nonfinite scale passed screening");
  HIP_OK(hipMemcpyWithStream(last_scale, &saved, sizeof(saved), hipMemcpyHostToDevice, stream));
  Check(screen.Init(head, stream) && screen.Ready(), "K=6 screen initialization failed");
  for (auto [rows, b] : {std::pair{0, 32}, {7, 64}, {6, 65}, {1, 16}}) {
    bool rejected = false;
    try {
      screen.Score(x, rows, b, logits, stream);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Check(rejected, "invalid score dimensions not rejected");
  }

  std::mt19937 rng(1487u);
  std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
  std::vector<float> src(R * H), ref(R * V), got(R * V);
  for (int rows = 1; rows <= R; ++rows) {
    for (int b : {32, 64}) {
      hipGraph_t graph = nullptr;
      hipGraphExec_t exec = nullptr;
      HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
      screen.Score(x, rows, b, logits, stream);
      HIP_OK(hipStreamEndCapture(stream, &graph));
      HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      HIP_OK(hipGraphDestroy(graph));
      // Change the hot chunk on replay. The zero input on the last pass tests lower-index ties
      // and ensures that the previous shortlist does not leak into the next logit buffer.
      for (int pass = 0; pass < 3; ++pass) {
        std::fill(src.begin(), src.end(), 0.0f);
        // On replay, use all 40 chunks to expose any change in the native accumulation order.
        if (pass == 1) {
          for (float& v : src) v = sample(rng) * 0x1p-12f;
        }
        for (int r = 0; r < rows && pass < 2; ++r) {
          float* hot = src.data() + r * H + Chunk((r + pass) % R) * 128;
          for (int i = 0; i < 128; ++i) hot[i] = sample(rng);
        }
        HIP_OK(hipMemcpyWithStream(x, src.data(), rows * H * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_OK(hipGraphLaunch(exec, stream));
        hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3(rows * H / 1024), dim3(256), 0, stream,
                           x, head.in_scale, rows, H, xh);
        hipLaunchKernelGGL((Dsv41Exl3FastGemvKernel<6, 6, true>), dim3(V / 128), dim3(256), 0, stream,
                           head.tiles, head.out_scale, xh, H, V, rows, 1, 1, 0, exact);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyWithStream(got.data(), logits, rows * V * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipMemcpyWithStream(ref.data(), exact, rows * V * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
        for (int r = 0; r < rows; ++r) {
          const float* row = ref.data() + r * V;
          const int winner = static_cast<int>(std::max_element(row, row + V) - row);
          Check(got[r * V + winner] == row[winner], "planted Top-1 missing");
          for (int i = 0; i < V; ++i) {
            const int id = V / 128 - 1 - i / 128;
            const bool keep = pass == 2 ? i < b * 128 : id < b * R && id % R == (r + pass) % R;
            const float want = keep ? row[i] : -INFINITY;
            if (got[r * V + i] != want) {
              std::fprintf(stderr, "rows=%d B=%d pass=%d row=%d token=%d expected=%g got=%g\n",
                           rows, b, pass, r, i, want, got[r * V + i]);
              throw std::runtime_error("screened logit mismatch");
            }
          }
        }
      }
      HIP_OK(hipGraphExecDestroy(exec));
    }
  }
  std::printf("PASS: K=6 head, B=32/64, rows=1..6, 36 graph replays, %zu bytes\n", Dsv41HeadScreen::Bytes());
}
}  // namespace

int main() {
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  try {
    Run(stream);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    HIP_OK_CLEANUP(hipStreamDestroy(stream));
    return 1;
  }
  HIP_OK(hipStreamDestroy(stream));
  return 0;
}
