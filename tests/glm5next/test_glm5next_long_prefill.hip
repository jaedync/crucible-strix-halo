// Compile this fixture against each tree with -I<root>. A 32769-token cold
// prompt in 2048-row passes ends with one decode row, not a full sparse pass.
#define MODULAR_BUILD 1
#define MODULAR_SKIP_SHARED_GLOBALS 1
#define GLM5NEXT_HIP_PROFILE 1
#include "../../engine/model/glm5next/gpu_model.h"
#include "dsa_oracle.h"

#include <bit>
#include <cstring>
#include <random>

namespace {
using namespace crucible::glm5next;
using namespace crucible::glm5next::detail;
constexpr auto g = kGlm5NextFlash;
constexpr int rows = 2048, context = 262144, pages = context / 64, pps = 512;

// The seed layout is independent of the production page resolver. Permuting by
// an odd multiplier visits all 4096 pages, including all eight segments.
__global__ void SeedHistory(Glm5NextMlaSlotState slot) {
  const int t = blockIdx.x, lane = threadIdx.x;
  const int page = (t / 64 * 1759 + 511) % pages;
  const int seg = page / pps;
  const int row = slot.page_ids ? (page % pps) * 64 + t % 64 : t;
  auto* codes = slot.page_ids ? slot.latent_kv_fp8_segs[seg] : slot.latent_kv_fp8;
  auto* scales = slot.page_ids ? slot.latent_kv_scale_segs[seg] : slot.latent_kv_scale;
  auto* pool = slot.page_ids ? slot.idx_kpool_bf16_segs[seg] : slot.idx_kpool_bf16;
  const unsigned bits = (t * 2654435761u + lane * 2246822519u) ^ (t >> 3);
  codes[row * 512 + lane] = (bits >> 23) & 0xbf;
  if (lane == 0) scales[row] = 0.01f * (1 + t % 31);
  if (t % 4 == 0 && lane < 128) {
    pool[row / 4 * 128 + lane] = DsaF32ToBf16(float(int(bits >> 20) - 2048) / 2048.0f);
  }
}

Glm5NextDeviceMlaWeights SyntheticWeights(Glm5NextDeviceArena& arena, std::mt19937& rng) {
  auto matrix = [&](int in, int out) {
    std::vector<__half> data(size_t(in) * out);
    for (auto& x : data) x = __float2half(float(int(rng() % 257) - 128) / 8192.0f);
    return arena.UploadVector(data);
  };
  auto linear = [&](int in, int out) {
    Glm5NextLinearRef w{in, out};
    w.dense_w_f16 = matrix(in, out);
    return w;
  };
  Glm5NextDeviceMlaWeights w;
  w.q_a_proj = linear(g.hidden_size, g.q_lora_rank);
  w.q_a_norm = arena.UploadVector(std::vector<float>(g.q_lora_rank, 1));
  w.q_b_proj = linear(g.q_lora_rank, g.MlaQWidth());
  w.kv_a_proj = linear(g.hidden_size, g.kv_lora_rank);
  w.kv_a_norm = arena.UploadVector(std::vector<float>(g.kv_lora_rank, 1));
  w.w_uk_f16 = matrix(g.kv_lora_rank, g.MlaQWidth());
  w.w_uv_f16 = matrix(g.kv_lora_rank, g.MlaVWidth());
  w.o_proj = linear(g.MlaVWidth(), g.hidden_size);
  w.idx_wq_b = linear(g.q_lora_rank, g.IndexerQWidth());
  w.idx_weights_proj_f16 = matrix(g.hidden_size, g.index_n_heads);
  return w;
}

void CheckFinalQueries(const SparsePrefillBuffers& buf, int keys) {
  std::vector<float> scores(buf.stride);
  std::vector<int> ids(buf.sel_stride);
  for (int last = 0; last < 4; ++last) {
    const int q = buf.batch - 1 - last;
    int count = 0;
    HIP_OK(hipMemcpy(&count, buf.counts + q, sizeof(int), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(scores.data(), buf.scores + q * buf.stride, scores.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ids.data(), buf.ids + q * buf.sel_stride, ids.size() * sizeof(int), hipMemcpyDeviceToHost));
    const auto ref = glm5next_test::DsaOracle(scores.data(), keys - last, 4, 2048, true);
    if (count != int(ref.size()) || !std::equal(ref.begin(), ref.end(), ids.begin()))
      throw std::runtime_error("selected IDs differ from the stable CPU order");
  }
}

std::vector<float> Measure(const Glm5NextDeviceMlaWeights& weights, Glm5NextDeviceWorkspace& ws,
                           Glm5NextMlaSlotState& slot, int keys) {
  const auto buf = SparseBuffers(g, ws, rows, keys, !crucible::NumericsExact());
  // Use a precomputed index so repeated measurements never change a partial pool.
  auto run = [&](Glm5NextStepProfiler* prof) {
    RunMlaDsaSublayerGpu(g, weights, slot, &slot, keys, keys - rows, ws.sub_in, rows, ws.sub_out, ws,
                        nullptr, nullptr, 0, false, context, prof);
    HIP_OK(hipDeviceSynchronize());
  };
  run(nullptr);
  Glm5NextStepProfiler prof(nullptr);
  run(&prof);
  CheckFinalQueries(buf, keys);
  std::vector<float> output(size_t(rows) * g.hidden_size);
  HIP_OK(hipMemcpy(output.data(), ws.sub_out, output.size() * sizeof(float), hipMemcpyDeviceToHost));
  uint64_t hash = 14695981039346656037ull;
  for (float x : output) {
    if (!std::isfinite(x)) throw std::runtime_error("nonfinite MLA output");
    hash = (hash ^ std::bit_cast<uint32_t>(x)) * 1099511628211ull;
  }
  if (!(prof.mla_attn_ms > 0)) throw std::runtime_error("missing attention timing");
  std::printf("keys=%d paged=%d exact=%d batch=%d expanded=%d attn_ms=%.6f hash=%016llx\n", keys,
              int(slot.page_ids != nullptr), int(crucible::NumericsExact()), buf.batch, int(buf.expanded != nullptr),
              prof.mla_attn_ms, static_cast<unsigned long long>(hash));
  return output;
}
}  // namespace

int main() {
  Glm5NextConfig cfg;
  cfg.geom = g;
  cfg.layer_types = g.DefaultLayerTypes();
  cfg.mlp_layer_types = g.DefaultMlpTypes();
  Glm5NextDeviceWorkspace ws(cfg, rows, context, 256, 1);
  Glm5NextDeviceArena arena(256u << 20);
  std::mt19937 rng(32001);
  const auto weights = SyntheticWeights(arena, rng);
  std::vector<float> input(size_t(rows) * g.hidden_size);
  for (float& x : input) x = float(int(rng() % 257) - 128) / 128.0f;
  HIP_OK(hipMemcpy(ws.sub_in, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
  Glm5NextUnifiedKvSlab slab(cfg, pps, pages / pps, 1);
  for (int s = 0; s < pages / pps; ++s) {
    if (!slab.TryAllocateSegment(s)) throw std::runtime_error("KV segment allocation failed");
  }
  Glm5NextDeviceState flat(cfg, context), paged(cfg, context, &slab, 0);
  std::vector<int32_t> ids(pages);
  for (int i = 0; i < pages; ++i) ids[i] = (i * 1759 + 511) % pages;
  paged.BindPages(ids);
  paged.BindPages(ids);
  const auto layer = slab.mla_layers.front();
  for (int keys : {32767, 32768, 32769, 65536, 122880, 262144}) {
    SeedHistory<<<context, 512>>>(flat.mla[layer]);
    SeedHistory<<<context, 512>>>(paged.mla[layer]);
    HIP_OK(hipGetLastError());
    const auto a = Measure(weights, ws, flat.mla[layer], keys);
    const auto b = Measure(weights, ws, paged.mla[layer], keys);
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) throw std::runtime_error("paged MLA differs");
  }
}
