// Independent CPU reference for hy_v4_flash_vision.py and hy_v4_vl.py.
#include <hip/hip_runtime.h>

#include "../../engine/exl3/host_exl3.h"
#include "../../engine/model/hy4flash/arena_plan.h"
#include "../../engine/model/hy4flash/hy4flash_tu_api.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace crucible::hy4flash;
using namespace crucible::exl3_host;
using Bits = std::vector<uint16_t>;
using Vec = std::vector<float>;
constexpr int D = kVitDim, H = kVitHeadDim, M = 4 * D, P = kVitPatch;

void Check(hipError_t rc) {
  if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

struct Device {
  hipStream_t stream{};
  std::vector<void*> buffers;
  Device() { Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)); }
  ~Device() {
    if (hipStreamDestroy(stream) != hipSuccess) std::abort();
    for (auto p : buffers) if (hipFree(p) != hipSuccess) std::abort();
  }
  template<class T> T* Alloc(size_t n) {
    T* p = nullptr;
    Check(hipMalloc(&p, n * sizeof(T)));
    buffers.push_back(p);
    return p;
  }
  template<class T> void Upload(T* p, const std::vector<T>& data) {
    Check(hipMemcpyWithStream(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice, stream));
  }
  template<class T> T* Put(const std::vector<T>& data) {
    auto* p = Alloc<T>(data.size());
    Upload(p, data);
    return p;
  }
  Vec Read(const float* p, size_t n) {
    Vec result(n);
    Check(hipGetLastError());
    Check(hipMemcpyWithStream(result.data(), p, n * sizeof(float), hipMemcpyDeviceToHost, stream));
    return result;
  }
};

void Near(const char* name, const Vec& got, const Vec& expected, int cols, int stride, float atol, float rms_limit) {
  double sum_sq = 0;
  float peak = 0;
  if (got.size() != expected.size() / cols * stride) throw std::runtime_error("wrong row count");
  for (size_t i = 0; i < got.size(); ++i) {
    if (i % stride >= size_t(cols)) {
      if (!std::isnan(got[i])) throw std::runtime_error("wrote into row padding");
      continue;
    }
    const float want = expected[i / stride * cols + i % stride];
    const float err = std::abs(got[i] - want);
    if (!(err <= atol))
      throw std::runtime_error(std::string(name) + "[" + std::to_string(i) + "] got " + std::to_string(got[i]) +
                               " expected " + std::to_string(want));
    sum_sq += double(err) * err;
    peak = std::max(peak, err);
  }
  const double rms = std::sqrt(sum_sq / expected.size());
  std::cout << name << " n=" << expected.size() << " peak=" << peak << " rms=" << rms << '\n';
  if (!(rms <= rms_limit)) throw std::runtime_error(std::string(name) + " RMS exceeded tolerance");
}

float Gelu(float x) { return float(0.5 * x * std::erfc(-double(x) / std::sqrt(2.))); }

Bits Pattern(int n, int seed, float scale, float offset = 0) {
  Bits result(n);
  for (int i = 0; i < n; ++i) result[i] = F32ToHalfBits(offset + scale * ((i * 17 + seed) % 23 - 11));
  return result;
}

// Dense F16 matrices have two nonzero taps per row. The CPU need not do
// billions of zero multiplies on the 2048 x 2048 image.
struct Affine {
  struct Taps { int a, b; float wa, wb; };
  Hy4DeviceAffine device;
  std::vector<Taps> taps;
  std::vector<uint32_t> tiles;
  Bits in_scale, out_scale, bias;

  Affine(Device& dev, int in, int out, int seed, float scale, bool k6 = false) {
    const int logical = out == kVitInterPad ? kVitInter : out;
    bias = Pattern(out, seed, 1.f / 128);
    if (logical < out) {
      bias[0] = F32ToHalfBits(2.5f);
      std::fill(bias.begin() + logical, bias.end(), 0x7e00);
    }
    device.bias_f16 = dev.Put(bias);
    auto& w = device.weight;
    if (k6) {
      w = Hy4Exl3Shape(in, logical, 6);
      std::mt19937 rng(811 + seed);
      tiles.resize(size_t(in / 16) * (out / 16) * crucible::TileDwords(6));
      for (auto& word : tiles) word = rng();
      in_scale = Bits(in, F32ToHalfBits(1.f / 64));
      out_scale = Bits(out, F32ToHalfBits(scale));
      w.tiles = dev.Put(tiles);
      w.in_scale = dev.Put(in_scale);
      w.out_scale = dev.Put(out_scale);
    } else {
      w = {in, out, logical};
      Bits weights(size_t(in) * out);
      for (int d = 0; d < out; ++d) {
        int a = (d * 37 + seed * 7) % in;
        if (in == kVitInterPad && d < 48) a = kVitInter + d;
        const int b = (a + 213) % in;
        const float wa = d || logical == out ? scale : 0.f, wb = (d % 3 ? -.5f : .5f) * wa;
        taps.push_back({a, b, wa, wb});
        weights[d * in + a] = F32ToHalfBits(wa);
        weights[d * in + b] = F32ToHalfBits(wb);
      }
      w.weight_f16 = dev.Put(weights);
    }
  }

  void Apply(const float* x, float* y) const {
    const auto& w = device.weight;
    if (w.exl3_k) HostMul1MatVec(tiles.data(), in_scale.data(), out_scale.data(), nullptr, x,
                                 w.in_dim, w.out_dim, w.exl3_k, y);
    for (int i = 0; i < w.logical_out; ++i) {
      if (!w.exl3_k) {
        const auto [a, b, wa, wb] = taps[i];
        y[i] = x[a] * wa + x[b] * wb;
      }
      y[i] += HalfBitsToF32(bias[i]);
    }
    std::fill(y + w.logical_out, y + w.out_dim, 0.f);
  }
};

// A direct, non-tiled reference: form every score, then normalize each row
// against all keys, including future patches. No rotary transform in this ViT.
Vec Bidirectional(const Vec& q, const Vec& k, const Vec& v, int n) {
  Vec y(n * D);
  std::vector<double> scores(n);
  for (int r = 0; r < n; ++r) for (int h = 0; h < kVitHeads; ++h) {
    const int first = r * D + h * H;
    for (int j = 0; j < n; ++j) {
      double dot = 0;
      for (int d = 0; d < H; ++d) dot += double(q[first + d]) * k[j * D + h * H + d];
      scores[j] = dot / std::sqrt(double(H));
    }
    const double peak = *std::max_element(scores.begin(), scores.end());
    double total = 0;
    for (double& s : scores) total += s = std::exp(s - peak);
    for (int d = 0; d < H; ++d) {
      double sum = 0;
      for (int j = 0; j < n; ++j) sum += scores[j] * v[j * D + h * H + d];
      y[first + d] = float(sum / total);
    }
  }
  return y;
}

void LayerNorm(const float* x, const Bits& weight, const Bits& bias, float* y) {
  double mu = 0, variance = 0;
  for (int d = 0; d < D; ++d) mu += x[d];
  mu /= D;
  for (int d = 0; d < D; ++d) variance += (x[d] - mu) * (x[d] - mu);
  const double inv = 1 / std::sqrt(variance / D + 1e-5);
  for (int d = 0; d < D; ++d) y[d] = float((x[d] - mu) * inv * HalfBitsToF32(weight[d]) + HalfBitsToF32(bias[d]));
}

struct Block {
  Bits nw = Pattern(D, 3, 1.f / 64, 1), nb = Pattern(D, 5, 1.f / 128);
  Bits mw = Pattern(D, 7, 1.f / 32, 1), mb = Pattern(D, 9, 1.f / 64);
  Affine q, k, v, o, up, down;
  Hy4DeviceVisionLayer device;
  Block(Device& dev, bool k6)
      : q(dev, D, D, 1, .75f, k6), k(dev, D, D, 2, .5f, k6), v(dev, D, D, 3, .5f, k6),
        o(dev, D, D, 4, .25f, k6), up(dev, D, kVitInterPad, 5, .75f, k6), down(dev, kVitInterPad, D, 6, .25f, k6),
        device{dev.Put(nw), dev.Put(nb), dev.Put(mw), dev.Put(mb),
               q.device, k.device, v.device, o.device, up.device, down.device} {}

  void Apply(Vec& x, int n) const {
    Vec a(n * D), b(n * D), c(n * D), norm(D), branch(D), mid(kVitInterPad);
    for (int i = 0; i < n * D; i += D) {
      LayerNorm(&x[i], nw, nb, norm.data());
      q.Apply(norm.data(), &a[i]);
      k.Apply(norm.data(), &b[i]);
      v.Apply(norm.data(), &c[i]);
    }
    for (auto* values : {&a, &b, &c}) for (float& e : *values) e = RoundF32ToHalf(e);
    const auto attn = Bidirectional(a, b, c, n);
    for (int i = 0; i < n * D; i += D) {
      o.Apply(&attn[i], branch.data());
      for (int d = 0; d < D; ++d) x[i + d] += branch[d];
      LayerNorm(&x[i], mw, mb, norm.data());
      up.Apply(norm.data(), mid.data());
      for (float& e : mid) e = Gelu(e);
      down.Apply(mid.data(), branch.data());
      for (int d = 0; d < D; ++d) x[i + d] += branch[d];
    }
  }
};

struct Tower {
  Device dev;
  Hy4Workspace ws;
  Hy4DeviceVisionWeights weights;
  Affine patch{dev, 3 * P * P, D, 12, .5f}, conv{dev, M, M, 15, .5f}, out{dev, M, kHidden, 16, .5f};
  Bits position, gamma, newline = Pattern(kHidden, 19, 1.f / 32), pixels;
  float *hidden, *embeddings;

  Tower() {
    ws.layout = PlanArena({.prefill_rows = 8}).workspace;
    ws.base = dev.Alloc<uint8_t>(ws.layout.total_bytes);
    hidden = reinterpret_cast<float*>(ws.base + ws.layout.vision_hidden.offset);
    embeddings = reinterpret_cast<float*>(ws.base + ws.layout.vision_embeddings.offset);
    position.resize((1 + kVitGrid * kVitGrid) * D, 0x7fc0);  // NaN class slot
    std::mt19937 rng(120120);
    for (size_t i = D; i < position.size(); ++i) position[i] = F32ToBf16Bits((int(rng() % 257) - 128) / 256.f);
    for (int d = 0; d < D; ++d) gamma.push_back(F32ToBf16Bits(.5f + (d % 13) / 32.f));
    weights.patch = patch.device;
    weights.merge_2x2 = conv.device;
    weights.merge_1x1 = out.device;
    weights.position_bf16 = dev.Put(position);
    weights.merge_norm_bf16 = dev.Put(gamma);
    weights.newline_f16 = dev.Put(newline);
  }

  Hy4VisionPass Image(int h, int w) {
    Check(hipMemsetAsync(ws.base, 0xff, ws.layout.total_bytes, dev.stream));
    pixels.resize(3 * h * w * P * P);
    for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = F32ToHalfBits((int(i * 29 % 127) - 63) / 64.f);
    auto* rgb = reinterpret_cast<uint16_t*>(ws.base + ws.layout.vision_pixels.offset);
    dev.Upload(rgb, pixels);
    return {rgb, h, w, embeddings, ws, crucible::NumericsExact(), dev.stream};
  }

  Vec PatchRef(int h, int w) const {
    Vec x(h * w * D), p(3 * P * P);
    auto coord = [](int i, int size) {
      const double scale = (size + .1) / kVitGrid;
      return std::clamp((i + .5) / scale - .5, 0., double(kVitGrid - 1));
    };
    for (int r = 0; r < h; ++r) for (int c = 0; c < w; ++c) {
      for (int ch = 0; ch < 3; ++ch) for (int py = 0; py < P; ++py) for (int px = 0; px < P; ++px)
        p[(ch * P + py) * P + px] = HalfBitsToF32(pixels[((ch * h + r) * P + py) * w * P + c * P + px]);
      auto* y = &x[(r * w + c) * D];
      patch.Apply(p.data(), y);
      // F.interpolate copies the input if both dimensions are unchanged.
      const bool native = h == kVitGrid && w == kVitGrid;
      const double a = native ? r : coord(r, h), b = native ? c : coord(c, w);
      for (int d = 0; d < D; ++d) {
        double sum = 0;
        for (int i = int(a); i <= std::ceil(a); ++i) for (int j = int(b); j <= std::ceil(b); ++j) {
          const float tap = Bf16BitsToF32(position[(1 + i * kVitGrid + j) * D + d]);
          sum += tap * (1 - std::abs(i - a)) * (1 - std::abs(j - b));
        }
        y[d] += float(sum);
      }
    }
    return x;
  }

  Vec MergeRef(const Vec& x, int h, int w) const {
    Vec y, patch4(M), mid(M), row(kHidden);
    for (int r = 0; r < h; r += 2) {
      for (int c = 0; c < w; c += 2) {
        for (int dy = 0; dy < 2; ++dy) for (int dx = 0; dx < 2; ++dx) {
          const auto* z = &x[((r + dy) * w + c + dx) * D];
          double ss = 0;
          for (int d = 0; d < D; ++d) ss += double(z[d]) * z[d];
          const double rms = std::sqrt(ss / D + 1e-5);
          for (int d = 0; d < D; ++d)
            patch4[(d * 2 + dy) * 2 + dx] = RoundF32ToHalf(float(z[d] / rms * Bf16BitsToF32(gamma[d])));
        }
        conv.Apply(patch4.data(), mid.data());
        for (float& e : mid) e = RoundF32ToHalf(Gelu(RoundF32ToHalf(e)));
        out.Apply(mid.data(), row.data());
        for (float e : row) y.push_back(RoundF32ToHalf(e));
      }
      for (auto e : newline) y.push_back(HalfBitsToF32(e));
    }
    return y;
  }

  void CheckMerge(const Vec& x, int h, int w, bool encoded) {
    const auto ref = MergeRef(x, h, w);
    const int stride = ws.layout.vision_embeddings.stride_bytes / sizeof(float);
    const int rows = h / 2 * (w / 2 + 1);
    const Vec got = dev.Read(embeddings, rows * stride);
    Near("perceive + newline", got, ref, kHidden, stride, .002f, encoded ? .0002f : .00004f);
    for (int i = w / 2; i < rows; i += w / 2 + 1) for (int d = 0; d < kHidden; ++d)
      if (got[i * stride + d] != HalfBitsToF32(newline[d])) throw std::runtime_error("newline changed");
    CheckScatter(got, rows, stride);
  }

  void CheckScatter(const Vec& got, int rows, int stride) {
    const std::vector<int> tokens{120118, kImage, kImage, kPad, kImage, kImage, kImage, 120119};
    const std::vector<int> map{-1, rows - 1, 0, -1, rows / 2, -1, rows - 2, -1};
    Hy4Pass pass;
    pass.batch.rows = int(tokens.size());
    pass.tokens = dev.Put(tokens);
    pass.workspace = ws;
    pass.stream = dev.stream;
    const int pitch = ws.layout.streams.stride_bytes / sizeof(float);
    auto* streams = reinterpret_cast<float*>(ws.base + ws.layout.streams.offset);
    Vec expected(tokens.size() * pitch, -9.f);
    dev.Upload(streams, expected);
    RunHy4VisionScatterTu(embeddings, dev.Put(map), pass);
    for (int r = 0; r < pass.batch.rows; ++r) if (map[r] >= 0) for (int s = 0; s < kHcMult; ++s)
      std::copy_n(&got[map[r] * stride], kHidden, &expected[r * pitch + s * kHidden]);
    if (dev.Read(streams, expected.size()) != expected) throw std::runtime_error("scatter, skip or stream stride");
  }

  void PatchAndMerge(int h, int w) {
    const auto pass = Image(h, w);
    RunHy4VisionPatchEmbedTu(weights, pass);
    const auto x = PatchRef(h, w);
    Near("patch + learned grid", dev.Read(hidden, x.size()), x, D, D, 2e-5f, 3e-6f);
    RunHy4VisionMergeTu(weights, pass);
    CheckMerge(x, h, w, false);
  }

  void Layer() {
    constexpr int n = 260;  // A partial query tile attends across the 256-row boundary in both directions.
    const auto pass = Image(10, 26);
    Block layer(dev, false);
    Vec x(n * D);
    std::mt19937 rng(4304);
    for (int i = 0; i < n * D; ++i) x[i] = (int(rng() % 203) - 101) / (i < D ? 32768.f : 128.f);
    dev.Upload(hidden, x);
    RunHy4VisionLayerTu(layer.device, pass);
    layer.Apply(x, n);
    Near("bidirectional block", dev.Read(hidden, x.size()), x, D, D, .001f, .00008f);
    const auto* tile = reinterpret_cast<float*>(ws.base + ws.layout.vision_tile.offset);
    const Vec y = dev.Read(tile, kVisionTileRows * kVitInterPad);
    for (int r = 0; r < kVisionTileRows; ++r) {
      if (!(std::abs(y[r * kVitInterPad] - Gelu(2.5f)) < 1e-6f)) throw std::runtime_error("not exact GELU");
      for (int d = kVitInter; d < kVitInterPad; ++d)
        if (y[r * kVitInterPad + d] != 0.f) throw std::runtime_error("nonzero MLP padding");
    }
  }

  void Encode() {
    const auto pass = Image(2, 2);
    Block block(dev, true);
    Vec x = PatchRef(2, 2);
    // All 162 projections use real K6 tiles. One block is fully active.
    // Distinct bias residuals let the CPU skip 26 full trellis decodes.
    const auto* zero_scale = dev.Put(Bits(D));
    for (int i = 0; i < kVitLayers; ++i) {
      auto& layer = weights.layers[i] = block.device;
      if (i == 13) {
        block.Apply(x, 4);
        continue;
      }
      auto b = Pattern(D, i, 1.f / 1024);
      b[i] = F32ToHalfBits(.25f);
      layer.o.weight.out_scale = layer.down.weight.out_scale = zero_scale;
      layer.o.bias_f16 = layer.down.bias_f16 = dev.Put(b);
      for (size_t j = 0; j < x.size(); ++j) x[j] = (x[j] + HalfBitsToF32(b[j % D])) + HalfBitsToF32(b[j % D]);
    }
    RunHy4VisionEncodeTu(weights, pass);
    Near("27 blocks K6", dev.Read(hidden, x.size()), x, D, D, .001f, .00015f);
    CheckMerge(x, 2, 2, true);
  }
};
}  // namespace

int main() try {
  hipDeviceProp_t p{};
  Check(hipGetDeviceProperties(&p, 0));
  if (!std::string_view(p.gcnArchName).starts_with("gfx1151")) throw std::runtime_error("requires gfx1151");
  std::cout << p.gcnArchName << " exact=" << crucible::NumericsExact() << '\n';
  Tower tower;
  tower.PatchAndMerge(32, 32);
  tower.PatchAndMerge(128, 128);
  tower.PatchAndMerge(8, 134);
  tower.Layer();
  tower.Encode();
  Check(hipDeviceSynchronize());
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
