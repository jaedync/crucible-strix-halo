// gfx1151 bit-exact test of the packed BF16 target KV cache against the FP32 cache that holds the same rounded values.
//   1. StoreKv and LoadKv keep all 65,536 BF16 encodings, and StoreKv rounds as DevRoundBf16 does.
//   2. The KV writer gives the high halves of the FP32 rows and zero low halves, also for extreme inputs. V holds no
//      infinity. K can hold one only in a head that also has a NaN.
//   3. Every attention reader gives the same output bits for both formats: signed zeros, subnormals, all finite value
//      encodings, NaN rows and random rows. The split reader keeps its residual WMMAs with +0.0 operands.
//   4. A padded sliding chunk (another pitch for each format) gives the same rows, attention output and ring.
#include "../../engine/model/inkling2/gpu_attention_flash.h"
#include "../../engine/model/inkling2/gpu_forward.h"
#include "../../engine/model/inkling2/gpu_slot_batch.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace crucible::inkling2;

static void Require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

template <class T>
static std::vector<T> Read(const T* p, size_t n) {
  std::vector<T> v(n);
  HIP_OK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

static uint32_t Bits(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  return b;
}
static float FromHi(uint32_t hi) { return detail::Bf16BitsToF32(uint16_t(hi)); }
static bool IsInf(uint32_t hi) { return (hi & 0x7fff) == 0x7f80; }

// out[i]: 0 when both formats give the same bits for input x[i].
__global__ void KvElementKernel(const uint32_t* in, int n, float* f32, uint16_t* bf16, uint32_t* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = __uint_as_float(in[i]);
  StoreKv(f32 + i, x, true);
  StoreKv(bf16 + i, x, true);
  uint32_t bad = __float_as_uint(LoadKv(f32 + i)) ^ __float_as_uint(LoadKv(bf16 + i));
  bad |= __float_as_uint(f32[i]) & 0xffffu;
  bad |= __float_as_uint(f32[i]) ^ __float_as_uint(DevRoundBf16(x));
  out[i] = bad;
}
__global__ void KvLoad4Kernel(const float* f32, const uint16_t* bf16, int n, uint32_t* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (4 * i >= n) return;
  const float4 a = LoadKv4(f32 + 4 * i), b = LoadKv4(bf16 + 4 * i);
  out[i] = (__float_as_uint(a.x) ^ __float_as_uint(b.x)) | (__float_as_uint(a.y) ^ __float_as_uint(b.y)) |
           (__float_as_uint(a.z) ^ __float_as_uint(b.z)) | (__float_as_uint(a.w) ^ __float_as_uint(b.w));
}

static void TestElements() {
  constexpr int kEnc = 65536, kLow = 6, n = kEnc * kLow;
  const uint32_t low[kLow] = {0, 1, 0x7fff, 0x8000, 0x8001, 0xffff};
  std::vector<uint32_t> in(n);
  for (int i = 0; i < n; ++i) in[i] = uint32_t(i % kEnc) << 16 | low[i / kEnc];
  DeviceArena arena(16 << 20);
  auto* d_in = arena.UploadVector(in);
  auto* f = arena.UploadVector(std::vector<float>(n));
  auto* h = arena.UploadVector(std::vector<uint16_t>(n));
  auto* out = arena.UploadVector(std::vector<uint32_t>(n, 1));
  KvElementKernel<<<n / 256, 256>>>(d_in, n, f, h, out);
  HIP_OK(hipGetLastError());
  size_t bad = 0;
  for (uint32_t v : Read(out, n)) bad += v != 0;
  Require(bad == 0, "KV element formats differ in " + std::to_string(bad) + " inputs");
  // With a zero low half, the packed value is the input encoding.
  const auto packed = Read(h, kEnc);
  for (int i = 0; i < kEnc; ++i) {
    if ((i & 0x7f80) == 0x7f80 && (i & 0x7f)) continue;  // DevRoundBf16 defines the NaN payload.
    Require(packed[i] == i, "encoding changed");
  }
  KvLoad4Kernel<<<(n / 4 + 255) / 256, 256>>>(f, h, n, out);
  HIP_OK(hipGetLastError());
  for (uint32_t v : Read(out, n / 4)) Require(v == 0, "LoadKv4 formats differ");
  std::printf("PASS: %d KV inputs (65536 encodings x %d low halves) keep the same bits\n", n, kLow);
}

static void TestWriter() {
  constexpr int hd = 128, kv_heads = 2, width = hd * kv_heads, rows = 25;
  std::mt19937 rng(515);
  std::vector<float> k(size_t(rows) * width), v(k.size());
  const float specials[] = {0.f, -0.f, 0x1p-149f, -0x1p-133f, 0x1p-126f, 1e-30f, 1e19f, -1e20f, 3e38f, -3.4e38f};
  for (int t = 0; t < rows; ++t)
    for (int c = 0; c < width; ++c)
      for (auto* m : {&k, &v}) {
        float x = float(int(rng() % 4001) - 2000) / 700;
        if (t >= 4 && t < 14) x = specials[t - 4];                 // One value in the complete row.
        if (t >= 14 && t < 20) x = specials[rng() % 10];           // A mix.
        if (t == 20 && c == 5) x = INFINITY;
        if (t == 21 && c == 9) x = NAN;
        if (t == 22) x = c & 1 ? INFINITY : -INFINITY;
        if (t == 23) x = 0x1p-140f * float(int(rng() % 9) - 4);
        if (t == 24 && c < 2) x = c ? INFINITY : NAN;  // Both in head 0.
        (*m)[size_t(t) * width + c] = x;
      }
  DeviceArena arena(16 << 20);
  auto* dk = arena.UploadVector(k);
  auto* dv = arena.UploadVector(v);
  auto* wk = arena.UploadVector(std::vector<float>(width, 0.75f));
  auto* wv = arena.UploadVector(std::vector<float>(width, 1.25f));
  size_t nans = 0, infinities = 0;
  auto run = [&]<class Kv>() {
    auto* ok = arena.UploadVector(std::vector<Kv>(size_t(rows) * width));
    auto* ov = arena.UploadVector(std::vector<Kv>(size_t(rows) * width));
    InklingKvConvClipKernel<Kv><<<dim3(kv_heads, rows), 256>>>(dk, dv, nullptr, nullptr, wk, nullptr, wv, nullptr,
        nullptr, nullptr, ok, ov, rows, 0, nullptr, kv_heads, hd, width, 1, rows, false, false, 22.627417f, 1e-6f, true);
    HIP_OK(hipGetLastError());
    auto a = Read(ok, size_t(rows) * width);
    const auto b = Read(ov, a.size());
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  const auto f = run.template operator()<float>();
  const auto h = run.template operator()<uint16_t>();
  for (size_t i = 0; i < f.size(); ++i) {
    const uint32_t bits = Bits(f[i]);
    Require((bits & 0xffff) == 0, "FP32 row holds an unrounded value");
    Require(h[i] == bits >> 16, "writer formats differ at " + std::to_string(i));
    nans += std::isnan(f[i]);
    if (!IsInf(h[i])) continue;
    ++infinities;
    const size_t head = i / hd * hd;
    bool nan_in_head = false;
    for (int c = 0; c < hd; ++c) nan_in_head |= std::isnan(f[head + c]);
    Require(i < f.size() / 2 && nan_in_head, "writer made an infinity without a NaN at " + std::to_string(i));
  }
  Require(nans > 0 && infinities > 0, "extreme inputs must reach the NaN and infinity paths");
  std::printf("PASS: writer rows match (%zu values, %zu NaN, %zu infinities in NaN heads)\n", f.size(), nans, infinities);
}

static void TestJoinedClip() {
  constexpr int d = 2304, hd = 128, nq = 3, dr = 16, window = 1024;
  std::mt19937 rng(418);
  DeviceArena arena(8 << 20);
  auto random = [&](int n) {
    std::vector<float> v(n);
    for (float& x : v) x = float(int(rng() % 4096) - 2048) / 2031;
    return arena.UploadVector(v);
  };
  for (const int n : {1, 8}) {
    auto *k = random(n * hd), *v = random(n * hd), *w = random(hd), *xin = random(n * d);
    auto *rel = random(n * nq * dr), *qs = random(nq * hd), *rs = random(nq * dr);
    auto *proj = random(dr * window), *sw = random(nq * d), *q0 = random(n * nq * hd);
    auto run = [&](bool joined) {
      auto* q = arena.UploadVector(Read(q0, n * nq * hd));
      auto *ko = random(n * hd), *vo = random(n * hd), *sinks = random(n * nq);
      auto* bias = arena.UploadVector(std::vector<float>(n * nq * window, -1.0f));
      if (joined) {
        const QueryClip clip{q, rel, xin, qs, rs, proj, sw, nq, dr, window, 1.f, 128.f, 0.1f, bias, sinks, nullptr};
        InklingKvConvClipKernel<float><<<dim3(1 + nq, n), 256>>>(k, v, nullptr, nullptr, w, nullptr, w, nullptr,
            nullptr, nullptr, ko, vo, n, 0, nullptr, 1, hd, d, 1, n, false, true, 1.f, 1e-6f, true,
            nullptr, nullptr, hd, SerialRows{}, KvPages{}, clip);
      } else {
        InklingKvConvClipKernel<float><<<dim3(1, n), 256>>>(k, v, nullptr, nullptr, w, nullptr, w, nullptr,
            nullptr, nullptr, ko, vo, n, 0, nullptr, 1, hd, d, 1, n, false, true, 1.f, 1e-6f, true);
        InklingQRelClipKernel<<<dim3(nq, n), 256>>>(q, rel, xin, qs, rs, proj, sw, n, 0, nullptr,
            nq, hd, dr, window, d, false, 1.f, 1.f, 128.f, 0.1f, true, bias, sinks);
      }
      HIP_OK(hipGetLastError());
      return std::vector{Read(ko, n * hd), Read(vo, n * hd), Read(q, n * nq * hd),
                         Read(bias, n * nq * window), Read(sinks, n * nq)};
    };
    const auto a = run(false), b = run(true);
    for (size_t i = 0; i < a.size(); ++i)
      Require(std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) == 0, "joined clip differs");
  }
}

static void TestReaders() {
  constexpr int hd = 128, heads = 3, dr = 16, window = 1024, keys = 4608, rows = 40;
  constexpr int q_dim = heads * hd;
  std::mt19937 rng(90210);
  DeviceArena arena(128 << 20);
  auto host = [&](size_t n, float s) {
    std::vector<float> v(n);
    for (float& x : v) x = s * float(int(rng() % 2049) - 1024) / 1024;
    return v;
  };
  auto random_hi = [&](size_t n) {
    std::vector<uint16_t> v(n);
    const auto x = host(n, 1.0f);
    for (size_t i = 0; i < n; ++i) v[i] = crucible::EmbedF32ToBf16Rne(x[i]);
    return v;
  };
  const uint16_t tiny[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x0400, 0x8400};
  auto tiny_hi = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = tiny[rng() % 10];
    return v;
  };
  constexpr size_t kElems = size_t(keys) * hd;
  // Each column holds 512 consecutive encodings, so a column with NaN leaves the others finite.
  auto sweep = [&](int max_exponent) {
    std::vector<uint16_t> v(kElems);
    for (int t = 0; t < keys; ++t)
      for (int c = 0; c < hd; ++c) {
        uint32_t e = uint32_t(c) * 512 + uint32_t(t * 37 % 512);
        if (IsInf(e)) e -= 1;  // The writer test shows that an infinity comes only with a NaN in its head.
        if (int(e >> 7 & 0xff) > max_exponent) e = (e & 0x807f) | uint32_t(max_exponent) << 7;
        v[size_t(t) * hd + c] = uint16_t(e);
      }
    return v;
  };
  auto one = [&](uint16_t value, int row) {
    auto v = random_hi(kElems);
    v[size_t(row) * hd + 17] = value;
    return v;
  };
  auto nan_and_infinity = one(0x7fc0, 4000);
  nan_and_infinity[size_t(4000) * hd + 18] = 0x7f80;
  nan_and_infinity[size_t(4000) * hd + 90] = 0xff80;
  const std::vector<uint16_t> neg_zero(kElems, 0x8000);
  struct Case { const char* name; std::vector<uint16_t> k, v; int q; };  // q: 0 random, 1 tiny, 2 negative zero
  const std::vector<Case> cases = {
      {"random", random_hi(kElems), random_hi(kElems), 0},
      {"all value encodings", random_hi(kElems), sweep(255), 0},
      {"key encodings", sweep(150), random_hi(kElems), 0},
      {"large keys", sweep(254), random_hi(kElems), 0},
      {"signed zeros and subnormals", tiny_hi(kElems), tiny_hi(kElems), 1},
      {"tiny values", random_hi(kElems), tiny_hi(kElems), 0},
      {"tiny queries", random_hi(kElems), random_hi(kElems), 1},
      {"negative zeros", neg_zero, neg_zero, 2},
      {"NaN key", one(0x7fc0, 4000), random_hi(kElems), 0},
      {"NaN value", random_hi(kElems), one(0xffc1, 4001), 0},
      {"NaN and infinity in one key", nan_and_infinity, random_hi(kElems), 0},
      // The writer cannot make this row. It shows that the split reader keeps the WMMAs with +0.0 operands, because
      // only the product inf * +0.0 turns the score into the NaN of the FP32 path.
      {"infinite key", one(0x7f80, 4000), random_hi(kElems), 0},
  };
  auto* gate = arena.UploadVector(host(size_t(rows) * q_dim, 1.5f));
  auto* sinks = arena.UploadVector(host(size_t(rows) * heads, 1.0f));
  auto* rel = arena.UploadVector(host(size_t(rows) * heads * dr, 0.5f));
  auto* proj = arena.UploadVector(host(size_t(dr) * window, 1.0f));
  auto* bias = arena.UploadVector(host(size_t(rows) * heads * window, 1.0f));
  auto* parts = arena.UploadVector(std::vector<float>(size_t(rows) * heads * 64 * kSplitPartStride));
  auto* out = arena.UploadVector(std::vector<float>(size_t(rows) * q_dim));
  auto* q = arena.UploadVector(std::vector<float>(size_t(rows) * q_dim));
  auto* k32 = arena.UploadVector(std::vector<float>(kElems));
  auto* v32 = arena.UploadVector(std::vector<float>(kElems));
  auto* k16 = arena.UploadVector(std::vector<uint16_t>(kElems));
  auto* v16 = arena.UploadVector(std::vector<uint16_t>(kElems));
  const std::vector<int> at_slot = {0, 7, 31, 32, 511, 1019, 1024, 4095};
  auto* positions = arena.UploadVector(at_slot);
  size_t compared = 0, nans = 0, negative_zeros = 0, subnormals = 0;
  for (const Case& cs : cases) {
    std::vector<float> fk(kElems), fv(kElems), fq = host(size_t(rows) * q_dim, 2.0f);
    for (size_t i = 0; i < kElems; ++i) fk[i] = FromHi(cs.k[i]), fv[i] = FromHi(cs.v[i]);
    for (float& x : fq) x = cs.q ? FromHi(cs.q == 1 ? tiny[rng() % 10] : 0x8000) : FromHi(crucible::EmbedF32ToBf16Rne(x));
    HIP_OK(hipMemcpy(q, fq.data(), fq.size() * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(k32, fk.data(), kElems * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(v32, fv.data(), kElems * 4, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(k16, cs.k.data(), kElems * 2, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(v16, cs.v.data(), kElems * 2, hipMemcpyHostToDevice));
    // Runs one reader with both formats. full: 4,608 keys. SWA: the first 1,024 rows are the ring, later rows the chunk.
    auto check = [&](const std::string& reader, int n, auto&& launch) {
      std::vector<float> got[2];
      for (int arm = 0; arm < 2; ++arm) {
        HIP_OK(hipMemset(out, 0xff, size_t(n) * q_dim * 4));
        if (arm) launch(static_cast<const uint16_t*>(k16), static_cast<const uint16_t*>(v16));
        else launch(static_cast<const float*>(k32), static_cast<const float*>(v32));
        HIP_OK(hipGetLastError());
        got[arm] = Read(out, size_t(n) * q_dim);
      }
      for (size_t i = 0; i < got[0].size(); ++i) {
        const uint32_t a = Bits(got[0][i]), c = Bits(got[1][i]);
        if (a != c) {
          std::fprintf(stderr, "%s / %s n=%d index=%zu fp32=%08x bf16=%08x\n", cs.name, reader.c_str(), n, i, a, c);
          throw std::runtime_error("KV formats give different attention bits");
        }
        ++compared;
        nans += std::isnan(got[0][i]);
        negative_zeros += a == 0x80000000u;
        subnormals += (a & 0x7f800000u) == 0 && (a & 0x7fffffu) != 0;
      }
    };
    for (int n : {1, 3, 8}) {
      for (int pos : {511, 4095, 4111}) {
        for (int splits : {2, 7, 64}) {
          check("split " + std::to_string(splits) + " pos " + std::to_string(pos), n, [&](auto* k, auto* v) {
            LaunchSplitFlash(q, k, v, rel, proj, sinks, gate, n, pos, nullptr, heads, 1, window, keys, splits, true,
                             parts, out, nullptr);
          });
        }
        check("scalar full", n, [&]<class Kv>(const Kv* k, const Kv* v) {
          InklingAttnGatedKernel<true, Kv><<<dim3(heads, n), 256>>>(q, k, v, nullptr, nullptr, bias, sinks, gate, n, pos,
              nullptr, heads, 1, hd, window, window, keys, true, true, out);
        });
      }
      for (int pos : {511, 1019, 2051}) {
        check("scalar SWA", n, [&]<class Kv>(const Kv* k, const Kv* v) {
          const size_t chunk = size_t(window) * hd;
          InklingAttnGatedKernel<true, Kv><<<dim3(heads, n), 256>>>(q, k, v, n > 1 ? k + chunk : nullptr,
              n > 1 ? v + chunk : nullptr, bias, sinks, gate, n, pos, nullptr, heads, 1, hd, window, window, window, false,
              true, out);
        });
      }
      check("scalar generic", n, [&]<class Kv>(const Kv* k, const Kv* v) {
        InklingAttnGatedKernel<false, Kv><<<dim3(heads, n), 256>>>(q, k, v, nullptr, nullptr, bias, sinks, gate, n, 4095,
            nullptr, heads, 1, hd, window, window, keys, true, true, out);
      });
    }
    for (bool full : {true, false}) {
      for (int pos : {0, 1019, 4000}) {
        const size_t chunk = size_t(window) * hd;
        const int cap = full ? keys : window;
        check("flash rounded", rows, [&]<class Kv>(const Kv* k, const Kv* v) {
          LaunchInklingAttnFlashT<kFlashRounded, true, Kv>(q, k, v, full ? nullptr : k + chunk, full ? nullptr : v + chunk,
              rel, proj, sinks, gate, rows, pos, heads, 1, window, window, cap, full, true, out, nullptr);
        });
        check("fp16 prefill", rows, [&]<class Kv>(const Kv* k, const Kv* v) {
          InklingAttnPrefillWmmaKernel<Kv><<<dim3(heads, (rows + 15) / 16), 128>>>(q, k, v, full ? nullptr : k + chunk,
              full ? nullptr : v + chunk, bias, sinks, gate, rows, pos, heads, 1, window, window, cap, full, true, out);
        });
      }
    }
    for (bool full : {true, false}) {
      for (bool cooperative : {false, true}) {
        check(cooperative ? "GQA-3 slots" : "slots", 8, [&]<class Kv>(const Kv* k, const Kv* v) {
          SlotPointers<Kv> pk{}, pv{};
          SlotBatchMeta8 meta{};
          for (int s = 0; s < 8; ++s) {
            const int offset = (7 - s) * 32 * hd;
            pk.ptr[s] = const_cast<Kv*>(k) + offset;
            pv.ptr[s] = const_cast<Kv*>(v) + offset;
            meta.pos[s] = at_slot[s];
            meta.kv_cap[s] = full ? keys - offset / hd : window;
          }
          if constexpr (std::is_same_v<Kv, uint16_t>) {
            if (cooperative) {
              for (int& pos : meta.pos) pos = 0;  // Graph replay must read the device positions.
              LaunchGatedSlotsGqa3(q, pk, pv, bias, sinks, gate, meta, positions, 8, 1, window, window, full, out, nullptr);
              return;
            }
          }
          InklingAttnGatedSlotsKernel<true, Kv><<<dim3(heads, 8), 256>>>(q, pk, pv, bias, sinks, gate, meta, nullptr, 8,
              heads, 1, hd, window, window, full, true, out);
        });
      }
      // Four slots with 8 rows each. The staged rows of the sliding layer come after the ring.
      for (bool wmma : {true, false}) {
        check(wmma ? "verify slots WMMA" : "verify slots scalar", 32, [&]<class Kv>(const Kv* k, const Kv* v) {
          SlotPointers<Kv> pk{}, pv{}, sk{}, sv{};
          SlotBatchMeta8 meta{};
          const int at[4] = {0, 509, 1019, 4090};
          for (int s = 0; s < 4; ++s) {
            pk.ptr[s] = const_cast<Kv*>(k);
            pv.ptr[s] = const_cast<Kv*>(v);
            if (!full) sk.ptr[s] = const_cast<Kv*>(k) + size_t(window + 700 * s) * hd;
            if (!full) sv.ptr[s] = const_cast<Kv*>(v) + size_t(window + 700 * s) * hd;
            meta.pos[s] = at[s];
            meta.kv_cap[s] = full ? keys : window;
          }
          if (wmma) {
            InklingAttnVerifySlotsWmmaKernel<Kv><<<dim3(heads, 4), 128>>>(q, pk, pv, sk, sv, bias, sinks, gate, meta, 4, 8,
                heads, 1, window, window, full, true, out);
          } else {
            InklingAttnGatedVerifySlotsKernel<true, Kv><<<dim3(heads, 32), 256>>>(q, pk, pv, sk, sv, bias, sinks, gate,
                meta, 4, 8, heads, 1, hd, window, window, full, true, out);
          }
        });
      }
      // The FP32 arm runs each slot separately. The packed arm must also match on
      // poisoned inputs, including the zero-operand WMMAs for an infinite key.
      for (int splits : {0, 2, 7, 64}) {
        if (!full && splits) continue;
        for (int width : {2, 5, 8}) {
          const int count = 4 * width;
          const size_t end = size_t(count) * q_dim;
          const size_t used = size_t(count) * heads * splits * kSplitPartStride;
          check("GQA-3 slot flash", count, [&]<class Kv>(const Kv* k, const Kv* v) {
            SlotPointers<Kv> pk{}, pv{}, sk{}, sv{};
            SlotBatchMeta8 meta{};
            const int at[4] = {0, 31, 1019, 4094};
            for (int s = 0; s < 4; ++s) {
              const size_t first = size_t(s) * width * heads;
              const size_t offset = size_t(3 - s) * 32 * hd;
              const size_t ring_end = offset + size_t(window + s * 700) * hd;
              const int cap = full ? at[s] + width : window;
              if constexpr (std::is_same_v<Kv, float>) {
                if (splits) {
                  LaunchSplitFlash(q + first * hd, k + offset, v + offset, rel + first * dr, proj,
                                   sinks + first, gate + first * hd,
                                   width, at[s], nullptr, heads, 1, window, cap, splits, true, parts,
                                   out + first * hd, nullptr);
                } else {
                  LaunchInklingAttnFlashT<kFlashRounded>(q + first * hd, k + offset, v + offset,
                      full ? nullptr : k + ring_end,
                      full ? nullptr : v + ring_end, rel + first * dr, proj, sinks + first, gate + first * hd,
                      width, at[s], heads, 1, window, window, cap, full, true, out + first * hd, nullptr);
                }
              } else {
                pk.ptr[s] = const_cast<Kv*>(k) + offset;
                pv.ptr[s] = const_cast<Kv*>(v) + offset;
                if (!full) sk.ptr[s] = const_cast<Kv*>(k) + ring_end;
                if (!full) sv.ptr[s] = const_cast<Kv*>(v) + ring_end;
                meta.pos[s] = at[s];
                meta.kv_cap[s] = cap;
              }
            }
            if constexpr (std::is_same_v<Kv, uint16_t>) {
              HIP_OK(hipMemset(parts, 0xff, (used + 1) * sizeof(float)));
              HIP_OK(hipMemset(out + end, 0xff, sizeof(float)));
              LaunchVerifySlotsFlash(q, pk, pv, sk, sv, rel, proj, sinks, gate, meta, 4, width, 1, window, window,
                                     full, splits, parts, out, nullptr);
              Require(Bits(Read(out + end, 1)[0]) == 0xffffffffu, "slot output overrun");
              Require(Bits(Read(parts + used, 1)[0]) == 0xffffffffu, "slot partial overrun");
            }
          });
        }
      }
    }
  }
  Require(nans > 0 && negative_zeros > 0, "cases must reach NaN and negative zero outputs");
  bool rejected = false;
  try {
    LaunchSplitFlash(q, k16, v16, rel, proj, sinks, gate, 1, 511, nullptr, heads, 1, window, keys, 2, false, parts, out,
                     nullptr);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "packed split attention accepts unrounded queries");
  std::printf("PASS: %zu attention outputs match bit for bit (%zu NaN, %zu negative zeros, %zu subnormals)\n", compared,
              nans, negative_zeros, subnormals);
}

// The write, read and commit sequence of a sliding prefill chunk with Mini widths. Each format uses its own pitch.
static void TestPaddedChunk() {
  constexpr int hd = 128, heads = 24, kv_heads = 8, width = kv_heads * hd, dr = 16, window = 1024, n = 65;
  std::mt19937 rng(6502);
  DeviceArena arena(128 << 20);
  auto up = [&](size_t count, float s, bool round = false) {
    std::vector<float> v(count);
    for (float& x : v) {
      x = s * float(int(rng() % 2049) - 1024) / 1024;
      if (round) x = FromHi(crucible::EmbedF32ToBf16Rne(x));
    }
    return arena.UploadVector(v);
  };
  auto* k_lin = up(size_t(n) * width, 3.0f);
  auto* v_lin = up(size_t(n) * width, 3.0f);
  auto* wk = up(width, 1.0f);
  auto* wv = up(width, 1.0f);
  auto* q = up(size_t(n) * heads * hd, 2.0f, true);
  auto* gate = up(size_t(n) * heads * hd, 1.5f);
  auto* sinks = up(size_t(n) * heads, 1.0f);
  auto* rel = up(size_t(n) * heads * dr, 0.5f);
  auto* proj = up(size_t(dr) * window, 1.0f);
  auto* bias = up(size_t(n) * heads * window, 1.0f);
  auto* out = up(size_t(n) * heads * hd, 0.0f);
  std::vector<float> ring(size_t(2 * window) * width);
  for (float& x : ring) x = FromHi(crucible::EmbedF32ToBf16Rne(float(int(rng() % 2049) - 1024) / 1024));
  constexpr int pos = 1000;  // The chunk crosses the end of the ring.
  auto run = [&]<class Kv>() {
    constexpr int pitch = int(SwaChunkPitch(width, n, size_t(n) * 1152, sizeof(Kv)));
    static_assert(pitch == (sizeof(Kv) == 2 ? 1152 : 1088));
    std::vector<Kv> host(ring.size());
    for (size_t i = 0; i < ring.size(); ++i) {
      if constexpr (sizeof(Kv) == 2) host[i] = uint16_t(Bits(ring[i]) >> 16);
      else host[i] = ring[i];
    }
    auto* k = arena.UploadVector(host);
    auto* v = k + size_t(window) * width;
    auto* ck = arena.UploadVector(std::vector<Kv>(size_t(2 * n) * pitch));
    auto* cv = ck + size_t(n) * pitch;
    InklingKvConvClipKernel<Kv><<<dim3(kv_heads, n), 256>>>(k_lin, v_lin, nullptr, nullptr, wk, nullptr, wv, nullptr,
        nullptr, nullptr, ck, cv, n, pos, nullptr, kv_heads, hd, heads * hd, 1, window, false, true, 22.627417f, 1e-6f, true,
        nullptr, nullptr, pitch);
    HIP_OK(hipGetLastError());
    std::vector<uint32_t> result;
    auto add = [&](const std::vector<float>& x) { for (float f : x) result.push_back(Bits(f)); };
    for (bool flash : {true, false}) {
      HIP_OK(hipMemset(out, 0xff, size_t(n) * heads * hd * 4));
      if (flash) {
        LaunchInklingAttnFlashT<kFlashRounded, true, Kv>(q, k, v, ck, cv, rel, proj, sinks, gate, n, pos, heads, kv_heads,
            window, window, window, false, true, out, nullptr, pitch);
      } else {
        InklingAttnPrefillWmmaKernel<Kv><<<dim3(heads, (n + 15) / 16), 128>>>(q, k, v, ck, cv, bias, sinks, gate, n, pos,
            heads, kv_heads, window, window, window, false, true, out, pitch);
      }
      HIP_OK(hipGetLastError());
      add(Read(out, size_t(n) * heads * hd));
    }
    // Mini's eight heads catch a wrong KV stride or a missing head offset in either launcher.
    constexpr int slots = 2, rows = 4, parts = 7;
    SlotPointers<Kv> ks{{k, v}}, vs{{v, k}};
    SlotBatchMeta8 meta{{511, 991}, {window, window}};
    auto* partial = up(size_t(slots * rows * heads * parts) * kSplitPartStride, 0.0f);
    if constexpr (std::is_same_v<Kv, float>) {
      InklingAttnGatedSlotsKernel<true, Kv><<<dim3(heads, slots), 256>>>(q, ks, vs, bias, sinks, gate, meta, nullptr,
          slots, heads, kv_heads, hd, window, window, true, true, out);
    } else {
      LaunchGatedSlotsGqa3(q, ks, vs, bias, sinks, gate, meta, nullptr, slots, kv_heads, window, window, true, out, nullptr);
    }
    HIP_OK(hipGetLastError());
    add(Read(out, size_t(slots) * heads * hd));
    HIP_OK(hipMemset(out, 0xff, size_t(slots * rows * heads * hd) * sizeof(float)));
    if constexpr (std::is_same_v<Kv, float>) {
      for (int b = 0; b < slots; ++b) {
        const size_t first = size_t(b * rows * heads);
        LaunchSplitFlash(q + first * hd, ks.ptr[b], vs.ptr[b], rel + first * dr, proj, sinks + first, gate + first * hd,
                         rows, meta.pos[b], nullptr, heads, kv_heads, window, window, parts, true, partial,
                         out + first * hd, nullptr);
      }
    } else {
      LaunchVerifySlotsFlash(q, ks, vs, {}, {}, rel, proj, sinks, gate, meta, slots, rows, kv_heads, window, window,
                             true, parts, partial, out, nullptr);
    }
    add(Read(out, size_t(slots * rows * heads * hd)));
    InklingCommitSwaChunkKernel<Kv><<<dim3(width / 256, n), 256>>>(ck, cv, k, v, pos, nullptr, 0, n, width, window, pitch);
    HIP_OK(hipGetLastError());
    for (Kv x : Read(k, host.size())) {
      if constexpr (sizeof(Kv) == 2) result.push_back(uint32_t(x) << 16);
      else result.push_back(Bits(x));
    }
    return result;
  };
  const auto f = run.template operator()<float>();
  const auto h = run.template operator()<uint16_t>();
  Require(f.size() == h.size(), "padded chunk sizes");
  size_t changed = 0;
  const size_t ring_at = f.size() - ring.size();
  for (size_t i = 0; i < f.size(); ++i) {
    Require(f[i] == h[i], "padded chunk differs at " + std::to_string(i));
    if (i >= ring_at) changed += f[i] != Bits(ring[i - ring_at]);
    else Require((f[i] & 0x7f800000u) != 0x7f800000u, "padded chunk output is not finite");
  }
  Require(changed > size_t(n) * width, "the commit must replace ring rows");
  std::printf("PASS: padded sliding chunk matches (%zu values, pitch 1088 and 1152)\n", f.size());
}

// The transpose writes one half per lane at a fixed key. Eight adjacent
// vectors must reach eight different bank groups, without aliasing rows.
static void TestPackedValueBanks() {
  bool seen[kFlashHd]{};
  for (int element = 0; element < 8; ++element) {
    for (int base = 0; base < kFlashHd; base += 64) {
      unsigned banks = 0;
      for (int lane = 0; lane < 8; ++lane) {
        const int row = PackedValueRow(base + 8 * lane + element);
        Require(row >= 0 && row < kFlashHd && !seen[row], "invalid packed value permutation");
        seen[row] = true;
        const int bank = (row * (kFlashBn + 8) / 2) % 32;
        Require(!(banks & (1u << bank)), "packed value bank conflict");
        banks |= 1u << bank;
      }
    }
  }
}

int main() try {
  TestPackedValueBanks();
  TestElements();
  TestWriter();
  TestJoinedClip();
  TestPaddedChunk();
  TestReaders();
  std::puts("ALL INKLING2 KV FORMAT TESTS PASSED");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
