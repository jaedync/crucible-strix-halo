// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "trunk_pack.h"
#include "kernels/formats.h"
#include "../../exl3/lin_fused.h"

namespace crucible::nemochonk::trunk {
// The default stream serializes projections. Decode partials and packed WMMA
// inputs have disjoint lifetimes. Counters must stay zero between calls.
inline constexpr int kPanelRows = 512;
inline constexpr size_t kCounters = Aligned(sizeof(unsigned) * (kDenseWidth / 128));
inline constexpr size_t kWorkspace = kPanelRows * kDenseWidth * sizeof(__half);
inline constexpr size_t kScratch = kCounters + kWorkspace;

inline uint64_t Reservation(uint64_t stock, const Pack& pack) {
  Require(stock >= pack.Displaced(), "invalid trunk reservation");
  return stock - pack.Displaced() + pack.Resident() + kScratch;
}

struct Store {
  float *out, *key, *value;
  int stride;
  __device__ void operator()(int r, int c, float x) const {
    // Match the BF16 projection boundary before the activation or residual update.
    const float y = kernels::format::Expand(kernels::format::Bfloat(x));
    if (!key) out[size_t(r) * size_t(stride) + c] = y;
    else if (c < 4096) out[size_t(r) * 4096 + c] = y;
    else if (c < 4352) key[size_t(r) * 256 + c - 4096] = y;
    else value[size_t(r) * 256 + c - 4352] = y;
  }
};

inline void Project(LinJob j, const float* input, float* out, int rows, int stride = 0,
                    float* key = nullptr, float* value = nullptr, bool decode = false) {
  if (!stride) stride = j.O;
  const int max_panel = decode ? 8 : kPanelRows;
  for (int first = 0; first < rows; first += j.R) {
    j.src = input + size_t(first) * size_t(j.I);
    j.R = std::min(max_panel, rows - first);
    Store store{out + size_t(first) * size_t(stride),
                key ? key + size_t(first) * 256 : nullptr,
                value ? value + size_t(first) * 256 : nullptr, stride};
    lin_fused::Apply(j, store, nullptr, !decode);
  }
}

struct GdpInput {
  const LinJob *q = nullptr, *k = nullptr, *v = nullptr, *gate = nullptr;
  void ProjectInto(const float* input, float* dst, int rows, bool decode = false) const {
    constexpr int key = kWidth, value = key + 9216, output_gate = value + 4608;
    constexpr int stride = output_gate + 1536;
    Project(*q, input, dst, rows, stride, nullptr, nullptr, decode);
    Project(*k, input, dst + key, rows, stride, nullptr, nullptr, decode);
    Project(*v, input, dst + value, rows, stride, nullptr, nullptr, decode);
    Project(*gate, input, dst + output_gate, rows, stride, nullptr, nullptr, decode);
  }
};

template<class Storage> class Sidecar {
  Storage arena_, scratch_;
  std::unordered_map<std::string, LinJob> jobs_;
  std::string digest_;
 public:
  const std::string& Digest() const { return digest_; }
  const LinJob* Find(const std::string& name) const {
    if (jobs_.empty()) return nullptr;
    auto it = jobs_.find(name);
    return it == jobs_.end() ? nullptr : &it->second;
  }
  void Load(const std::string& dir, const std::string& root, Layout& schema) {
    const Pack pack;
    const auto expected = pack.ValidateIndex(ReadText(dir + "/" + kIndex));
    File file(dir + "/" + kFile);
    pack.ValidateFile(file);
    VerifyBase(root);
    arena_.Allocate(pack.Resident());
    scratch_.Allocate(kScratch);
    scratch_.Zero(kCounters);
    auto* dst = arena_.Data();
    pack.Upload(file, expected, [&](const Field& field, const void* data) {
      Storage::Upload(dst + field.offset, data, field.bytes);
    });
    auto* work = scratch_.Data() + kCounters;
    for (size_t i = 0; i < pack.matrices.size(); ++i) {
      const auto& m = pack.matrices[i];
      const auto* fields = &pack.tensors[3 * i];
      Require(m.in <= kDenseWidth && m.out <= kDenseWidth &&
              8 * m.splits * m.out * sizeof(float) <= kWorkspace, "invalid trunk scratch size");
      LinJob job{reinterpret_cast<const uint32_t*>(dst + fields[0].offset),
                 reinterpret_cast<const __half*>(dst + fields[1].offset),
                 reinterpret_cast<const __half*>(dst + fields[2].offset),
                 nullptr, reinterpret_cast<__half*>(work), reinterpret_cast<float*>(work), nullptr, nullptr,
                 reinterpret_cast<unsigned*>(scratch_.Data()), 0, m.in, m.out, fields[0].code, m.splits,
                 1, m.in, m.out, kEpiStore};
      Require(jobs_.emplace(m.prefix, job).second, "duplicate trunk projection");
      for (const auto& src : m.sources) {
        schema.at(src + ".weight").resident = false;
        auto scale = schema.find(src + ".qscale_weight");
        if (scale != schema.end()) scale->second.resident = false;
      }
    }
    digest_ = expected;
  }
};
}  // namespace crucible::nemochonk::trunk
