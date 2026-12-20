// SPDX-License-Identifier: Apache-2.0
// Optional BF16 MTP draft overlay loader for NemoChonk.
// Replaces the 17 BF16 draft-layer tensors (and optionally the FP32 router_biases
// tensor, 18 tensors total) from a single safetensors file while keeping the
// target model, draft vocabulary, and execution widths unchanged.
#pragma once
#include "loader.h"
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace crucible::nemochonk {
class DraftOverlay {
  struct Span {
    size_t start = 0;
    size_t end = 0;
    size_t consumed = 0;
  };
  std::vector<uint8_t> data_;
  std::unordered_map<std::string, Span> tensors_;
  std::string sha256_;
  size_t used_ = 0, expected_ = 0;

  static std::string NormalizeSha256(const std::string& hex) {
    Require(hex.size() == 64, "draft overlay SHA-256 must be 64 hex characters");
    std::string out;
    out.reserve(64);
    for (unsigned char c : hex) {
      Require(std::isxdigit(c) != 0, "draft overlay SHA-256 must be hexadecimal");
      out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
  }

 public:
  DraftOverlay(bool exact, const Layout& schema, const std::string& path = {},
               const std::string& expected_sha256 = {}) {
    Require(expected_sha256.empty() || !path.empty(),
            "--draft-overlay-sha256 requires --draft-overlay");
    if (path.empty()) return;
    Require(!exact, "draft overlay is disabled in exact mode");
    const std::string expected = expected_sha256.empty() ? std::string{} : NormalizeSha256(expected_sha256);
    File file(path);
    constexpr size_t kBf16Bytes = 154179072;
    Require(file.size >= 8 + kBf16Bytes && file.size <= 8 + kHeaderLimit + kBf16Bytes + 512 * 4,
            "invalid draft overlay file length");
    data_.resize(file.size);
    file.Read(0, data_.data(), data_.size());
    Sha256 digest;
    digest.Update(data_.data(), data_.size());
    const auto sha = digest.HexDigest();
    Require(expected.empty() || sha == expected, "draft overlay SHA-256 mismatch");
    uint64_t len = 0;
    std::memcpy(&len, data_.data(), 8);
    Require(len && len <= kHeaderLimit && len <= file.size - 8, "invalid draft overlay header");
    const std::string_view header(reinterpret_cast<const char*>(data_.data() + 8), len);
    const size_t base = 8 + len;
    expected_ = file.size - base;
    auto entries = ParseNemoHeader(header, schema, expected_);
    std::unordered_set<std::string> required = {
        "mtp_linear.weight",
        "mtp_norm.weight",
        "mtp_norm_e.weight",
        "mtp_norm_h.weight",
        "mtp_layers.0.attention.wq.weight",
        "mtp_layers.0.attention.wk.weight",
        "mtp_layers.0.attention.wv.weight",
        "mtp_layers.0.attention.wo.weight",
        "mtp_layers.0.attention_norm.weight",
        "mtp_layers.0.ffn_norm.weight",
        "mtp_layers.0.gate.weight",
        "mtp_layers.0.routed_expert_down_proj.weight",
        "mtp_layers.0.routed_expert_norm.weight",
        "mtp_layers.0.routed_expert_up_proj.weight",
        "mtp_layers.0.shared_experts.w1.weight",
        "mtp_layers.0.shared_experts.w2.weight",
        "mtp_layers.0.shortcut_moe_pre_norm.weight",
    };
    Require(entries.size() == 17 || entries.size() == 18, "incomplete draft overlay");
    bool bias = false;
    for (auto& e : entries) {
      const auto& t = schema.at(e.name);
      Require(t.resident, "nonresident draft tensor");
      if (e.name == "mtp_layers.0.router_biases") {
        Require(!bias && t.dtype == "F32" && t.Bytes() == 512 * 4, "invalid draft router_biases");
        bias = true;
        for (auto i = e.start; i < e.end; i += 4) {
          float x;
          std::memcpy(&x, data_.data() + base + i, 4);
          Require(std::isfinite(x), "nonfinite draft router bias");
        }
      } else {
        Require(t.dtype == "BF16" && required.erase(e.name) == 1, "unexpected draft tensor");
        for (auto i = e.start; i < e.end; i += 2) {
          uint16_t x;
          std::memcpy(&x, data_.data() + base + i, 2);
          Require((x & 0x7f80) != 0x7f80, "nonfinite draft weight");
        }
      }
      tensors_.emplace(e.name, Span{base + e.start, base + e.end, 0});
    }
    Require(required.empty() && expected_ == kBf16Bytes + size_t(bias) * 2048,
            "incomplete draft overlay payload");
    sha256_ = sha;
    std::fprintf(stderr, "nemochonk draft overlay loaded: sha256=%s tensors=%zu router_bias=%d\n",
                 sha256_.c_str(), tensors_.size(), int(bias));
  }

  bool Loaded() const noexcept { return !tensors_.empty(); }
  const std::string& Sha256Hex() const noexcept { return sha256_; }

  const uint8_t* Find(const std::string& name, size_t offset, size_t size) {
    if (tensors_.empty() || !name.starts_with("mtp_")) return nullptr;
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return nullptr;
    auto& s = it->second;
    const size_t len = s.end - s.start;
    Require(offset <= len && size <= len - offset, "draft overlay slice overrun");
    Require(offset == s.consumed, "non-sequential draft overlay read");
    Require(size <= len - s.consumed, "unused or repeated draft overlay weights");
    s.consumed += size;
    used_ += size;
    return data_.data() + s.start + offset;
  }

  void Finish() const {
    Require(used_ == expected_, "unused or repeated draft overlay weights");
  }
};
}  // namespace crucible::nemochonk
