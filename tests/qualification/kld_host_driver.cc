// SPDX-License-Identifier: Apache-2.0
// The driver runtime on a 260-token CPU model: tests/test_kld_driver.py sends its wire through kld_capture.py.
// Each logit row is a hash of the whole committed history, so a wrong, missing or repeated commit changes the row.
#include "kld_replay.h"

#include <iostream>

namespace {
using namespace crucible::kld;
constexpr uint32_t kVocab = 260;

std::string Fault() {
  const char* fault = std::getenv("KLD_HOST_FAULT");
  return fault ? fault : "";
}

class HistoryModel {
 public:
  explicit HistoryModel(const Options& options) : checkpoint_(options.checkpoint), exact_(options.Exact()) {}
  void Begin(const Case& c) {
    prompt_ = c.ids.size() == c.prefix ? c.prefix : 0;
    if (Fault() != "stale") length_ = 0;
    if (Fault() != "stale" && Fault() != "residue") history_ = 0x9e3779b97f4a7c15ull;
    for (const Image& image : c.images) Mix(image.sha[0]);
    std::cout << "engine text on stdout\n" << std::flush;
  }
  void Prompt(std::span<const int> ids, std::span<float> row) {
    for (const int id : ids) Push(id);
    Predict(row);
  }
  void Commit(int id, std::span<float> row) {
    Push(Fault() == "argmax" ? argmax_ : id);
    Predict(row);
  }
  size_t Length() const { return length_; }
  std::string Tower() const {
    return TowerDigest(checkpoint_, [](const std::string& name) { return name.starts_with("model.visual."); },
                       "vision_k6.safetensors");
  }
  std::string KvProfile() const { return exact_ ? "pool-fp32.kv-fp16" : "pool-bf16.kv-fp16"; }
  std::string Trunk() const { return "null"; }

 private:
  void Mix(uint64_t x) { history_ = (history_ ^ x) * 0x100000001b3ull; }
  void Push(int id) { Mix(uint64_t(id) + 1); ++length_; }
  void Predict(std::span<float> row) {
    uint64_t x = history_;
    for (float& value : row) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
      value = float(x >> 48) / 4096.f;
    }
    // Exercise the three decoding paths in order: special, text rank, stop.
    if (prompt_) row[length_ == prompt_ ? 2 : length_ == prompt_ + 1 ? 1 : 200] = 20.f;
    if (Fault() == "nan" || (prompt_ && Fault() == "behavior_nan")) row[7] = std::bit_cast<float>(0x7fc00000u);
    argmax_ = int(std::max_element(row.begin(), row.end()) - row.begin());
  }
  fs::path checkpoint_;
  bool exact_;
  size_t prompt_ = 0;
  uint64_t history_ = 0x9e3779b97f4a7c15ull;
  size_t length_ = 0;
  int argmax_ = 0;
};

std::vector<std::string> Letters(const fs::path& path, uint32_t) { return TiktokenBytes(path); }
}  // namespace

int main(int argc, char** argv) {
  static const Family family{"qwen4", kVocab, "tiktoken.model", Letters};
  return DriverMain(argc, argv, family, [](const Options& options) { return std::make_unique<HistoryModel>(options); });
}
