// Block Attention Residuals: each sublayer reads a learned mix of the earlier block sums in place of one running sum.
#pragma once

#include "geometry.h"
#include "ref_ops.h"

#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::kimi_k3 {

struct ResidualRead {
  std::vector<float> norm;        // [hidden] RMSNorm gain, for the score only
  std::vector<float> projection;  // [hidden] one score for each source
};

// Softmax mix of the bank rows and the open sum. The score reads the normalized row. The mix reads the raw row.
inline std::vector<float> ReadResiduals(const ResidualRead& read, std::span<const float> bank,
                                        std::span<const float> open, float eps) {
  const size_t hidden = open.size();
  detail::RequireSize(read.projection.size(), hidden, "the residual projection");
  if (hidden == 0 || bank.size() % hidden != 0)
    throw std::invalid_argument("kimi_k3 reference: the residual bank size is not a multiple of the row size");
  const size_t rows = bank.size() / hidden;
  const auto source = [&](size_t s) { return s < rows ? bank.subspan(s * hidden, hidden) : open; };
  std::vector<float> score(rows + 1);
  for (size_t s = 0; s <= rows; ++s) score[s] = Multiply(read.projection, RmsNorm(source(s), read.norm, eps))[0];
  const float top = *std::max_element(score.begin(), score.end());
  double total = 0.0;
  for (float& p : score) total += p = std::exp(p - top);
  std::vector<double> mix(hidden, 0.0);
  for (size_t s = 0; s <= rows; ++s) {
    const double weight = double(score[s]) / total;
    const std::span<const float> row = source(s);
    for (size_t i = 0; i < hidden; ++i) mix[i] += weight * double(row[i]);
  }
  return {mix.begin(), mix.end()};
}

// The sources of one live token row through the layers. The bank gets the open sum at the start of each block, before the
// attention of that layer, so its first row is the embedding.
class BlockResiduals {
 public:
  BlockResiduals(int block, int layers, float eps, std::vector<float> embedding)
      : block_(block), layers_(layers), eps_(eps), open_(std::move(embedding)) {
    if (block < 1 || layers < 1 || layers > kMaxLayers)
      throw std::invalid_argument("kimi_k3 reference: the residual block or the layer count is out of range");
    if (open_.empty()) throw std::invalid_argument("kimi_k3 reference: the embedding row is empty");
  }

  std::vector<float> AttentionInput(int layer, const ResidualRead& read) const {
    RequireStep(layer, 0);
    return ReadResiduals(read, bank_, open_, eps_);
  }
  std::vector<float> MlpInput(int layer, const ResidualRead& read) const {
    RequireStep(layer, 1);
    return ReadResiduals(read, bank_, open_, eps_);
  }
  std::vector<float> Output(const ResidualRead& read) const {
    if (done_ != 2 * layers_) RefuseOrder();
    return ReadResiduals(read, bank_, open_, eps_);
  }

  // Both checks come first, so a refused output leaves the bank and the step as they were.
  void AddAttention(int layer, std::span<const float> out) {
    RequireStep(layer, 0);
    RequireWidth(out);
    if (layer % block_ == 0) {
      bank_.insert(bank_.end(), open_.begin(), open_.end());
      std::fill(open_.begin(), open_.end(), 0.0f);
    }
    Accumulate(out);
  }
  void AddMlp(int layer, std::span<const float> out) {
    RequireStep(layer, 1);
    RequireWidth(out);
    Accumulate(out);
  }

 private:
  [[noreturn]] static void RefuseOrder() {
    throw std::logic_error("kimi_k3 reference: a residual step is out of order");
  }
  // part 0 is the attention of the layer and part 1 its MLP.
  void RequireStep(int layer, int part) const {
    if (layer < 0 || layer >= layers_ || 2 * layer + part != done_) RefuseOrder();
  }
  void RequireWidth(std::span<const float> out) const {
    detail::RequireSize(out.size(), open_.size(), "a sublayer output");
  }
  void Accumulate(std::span<const float> out) {
    for (size_t i = 0; i < open_.size(); ++i) open_[i] += out[i];
    ++done_;
  }

  int block_, layers_;
  float eps_;
  int done_ = 0;  // sublayers that added their output
  std::vector<float> bank_, open_;
};

}  // namespace crucible::kimi_k3
