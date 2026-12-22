// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::dflash {
struct Linear {
  std::span<const int> drafts;
  int Child(int row, int token) const {
    return size_t(row) < drafts.size() && drafts[row] == token ? row + 1 : -1;
  }
};

// Draw exactly once per emitted token, never once per sibling. Key the target
// by logical offset, not physical row. Return the last consumed INPUT row:
// the mismatch/bonus is the next anchor, not part of the committed cache.
template<class Window, class Draw, class Emit>
inline int Walk(const Window& window, Draw draw, Emit emit) {
  int row = 0;
  for (int offset = 0;; ++offset) {
    const int token = draw(row, offset);
    const int child = window.Child(row, token);
    if (emit(token, child >= 0) || child < 0) return row;
    row = child;
  }
}

// Lossless verify for one slot (standard speculative sampling with a sparse q over K distinct candidates).
// Accept the draft token when u * q(x) < p(x). On reject, sample from max(p - q, 0) / Z.
template<class Uniform>
inline bool DFlashAcceptDraft(float p_draft_token, float q_draft_token, Uniform u) {
  return u * q_draft_token < p_draft_token;
}

// Residual distribution over the vocab, unnormalized: max(p[v] - q(v), 0). Returns Z (its sum).
inline double DFlashResidual(const float* p, int vocab, const int* cand_ids, const float* q_row, int K,
                             std::vector<double>* out) {
  out->assign(size_t(vocab), 0.0);
  for (int v = 0; v < vocab; ++v) (*out)[size_t(v)] = p[v];
  for (int c = 0; c < K; ++c) (*out)[size_t(cand_ids[c])] -= q_row[c];
  double z = 0.0;
  for (auto& x : *out) {
    x = std::max(x, 0.0);
    z += x;
  }
  return z;
}

// For a primary drawn from q with independent uniforms in [0,1). At each
// visited parent, min(p,q) + (p-q)+ = p. Walk can reuse any child matching
// the residual draw. Never apply this ratio to a ranked or shared-noise draft.
inline int RejectSample(std::span<const float> p, std::span<const int> ids,
                        std::span<const float> q, int choice, double accept,
                        double replacement, std::vector<double>& residual) {
  if (ids.size() != q.size() || size_t(choice) >= q.size() || !(q[choice] > 0))
    throw std::invalid_argument("invalid sparse draft choice");
  for (size_t i = 0; i < ids.size(); ++i) {
    if (size_t(ids[i]) >= p.size()) throw std::out_of_range("draft candidate outside vocabulary");
    if (std::find(ids.begin(), ids.begin() + i, ids[i]) != ids.begin() + i)
      throw std::invalid_argument("duplicate sparse draft candidate");
  }
  if (DFlashAcceptDraft(p[ids[choice]], q[choice], accept)) return ids[choice];
  const double z = DFlashResidual(p.data(), int(p.size()), ids.data(), q.data(), int(q.size()), &residual);
  double point = replacement * z;
  int last = -1;
  for (int v = 0; v < int(p.size()); ++v) {
    if (residual[v] > 0) last = v;
    point -= residual[v];
    if (point < 0) return v;
  }
  if (last < 0) throw std::domain_error("empty rejection residual");
  return last;
}
}  // namespace crucible::dflash
