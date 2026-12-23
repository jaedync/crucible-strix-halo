// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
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
  const double ud = static_cast<double>(u);
  if (!(std::isfinite(p_draft_token) && std::isfinite(q_draft_token) && std::isfinite(ud))) return false;
  return ud * static_cast<double>(q_draft_token) < static_cast<double>(p_draft_token);
}

// Residual distribution over the vocab, unnormalized: max(p[v] - q(v), 0). Returns Z (its sum).
inline double DFlashResidual(const float* p, int vocab, const int* cand_ids, const float* q_row, int K,
                             std::vector<double>* out) {
  out->assign(size_t(vocab), 0.0);
  for (int v = 0; v < vocab; ++v) (*out)[size_t(v)] = p[v];
  for (int c = 0; c < K; ++c) (*out)[size_t(cand_ids[c])] -= q_row[c];
  double z = 0.0;
  for (auto& x : *out) {
    x = x > 0.0 ? x : 0.0;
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
  if (p.empty() || ids.size() != q.size() || size_t(choice) >= q.size() ||
      !(std::isfinite(q[choice]) && q[choice] > 0.0f))
    throw std::invalid_argument("invalid sparse draft choice");
  if (!(std::isfinite(accept) && accept >= 0.0 && accept <= 1.0) ||
      !(std::isfinite(replacement) && replacement >= 0.0 && replacement <= 1.0))
    throw std::invalid_argument("invalid uniform draw");
  for (size_t i = 0; i < ids.size(); ++i) {
    if (size_t(ids[i]) >= p.size()) throw std::out_of_range("draft candidate outside vocabulary");
    if (!(std::isfinite(q[i]) && q[i] >= 0.0f)) throw std::invalid_argument("invalid sparse draft probability");
    if (std::find(ids.begin(), ids.begin() + i, ids[i]) != ids.begin() + i)
      throw std::invalid_argument("duplicate sparse draft candidate");
  }
  for (float pv : p) {
    if (!(std::isfinite(pv) && pv >= 0.0f)) throw std::invalid_argument("invalid target probability");
  }
  if (DFlashAcceptDraft(p[ids[choice]], q[choice], accept)) return ids[choice];
  const double z = DFlashResidual(p.data(), int(p.size()), ids.data(), q.data(), int(q.size()), &residual);
  if (z > 0.0) {
    double point = replacement * z;
    int last = -1;
    for (int v = 0; v < int(p.size()); ++v) {
      if (residual[v] > 0.0) last = v;
      point -= residual[v];
      if (point < 0.0) return v;
    }
    if (last >= 0) return last;
  }
  // 1-ULP rounding between normalized float32 distributions can leave p <= q everywhere after
  // rejecting u * q >= p. Sample from p itself so zero-mass tokens stay impossible.
  double total_p = 0.0;
  int last_p = -1;
  for (int v = 0; v < int(p.size()); ++v) {
    if (p[v] > 0.0f) {
      total_p += double(p[v]);
      last_p = v;
    }
  }
  if (!(total_p > 0.0) || last_p < 0) throw std::domain_error("empty rejection residual");
  double point = replacement * total_p;
  for (int v = 0; v < int(p.size()); ++v) {
    point -= double(p[v]);
    if (point < 0.0) return v;
  }
  return last_p;
}
}  // namespace crucible::dflash
