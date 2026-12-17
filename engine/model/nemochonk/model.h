#pragma once
#include "schema.h"
#include <span>
#include <vector>

namespace crucible::nemochonk {
// The model publishes new recurrent state only at Commit. Save/Rollback cover speculative GDP writes.
class Model {
 public:
  virtual ~Model() = default;
  virtual int PassRows() const { return kChunk; }
  virtual void Reset() = 0;
  virtual void Save() = 0;
  virtual void Rollback(std::span<const int> kept, int pos) = 0;
  virtual void Synchronize() = 0;
  virtual std::vector<int> Propose(int token, int pos, int depth) = 0;
  virtual void Target(std::span<const int> tokens, int pos, int logit_rows) = 0;
  virtual void Commit(std::span<const int> tokens, int pos, bool mtp) = 0;
  virtual std::span<const float> Logits(int row) = 0;
  virtual std::span<const int> Greedy() const { return {}; }
};
}  // namespace crucible::nemochonk
