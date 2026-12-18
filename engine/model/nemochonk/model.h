#pragma once
#include "schema.h"
#include <span>
#include <vector>

namespace crucible::nemochonk {
// A draft and its target race with the same noise at each absolute position.
// Only the target draw can emit a token. A zero temperature disables the race.
struct Race {
  double temperature = 0, margin = 0;
  uint64_t seed = 0;
};
struct Packet {
  static constexpr int capacity = 1024;
  int count;
  struct Item { int id; float value; } items[capacity];
};

// The model publishes new recurrent state only at Commit. Save/Rollback cover speculative GDP writes.
class Model {
 public:
  virtual ~Model() = default;
  virtual int PassRows() const { return kChunk; }
  virtual void Reset() = 0;
  virtual void SetRace(Race) {}
  virtual const Packet* Candidates(int) const { return nullptr; }
  virtual size_t SnapshotBytes(int rows, bool mtp) const = 0;
  virtual void Transfer(int rows, uint8_t* host, bool restore, bool mtp) = 0;
  virtual void Readout() = 0;
  virtual void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) {
    Target(ids,pos,logits);
    Commit(ids,pos,mtp);
  }
  // Backends with different decode arithmetic rebase only the new tail before reuse.
  virtual void SavePrompt() {}
  virtual void FinishTail(std::span<const int>, int, bool) {}
  virtual void Save() = 0;
  virtual void Rollback(std::span<const int> kept, int pos) = 0;
  virtual void Synchronize() = 0;
  // Return one to depth candidates. A close draft decision can shorten the pass.
  virtual std::vector<int> Propose(int token, int pos, int depth) = 0;
  virtual void Target(std::span<const int> tokens, int pos, int logit_rows) = 0;
  virtual void Commit(std::span<const int> tokens, int pos, bool mtp) = 0;
  virtual std::span<const float> Logits(int row) = 0;
  virtual std::span<const int> Greedy() const { return {}; }
};
}  // namespace crucible::nemochonk
