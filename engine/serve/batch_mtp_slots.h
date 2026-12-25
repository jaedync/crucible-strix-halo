// The MTP state of a slot, as the prefix cache and the PD bridge see it.
#pragma once
#include "batch_mtp_history.h"
#include <cstddef>
#include <cstdint>
#include <optional>

// The MTP side of full-window snapshots (BatchSpecDecoder). For each slot: its MTP
// pair buffers, and the MTP history that the slot's MTP cache and carry hold (batch_mtp_history.h).
struct BatchMtpSlots {
  // The floats of one slot's carry (Carry): one trunk stack row. A checkpoint's carry tail copies this many.
  static constexpr size_t kCarryFloats = size_t(kWide);
  virtual ~BatchMtpSlots() = default;
  virtual float* Stacks(int slot) = 0;
  virtual float* Carry(int slot) = 0;
  // Whether `slot` currently holds a live, request-populated MTP carry row safe to save into a checkpoint.
  virtual bool HasCarry(int slot) const { return false; }
  // Marks `slot`'s carry buffer as restored from a validated End checkpoint for the upcoming Open.
  virtual void RestoredCarry(int slot) {}
  // Pre-device check that `slot` can pair and export a speculative PD prompt without restarting MTP.
  virtual bool CanPairPd(int slot, const crucible::ServeRequest& r) const { return r.spec <= 0; }
  // A host restore or a checkpoint wrote the slot. `held`: the MTP history that the restore wrote (none: target only).
  virtual void Restored(int slot, std::optional<crucible::MtpHeld> held) = 0;
  // The prefilling request on `slot` after prompt row `cursor`: its MTP history, when it is the whole prefix.
  virtual std::optional<crucible::MtpHeld> Live(int slot, size_t cursor) const = 0;
  virtual crucible::MtpHeld Paired(uint64_t id, int slot, size_t cursor) const = 0;
  // The finished request on `slot` keeps a tail of `logical` rows: its pending pairs go through the MTP up to the
  // tail, and the slot then holds the returned MTP history (none: the request did not warm the whole prefix).
  virtual std::optional<crucible::MtpHeld> Settle(int slot, size_t logical) = 0;
};
