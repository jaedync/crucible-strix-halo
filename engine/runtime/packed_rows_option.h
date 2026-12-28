// Rows of one packed verify pass in batch serve (CRUCIBLE_PACKED_ROWS).
#pragma once
#include <stdexcept>
#include <string>
#include "../gfx1151/limits.h"

static_assert(crucible::kMaxRows == 8 && crucible::kPackedRows == 32, "the message names the limits");

namespace crucible {

// Decoders from which an automatic pass may widen above kMaxRows.
// With Lever 1B R > 16 WMMA dense GEMMs + MoeSg on Qwen4, scaling automatic passes by 4 rows per
// decoder (1 anchor + 3 proposals, capped at kPackedRows = 32) keeps every C=4..8 DFlash2 slot at
// cap=3 inside DFlashPacked<2> (avoiding solo-drafter prose regressions at C=4/6 while boosting
// C=6/8 DFlash2 and MTP decode by +10% to +43% on Radeon 8060S).
constexpr int kWideDecoders = 4;
constexpr int kArDecoders = 8;
constexpr int kBatchedMtpDecoders = 9;
constexpr int kDefaultPackedRows = 16;
constexpr int kQwen4AutoRowsPerDecoder = 4;

// Effective row cap for a packed verify pass of `decoders` active streams.
// Automatic mode (wide_from > 0, CRUCIBLE_PACKED_ROWS unset):
//   - decoders == 1: kMaxRows (8)
//   - decoders == 2..3:
//       * Qwen4: kMaxRows (8) at C=2, 24 at C=3 when pass_rows > kMaxRows
//       * Flash-Next: pass_rows (16) at C=2..3 when pass_rows > kMaxRows
//   - decoders >= wide_from (4..16):
//       * Qwen4: min(kPackedRows, max(pass_rows, decoders * 4)) when pass_rows > kMaxRows
//         (16 at C=4, 20 at C=5, 24 at C=6, 28 at C=7, 32 at C=8..16); else kMaxRows / pure AR
//       * Flash-Next: pass_rows (16) at C=4..7, kPackedRows (32) at C=8, decoders (pure AR) at C=9..16
// Fixed mode (wide_from == 0, explicit CRUCIBLE_PACKED_ROWS=8..32): honor pass_rows.
inline constexpr int PackedPassRowCap(int pass_rows, int wide_from, int decoders) {
  if (wide_from <= 0) return pass_rows;
#ifdef QWEN4_MODEL_TARGET
  if (decoders == 3 && pass_rows > kMaxRows) return 24;
  if (decoders >= wide_from && pass_rows > kMaxRows) {
    const int scaled = decoders * kQwen4AutoRowsPerDecoder;
    const int wanted = scaled > pass_rows ? scaled : pass_rows;
    return wanted > kPackedRows ? kPackedRows : wanted;
  }
#else
  if ((decoders == 2 || decoders == 3) && pass_rows > kMaxRows) return pass_rows;
  if (decoders == kArDecoders && decoders >= wide_from)
    return pass_rows > kMaxRows ? kPackedRows : pass_rows;
#endif
  if (decoders >= kArDecoders) return decoders;
  return decoders < wide_from ? kMaxRows : pass_rows;
}

// rows: the row cap of a pass. wide_from: 0 for a fixed cap; else automatic mode (8 at C=1, 16 at C=2..3 on
// Flash-Next, 8 at C=2 and 24 at C=3 on Qwen4, scaling from wide_from).
struct PackedRowsSetting {
  int rows = kMaxRows, wide_from = 0;
  bool operator==(const PackedRowsSetting&) const = default;
};

// Unset or empty: automatic (8 at C=1; 16 at C=2..7 and 32 at C=8 on Flash-Next; 8 at C=2, 24 at C=3, and
// linear decoders * 4 clamped to 16..32 from C=4 on Qwen4; BatchSession::SetPassRows falls back to kMaxRows
// where wide passes cannot run). Otherwise a plain decimal from kMaxRows to kPackedRows (8..32): a fixed cap,
// which needs an engine that runs it (Engine::MaxPassRows). The rows change only how many drafts each request
// proposes, never a request's output.
inline PackedRowsSetting PackedRowsOption(const char* value) {
  if (!value || !*value) return {kDefaultPackedRows, kWideDecoders};
  const std::string text(value);
  int rows = 0;
  for (const char c : text) {
    if (c < '0' || c > '9' || rows > kPackedRows) throw std::invalid_argument("CRUCIBLE_PACKED_ROWS must be 8 to 32");
    rows = rows * 10 + (c - '0');
  }
  if (rows < kMaxRows || rows > kPackedRows) throw std::invalid_argument("CRUCIBLE_PACKED_ROWS must be 8 to 32");
  return {rows, 0};
}

// The serve stderr line for the pass rows: empty for the default (automatic) and for 8 rows, so default stderr
// does not change.
inline std::string PackedRowsNotice(PackedRowsSetting setting) {
  if (setting.rows == kMaxRows || setting.wide_from) return {};
  return "serve: packed verify passes of up to " + std::to_string(setting.rows) + " rows\n";
}

}  // namespace crucible
