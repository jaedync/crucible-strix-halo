// Numerics mode. CRUCIBLE_EXACT=1 selects option A: every
// switch that selects a non-bitwise path reads as unset, so the output is
// bitwise equal to the named baseline whatever the per-change switches say.
// Unset or 0 is option B: the switches apply, and a non-bitwise change that
// passed the guard may be on by default (NumericsDefaultOn).
// Every numerics switch must be read through these functions; the classified
// list is the kNumerics kind in engine/switches.h, and tools/gates.py
// NUMERICS_SWITCHES must match it (tests/test_numerics_switch.py and
// tests/test_switch_lists.py).
#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "../exl3/head_screen_policy.h"
#include "../exl3/row_policy.h"
#include "cache_storage.h"

namespace crucible {
inline bool NumericsExact() {
  const char* v = crucible::SwitchText("CRUCIBLE_EXACT");
  if (!v || std::string(v) == "0") return false;
  if (std::string(v) == "1") return true;
  // A typo must not silently leave option B on.
  throw std::invalid_argument("CRUCIBLE_EXACT needs 0 or 1");
}

// The switch's environment value, or null in option A.
inline const char* NumericsEnv(SwitchName name) {
  return NumericsExact() ? nullptr : SwitchText(name);
}

// An integer switch; option A keeps the default (the baseline's path).
inline int NumericsInt(SwitchName name, int fallback, int low, int high) {
  return NumericsExact() ? fallback : RowPolicyInt(name, fallback, low, high);
}

// A "1" opt-in switch; unset, empty and "0" are off, and option A keeps it off. Any other text is a typo that
// would leave the candidate path silently off, so it fails like CRUCIBLE_EXACT does.
inline bool NumericsOn(SwitchName name) {
  const char* v = NumericsEnv(name);
  if (!v || !*v || std::string(v) == "0") return false;
  if (std::string(v) == "1") return true;
  throw std::invalid_argument(std::string(name.text()) + " needs 0 or 1");
}

// Checks the text of every opt-in switch (registry kind kNumerics, default "off") once at startup. Two of them are
// read inside function-local statics at the first long prompt, so without this a bad value would fail a request in
// progress (and again at each later long prompt). It also checks the text in option A, where NumericsOn never
// reads it. Each entry point calls it before it builds an engine.
inline void ValidateNumericsSwitches() {
  for (const SwitchInfo& info : kSwitches) {
    if (info.kind != SwitchKind::kNumerics) continue;
    const char* v = SwitchText(info);
    if (std::string_view(info.name) == "CRUCIBLE_GDN_STATE_BF16") {
      if (!v || !*v || std::string(v) == "0" || std::string(v) == "1") continue;
      throw std::invalid_argument("CRUCIBLE_GDN_STATE_BF16 needs 0 or 1");
    }
    if (std::string_view(info.name) == "CRUCIBLE_NEMO_REUSE_REPLY") {
      if (!v || !*v || std::string(v) == "0" || std::string(v) == "1") continue;
      throw std::invalid_argument("CRUCIBLE_NEMO_REUSE_REPLY needs 0 or 1");
    }
    if (std::string_view(info.name) == "CRUCIBLE_HEAD_SCREEN") {
      (void)ResolveHeadScreenMode(v, false);
      continue;
    }
    if (std::string_view(info.default_value) == "auto") {
      (void)ResolveQsaPoolBf16(v, false, false);
      continue;
    }
    if (std::string_view(info.name) == "CRUCIBLE_QSA_KV_QUANT") {
      (void)ResolveQsaKvQuant(v, false);
      continue;
    }
    if (std::string_view(info.default_value) != "off") continue;
    if (!v || !*v || std::string(v) == "0" || std::string(v) == "1") continue;
    throw std::invalid_argument(std::string(info.name) + " needs 0 or 1");
  }
}

// A landed option-B change: on unless the switch is 0, off in option A.
inline bool NumericsDefaultOn(SwitchName name) {
  if (NumericsExact()) return false;
  const char* v = SwitchText(name);
  return !(v && std::string(v) == "0");
}

// A landed option-B integer default: `fallback` when unset, the set value in range otherwise, and `exact` (the
// baseline's value) in option A without a read of the switch.
inline int NumericsDefaultInt(SwitchName name, int fallback, int exact, int low, int high) {
  return NumericsExact() ? exact : RowPolicyInt(name, fallback, low, high);
}

inline const char* NumericsModeText() {
  return NumericsExact() ? "A (CRUCIBLE_EXACT=1: numerics switches ignored, bitwise to the baseline)"
                         : "B (numerics switches and approved non-bitwise defaults apply)";
}

// Runtime CRUCIBLE_QSA_POOL_BF16 resolution: "auto"/unset enables BF16 on EXL3 checkpoints and keeps FP32
// on FP8 checkpoints; "0" forces FP32; "1" forces BF16; CRUCIBLE_EXACT=1 forces FP32 unconditionally
// while still rejecting invalid values.
inline bool QsaPoolBf16FromEnv(bool native_fp8_bf16) {
  ValidateNumericsSwitches();
  const char* raw = NumericsEnv("CRUCIBLE_QSA_POOL_BF16");
  return ResolveQsaPoolBf16(raw, NumericsExact(), native_fp8_bf16);
}

// Runtime CRUCIBLE_GDN_STATE_BF16 resolution: unset enables BF16 on both Qwen4 and Flash-Next
// (when not using persistent GDN); "1" forces BF16; "0" forces FP32; CRUCIBLE_EXACT=1 forces FP32 unconditionally.
inline bool GdnStateBf16FromEnv([[maybe_unused]] bool use_pgdn = false) {
  const char* v = NumericsEnv("CRUCIBLE_GDN_STATE_BF16");
  if (!v || !*v) {
    return !NumericsExact() && !use_pgdn;
  }
  if (std::string(v) == "0") return false;
  if (std::string(v) == "1") return true;
  throw std::invalid_argument("CRUCIBLE_GDN_STATE_BF16 needs 0 or 1");
}

// Runtime CRUCIBLE_QSA_KV_QUANT resolution: "fp16"/unset keeps FP16 K/V (kvl = 0), "q8" enables inline Q8_0-g32
// K/V (kvl = 1, 272 B/head), "q8-q4_1" enables hybrid Q8_0-g32 K + affine Q4_1-g32 V (kvl = 5, 272/160 B/head);
// CRUCIBLE_EXACT=1 forces fp16 (0) unconditionally while still rejecting invalid values.
inline int QsaKvLayoutFromEnv() {
  ValidateNumericsSwitches();
  const char* raw = NumericsEnv("CRUCIBLE_QSA_KV_QUANT");
  return ResolveQsaKvQuant(raw, NumericsExact());
}
// Runtime CRUCIBLE_HEAD_SCREEN resolution: auto/unset/1 enables 2-bit EXL3 lm_head screening in numerics B,
// 0 disables, and CRUCIBLE_EXACT=1 forces disabled unconditionally while still validating invalid values.
inline bool HeadScreenFromEnv(bool* forced = nullptr) {
  ValidateNumericsSwitches();
  const char* raw = NumericsEnv("CRUCIBLE_HEAD_SCREEN");
  if (forced) *forced = raw && std::string_view(raw) == "1";
  return ResolveHeadScreenMode(raw, NumericsExact());
}
// Runtime CRUCIBLE_NEMO_REUSE_REPLY resolution: unset/""/1 reuses committed Nano decode state directly
// across turns (skips FinishTail rebase and 512-token multi-slot cap), 0 rolls back to FinishTail rebase,
// and CRUCIBLE_EXACT=1 disables the numerics switch while exact mode continues reusing exact state directly.
inline bool NemoReuseReplyFromEnv() {
  ValidateNumericsSwitches();
  return NumericsDefaultOn("CRUCIBLE_NEMO_REUSE_REPLY");
}
}  // namespace crucible
