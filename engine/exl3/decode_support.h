// CPU-visible decode capabilities. Dispatch and checkpoint validation share this list.
#pragma once
#include <array>
#include <string>
namespace crucible {
inline constexpr std::array kSupportedDecodeK{2, 3, 4, 5, 6};
// K7 and K8 (the h6_ng8 packs) have their own kernel instantiations (MaxK = kMaxWideDecodeK).
// They are not in kSupportedDecodeK: the ring kernels walk that whole list, and they hold
// K <= kMaxNarrowDecodeK only (lin_ring::kMaxK).
inline constexpr std::array kWideDecodeK{7, 8};
inline constexpr int kMaxNarrowDecodeK = 6, kMaxWideDecodeK = 8;
constexpr bool SupportedDecodeK(int k) {
  for (const int supported : kSupportedDecodeK) if (k == supported) return true;
  return false;
}
constexpr bool WideDecodeK(int k) {
  for (const int wide : kWideDecodeK) if (k == wide) return true;
  return false;
}
// Every width that a dense or expert matrix may have on this engine.
constexpr bool LoadableDecodeK(int k) { return SupportedDecodeK(k) || WideDecodeK(k); }
// Half-integer widths (exllamav3 1.6) by their code 10 KA + 5 (lane_window.h): 25 = K2.5 (routed
// experts of the 2.18, 2.68 h6_ng8 and Qwen4 v2 16GB packs), 35 = K3.5 (3.18, 3.68, Flash-Next sc).
// Only the MoE kernels (MoeFusedKernelWide, kPrefillMoeK7Half, kPrefillMoeK8Half, kPrefillMoeK6Low)
// hold them, so only routed experts may have them.
inline constexpr std::array kHalfDecodeK{25, 35};
constexpr bool HalfDecodeK(int k) {
  for (const int half : kHalfDecodeK) if (k == half) return true;
  return false;
}
// Every width that a routed expert may have.
constexpr bool LoadableExpertK(int k) { return LoadableDecodeK(k) || HalfDecodeK(k); }
// "3.5" for the code 35 (a half width), else the integer.
inline std::string KName(int k) {
  return HalfDecodeK(k) ? std::to_string(k / 10) + ".5" : std::to_string(k);
}

// The MoE widths that the decode kernels hold (MoeFusedKernel, MoeFusedKernelWide; the engine's
// MoeFusedR): routed gate/up have width kr, routed down has width kr_dn (default kr), and the
// shared expert has width ks.
struct MoeWidths {
  int kr, ks, kr_dn;
  constexpr MoeWidths(int routed, int shared) : kr(routed), ks(shared), kr_dn(routed) {}
  constexpr MoeWidths(int routed_gu, int shared, int routed_dn) : kr(routed_gu), ks(shared), kr_dn(routed_dn) {}
  static constexpr MoeWidths Split(int routed_gu, int routed_dn, int shared) {
    return MoeWidths(routed_gu, shared, routed_dn);
  }
  constexpr bool UniformRouted() const { return kr == kr_dn; }
  constexpr bool operator==(const MoeWidths&) const = default;
};
inline constexpr std::array kSupportedMoeWidths{
    MoeWidths{3, 5},              // 3.05
    MoeWidths{4, 6},              // 4.05
    MoeWidths{4, 8},              // 4.18 (h6_ng8): 46 layers
    MoeWidths{5, 8},              // 4.18: 3 layers
    MoeWidths{3, 7},              // 3.18 (h6_ng8): 41 layers with the MTP layer
    MoeWidths{35, 7},             // 3.18: 8 layers; 3.68: 41 layers with the MTP layer
    MoeWidths{4, 7},              // 3.68: 8 layers
    MoeWidths{2, 6},              // 2.18 (h6_ng8): 41 layers with the MTP layer
    MoeWidths{25, 6},             // 2.18: 8 layers; 2.68: 41 layers with the MTP layer
    MoeWidths{3, 6},              // 2.68: 8 layers
    MoeWidths{6, 8},              // Qwen4 ProCreations 4.5/5.05 MTP & 6.05 body
    MoeWidths{4, 5},              // Qwen4 EXL3 v2-24GB: L00..L39
    MoeWidths{25, 5},             // Qwen4 EXL3 v2-16GB: L00..L39
    MoeWidths{4, 4},              // Qwen4 EXL3 v2-24GB/16GB & Flash-Next sc: MTP0
    MoeWidths::Split(3, 5, 8),    // Flash-Next sc 4.05bpw_sc_h8_ng8: L00 (gate/up K3, down K5, shared K8)
    MoeWidths::Split(35, 5, 8),   // Flash-Next sc 4.05bpw_sc_h8_ng8: L01..L07, L09 (gate/up K3.5, down K5, shared K8)
};
constexpr bool SupportedMoeWidths(MoeWidths w) {
  for (const MoeWidths& supported : kSupportedMoeWidths) if (w == supported) return true;
  return false;
}
// Twice the width, so widths compare and sort by value (the code 35 = K3.5 between K3 and K4).
constexpr int WidthHalves(int k) { return HalfDecodeK(k) ? 2 * (k / 10) + 1 : 2 * k; }
// MoeFusedKernel<R, kr> (moe_rows.h): uniform K3 or K4 routed experts with a shared expert of kr + 2.
constexpr bool NarrowMoeWidths(MoeWidths w) {
  return w.UniformRouted() && (w.kr == 3 || w.kr == 4) && w.ks == w.kr + 2;
}
// MoeFusedKernelWide<R, kr, ks, ..., kr_dn>: the engine instantiates one launch for each entry (MoeFusedWideR).
inline constexpr std::array kWideMoeWidths{
    MoeWidths{4, 8},            MoeWidths{5, 8},          MoeWidths{3, 7},
    MoeWidths{35, 7},           MoeWidths{4, 7},          MoeWidths{2, 6},
    MoeWidths{25, 6},           MoeWidths{3, 6},          MoeWidths{6, 8},
    MoeWidths{4, 5},            MoeWidths{25, 5},         MoeWidths{4, 4},
    MoeWidths::Split(3, 5, 8),  MoeWidths::Split(35, 5, 8),
};

// KMAX code of the prefill MoE kernels (prefill_moe.h) that hold K3.5 routed experts next to a K7
// shared expert (3.18, 3.68). They are separate instantiations, so the KMAX 7 kernels keep their code.
inline constexpr int kPrefillMoeK7Half = 75;
// KMAX code of the prefill MoE kernels that hold K3.5 routed gate/up with K5 down and K8 shared
// experts (Flash-Next 4.05bpw_sc_h8_ng8). Separate instantiations, so KMAX 8 keeps its code.
inline constexpr int kPrefillMoeK8Half = 85;
// KMAX code of the prefill MoE kernels that hold K2, K2.5 and K3 routed experts next to a K5 or K6
// shared expert (2.18, 2.68, Qwen4 v2-16GB). Separate instantiations too: the K6 kernels (4.05) keep their code.
inline constexpr int kPrefillMoeK6Low = 65;
// The KMAX of a layer's prefill MoE kernels from the widths of its projections:
// - K3..5 (including uniform K4+K4 MTP0) -> 5; K6 -> 6; K7 (without K6) -> 7; K8 (without K7) -> 8;
// - K3.5 with max K7 (without K6) -> kPrefillMoeK7Half; K3.5 with max K8 (without K6/K7) -> kPrefillMoeK8Half;
// - K2 or K2.5 (without K4/K3.5) with max K5 or K6 -> kPrefillMoeK6Low;
// - 0 when no kernel set holds every width in `widths`.
template <class Widths>
constexpr int PrefillMoeKmax(const Widths& widths) {
  int kmax = 0;
  bool half35 = false, low = false;
  bool has4 = false, has6 = false, has7 = false;
  for (const int k : widths) {
    if (k == 35) half35 = true;
    else if (k == 25 || k == 2) low = true;
    else if (k < 3 || k > kMaxWideDecodeK) return 0;
    else {
      if (k == 4) has4 = true;
      else if (k == 6) has6 = true;
      else if (k == 7) has7 = true;
      if (k > kmax) kmax = k;
    }
  }
  if (kmax == 0) return 0;
  if (half35 && low) return 0;
  if (half35) {
    if (has6) return 0;
    if (kmax == 7) return kPrefillMoeK7Half;
    if (kmax == 8 && !has7) return kPrefillMoeK8Half;
    return 0;
  }
  if (low) {
    if (has4) return 0;
    return (kmax == 5 || kmax == 6) ? kPrefillMoeK6Low : 0;
  }
  if (kmax == 7 && has6) return 0;
  if (kmax == 8 && has7) return 0;
  return kmax < 5 ? 5 : kmax;
}
}  // namespace crucible
