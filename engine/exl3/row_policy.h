// With the R > 1 dense ring (ring_rows.h), 4 lookahead blocks and 24 MiB win
// at every R on tuned packs across headK in {4, 5, 6, 8} and every loadable
// expertK (including packed verify R = 1..kPackedRows). CRUCIBLE_TUNE_ROWS=0
// selects the untuned policy.
#pragma once
#include <array>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "../gfx1151/limits.h"
#include "../switches.h"
#include "decode_support.h"

namespace crucible {
struct RowPolicy {
  int fuse=0, cache=0, state=0, blocks=0, mib=16;
  bool operator==(const RowPolicy&) const = default;
};
constexpr bool RowPolicyTunedWidths(int headK, int expertK) {
  return (headK == 4 || headK == 5 || headK == 6 || headK == 8) && LoadableExpertK(expertK);
}
inline int RowPolicyInt(SwitchName name, int fallback, int low, int high) {
  const char* text=SwitchText(name);
  if (!text) return fallback;
  char* end; errno=0;
  const long value=std::strtol(text,&end,10);
  if (errno || end==text || *end || value<low || value>high)
    throw std::invalid_argument(std::string(name.text())+" needs an integer within "+
                                std::to_string(low)+".."+std::to_string(high));
  return int(value);
}
inline RowPolicy ResolveRowPolicy(int rows, int headK, int expertK) {
  constexpr RowPolicy tuned{3,4,4,4,24};
  constexpr std::array<RowPolicy,8> regular{tuned,tuned,tuned,tuned,tuned,tuned,tuned,tuned};
  RowPolicy policy;
  // Packed verify passes (9..kPackedRows) take the 8-row entry.
  if (RowPolicyInt("CRUCIBLE_TUNE_ROWS",1,0,1) && rows>=1 && rows<=kPackedRows) {
    const int row=rows<8 ? rows : 8;
    // Covers head-K4/K5/K6/K8 packs across all loadable routed expert widths
    // (turboderp 3.17/3.65/4.17, 3.05/4.05/4.08/h6_ng8, ProCreations 4.5/5.05/6.05).
    if (RowPolicyTunedWidths(headK, expertK)) policy=regular[row-1];
  }
  policy.fuse=RowPolicyInt("CRUCIBLE_FUSE",policy.fuse,0,3);
  policy.cache=RowPolicyInt("CRUCIBLE_STATIC_CACHE",policy.cache,0,4);
  policy.state=RowPolicyInt("CRUCIBLE_STATE_CACHE",policy.state,0,6);
  policy.blocks=RowPolicyInt("CRUCIBLE_LOOKAHEAD",policy.blocks,0,8);
  policy.mib=RowPolicyInt("CRUCIBLE_LOOKAHEAD_MIB",policy.mib,1,32);
  if (policy.cache!=0 && policy.cache!=4)
    throw std::invalid_argument("CRUCIBLE_STATIC_CACHE needs 0 or 4");
  if (policy.state!=0 && policy.state!=4 && policy.state!=6)
    throw std::invalid_argument("CRUCIBLE_STATE_CACHE needs 0, 4, or 6");
  return policy;
}
}  // namespace crucible
