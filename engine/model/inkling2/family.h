// Pre-HIP checkpoint family detection for inkling2_loop checkpoints.
// Host only: inspects top-level model_type in config.json without reading weights.
#pragma once

#include <fstream>
#include <optional>
#include <sstream>
#include <string>

#include "../../exl3/safetensors.h"

namespace crucible::inkling2 {

inline constexpr char kModelType[] = "inkling2_loop";

// Returns true iff DIR/config.json is a JSON object whose top-level model_type is "inkling2_loop".
// Nested objects do not count; any read or parse failure returns false so the caller fails closed.
inline bool IsInkling2Checkpoint(const std::string& dir) noexcept {
  try {
    std::ifstream f(dir + "/config.json", std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    st::Scanner s(text, "config.json", /*recover=*/true);
    std::optional<std::string> type;
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "model_type" && s.Peek('"')) {
        type = s.Str();
      } else {
        if (key == "model_type") type.reset();
        s.Skip();
      }
      s.Separator('}');
    }
    s.Expect('}');
    s.Finish();
    return type && *type == kModelType;
  } catch (...) {
    return false;
  }
}

}  // namespace crucible::inkling2
