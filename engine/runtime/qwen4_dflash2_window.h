#pragma once

#include <algorithm>
#include <array>

namespace crucible::qwen4 {

inline constexpr int kDFlashBlock = 8;
inline constexpr int kDFlashProposals = kDFlashBlock - 1;  // 7
inline constexpr int kDFlashWindow = 2048;
static_assert((kDFlashWindow & (kDFlashWindow - 1)) == 0);

// A checkpoint carries target state only. Track the contiguous suffix of draft KV actually
// written after a resume or a slot reassignment. A gap must never expose old ring entries.
struct DFlashWindow {
  int end = 0;
  int valid = 0;

  int Rows(int pos) const { return end == pos ? valid : 0; }
  bool CanExtend(int live) const { return valid > 0 && end == live; }
  void Commit(int pos, int count) {
    valid = std::min(kDFlashWindow, Rows(pos) + count);
    end = pos + count;
  }
};

// Only the tail of an uninterrupted prompt can contribute to the first block.
constexpr int DFlashPromptSkip(int pos, int rows, int prompt_end) {
  return std::clamp(prompt_end - pos - kDFlashWindow, 0, rows);
}

struct DFlashGraphKey {
  int slot, splits, width;
  int block_size = kDFlashBlock;
  bool operator==(const DFlashGraphKey&) const = default;
};

// Move each hit to the front. A miss releases only the oldest executable.
template <class Handle>
class DFlashGraphCache {
  struct Entry { DFlashGraphKey key{}; Handle exec{}; };
  std::array<Entry, 8> entries_{};
 public:
  Handle& Get(DFlashGraphKey key) {
    auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.key == key; });
    if (it == entries_.end()) {
      --it;
      *it = Entry{key};
    }
    std::rotate(entries_.begin(), it, it + 1);
    return entries_.front().exec;
  }
  void Clear() { entries_ = {}; }
};

}  // namespace crucible::qwen4
