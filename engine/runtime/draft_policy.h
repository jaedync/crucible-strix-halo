// CPU-only proposal helpers. Verification, never a proposal, commits tokens.
#pragma once

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <string>
#include <string_view>
#include <vector>

namespace crucible {

inline bool ValidDraftSelection(const std::vector<int>& ids, int limit) {
  int previous = -1;
  for (int id : ids) {
    if (id <= previous || id >= limit) return false;
    previous = id;
  }
  return !ids.empty();
}

inline std::vector<int> ParseDraftSelection(const std::string& text) {
  std::vector<int> ids;
  for (size_t start = 0;;) {
    const size_t end = text.find(',', start);
    std::string_view field(text.data() + start, (end == std::string::npos ? text.size() : end) - start);
    while (!field.empty() && std::isspace((unsigned char)field.front())) field.remove_prefix(1);
    while (!field.empty() && std::isspace((unsigned char)field.back())) field.remove_suffix(1);
    int value = 0;
    const auto [next, error] = std::from_chars(field.data(), field.data() + field.size(), value);
    if (field.empty() || error != std::errc{} || next != field.data() + field.size())
      throw std::invalid_argument("draft selection must contain comma-separated integers");
    ids.push_back(value);
    if (end == std::string::npos) return ids;
    start = end + 1;
  }
}

// serve --draft-blocks: the block IDs of a served head file. Every fault gives one fixed text, so that
// the startup error never quotes the file.
inline std::vector<int> ServeDraftBlocks(const std::string& text, int limit) {
  if (std::all_of(text.begin(), text.end(), [](char c) { return std::isspace((unsigned char)c); }))
    throw std::invalid_argument("draft-blocks file is empty");
  std::vector<int> blocks;
  try {
    blocks = ParseDraftSelection(text);
  } catch (const std::invalid_argument&) {
    blocks.clear();
  }
  if (!ValidDraftSelection(blocks, limit))
    throw std::invalid_argument("draft-blocks needs sorted unique block IDs in the vocabulary");
  return blocks;
}

// The full selection (1940 blocks) is about 10 KB; a larger file is no head file.
inline constexpr std::size_t kDraftBlocksFileMax = 64 * 1024;

// serve --draft-blocks FILE: read and check the head file before the model loads.
inline std::vector<int> ReadServeDraftBlocks(const std::string& path, int limit) {
  std::error_code error;
  const auto status = std::filesystem::status(path, error);
  if (error || !std::filesystem::exists(status)) throw std::runtime_error("draft-blocks file could not be read");
  if (!std::filesystem::is_regular_file(status)) throw std::runtime_error("draft-blocks file must be a regular file");
  std::ifstream file(path, std::ios::binary);
  std::string text(kDraftBlocksFileMax + 1, '\0');
  if (!file || (!file.read(text.data(), text.size()) && !file.eof()))
    throw std::runtime_error("draft-blocks file could not be read");
  text.resize(file.gcount());
  if (text.size() > kDraftBlocksFileMax) throw std::invalid_argument("draft-blocks file is larger than 64 KiB");
  return ServeDraftBlocks(text, limit);
}

// The serve startup line of a --draft-blocks head: its size and the built-in head's size (one block is 128 head
// rows of token_bytes each), so a memory budget sees what a larger head costs.
inline std::string ServeDraftHeadLine(int blocks, int default_blocks, std::size_t token_bytes) {
  char line[160];
  std::snprintf(line, sizeof line,
                "serve draft head: %d blocks from --draft-blocks, %.2f MB (the built-in head: %d blocks, %.2f MB)",
                blocks, blocks * 128.0 * token_bytes / 1e6, default_blocks, default_blocks * 128.0 * token_bytes / 1e6);
  return line;
}

// Prefer the longest matching suffix, then its latest occurrence. Only copy
// already-known tokens; verification handles mismatches exactly as for MTP.
inline std::vector<int> LookupDraft(const std::vector<int>& history, int depth,
                                    int min_match = 3, int max_match = 32) {
  const int n = static_cast<int>(history.size());
  if (depth <= 0 || min_match <= 0) return {};
  int best_length = min_match - 1, best_end = -1;
  for (int end = n - 1; end >= min_match; --end) {
    int length = 0;
    while (length < std::min(max_match, end) &&
           history[end - length - 1] == history[n - length - 1]) ++length;
    if (length <= best_length) continue;
    best_length = length;
    best_end = end;
    if (length == max_match) break;
  }
  if (best_end < 0) return {};
  return {history.begin() + best_end, history.begin() + best_end + std::min(depth, n - best_end)};
}

// LookupDraft over a growing history, with the same result: a full scan costs about 0.2 ms at 262K tokens, and
// batched serve looks up every speculative request twice per pass. Ends whose preceding min_match tokens hash
// alike are chained, latest first, so a lookup visits only ends that can match.
class LookupIndex {
 public:
  explicit LookupIndex(int min_match = 8) : min_(min_match) {
    if (min_match < 1) throw std::invalid_argument("lookup minimum must be positive");
  }
  void Append(std::span<const int> tokens) {
    for (const int token : tokens) {
      history_.push_back(token);
      // LookupDraft scans ends up to n - 1, so the newest position becomes an end when the next token arrives;
      // its key (the min_match tokens before it) is already known.
      const int end = int(history_.size()) - 1;
      if (end < min_) { previous_.push_back(-1); continue; }
      const auto [head, added] = heads_.try_emplace(Key(end), end);
      previous_.push_back(added ? -1 : head->second);
      head->second = end;
    }
  }
  std::vector<int> Draft(int depth, int max_match = 32) const {
    if (depth <= 0) return {};
    const auto [end, length] = Find(max_match, -1, int(history_.size()));
    if (end < 0) return {};
    return {history_.begin() + end, history_.begin() + end + std::min(depth, int(history_.size()) - end)};
  }

  // A neural first token can select an older occurrence of the same suffix. Neither the
  // predicted token nor an overlapping LZ copy enters history until the target verifies it.
  std::vector<int> Continue(int depth, int first = -1) const {
    if (depth < 1) return {};
    return Copy(Find(kMatchLimit, first, kProbeLimit), depth);
  }

  // A long match can replace the neural head. After a miss require stronger evidence
  // until a verified copy succeeds again. Short matches still use the neural check.
  std::vector<int> Direct(int depth) const {
    if (depth < 2) return {};
    const auto match = Find(kMatchLimit, -1, kProbeLimit);
    if (match.length < direct_min_) return {};
    return Copy(match, depth);
  }
  void ObserveCopy(int proposed, int accepted) {
    if (proposed < 2) return;
    if (accepted == proposed) direct_min_ = kTrusted;
    else if (accepted * 2 < proposed) direct_min_ = kCautious;
  }
  bool Empty() const { return history_.empty(); }
  int Back() const { return history_.back(); }
  size_t Size() const { return history_.size(); }

 private:
  static constexpr int kProbeLimit = 16, kMatchLimit = 32;
  static constexpr int kTrusted = 12, kCautious = 24;
  int direct_min_ = kTrusted;
  struct Match { int end = -1, length = 0; };
  Match Find(int max_match, int first, int probes) const {
    const int n = int(history_.size());
    if (n <= min_) return {};
    const auto head = heads_.find(Key(n));
    if (head == heads_.end()) return {};
    Match best;
    // Newest first. Check the entire suffix even on a hash hit.
    for (int end = head->second; end >= 0 && probes-- > 0; end = previous_[end]) {
      if (first >= 0 && history_[end] != first) continue;
      int length = 0;
      while (length < std::min(max_match, end) && history_[end - length - 1] == history_[n - length - 1]) ++length;
      if (length < min_ || length <= best.length) continue;
      best = {end, length};
      if (length == max_match) break;
    }
    return best;
  }
  std::vector<int> Copy(Match match, int depth) const {
    if (match.end < 0) return {};
    const int period = int(history_.size()) - match.end;
    std::vector<int> out;
    out.reserve(depth);
    for (int i = 0; i < depth; ++i) out.push_back(history_[match.end + i % period]);
    return out;
  }
  // FNV-1a over the min_match tokens before `end`.
  uint64_t Key(int end) const {
    uint64_t hash = 1469598103934665603ull;
    for (int i = end - min_; i < end; ++i) hash = (hash ^ uint32_t(history_[i])) * 1099511628211ull;
    return hash;
  }
  int min_;
  std::vector<int> history_, previous_;
  std::unordered_map<uint64_t, int> heads_;
};

// Tracks which sequence's verified logits currently live in AsyncHead::Logits().
// Any non-overlapped target head write, Truncate(), or Reset() clears it so CopyLogits() never reads stale data.
struct OverlapLogitsState {
  const void* sequence = nullptr;
  size_t length = 0;

  void Set(const void* seq, size_t len) {
    sequence = seq;
    length = len;
  }
  void Clear() {
    sequence = nullptr;
    length = 0;
  }
  bool Matches(const void* seq, size_t len, int rows, int first, int max_rows) const {
    return sequence != nullptr && sequence == seq && length == len && rows + first <= max_rows;
  }
};

}  // namespace crucible
