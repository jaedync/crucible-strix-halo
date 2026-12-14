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

// Bounded, lazily allocated O(1) host suffix matcher stacked ahead of MTP and DFlash2.
// Keeps a fixed sliding window of the most recent `max_window` tokens in a circular ring with flat open-chained
// hash tables (zero per-token heap nodes, deterministic eviction, exact reverse-order Truncate() rollback).
// Primary index is keyed on `min_match` tokens (matching LookupDraft over the live window); when min_match > 4,
// a secondary 4-gram index supports StackedDraft() so coding-agent edit/refactor runs chain copies with zero GPU
// draft cost while ObserveCopy() backs off steeply on non-copy prose.
// Memory footprint once allocated (at default max_window=32768 -> cap=65536, table_size=32768):
//   - min_match > 4 (dual table, default min_match=8): 2,621,440 bytes (2.50 MiB exact)
//   - min_match <= 4 (single table):                   1,441,792 bytes (1.375 MiB exact)
class LookupIndex {
 public:
  static constexpr size_t kDefaultWindow = 32768;
  static constexpr size_t kMaxWindow = size_t(1) << 24;
  static constexpr int kShortAnchor = 4;

  static constexpr size_t ExpectedMemoryBytes(int min_match, size_t max_window = kDefaultWindow) {
    const size_t lo = size_t(min_match > 0 ? min_match : 1) + 2;
    const size_t win = max_window < lo ? lo : (max_window > kMaxWindow ? kMaxWindow : max_window);
    const size_t cap = NextPow2(win + 1);
    const size_t table_size = cap < kMaxBuckets ? cap : kMaxBuckets;
    const size_t ring_bytes = cap * sizeof(int);
    const size_t one_table =
        cap * (sizeof(int64_t) + sizeof(uint32_t) + sizeof(uint16_t)) + table_size * sizeof(int64_t);
    return ring_bytes + (min_match > kShortAnchor ? 2 * one_table : one_table);
  }

  explicit LookupIndex(int min_match = 8, size_t max_window = kDefaultWindow)
      : min_(min_match),
        window_(std::clamp(max_window, size_t(min_match > 0 ? min_match : 1) + 2, kMaxWindow)),
        stacked_min_(std::min(min_match, kStackedInit)) {
    if (min_match < 1) throw std::invalid_argument("lookup minimum must be positive");
    cap_ = NextPow2(window_ + 1);
    mask_ = cap_ - 1;
    table_size_ = std::min<size_t>(cap_, kMaxBuckets);
    table_mask_ = table_size_ - 1;
    has_short_ = (min_ > kShortAnchor);
  }

  void Append(std::span<const int> tokens) {
    if (tokens.empty()) return;
    EnsureAllocated();
    for (const int token : tokens) {
      const size_t end = total_len_;
      const size_t slot = end & mask_;
      ring_[slot] = token;
      // Primary min_-gram key over [end - min_, end) if all min_ preceding tokens are live.
      if (end >= window_start_ + size_t(min_)) {
        const uint64_t h = HashAt(end, min_);
        const uint16_t b = uint16_t(h & table_mask_);
        prev_[slot] = buckets_[b];
        tag_[slot] = uint32_t(h >> 32);
        bidx_[slot] = b;
        buckets_[b] = int64_t(end);
      } else {
        prev_[slot] = -1;
        tag_[slot] = 0;
        bidx_[slot] = kNoBucket;
      }
      if (has_short_) {
        if (end >= window_start_ + size_t(kShortAnchor)) {
          const uint64_t h4 = HashAt(end, kShortAnchor);
          const uint16_t b4 = uint16_t(h4 & table_mask_);
          prev4_[slot] = buckets4_[b4];
          tag4_[slot] = uint32_t(h4 >> 32);
          bidx4_[slot] = b4;
          buckets4_[b4] = int64_t(end);
        } else {
          prev4_[slot] = -1;
          tag4_[slot] = 0;
          bidx4_[slot] = kNoBucket;
        }
      }
      ++total_len_;
      if (total_len_ > window_ && total_len_ - window_ > window_start_) {
        window_start_ = total_len_ - window_;
      }
    }
  }

  // Exact rollback on draft rejection or conversation rewind.
  void Truncate(size_t new_size) {
    if (new_size >= total_len_) return;
    if (new_size == 0) {
      Clear();
      return;
    }
    if (new_size < window_start_) {
      window_start_ = new_size;
      total_len_ = new_size;
      if (!buckets_.empty()) std::fill(buckets_.begin(), buckets_.end(), int64_t(-1));
      if (!buckets4_.empty()) std::fill(buckets4_.begin(), buckets4_.end(), int64_t(-1));
      return;
    }
    for (size_t pos = total_len_; pos > new_size; --pos) {
      const size_t end = pos - 1;
      const size_t slot = end & mask_;
      const uint16_t b = bidx_[slot];
      if (b != kNoBucket && buckets_[b] == int64_t(end)) buckets_[b] = prev_[slot];
      if (has_short_) {
        const uint16_t b4 = bidx4_[slot];
        if (b4 != kNoBucket && buckets4_[b4] == int64_t(end)) buckets4_[b4] = prev4_[slot];
      }
    }
    total_len_ = new_size;
  }

  void Clear() {
    total_len_ = 0;
    window_start_ = 0;
    direct_min_ = kTrusted;
    stacked_min_ = std::min(min_, kStackedInit);
    if (!buckets_.empty()) std::fill(buckets_.begin(), buckets_.end(), int64_t(-1));
    if (!buckets4_.empty()) std::fill(buckets4_.begin(), buckets4_.end(), int64_t(-1));
  }

  std::vector<int> Draft(int depth, int max_match = 32) const {
    if (depth <= 0 || LiveSize() <= size_t(min_)) return {};
    const auto [end, length] = Find(max_match, -1, int(LiveSize()), min_, false);
    if (end < 0) return {};
    const size_t copy_len = std::min<size_t>(size_t(depth), total_len_ - size_t(end));
    std::vector<int> out;
    out.reserve(copy_len);
    for (size_t i = 0; i < copy_len; ++i) out.push_back(ring_[(size_t(end) + i) & mask_]);
    return out;
  }

  // A neural first token can select an older occurrence of the same suffix. Neither the
  // predicted token nor an overlapping LZ copy enters history until the target verifies it.
  std::vector<int> Continue(int depth, int first = -1) const {
    if (depth < 1 || LiveSize() <= size_t(min_)) return {};
    return Copy(Find(kMatchLimit, first, kProbeLimit, min_, false), depth);
  }

  // A long match can replace the neural head. After a miss require stronger evidence
  // until a verified copy succeeds again. Short matches still use the neural check.
  std::vector<int> Direct(int depth) const {
    if (depth < 2 || LiveSize() <= size_t(min_)) return {};
    const auto match = Find(kMatchLimit, -1, kProbeLimit, min_, false);
    if (match.length < direct_min_) return {};
    return Copy(match, depth);
  }

  // Adaptive host suffix drafter stacked ahead of MTP and DFlash2: uses a 4-gram anchor
  // when min_ > 4 so coding-agent edit/refactor prompts chain verbatim copies at zero GPU
  // draft cost, while ObserveCopy() raises stacked_min_ steeply on prose misses.
  std::vector<int> StackedDraft(int depth) const {
    if (depth < 2) return {};
    const bool use_short = has_short_ && stacked_min_ < min_;
    const int anchor = use_short ? kShortAnchor : min_;
    if (LiveSize() <= size_t(anchor)) return {};
    const auto match = Find(kMatchLimit, -1, kProbeLimit, stacked_min_, use_short);
    if (match.length < stacked_min_) return {};
    return Copy(match, depth);
  }

  void ObserveCopy(int proposed, int accepted) {
    if (proposed < 2) return;
    if (accepted == proposed) direct_min_ = kTrusted;
    else if (accepted * 2 < proposed) direct_min_ = kCautious;

    if (min_ < kShortAnchor) return;  // explicit small min_match keeps fixed threshold
    if (accepted >= 2 && accepted * 2 >= proposed) {
      stacked_min_ = std::min(min_, kStackedFast);
    } else if (accepted * 2 < proposed) {
      if (stacked_min_ < 8) stacked_min_ = 10;
      else if (stacked_min_ < 12) stacked_min_ = 14;
      else stacked_min_ = 18;
    }
  }

  bool Empty() const { return LiveSize() == 0; }
  // Caller must ensure !Empty() (LiveSize() > 0).
  int Back() const { return ring_[(total_len_ - 1) & mask_]; }
  size_t Size() const { return total_len_; }
  size_t LiveSize() const { return total_len_ - window_start_; }
  size_t WindowCapacity() const { return window_; }
  int StackedMin() const { return stacked_min_; }
  size_t MemoryBytes() const {
    return ring_.capacity() * sizeof(int) + prev_.capacity() * sizeof(int64_t) +
           tag_.capacity() * sizeof(uint32_t) + bidx_.capacity() * sizeof(uint16_t) +
           buckets_.capacity() * sizeof(int64_t) + prev4_.capacity() * sizeof(int64_t) +
           tag4_.capacity() * sizeof(uint32_t) + bidx4_.capacity() * sizeof(uint16_t) +
           buckets4_.capacity() * sizeof(int64_t);
  }

 private:
  static constexpr int kProbeLimit = 16, kMatchLimit = 32;
  static constexpr int kTrusted = 12, kCautious = 24;
  static constexpr int kStackedInit = 6, kStackedFast = 4;
  static constexpr size_t kMaxBuckets = 32768;  // fits uint16_t with kNoBucket = 0xFFFF
  static constexpr uint16_t kNoBucket = 0xFFFFu;

  static constexpr size_t NextPow2(size_t v) {
    size_t p = 64;
    while (p < v) p <<= 1;
    return p;
  }

  void EnsureAllocated() {
    if (!ring_.empty()) return;
    ring_.assign(cap_, 0);
    prev_.assign(cap_, -1);
    tag_.assign(cap_, 0);
    bidx_.assign(cap_, kNoBucket);
    buckets_.assign(table_size_, -1);
    if (has_short_) {
      prev4_.assign(cap_, -1);
      tag4_.assign(cap_, 0);
      bidx4_.assign(cap_, kNoBucket);
      buckets4_.assign(table_size_, -1);
    }
  }

  struct Match { int64_t end = -1; int length = 0; };

  Match Find(int max_match, int first, int probes, int req_min, bool use_short) const {
    if (ring_.empty()) return {};
    const int anchor = use_short ? kShortAnchor : min_;
    if (LiveSize() <= size_t(anchor)) return {};
    const uint64_t h = HashAt(total_len_, anchor);
    const uint16_t b = uint16_t(h & table_mask_);
    const uint32_t want_tag = uint32_t(h >> 32);
    const auto& buckets = use_short ? buckets4_ : buckets_;
    const auto& prev = use_short ? prev4_ : prev_;
    const auto& tag = use_short ? tag4_ : tag_;
    const int64_t min_valid_end = int64_t(window_start_ + size_t(anchor));
    const bool full_scan = (probes >= int(LiveSize()));
    int hops_left = full_scan ? int(LiveSize()) : std::max(probes * 4, 64);
    Match best;
    // Newest first. Check the entire suffix within the live window even on a hash hit.
    for (int64_t end = buckets[b]; end >= min_valid_end && probes > 0 && hops_left-- > 0;
         end = prev[size_t(end) & mask_]) {
      if (tag[size_t(end) & mask_] != want_tag) continue;
      --probes;
      if (first >= 0 && ring_[size_t(end) & mask_] != first) continue;
      const int avail = int(std::min<size_t>(size_t(max_match), size_t(end) - window_start_));
      int length = 0;
      while (length < avail &&
             ring_[(size_t(end) - size_t(length) - 1) & mask_] ==
                 ring_[(total_len_ - size_t(length) - 1) & mask_]) {
        ++length;
      }
      if (length < req_min || length <= best.length) continue;
      best = {end, length};
      if (length == max_match) break;
    }
    return best;
  }

  std::vector<int> Copy(Match match, int depth) const {
    if (match.end < 0) return {};
    const size_t period = total_len_ - size_t(match.end);
    std::vector<int> out;
    out.reserve(size_t(depth));
    for (int i = 0; i < depth; ++i)
      out.push_back(ring_[(size_t(match.end) + size_t(i) % period) & mask_]);
    return out;
  }

  // FNV-1a over the `len` tokens before `end` inside the ring.
  uint64_t HashAt(size_t end, int len) const {
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = end - size_t(len); i < end; ++i)
      hash = (hash ^ uint32_t(ring_[i & mask_])) * 1099511628211ull;
    return hash;
  }

  int min_;
  size_t window_;
  size_t cap_ = 0;
  size_t mask_ = 0;
  size_t table_size_ = 0;
  size_t table_mask_ = 0;
  bool has_short_ = false;
  size_t total_len_ = 0;
  size_t window_start_ = 0;
  int direct_min_ = kTrusted;
  int stacked_min_ = kStackedInit;
  std::vector<int> ring_;
  std::vector<int64_t> prev_, buckets_;
  std::vector<uint32_t> tag_;
  std::vector<uint16_t> bidx_;
  std::vector<int64_t> prev4_, buckets4_;
  std::vector<uint32_t> tag4_;
  std::vector<uint16_t> bidx4_;
};
static_assert(LookupIndex::ExpectedMemoryBytes(8, LookupIndex::kDefaultWindow) == 2621440u,
              "default dual-table LookupIndex footprint is 2.50 MiB (2,621,440 bytes)");
static_assert(LookupIndex::ExpectedMemoryBytes(4, LookupIndex::kDefaultWindow) == 1441792u,
              "single-table LookupIndex footprint is 1.375 MiB (1,441,792 bytes)");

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
