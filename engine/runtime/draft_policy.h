// CPU-only proposal helpers. Verification, never a proposal, commits tokens.
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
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

enum class BoundedReadStatus { Ok, OpenOrReadError, NotRegular, TooLarge };

// Non-blocking bounded reader for small host config/vocab files. Rejects FIFOs, directories, and oversized files.
inline BoundedReadStatus ReadRegularFileBounded(const std::string& path, size_t max_bytes, bool follow_symlinks,
                                                std::string& out) {
  out.clear();
  const int flags = O_RDONLY | O_CLOEXEC | O_NONBLOCK | (follow_symlinks ? 0 : O_NOFOLLOW);
  const int fd = ::open(path.c_str(), flags);
  if (fd < 0) {
    return (errno == ELOOP || errno == ENXIO) ? BoundedReadStatus::NotRegular : BoundedReadStatus::OpenOrReadError;
  }
  struct FdGuard {
    int fd;
    ~FdGuard() { if (fd >= 0) ::close(fd); }
  } guard{fd};
  struct stat st{};
  if (::fstat(fd, &st) != 0) return BoundedReadStatus::OpenOrReadError;
  if (!S_ISREG(st.st_mode)) return BoundedReadStatus::NotRegular;
  if (st.st_size < 0) return BoundedReadStatus::OpenOrReadError;
  if (static_cast<uint64_t>(st.st_size) > max_bytes) return BoundedReadStatus::TooLarge;
  out.reserve(static_cast<size_t>(st.st_size));
  std::array<char, 65536> buf{};
  for (;;) {
    const size_t want = std::min(buf.size(), (max_bytes + 1) - out.size());
    const ssize_t n = ::read(fd, buf.data(), want);
    if (n < 0) {
      if (errno == EINTR) continue;
      out.clear();
      return BoundedReadStatus::OpenOrReadError;
    }
    if (n == 0) break;
    out.append(buf.data(), static_cast<size_t>(n));
    if (out.size() > max_bytes) {
      out.clear();
      return BoundedReadStatus::TooLarge;
    }
  }
  return BoundedReadStatus::Ok;
}

// serve --draft-blocks FILE: read and check the head file before the model loads.
inline std::vector<int> ReadServeDraftBlocks(const std::string& path, int limit) {
  std::string text;
  const BoundedReadStatus status = ReadRegularFileBounded(path, kDraftBlocksFileMax, /*follow_symlinks=*/false, text);
  if (status == BoundedReadStatus::NotRegular) throw std::runtime_error("draft-blocks file must be a regular file");
  if (status == BoundedReadStatus::TooLarge) throw std::invalid_argument("draft-blocks file is larger than 64 KiB");
  if (status != BoundedReadStatus::Ok) throw std::runtime_error("draft-blocks file could not be read");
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
inline constexpr uint8_t kLookupTokLineBreak = 1u;
inline constexpr uint8_t kLookupTokBlank = 2u;

// Per-model read-only token class bitset for MIT list-spliced prompt lookup (gufo#1655).
// Shared across all slots (zero per-slot memory overhead).
struct LookupTokenClasses {
  std::vector<uint8_t> flags;
  bool Empty() const { return flags.empty(); }
  bool IsLineBreak(int id) const {
    return id >= 0 && size_t(id) < flags.size() && (flags[size_t(id)] & kLookupTokLineBreak) != 0u;
  }
  bool IsBlank(int id) const {
    return id >= 0 && size_t(id) < flags.size() && (flags[size_t(id)] & kLookupTokBlank) != 0u;
  }
};

// Classify one GPT-2 ByteLevel / raw UTF-8 token piece into line-break and blank flags.
inline uint8_t ClassifyLookupTokenPiece(std::string_view piece) {
  if (piece.empty()) return 0u;
  bool has_nl = false;
  bool all_blank = true;
  for (size_t i = 0; i < piece.size();) {
    const unsigned char b = static_cast<unsigned char>(piece[i]);
    if (b == '\n' || b == '\r') {
      has_nl = true;
      ++i;
      continue;
    }
    if (b == ' ' || b == '\t' || b == '\v' || b == '\f') {
      ++i;
      continue;
    }
    // GPT-2 ByteLevel two-byte UTF-8 encodings for ASCII whitespace:
    //   U+0109 (C4 89) = '\t', U+010A (C4 8A) = '\n', U+010B (C4 8B) = '\v',
    //   U+010C (C4 8C) = '\f', U+010D (C4 8D) = '\r', U+0120 (C4 A0) = ' '.
    if (b == 0xC4u && i + 1 < piece.size()) {
      const unsigned char b2 = static_cast<unsigned char>(piece[i + 1]);
      if (b2 == 0x8Au || b2 == 0x8Du) {
        has_nl = true;
        i += 2;
        continue;
      }
      if (b2 == 0x89u || b2 == 0x8Bu || b2 == 0x8Cu || b2 == 0xA0u) {
        i += 2;
        continue;
      }
    }
    all_blank = false;
    ++i;
  }
  return uint8_t((has_nl ? kLookupTokLineBreak : 0u) | (all_blank ? kLookupTokBlank : 0u));
}

// Parse a JSON vocab object (`{"token": id, ...}`) or a `tokenizer.json` containing `"vocab": { ... }`
// and build LookupTokenClasses once per model. Pure host C++20, zero external JSON dependency.
inline LookupTokenClasses BuildLookupTokenClassesFromVocabJson(std::string_view json, int vocab_size) {
  LookupTokenClasses out;
  if (vocab_size <= 0 || json.empty()) return out;
  size_t pos = 0;
  const size_t n = json.size();
  auto skip_ws = [&] {
    while (pos < n && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
  };
  auto parse_hex4 = [&](uint32_t& cp) -> bool {
    if (pos + 4 > n) return false;
    cp = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = json[pos + size_t(k)];
      cp <<= 4;
      if (c >= '0' && c <= '9') cp |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') cp |= uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') cp |= uint32_t(c - 'A' + 10);
      else return false;
    }
    pos += 4;
    return true;
  };
  auto append_utf8 = [](std::string& dst, uint32_t cp) {
    if (cp <= 0x7Fu) {
      dst.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  };
  auto parse_string = [&](std::string& dst) -> bool {
    skip_ws();
    if (pos >= n || json[pos] != '"') return false;
    ++pos;
    dst.clear();
    while (pos < n) {
      const char c = json[pos++];
      if (c == '"') return true;
      if (c != '\\') {
        dst.push_back(c);
        continue;
      }
      if (pos >= n) return false;
      const char e = json[pos++];
      switch (e) {
        case '"': case '\\': case '/': dst.push_back(e); break;
        case 'b': dst.push_back('\b'); break;
        case 'f': dst.push_back('\f'); break;
        case 'n': dst.push_back('\n'); break;
        case 'r': dst.push_back('\r'); break;
        case 't': dst.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!parse_hex4(cp)) return false;
          append_utf8(dst, cp);
          break;
        }
        default: return false;
      }
    }
    return false;
  };
  // If this looks like tokenizer.json, seek to `"vocab" : {`.
  // Skip flat vocab.json entries whose token string happens to be `"vocab": <id>`.
  size_t search = 0;
  while (true) {
    const size_t vocab_key = json.find("\"vocab\"", search);
    if (vocab_key == std::string_view::npos) {
      pos = 0;
      break;
    }
    pos = vocab_key + 7;
    skip_ws();
    if (pos < n && json[pos] == ':') {
      ++pos;
      skip_ws();
      if (pos < n && json[pos] == '{') break;
    }
    search = vocab_key + 7;
  }
  skip_ws();
  if (pos >= n || json[pos] != '{') return out;
  ++pos;
  out.flags.assign(size_t(vocab_size), 0u);
  std::string key;
  key.reserve(64);
  bool any = false;
  while (pos < n) {
    skip_ws();
    if (pos >= n || json[pos] == '}') break;
    if (!parse_string(key)) break;
    skip_ws();
    if (pos >= n || json[pos] != ':') break;
    ++pos;
    skip_ws();
    const size_t num_start = pos;
    if (pos < n && json[pos] == '-') ++pos;
    while (pos < n && json[pos] >= '0' && json[pos] <= '9') ++pos;
    if (pos > num_start) {
      int id = -1;
      const auto [ptr, ec] = std::from_chars(json.data() + num_start, json.data() + pos, id);
      if (ec == std::errc{} && ptr == json.data() + pos && id >= 0 && id < vocab_size) {
        out.flags[size_t(id)] = ClassifyLookupTokenPiece(key);
        any = true;
      }
    }
    skip_ws();
    if (pos < n && json[pos] == ',') {
      ++pos;
      continue;
    }
    if (pos < n && json[pos] == '}') break;
    break;
  }
  if (!any) out.flags.clear();
  return out;
}

inline LookupTokenClasses LoadLookupTokenClasses(const std::string& checkpoint_dir, int vocab_size) {
  namespace fs = std::filesystem;
  constexpr size_t kMaxTokJsonBytes = 64ull << 20;
  for (const char* rel : {"vocab.json", "tokenizer.json", "tokenizer-compat/tokenizer.json"}) {
    const fs::path p = fs::path(checkpoint_dir) / rel;
    std::string text;
    if (ReadRegularFileBounded(p.string(), kMaxTokJsonBytes, /*follow_symlinks=*/true, text) != BoundedReadStatus::Ok ||
        text.empty()) {
      continue;
    }
    auto parsed = BuildLookupTokenClassesFromVocabJson(text, vocab_size);
    if (!parsed.Empty()) return parsed;
  }
  return {};
}

class LookupIndex {
 public:
  static constexpr size_t kDefaultWindow = 32768;
  static constexpr size_t kMaxWindow = size_t(1) << 24;
  static constexpr int kShortAnchor = 4;
  static constexpr int kSpliceMinRun = 4;
  static constexpr int kSpliceScanMax = 64;
  static constexpr int kSpliceLookback = 24;

  // Fixed-minimum callers never query the second table used by StackedDraft.
  enum class Mode { Stacked, PrimaryOnly };

  static constexpr size_t ExpectedMemoryBytes(int min_match, size_t max_window = kDefaultWindow,
                                              Mode mode = Mode::Stacked) {
    const size_t lo = size_t(min_match > 0 ? min_match : 1) + 2;
    const size_t win = max_window < lo ? lo : (max_window > kMaxWindow ? kMaxWindow : max_window);
    const size_t cap = NextPow2(win + 1);
    const size_t table_size = cap < kMaxBuckets ? cap : kMaxBuckets;
    const size_t ring_bytes = cap * sizeof(int);
    const size_t one_table =
        cap * (sizeof(int64_t) + sizeof(uint32_t) + sizeof(uint16_t)) + table_size * sizeof(int64_t);
    return ring_bytes + (mode == Mode::Stacked && min_match > kShortAnchor ? 2 * one_table : one_table);
  }

  explicit LookupIndex(int min_match = 8, size_t max_window = kDefaultWindow, Mode mode = Mode::Stacked)
      : min_(min_match),
        window_(std::clamp(max_window, size_t(min_match > 0 ? min_match : 1) + 2, kMaxWindow)),
        stacked_min_(std::min(min_match, kStackedInit)) {
    if (min_match < 1) throw std::invalid_argument("lookup minimum must be positive");
    cap_ = NextPow2(window_ + 1);
    mask_ = cap_ - 1;
    table_size_ = std::min<size_t>(cap_, kMaxBuckets);
    table_mask_ = table_size_ - 1;
    has_short_ = mode == Mode::Stacked && min_ > kShortAnchor;
  }

  // Append prompt tokens and build the O(1) prompt-line-end table for list-entry splicing (gufo#1655).
  // `classes` must outlive the LookupIndex (owned by Engine/BatchSpecDecoder).
  void AppendPrompt(std::span<const int> prompt, const LookupTokenClasses* classes) {
    Append(prompt);
    prompt_end_ = total_len_;
    classes_ = classes;
    BuildPromptLines(prompt);
  }

  // The batch decoder already owns an immutable prompt for MTP warm-up.
  void AppendSharedPrompt(const std::shared_ptr<const std::vector<int>>& prompt, const LookupTokenClasses* classes) {
    if (!prompt) throw std::invalid_argument("shared lookup prompt must not be null");
    Append(*prompt);
    prompt_end_ = total_len_;
    classes_ = classes;
    BuildPromptLines(*prompt, prompt);
  }

  void Append(std::span<const int> tokens) {
    if (tokens.empty()) return;
    EnsureAllocated();
    // Truncation never brings expired positions back. Keep absolute offsets for splice and rollback.
    if (tokens.size() > window_) {
      total_len_ += tokens.size() - window_;
      window_start_ = total_len_;
      tokens = tokens.last(window_);
    }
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
    if (new_size < prompt_end_) {
      prompt_end_ = 0;
      ClearPromptLines();
    }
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
    prompt_end_ = 0;
    classes_ = nullptr;
    ClearPromptLines();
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
  // When a prompt list is indexed, an answer-history match whose spliced next list entry starts
  // with `first` proposes the spliced continuation.
  std::vector<int> Continue(int depth, int first = -1, bool allow_splice = true) const {
    if (depth < 1 || LiveSize() <= size_t(min_)) return {};
    const auto match = Find(kMatchLimit, first, kProbeLimit, min_, false);
    if (match.end >= 0) {
      if (allow_splice) {
        auto spliced = TrySplice(match, depth, first);
        if (!spliced.empty()) return spliced;
      }
      return Copy(match, depth);
    }
    if (allow_splice && first >= 0 && !prompt_lines_.empty()) {
      const auto base = Find(kMatchLimit, -1, kProbeLimit, min_, false);
      if (base.end >= 0) {
        auto spliced = TrySplice(base, depth, first);
        if (!spliced.empty()) return spliced;
      }
    }
    return {};
  }

  // A long match can replace the neural head. After a miss require stronger evidence
  // until a verified copy succeeds again. Short matches still use the neural check.
  std::vector<int> Direct(int depth, bool allow_splice = true) const {
    if (depth < 2 || LiveSize() <= size_t(min_)) return {};
    const auto match = Find(kMatchLimit, -1, kProbeLimit, min_, false);
    if (match.length < direct_min_) return {};
    if (allow_splice) {
      auto spliced = TrySplice(match, depth, -1);
      if (!spliced.empty()) return spliced;
    }
    return Copy(match, depth);
  }

  // Adaptive host suffix drafter stacked ahead of MTP and DFlash2: uses a 4-gram anchor
  // when min_ > 4 so coding-agent edit/refactor prompts chain verbatim copies at zero GPU
  // draft cost, while ObserveCopy() raises stacked_min_ steeply on prose misses.
  std::vector<int> StackedDraft(int depth, bool allow_splice = true) const {
    if (depth < 2) return {};
    const bool use_short = has_short_ && stacked_min_ < min_;
    const int anchor = use_short ? kShortAnchor : min_;
    if (LiveSize() <= size_t(anchor)) return {};
    const auto match = Find(kMatchLimit, -1, kProbeLimit, stacked_min_, use_short);
    if (match.length < stacked_min_) return {};
    if (allow_splice) {
      auto spliced = TrySplice(match, depth, -1);
      if (!spliced.empty()) return spliced;
    }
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

  // Copy the live suffix into caller storage. A prompt length in `from` excludes prompt tokens.
  std::span<const int> Tail(std::span<int> out, size_t from = 0) const {
    if (from >= total_len_) return {};
    const size_t count = std::min({out.size(), LiveSize(), total_len_ - from});
    for (size_t i = 0; i < count; ++i) out[i] = ring_[(total_len_ - count + i) & mask_];
    return out.first(count);
  }
  bool Empty() const { return LiveSize() == 0; }
  // Caller must ensure !Empty() (LiveSize() > 0).
  int Back() const { return ring_[(total_len_ - 1) & mask_]; }
  size_t Size() const { return total_len_; }
  size_t LiveSize() const { return total_len_ - window_start_; }
  size_t WindowCapacity() const { return window_; }
  int MinMatch() const { return min_; }
  int StackedMin() const { return stacked_min_; }
  size_t MemoryBytes() const {
    return ring_.capacity() * sizeof(int) + prev_.capacity() * sizeof(int64_t) +
           tag_.capacity() * sizeof(uint32_t) + bidx_.capacity() * sizeof(uint16_t) +
           buckets_.capacity() * sizeof(int64_t) + prev4_.capacity() * sizeof(int64_t) +
           tag4_.capacity() * sizeof(uint32_t) + bidx4_.capacity() * sizeof(uint16_t) +
           buckets4_.capacity() * sizeof(int64_t) + (prompt_tokens_ ? prompt_tokens_->capacity() * sizeof(int) : 0) +
           prompt_lines_.capacity() * sizeof(PromptLine) + line_end_prev_.capacity() * sizeof(int32_t) +
           line_end_buckets_.capacity() * sizeof(int32_t) + line_end_tag_.capacity() * sizeof(uint32_t);
  }

 private:
  static constexpr int kProbeLimit = 16, kMatchLimit = 32;
  static constexpr int kTrusted = 12, kCautious = 24;
  static constexpr int kStackedInit = 6, kStackedFast = 4;
  static constexpr size_t kMaxBuckets = 32768;  // fits uint16_t with kNoBucket = 0xFFFF
  static constexpr uint16_t kNoBucket = 0xFFFFu;
  static constexpr size_t kMaxPromptSpliceTokens = 262144;
  static constexpr size_t kPromptLineBuckets = 4096;

  struct PromptLine {
    uint32_t start = 0;
    uint32_t len = 0;
  };

  static constexpr size_t NextPow2(size_t v) {
    size_t p = 64;
    while (p < v) p <<= 1;
    return p;
  }

  static uint64_t HashSlice(const int* data, size_t len) {
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < len; ++i) hash = (hash ^ uint32_t(data[i])) * 1099511628211ull;
    return hash;
  }

  void ClearPromptLines() {
    prompt_tokens_.reset();
    prompt_lines_.clear();
    line_end_prev_.clear();
    line_end_tag_.clear();
    line_end_buckets_.clear();
  }

  void BuildPromptLines(std::span<const int> prompt, std::shared_ptr<const std::vector<int>> owner = {}) {
    ClearPromptLines();
    if (!classes_ || classes_->Empty() || prompt.size() < size_t(kSpliceMinRun) * 2) return;
    prompt = prompt.last(std::min(prompt.size(), kMaxPromptSpliceTokens));
    const size_t n = prompt.size();
    size_t line_start = 0;
    auto push_line = [&](size_t start, size_t end) {
      while (end > start && classes_->IsBlank(prompt[end - 1])) --end;
      if (end > start) prompt_lines_.push_back({uint32_t(start), uint32_t(end - start)});
    };
    for (size_t i = 0; i < n; ++i) {
      const int tok = prompt[i];
      if (!classes_->IsLineBreak(tok)) continue;
      if (classes_->IsBlank(tok)) {
        push_line(line_start, i);
      } else {
        push_line(line_start, i + 1);
      }
      line_start = i + 1;
    }
    if (line_start < n) push_line(line_start, n);
    if (prompt_lines_.size() < 2) {
      ClearPromptLines();
      return;
    }
    prompt_tokens_ = owner ? std::move(owner) : std::make_shared<const std::vector<int>>(prompt.begin(), prompt.end());
    line_end_buckets_.assign(kPromptLineBuckets, -1);
    line_end_prev_.assign(prompt_lines_.size(), -1);
    line_end_tag_.assign(prompt_lines_.size(), 0u);
    for (size_t j = 0; j + 1 < prompt_lines_.size(); ++j) {
      const PromptLine& ln = prompt_lines_[j];
      if (ln.len < uint32_t(kSpliceMinRun)) continue;
      const uint64_t h = HashSlice(prompt.data() + ln.start + ln.len - kSpliceMinRun, kSpliceMinRun);
      const size_t b = size_t(h) & (kPromptLineBuckets - 1);
      line_end_prev_[j] = line_end_buckets_[b];
      line_end_tag_[j] = uint32_t(h >> 32);
      line_end_buckets_[b] = int32_t(j);
    }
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

  // MIT list-spliced prompt lookup (gufo#1655): when an answer-history copy contains a run of >= kSpliceMinRun tokens
  // ending prompt line j and prompt line j + 1 shares the same non-blank prefix, propose the copied window
  // with entry j + 1 spliced in place of entry j. Returns empty if no splice applies.
  std::vector<int> TrySplice(Match match, int depth, int first) const {
    if (match.end < 0 || depth <= 0 || !classes_ || !prompt_tokens_ || prompt_lines_.size() < 2) return {};
    if (prompt_end_ == 0 || size_t(match.end) < prompt_end_) return {};
    const auto prompt = std::span<const int>(*prompt_tokens_).last(std::min(prompt_tokens_->size(), kMaxPromptSpliceTokens));
    const size_t end_pos = size_t(match.end);
    const size_t avail_fwd = total_len_ - end_pos;
    if (avail_fwd < 2) return {};
    const size_t fwd = std::min<size_t>(avail_fwd, size_t(kSpliceScanMax));
    const size_t max_back = std::min<size_t>(size_t(match.length), end_pos - std::max(window_start_, prompt_end_));
    const size_t back = std::min<size_t>(max_back, size_t(kSpliceLookback));

    int ctx[kSpliceLookback + kSpliceScanMax];
    const size_t ctx_len = back + fwd;
    for (size_t i = 0; i < ctx_len; ++i) ctx[i] = ring_[(end_pos - back + i) & mask_];
    const size_t anchor = back;

    // Require re < ctx_len so the copied window contains the whole field (terminated before window end).
    const size_t min_re = std::max<size_t>(size_t(kSpliceMinRun), anchor + 1);
    for (size_t re = min_re; re < ctx_len; ++re) {
      const uint64_t h = HashSlice(ctx + (re - kSpliceMinRun), kSpliceMinRun);
      const size_t b = size_t(h) & (kPromptLineBuckets - 1);
      const uint32_t want_tag = uint32_t(h >> 32);
      int probes = 16;
      for (int32_t j = line_end_buckets_[b]; j >= 0 && probes-- > 0; j = line_end_prev_[size_t(j)]) {
        if (line_end_tag_[size_t(j)] != want_tag) continue;
        const PromptLine& ln = prompt_lines_[size_t(j)];
        const int* p_cur = prompt.data() + ln.start;
        bool tail_ok = true;
        for (int k = 0; k < kSpliceMinRun; ++k) {
          if (p_cur[ln.len - size_t(kSpliceMinRun) + size_t(k)] != ctx[re - size_t(kSpliceMinRun) + size_t(k)]) {
            tail_ok = false;
            break;
          }
        }
        if (!tail_ok) continue;
        // Extend backwards to the full matched suffix of prompt line j.
        size_t matched = size_t(kSpliceMinRun);
        const size_t max_ext = std::min<size_t>(re, size_t(ln.len));
        while (matched < max_ext && p_cur[ln.len - matched - 1] == ctx[re - matched - 1]) ++matched;
        const size_t rs = re - matched;
        if (rs >= anchor + size_t(depth)) continue;

        const size_t prefix_len = size_t(ln.len) - matched;
        const PromptLine& nxt = prompt_lines_[size_t(j) + 1];
        const int* p_nxt = prompt.data() + nxt.start;
        if (nxt.len <= prefix_len) continue;

        bool prefix_eq = true;
        bool prefix_nonblank = false;
        for (size_t p = 0; p < prefix_len; ++p) {
          if (p_cur[p] != p_nxt[p]) {
            prefix_eq = false;
            break;
          }
          if (!classes_->IsBlank(p_cur[p])) prefix_nonblank = true;
        }
        if (!prefix_eq) continue;
        if (prefix_len == 0) {
          // Bare unprefixed list lines: require a shared non-blank leading token (e.g., "src/").
          const size_t lim = std::min<size_t>(size_t(ln.len), size_t(nxt.len));
          for (size_t p = 0; p < lim && p_cur[p] == p_nxt[p]; ++p) {
            if (!classes_->IsBlank(p_cur[p])) {
              prefix_nonblank = true;
              break;
            }
          }
        }
        if (!prefix_nonblank) continue;

        const int* entry_nxt = p_nxt + prefix_len;
        const size_t entry_nxt_len = size_t(nxt.len) - prefix_len;
        if (entry_nxt_len == 0) continue;
        // Skip identical adjacent entries.
        if (entry_nxt_len == matched && std::equal(entry_nxt, entry_nxt + entry_nxt_len, p_cur + prefix_len))
          continue;

        std::vector<int> out;
        out.reserve(size_t(depth));
        if (rs < anchor) {
          const size_t already = anchor - rs;
          if (entry_nxt_len <= already) continue;
          if (!std::equal(ctx + rs, ctx + anchor, entry_nxt)) continue;
          for (size_t i = already; i < entry_nxt_len && int(out.size()) < depth; ++i) out.push_back(entry_nxt[i]);
        } else {
          for (size_t i = anchor; i < rs && int(out.size()) < depth; ++i) out.push_back(ctx[i]);
          for (size_t i = 0; i < entry_nxt_len && int(out.size()) < depth; ++i) out.push_back(entry_nxt[i]);
        }
        for (size_t i = re; i < ctx_len && int(out.size()) < depth; ++i) out.push_back(ctx[i]);
        if (out.empty()) continue;
        if (first >= 0 && out[0] != first) continue;
        return out;
      }
    }
    return {};
  }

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
  size_t prompt_end_ = 0;
  const LookupTokenClasses* classes_ = nullptr;
  int direct_min_ = kTrusted;
  int stacked_min_ = kStackedInit;
  std::vector<int> ring_;
  std::vector<int64_t> prev_, buckets_;
  std::vector<uint32_t> tag_;
  std::vector<uint16_t> bidx_;
  std::vector<int64_t> prev4_, buckets4_;
  std::vector<uint32_t> tag4_;
  std::vector<uint16_t> bidx4_;
  std::shared_ptr<const std::vector<int>> prompt_tokens_;
  std::vector<PromptLine> prompt_lines_;
  std::vector<int32_t> line_end_prev_, line_end_buckets_;
  std::vector<uint32_t> line_end_tag_;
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
