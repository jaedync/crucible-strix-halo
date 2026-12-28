// The serve JSON-line limit and reader. CPU-only, so tests/serve_line_test.cpp compiles it.
//
// The server sends a prompt as token IDs in one line. A line of the old fixed 2 MiB held about 300,000 to 400,000
// prompt IDs, so a 524,288-token YaRN server refused long prompts with HTTP 413. The limit now follows the context:
// 8 bytes a token (the widest ID has 6 digits and a comma) plus 1 MiB for the other fields, never less than 2 MiB.
// Image pixels go in private files, so one limit serves text and image lines. The engine
// reports the value in its ready event ("line_bytes"); the server refuses a longer request before it reaches the engine.
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <poll.h>
#include <unistd.h>

namespace crucible {
// Valid UTF-8 byte sequence length starting at value[pos] (RFC 3629), or 0 if invalid.
inline size_t ValidUtf8SequenceLength(const std::string& value, size_t pos) {
  if (pos >= value.size()) return 0;
  const auto b0 = static_cast<unsigned char>(value[pos]);
  if (b0 < 0x80) return 1;
  const auto is_cont = [&](size_t idx) {
    return idx < value.size() && (static_cast<unsigned char>(value[idx]) & 0xC0) == 0x80;
  };
  if (b0 >= 0xC2 && b0 <= 0xDF) return is_cont(pos + 1) ? 2 : 0;
  if (b0 == 0xE0) {
    if (pos + 2 >= value.size()) return 0;
    const auto b1 = static_cast<unsigned char>(value[pos + 1]);
    return (b1 >= 0xA0 && b1 <= 0xBF && is_cont(pos + 2)) ? 3 : 0;
  }
  if ((b0 >= 0xE1 && b0 <= 0xEC) || (b0 >= 0xEE && b0 <= 0xEF)) {
    return (is_cont(pos + 1) && is_cont(pos + 2)) ? 3 : 0;
  }
  if (b0 == 0xED) {
    if (pos + 2 >= value.size()) return 0;
    const auto b1 = static_cast<unsigned char>(value[pos + 1]);
    return (b1 >= 0x80 && b1 <= 0x9F && is_cont(pos + 2)) ? 3 : 0;
  }
  if (b0 == 0xF0) {
    if (pos + 3 >= value.size()) return 0;
    const auto b1 = static_cast<unsigned char>(value[pos + 1]);
    return (b1 >= 0x90 && b1 <= 0xBF && is_cont(pos + 2) && is_cont(pos + 3)) ? 4 : 0;
  }
  if (b0 >= 0xF1 && b0 <= 0xF3) {
    return (is_cont(pos + 1) && is_cont(pos + 2) && is_cont(pos + 3)) ? 4 : 0;
  }
  if (b0 == 0xF4) {
    if (pos + 3 >= value.size()) return 0;
    const auto b1 = static_cast<unsigned char>(value[pos + 1]);
    return (b1 >= 0x80 && b1 <= 0x8F && is_cont(pos + 2) && is_cont(pos + 3)) ? 4 : 0;
  }
  return 0;
}

// A JSON string literal of value, for the lines that the serve writes.
// Valid multi-byte UTF-8 sequences pass through intact; invalid or truncated high bytes become \ufffd.
inline std::string JsonQuote(const std::string& value) {
  std::string out;
  out.reserve(value.size() + 2);
  out += '"';
  for (size_t i = 0; i < value.size();) {
    const auto c = static_cast<unsigned char>(value[i]);
    if (c == '"' || c == '\\') {
      out += '\\';
      out += static_cast<char>(c);
      ++i;
    } else if (c < 32) {
      char escaped[7];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
      ++i;
    } else if (c < 0x80) {
      out += static_cast<char>(c);
      ++i;
    } else if (const size_t len = ValidUtf8SequenceLength(value, i); len > 0) {
      out.append(value, i, len);
      i += len;
    } else {
      out += "\\ufffd";
      ++i;
    }
  }
  out += '"';
  return out;
}

inline constexpr size_t kServeLineFloorBytes = size_t(2) << 20;
inline constexpr size_t kServeLineTokenBytes = 8;
inline constexpr size_t kServeLineMarginBytes = size_t(1) << 20;

// The stop hook of a tier engine (state_stop.h KeepRunningOnTerm sets it). When set, a reader that would wait for input
// asks it every kServeInputPollMs, and a true answer ends the input as an end of file does. A partial line is dropped.
// Without the hook, the reader blocks in read(2) as before.
using ServeInputStop = bool (*)();
inline ServeInputStop g_serve_input_stop = nullptr;
inline constexpr int kServeInputPollMs = 200;

inline size_t ServeLineBytes(int ctx) {
  return std::max(kServeLineFloorBytes, size_t(std::max(ctx, 0)) * kServeLineTokenBytes + kServeLineMarginBytes);
}

// Reads newline-ended lines from a file descriptor in blocks. The old reader took one character at a time through
// std::cin (about 120 ms for a 3.7 MB line on the test machine, in the time to the first token); this one scans each block with memchr.
// A line longer than the limit keeps its first `limit` bytes, sets `oversized`, and is read to its end, so the next
// line starts clean. A last line without a newline is still a line.
class ServeLineReader {
 public:
  ServeLineReader(int fd, size_t limit) : fd_(fd), limit_(limit), block_(size_t(1) << 16) {}
  size_t Limit() const { return limit_; }

  bool Next(std::string& line, bool& oversized) {
    line.clear();
    oversized = false;
    bool any = false;
    for (;;) {
      if (begin_ == end_ && !Fill()) return any && !stopped_;
      any = true;
      const char* start = block_.data() + begin_;
      const size_t avail = end_ - begin_;
      const void* found = std::memchr(start, '\n', avail);
      const size_t take = found ? size_t(static_cast<const char*>(found) - start) : avail;
      Append(line, oversized, start, take);
      begin_ += take;
      if (found) {
        ++begin_;
        return true;
      }
    }
  }

 private:
  void Append(std::string& line, bool& oversized, const char* data, size_t size) {
    const size_t room = limit_ - std::min(limit_, line.size());
    if (size > room) oversized = true;
    line.append(data, std::min(size, room));
  }
  bool Fill() {
    if (eof_) return false;
    for (;;) {
      if (g_serve_input_stop && !Ready()) {
        if (!g_serve_input_stop()) continue;
        stopped_ = eof_ = true;
        return false;
      }
      const ssize_t n = read(fd_, block_.data(), block_.size());
      if (n > 0) {
        begin_ = 0;
        end_ = size_t(n);
        return true;
      }
      if (n < 0 && errno == EINTR) continue;
      eof_ = true;  // end of input, or a read error: both end the serve loop, as std::cin.get did
      return false;
    }
  }

  // True when a read would not wait (input, end of file or an error), false after kServeInputPollMs without input.
  bool Ready() const {
    pollfd input{fd_, POLLIN, 0};
    const int got = ::poll(&input, 1, kServeInputPollMs);
    return got > 0 || (got < 0 && errno != EINTR);
  }

  int fd_;
  size_t limit_;
  std::vector<char> block_;
  size_t begin_ = 0, end_ = 0;
  bool eof_ = false, stopped_ = false;
};
}  // namespace crucible
