// the serve JSON-line limit follows the context, and the reader takes a long line whole (serve_line.h).
#include "../engine/serve/serve_line.h"
#include <cassert>
#include <cstdio>
#include <string>
#include <thread>
#include <unistd.h>

namespace {
// Feeds `text` into a pipe from a second thread (a long line does not fit the pipe buffer) and reads it back.
struct Piped {
  int read_end = -1;
  std::thread writer;
  explicit Piped(std::string text) {
    int fds[2];
    assert(pipe(fds) == 0);
    read_end = fds[0];
    writer = std::thread([fd = fds[1], text = std::move(text)] {
      size_t done = 0;
      while (done < text.size()) {
        const ssize_t n = write(fd, text.data() + done, text.size() - done);
        assert(n > 0);
        done += size_t(n);
      }
      close(fd);
    });
  }
  ~Piped() { writer.join(); close(read_end); }
};
}  // namespace

int main() {
  using crucible::ServeLineBytes;
  constexpr size_t kMiB = size_t(1) << 20;
  // The same numbers as server/tests/test_engine_line.py LINE_BYTES: max(2 MiB, 8 bytes a token + 1 MiB).
  assert(ServeLineBytes(32768) == 2 * kMiB);
  assert(ServeLineBytes(262144) == 3 * kMiB);
  assert(ServeLineBytes(524288) == 5 * kMiB);
  assert(ServeLineBytes(1048576) == 9 * kMiB);
  // A prompt that fills the context with the widest IDs (6 digits and a comma) fits, with room for the other fields.
  for (const int ctx : {1, 4096, 262144, 524288, 1048576})
    assert(size_t(ctx) * 7 + 64 * 1024 < ServeLineBytes(ctx));

  const size_t limit = ServeLineBytes(524288);
  const std::string big(3 * kMiB + 17, '7');       // above the old 2 MiB, under the limit
  const std::string huge(limit + 4096, '9');        // above the limit
  {
    Piped input(big + "\n" + huge + "\nshort\n\nlast");
    crucible::ServeLineReader reader(input.read_end, limit);
    std::string line;
    bool oversized = true;
    assert(reader.Next(line, oversized) && !oversized && line == big);
    // An oversized line is consumed to its end, and the next line is read normally.
    assert(reader.Next(line, oversized) && oversized && line.size() == limit);
    assert(reader.Next(line, oversized) && !oversized && line == "short");
    assert(reader.Next(line, oversized) && !oversized && line.empty());
    // A last line with no newline is still a line (as std::cin.get before).
    assert(reader.Next(line, oversized) && !oversized && line == "last");
    assert(!reader.Next(line, oversized));
    assert(!reader.Next(line, oversized));
  }
  {
    // An oversized last line with no newline still reports the error.
    Piped input(huge);
    crucible::ServeLineReader reader(input.read_end, limit);
    std::string line;
    bool oversized = false;
    assert(reader.Next(line, oversized) && oversized);
    assert(!reader.Next(line, oversized));
  }
  {
    // A line of exactly the limit is not oversized; one byte more is.
    Piped input(std::string(limit, 'a') + "\n" + std::string(limit + 1, 'b') + "\n");
    crucible::ServeLineReader reader(input.read_end, limit);
    std::string line;
    bool oversized = true;
    assert(reader.Next(line, oversized) && !oversized && line.size() == limit);
    assert(reader.Next(line, oversized) && oversized);
    assert(!reader.Next(line, oversized));
  }
  {
    // Empty input: no line.
    Piped input("");
    crucible::ServeLineReader reader(input.read_end, limit);
    std::string line;
    bool oversized = false;
    assert(!reader.Next(line, oversized));
  }
  {
    // The stop hook (state_stop.h): with an open input, ready lines are still read; when the hook says stop, the reader
    // ends and drops the partial line. Without the hook it would wait for the rest of that line.
    int fds[2];
    assert(pipe(fds) == 0);
    assert(write(fds[1], "one\npart", 8) == 8);
    static int asked = 0;
    crucible::g_serve_input_stop = [] { return ++asked >= 2; };
    crucible::ServeLineReader reader(fds[0], limit);
    std::string line;
    bool oversized = false;
    assert(reader.Next(line, oversized) && line == "one");
    assert(!reader.Next(line, oversized) && asked == 2);
    assert(!reader.Next(line, oversized) && asked == 2);  // the end stays
    crucible::g_serve_input_stop = nullptr;
    close(fds[0]);
    close(fds[1]);
  }
  {
    // JsonQuote (serve_line.h): valid UTF-8 passes intact; invalid/truncated/overlong/surrogate bytes become \ufffd.
    auto is_valid_utf8 = [](std::string_view s) {
      size_t i = 0;
      while (i < s.size()) {
        const auto b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80) { ++i; continue; }
        auto cont = [&](size_t off) {
          return off < s.size() && (static_cast<unsigned char>(s[off]) & 0xC0) == 0x80;
        };
        if (b0 >= 0xC2 && b0 <= 0xDF && cont(i + 1)) { i += 2; continue; }
        if (b0 == 0xE0 && i + 2 < s.size()) {
          const auto b1 = static_cast<unsigned char>(s[i + 1]);
          if (b1 >= 0xA0 && b1 <= 0xBF && cont(i + 2)) { i += 3; continue; }
        } else if (((b0 >= 0xE1 && b0 <= 0xEC) || (b0 >= 0xEE && b0 <= 0xEF)) && cont(i + 1) && cont(i + 2)) {
          i += 3; continue;
        } else if (b0 == 0xED && i + 2 < s.size()) {
          const auto b1 = static_cast<unsigned char>(s[i + 1]);
          if (b1 >= 0x80 && b1 <= 0x9F && cont(i + 2)) { i += 3; continue; }
        } else if (b0 == 0xF0 && i + 3 < s.size()) {
          const auto b1 = static_cast<unsigned char>(s[i + 1]);
          if (b1 >= 0x90 && b1 <= 0xBF && cont(i + 2) && cont(i + 3)) { i += 4; continue; }
        } else if (b0 >= 0xF1 && b0 <= 0xF3 && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
          i += 4; continue;
        } else if (b0 == 0xF4 && i + 3 < s.size()) {
          const auto b1 = static_cast<unsigned char>(s[i + 1]);
          if (b1 >= 0x80 && b1 <= 0x8F && cont(i + 2) && cont(i + 3)) { i += 4; continue; }
        }
        return false;
      }
      return true;
    };

    using crucible::JsonQuote;
    // Out-of-bounds pos guard in ValidUtf8SequenceLength.
    assert(crucible::ValidUtf8SequenceLength("", 0) == 0);
    assert(crucible::ValidUtf8SequenceLength("abc", 3) == 0);
    assert(crucible::ValidUtf8SequenceLength("abc", 100) == 0);

    // Basic ASCII and control characters.
    assert(JsonQuote("a\n\"b\\c") == "\"a\\u000a\\\"b\\\\c\"");
    assert(JsonQuote(std::string("\0\x1f", 2)) == "\"\\u0000\\u001f\"");

    // Valid 2-, 3-, and 4-byte UTF-8 sequences (including boundary code points) stay intact.
    const std::string valid_utf8 = "caf\xC3\xA9 \xC2\x80 \xDF\xBF \xE0\xA0\x80 \xE2\x82\xAC "
                                   "\xED\x9F\xBF \xEE\x80\x80 \xEF\xBF\xBF \xF0\x90\x80\x80 "
                                   "\xF0\x9F\x9A\x80 \xF4\x8F\xBF\xBF";
    const std::string quoted_valid = JsonQuote(valid_utf8);
    assert(quoted_valid == "\"" + valid_utf8 + "\"");
    assert(is_valid_utf8(quoted_valid));

    // Lone continuations, overlongs, surrogates, >U+10FFFF, and truncated sequences produce valid UTF-8 JSON.
    assert(JsonQuote("\x80") == "\"\\ufffd\"");
    assert(JsonQuote("\xBF") == "\"\\ufffd\"");
    assert(JsonQuote("\xFF") == "\"\\ufffd\"");
    assert(JsonQuote("\xC0\xAF") == "\"\\ufffd\\ufffd\"");
    assert(JsonQuote("\xC1\xBF") == "\"\\ufffd\\ufffd\"");
    assert(JsonQuote("\xC3") == "\"\\ufffd\"");
    assert(JsonQuote("\xE2\x82") == "\"\\ufffd\\ufffd\"");
    assert(JsonQuote("\xE2\x82" "a") == "\"\\ufffd\\ufffda\"");
    assert(JsonQuote("\xC3\xC3\xA9") == "\"\\ufffd\xC3\xA9\"");
    assert(JsonQuote("\xE0\x80\xAF") == "\"\\ufffd\\ufffd\\ufffd\"");
    assert(JsonQuote("\xED\xA0\x80") == "\"\\ufffd\\ufffd\\ufffd\"");
    assert(JsonQuote("\xED\xBF\xBF") == "\"\\ufffd\\ufffd\\ufffd\"");
    assert(JsonQuote("\xF0\x80\x80\x80") == "\"\\ufffd\\ufffd\\ufffd\\ufffd\"");
    assert(JsonQuote("\xF4\x90\x80\x80") == "\"\\ufffd\\ufffd\\ufffd\\ufffd\"");
    assert(JsonQuote("\xF5\x80\x80\x80") == "\"\\ufffd\\ufffd\\ufffd\\ufffd\"");
    assert(JsonQuote("\xF0\x9F\x9A") == "\"\\ufffd\\ufffd\\ufffd\"");

    // Exhaustive single-byte check: every single byte produces strictly valid UTF-8 JSON.
    for (int b = 0; b < 256; ++b) {
      const std::string s(1, static_cast<char>(b));
      const std::string q = JsonQuote(s);
      assert(q.size() >= 2 && q.front() == '"' && q.back() == '"');
      assert(is_valid_utf8(q));
    }
  }
  std::puts("serve_line_test: ok");
  return 0;
}
