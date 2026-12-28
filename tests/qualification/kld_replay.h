// SPDX-License-Identifier: Apache-2.0
// Write side of the offline reference drivers: the KLDGT001 wire of tools/qualification/kld_capture.py, the forced
// replay loop and the greedy behavior tasks. A family driver supplies only the model adapter (see ReplayCase).
#pragma once
#include "kld_bundle.h"

#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <utility>

namespace crucible::kld {
enum class Role : uint32_t { kShip = 2, kExact = 3 };  // kld_rows.py: NATIVE 1, SHIP 2, EXACT 3, FP32 4

// kld_rows.py _header: struct '<8s6I', four digests, zeros to 4096.
struct Header {
  char magic[8] = {'K', 'L', 'D', 'G', 'T', '0', '0', '1'};
  uint32_t version = 1, role = 0, rows = kRows, vocab = 0, stride = 64, dtype = 1;
  Digest source{}, corpus{}, vocabulary{}, build{};
  uint8_t zeros[4096 - 160] = {};
};
// kld_rows.py INDEX: struct '<8I32s'.
struct Row {
  uint32_t row_id = 0, sequence = 0, visible = 0, label = 0, category = 0, phase = 0, turn = 0, step = 0;
  Digest conditioning{};
};
static_assert(sizeof(Header) == 4096 && offsetof(Header, version) == 8 && offsetof(Header, role) == 12 &&
              offsetof(Header, rows) == 16 && offsetof(Header, vocab) == 20 && offsetof(Header, stride) == 24 &&
              offsetof(Header, dtype) == 28 && offsetof(Header, source) == 32 && offsetof(Header, corpus) == 64 &&
              offsetof(Header, vocabulary) == 96 && offsetof(Header, build) == 128 && offsetof(Header, zeros) == 160);
static_assert(sizeof(Row) == 64 && offsetof(Row, sequence) == 4 && offsetof(Row, visible) == 8 &&
              offsetof(Row, label) == 12 && offsetof(Row, category) == 16 && offsetof(Row, phase) == 20 &&
              offsetof(Row, turn) == 24 && offsetof(Row, step) == 28 && offsetof(Row, conditioning) == 32);
constexpr uint64_t BlockBytes(uint64_t vocab) { return sizeof(Header) + kRows * (sizeof(Row) + 4 * vocab); }
static_assert(BlockBytes(248320) == 7950848 && BlockBytes(262144) == 8393216);  // kld_rows.byte_size(8, V)

inline std::array<Row, kRows> Rows(const Case& c) {
  std::array<Row, kRows> out;
  for (uint32_t step = 0; step < kRows; ++step) {
    const uint32_t visible = c.prefix + step;
    out[step] = {c.id * kRows + step, c.id, visible, uint32_t(c.ids[visible]), c.category,
                 uint32_t(step != 0), c.turn, step, Conditioning(c, visible)};
  }
  return out;
}

// Engine code prints to stdout. The wire takes the pipe first, then points fd 1 at stderr.
class Wire {
 public:
  Wire() : fd_(::fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3)) {
    Require(fd_ >= 0 && ::dup2(STDERR_FILENO, STDOUT_FILENO) == STDOUT_FILENO, "cannot reserve the KLD wire");
  }
  Wire(const Wire&) = delete;
  Wire& operator=(const Wire&) = delete;
  ~Wire() { if (fd_ >= 0) ::close(fd_); }
  void Write(const void* data, size_t size) {
    const char* at = static_cast<const char*>(data);
    while (size) {
      const ssize_t n = ::write(fd_, at, size);
      if (n < 0 && errno == EINTR) continue;
      Require(n > 0, "the KLD reader closed the wire");
      at += n, size -= size_t(n);
    }
  }
  void Frame(std::string_view json) {
    Require(!json.empty() && json.size() <= (size_t(1) << 20), "invalid KLD frame size");
    const uint32_t size = uint32_t(json.size());
    Write(&size, 4);
    Write(json.data(), json.size());
  }
  void Close() {
    Require(::close(std::exchange(fd_, -1)) == 0, "cannot close the KLD wire");
  }

 private:
  int fd_;
};

struct Options {
  std::string root, checkpoint, scope, trunk;
  std::vector<uint32_t> sequences;  // empty: every block came from the resume cache
  Role role = Role::kShip;
  uint32_t context = 0;
  bool Exact() const { return role == Role::kExact; }
};
inline uint32_t Decimal(std::string_view text) {
  uint32_t value = 0;
  const auto r = std::from_chars(text.data(), text.data() + text.size(), value);
  Require(!text.empty() && r.ec == std::errc{} && r.ptr == text.data() + text.size(), "invalid decimal argument");
  return value;
}
inline Options Parse(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; i += 2) {
    Require(i + 1 < argc && std::string_view(argv[i]).starts_with("--"), "each option needs one value");
    Require(args.emplace(argv[i] + 2, argv[i + 1]).second, "duplicate option");
  }
  auto take = [&](const char* key, bool required = true) {
    auto node = args.extract(key);
    Require(node || !required, "missing driver option");
    return node ? node.mapped() : std::string();
  };
  Options o;
  o.root = take("root"), o.checkpoint = take("checkpoint"), o.scope = take("scope"), o.trunk = take("trunk", false);
  const uint32_t role = Decimal(take("role"));
  o.context = Decimal(take("context"));
  const std::string list = take("sequences");
  Require(args.empty(), "unknown driver option");
  Require(role == 2 || role == 3, "a driver runs only the ship or the exact role");
  o.role = Role(role);
  Require((o.scope == "full" && o.context == 67584) || (o.scope == "smoke_only" && o.context == 18432),
          "scope and context differ from kld_gt.py plan()");
  Require(!o.Exact() || o.trunk.empty(), "the exact arm has no trunk overlay");
  for (size_t at = 0; !list.empty() && at <= list.size();) {
    const size_t end = std::min(list.find(',', at), list.size());
    const uint32_t id = Decimal(std::string_view(list).substr(at, end - at));
    Require(id < kCases && (o.sequences.empty() || id > o.sequences.back()), "sequences must ascend");
    o.sequences.push_back(id);
    at = end + 1;
  }
  const char* exact = std::getenv("CRUCIBLE_EXACT");
  Require(exact && std::string_view(exact) == (o.Exact() ? "1" : "0"), "CRUCIBLE_EXACT differs from the role");
  return o;
}

inline void CheckLogits(std::span<const float> values) {
  // A bit test, because device builds can enable finite-math.
  for (const float& x : values)
    Require((std::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u, "nonfinite logit");
}

// The adapter contract. Begin must leave no KV, recurrent, convolution, n-gram or image state of the last case.
// Prompt and Commit write one full unscreened FP32 row. Neither returns a token, so a sampled ID cannot reach the
// next step: Commit gets the frozen ID and must fold it into every state before it predicts.
template <class M>
void ReplayCase(M& model, const Case& c, uint32_t vocab, std::span<float> rows) {
  Require(rows.size() == size_t(kRows) * vocab && c.ids.size() == size_t(c.prefix) + kRows, "invalid replay buffer");
  model.Begin(c);
  Require(model.Length() == 0, "a new case starts with old state");
  const std::span<const int> ids(c.ids);
  model.Prompt(ids.first(c.prefix), rows.first(vocab));
  for (uint32_t step = 1; step < kRows; ++step) {
    const uint32_t at = c.prefix + step - 1;
    Require(model.Length() == at, "the model state is not at the frozen boundary");
    model.Commit(ids[at], rows.subspan(size_t(step) * vocab, vocab));
  }
  Require(model.Length() == size_t(c.prefix) + kRows - 1, "the last commit is missing");
  CheckLogits(rows);
}

// ---- greedy behavior tasks (ship role only) ----
inline std::string Base64(std::string_view text) {
  std::string out;
  uint32_t bits = 0;
  int held = 0;
  while (!text.empty() && text.back() == '=') text.remove_suffix(1);
  for (const char c : text) {
    const int v = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26
                : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
    Require(v >= 0, "invalid base64 token");
    bits = bits << 6 | uint32_t(v);
    if ((held += 6) >= 8) out += char(bits >> (held -= 8) & 255);
  }
  return out;
}
// tiktoken.model: one 'base64 rank' pair per line.
inline std::vector<std::string> TiktokenBytes(const fs::path& path) {
  std::ifstream in(path);
  std::vector<std::string> out;
  std::string token;
  for (size_t rank; in >> token >> rank;) {
    Require(rank == out.size(), "tiktoken ranks are not contiguous");
    out.push_back(Base64(token));
  }
  Require(in.eof() && !out.empty(), "invalid tiktoken file");
  return out;
}
// tekken.json: vocab[rank].token_bytes; IDs start after the special tokens.
inline std::vector<std::string> TekkenBytes(const fs::path& path, uint32_t vocab, uint32_t specials) {
  const std::string raw = ReadFile(path, size_t(64) << 20);
  std::vector<std::string> out(vocab);
  for (const auto item : Array(At(Object(raw), "vocab"))) {
    const Fields f = Object(item);
    const size_t id = size_t(Number(At(f, "rank"))) + specials;
    if (id < vocab) out[id] = Base64(Text(At(f, "token_bytes")));
  }
  return out;
}
inline bool Utf8(std::string_view s) {
  for (size_t i = 0; i < s.size();) {
    const uint8_t c = uint8_t(s[i]);
    const int n = c < 0x80 ? 1 : c >= 0xc2 && c < 0xe0 ? 2 : (c & 0xf0) == 0xe0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0;
    if (!n || i + size_t(n) > s.size()) return false;
    uint32_t point = n == 1 ? c : c & (0x7f >> n);
    for (int k = 1; k < n; ++k) {
      if ((uint8_t(s[i + k]) & 0xc0) != 0x80) return false;
      point = point << 6 | (uint8_t(s[i + k]) & 0x3f);
    }
    if ((n == 3 && (point < 0x800 || (point >= 0xd800 && point < 0xe000))) ||
        (n == 4 && (point < 0x10000 || point > 0x10ffff))) return false;
    i += size_t(n);
  }
  return true;
}
// schema.py canonical(): json.dumps(ensure_ascii=False).
inline std::string Quote(std::string_view text) {
  Require(Utf8(text), "generated text is not UTF-8");
  std::string out = "\"";
  for (const char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default: {
        char code[8];
        if (uint8_t(c) >= 0x20) { out += c; break; }
        std::snprintf(code, sizeof code, "\\u%04x", unsigned(uint8_t(c)));
        out += code;
      }
    }
  }
  return out + '"';
}

template <class M>
std::string Generate(M& model, const Task& task, uint32_t vocab, const std::vector<std::string>& bytes) {
  std::vector<float> row(vocab);
  std::string text;
  const char* reason = "length";  // the validator refuses it; do not hide a missing stop
  uint32_t count = 0;
  model.Begin(task.prompt);
  Require(model.Length() == 0, "a behavior task starts with old state");
  model.Prompt(task.prompt.ids, row);
  for (;;) {
    Require(model.Length() == task.prompt.prefix + count, "incorrect behavior position");
    CheckLogits(row);
    const int id = int(std::max_element(row.begin(), row.end()) - row.begin());  // lowest ID wins a tie
    ++count;
    if (std::find(task.stops.begin(), task.stops.end(), uint32_t(id)) != task.stops.end()) { reason = "stop"; break; }
    if (const auto special = task.specials.find(id); special != task.specials.end()) text += special->second;
    else {
      Require(size_t(id) < bytes.size() && !bytes[id].empty(), "generated a special ID without a text");
      text += bytes[id];
    }
    if (count == task.cap) break;
    model.Commit(id, row);
  }
  return "{\"prompt_sha256\":\"" + Hex(task.pin) + "\",\"stop_reason\":\"" + reason + "\",\"text\":" + Quote(text) +
         ",\"token_count\":" + std::to_string(count) + '}';
}
inline std::vector<size_t> BehaviorIndices(bool full) {
  if (!full) return {0, 1, 8, 9};  // kld_behavior.py validate_captures
  std::vector<size_t> picks;
  while (picks.size() < 24) picks.push_back(picks.size());
  return picks;
}

template <class M>
std::string Behavior(M& model, const Bundle& bundle, bool full, uint32_t vocab,
                     const std::vector<std::string>& bytes) {
  const auto picks = BehaviorIndices(full);
  std::string out = "[";
  for (size_t i = 0; i < picks.size(); ++i) {
    const Task& task = bundle.tasks.at(picks[i]);
    const std::string output = Generate(model, task, vocab, bytes), repeat = Generate(model, task, vocab, bytes);
    out += (i ? "," : "") + std::string("{\"output\":") + output + ",\"repeat\":" + repeat +
           ",\"task_id\":" + std::to_string(i) + '}';
  }
  return out + ']';
}

struct Family {
  const char* name;
  uint32_t vocab;
  const char* tokenizer;  // the checkpoint file that source.tokenizer_sha256 pins
  std::vector<std::string> (*bytes)(const fs::path&, uint32_t);
};

// kld_gt.py _capture 'expected'. DriverMain compares each measured identity with the manifest first. One exception:
// both arms carry the ship KV profile, and the exact arm runs its own profile, which DriverMain logs.
inline std::string Receipt(const Options& o, const Family& family, const Bundle& b, const std::string& trunk) {
  auto flag = [](bool on) { return on ? "true" : "false"; };
  return std::string("{\"behavior_complete\":true,\"build_sha256\":\"") + Hex(b.build) +
         "\",\"cold\":true,\"context\":" + std::to_string(o.context) + ",\"exact\":" + flag(o.Exact()) +
         ",\"family\":\"" + family.name + "\",\"full_head\":true,\"kv_profile\":" + Quote(b.kv_profile) +
         ",\"pack_sha256\":\"" + Hex(b.pack) + "\",\"role\":" + std::to_string(uint32_t(o.role)) +
         ",\"scope\":\"" + o.scope + "\",\"spec\":0,\"teacher_forced\":true,\"tokenizer_match\":true,\"tower\":" +
         b.tower + ",\"trunk\":" + trunk + '}';
}

template <class MakeModel>
int DriverMain(int argc, char** argv, const Family& family, MakeModel&& make_model) {
  try {
    Wire wire;  // before any engine code can print
    const Options o = Parse(argc, argv);
    const Bundle bundle(o.root, family.name, family.vocab);
    Require(FileDigest("/proc/self/exe") == bundle.build, "this driver is not the pinned build");
    Require(PackDigest(o.checkpoint) == bundle.pack, "checkpoint differs from the pinned pack");
    const std::string_view name = family.name, file = family.tokenizer;
    Require((name != "qwen4" || file == "tiktoken.model") && (name != "nemochonk" || file == "tekken.json"),
            "unexpected tokenizer file");
    const fs::path tokenizer = fs::path(o.checkpoint) / family.tokenizer;
    Require(FileDigest(tokenizer) == bundle.tokenizer, "tokenizer differs from the upstream file");
    const auto bytes = family.bytes(tokenizer, family.vocab);
    for (const auto& task : bundle.tasks)
      for (const auto& [id, _] : task.specials)
        Require(size_t(id) >= bytes.size() || bytes[id].empty(), "special token replaces a text rank");
    for (const uint32_t id : o.sequences)
      Require(bundle.cases[id].ids.size() <= o.context, "a case does not fit the context");
    if (!o.Exact()) {
      for (const size_t index : BehaviorIndices(o.scope == "full")) {
        const Task& task = bundle.tasks.at(index);
        Require(task.prompt.prefix + task.cap <= o.context, "a behavior task does not fit the context");
      }
    }
    const auto model = make_model(o);
    Require(model->Tower() == bundle.tower, "vision tower differs from the manifest");
    Require(o.Exact() || model->KvProfile() == bundle.kv_profile, "KV profile differs from the manifest");
    const std::string trunk = model->Trunk();
    Require(trunk == (o.Exact() ? "null" : bundle.trunk), "trunk overlay differs from the manifest");
    wire.Frame(Receipt(o, family, bundle, trunk));
    Header header;
    header.role = uint32_t(o.role), header.vocab = family.vocab;
    header.source = bundle.source, header.corpus = bundle.corpus;
    header.vocabulary = bundle.vocabulary, header.build = bundle.build;
    std::fprintf(stderr, "crucible-kld-%s: measured KV profile %s\n", family.name, model->KvProfile().c_str());
    std::vector<float> rows(size_t(kRows) * family.vocab), first;
    for (const uint32_t id : o.sequences) {
      const Case& c = bundle.cases[id];
      const auto index = Rows(c);
      ReplayCase(*model, c, family.vocab, std::span<float>(rows));
      wire.Write(&header, sizeof header);
      wire.Write(index.data(), sizeof index);
      wire.Write(rows.data(), rows.size() * sizeof(float));
      if (first.empty()) first = rows;
    }
    if (!first.empty()) {  // state that survives a reset changes these rows; a length check cannot see it
      ReplayCase(*model, bundle.cases[o.sequences.front()], family.vocab, std::span<float>(rows));
      Require(std::memcmp(first.data(), rows.data(), rows.size() * sizeof(float)) == 0,
              "the first case changed after the later cases");
    }
    wire.Frame(o.Exact() ? "[]" : Behavior(*model, bundle, o.scope == "full", family.vocab, bytes));
    wire.Close();
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "crucible-kld-%s: %s\n", family.name, error.what());
    return 1;
  }
}
}  // namespace crucible::kld
