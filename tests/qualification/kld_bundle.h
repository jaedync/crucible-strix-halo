// SPDX-License-Identifier: Apache-2.0
// Read side of the offline reference drivers: the frozen bundle, its fingerprints and the RGB fixtures.
// The Python twins are tools/qualification/{kld_inputs,kld_manifest,kld_gt}.py and tools/kld_reference/*.py.
#pragma once
#include "../../engine/exl3/safetensors.h"
#include "../../engine/runtime/sha256.h"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible::kld {
namespace fs = std::filesystem;
using Digest = std::array<uint8_t, 32>;
using Axis = std::array<uint32_t, 3>;

inline constexpr uint32_t kRows = 8;       // kld_capture.py: one prompt row and seven commit rows
inline constexpr uint32_t kCases = 128;    // kld_inputs.py read_cases
inline constexpr int kSide = 672;          // corpus_fixtures.py SIDE
inline constexpr std::array<std::string_view, 6> kCategories{
    "prose_factual", "math_and_reasoning_cot", "code_and_diffs",
    "tool_calling_and_json", "long_context_64k", "multimodal_vision"};  // kld_policy.py categories()
static_assert(std::endian::native == std::endian::little, "the wire and ids.u32 are little-endian");

inline void Require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

// ---- digests ----
inline Digest Sha(std::string_view raw) {
  Sha256 hash;
  hash.Update(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
  return hash.Digest();
}
inline std::string Hex(const Digest& digest) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  for (const uint8_t b : digest) out += kHex[b >> 4], out += kHex[b & 15];
  return out;
}
inline Digest Unhex(std::string_view text) {
  auto nibble = [](char c) {
    Require((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'), "digest is not lowercase hex");
    return c <= '9' ? c - '0' : c - 'a' + 10;
  };
  Require(text.size() == 64, "digest does not have 64 characters");
  Digest out{};
  for (size_t i = 0; i < 32; ++i) out[i] = uint8_t(nibble(text[2 * i]) << 4 | nibble(text[2 * i + 1]));
  return out;
}
inline void HashStream(Sha256& hash, std::istream& in, uint64_t bytes) {
  std::vector<char> block(size_t(1) << 20);
  while (bytes) {
    const size_t want = size_t(std::min<uint64_t>(bytes, block.size()));
    Require(bool(in.read(block.data(), std::streamsize(want))), "short file while hashing");
    hash.Update(reinterpret_cast<const uint8_t*>(block.data()), want);
    bytes -= want;
  }
}
inline Digest FileDigest(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  Require(bool(in), "cannot open a file to hash");
  in.seekg(0, std::ios::end);
  const auto size = in.tellg();
  Require(size >= 0, "cannot size a file to hash");
  in.seekg(0);
  Sha256 hash;
  HashStream(hash, in, uint64_t(size));
  return hash.Digest();
}
// kld_gt.py pack_digest: path components order, relative path, NUL, raw file digest.
inline Digest PackDigest(const fs::path& root) {
  std::vector<fs::path> files;
  for (const auto& item : fs::recursive_directory_iterator(root))
    if (item.is_regular_file()) files.push_back(item.path().lexically_relative(root));
  Require(!files.empty(), "missing checkpoint files");
  std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
    return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(),
                                        [](const fs::path& x, const fs::path& y) { return x.native() < y.native(); });
  });
  Sha256 hash;
  for (const auto& file : files) {
    const std::string& name = file.native();
    hash.Update(reinterpret_cast<const uint8_t*>(name.c_str()), name.size() + 1);
    const Digest body = FileDigest(root / file);
    hash.Update(body.data(), body.size());
  }
  return hash.Digest();
}

// ---- strict canonical JSON, as raw slices, so a digest covers the exact Python bytes ----
using Fields = std::map<std::string, std::string_view, std::less<>>;
inline std::string_view Value(st::Scanner& scan, std::string_view raw) {
  const size_t start = scan.pos();
  scan.Skip();
  return raw.substr(start, scan.pos() - start);
}
inline Fields Object(std::string_view raw) {
  st::Scanner scan(raw, "KLD JSON", true);
  Fields out;
  scan.Expect('{');
  while (!scan.Peek('}')) {
    std::string key = scan.Str();
    scan.Expect(':');
    Require(out.emplace(std::move(key), Value(scan, raw)).second, "duplicate JSON key");
    scan.Separator('}');
  }
  scan.Expect('}');
  scan.Finish();
  return out;
}
inline std::vector<std::string_view> Array(std::string_view raw) {
  st::Scanner scan(raw, "KLD JSON", true);
  std::vector<std::string_view> out;
  scan.Expect('[');
  while (!scan.Peek(']')) {
    out.push_back(Value(scan, raw));
    scan.Separator(']');
  }
  scan.Expect(']');
  scan.Finish();
  return out;
}
inline std::string_view At(const Fields& fields, std::string_view key) {
  const auto it = fields.find(key);
  Require(it != fields.end(), "missing JSON field");
  return it->second;
}
inline std::string Text(std::string_view raw) {
  st::Scanner scan(raw, "KLD JSON", true);
  std::string out = scan.Str();
  scan.Finish();
  return out;
}
inline uint32_t Number(std::string_view raw, uint32_t maximum = INT32_MAX) {
  st::Scanner scan(raw, "KLD JSON", true);
  const uint64_t value = scan.Uint();
  scan.Finish();
  Require(value <= maximum, "JSON integer is too large");
  return uint32_t(value);
}
inline std::string ReadFile(const fs::path& path, size_t limit = size_t(16) << 20) {
  std::ifstream in(path, std::ios::binary);
  Require(bool(in), "cannot open a bundle file");
  std::string out(limit + 1, '\0');
  in.read(out.data(), std::streamsize(out.size()));
  out.resize(size_t(in.gcount()));
  Require(!out.empty() && out.size() <= limit, "empty or oversized bundle file");
  return out;
}

// ---- corpus_fixtures.py raster(): the bundle holds the primitive and the digest, not the pixels ----
inline std::vector<uint8_t> Raster(std::string_view kind, const std::vector<std::string>& values) {
  using Color = std::array<uint8_t, 3>;
  static constexpr Color kInk{0x14, 0x20, 0x30}, kBlue{0x10, 0x55, 0xc0}, kRed{0xcc, 0x30, 0x24};
  static constexpr std::array<std::string_view, 10> kSegments{
      "abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg"};
  static constexpr int kRects[7][4] = {{1, 0, 4, 1}, {5, 1, 1, 4}, {5, 6, 1, 4}, {1, 10, 4, 1},
                                       {0, 6, 1, 4}, {0, 1, 1, 4}, {1, 5, 4, 1}};
  std::vector<uint8_t> pixels(size_t(kSide) * kSide * 3, 0xff);
  auto box = [&](int x, int y, int w, int h, const Color& color) {
    Require(x >= 0 && y >= 0 && w >= 0 && h >= 0 && x + w <= kSide && y + h <= kSide, "fixture leaves the image");
    for (int row = y; row < y + h; ++row)
      for (int col = x; col < x + w; ++col)
        std::copy(color.begin(), color.end(), pixels.begin() + (size_t(row) * kSide + col) * 3);
  };
  auto digits = [&](std::string_view text, int x, int y, int scale) {
    for (const char digit : text) {
      Require(digit >= '0' && digit <= '9', "fixture value is not decimal");
      for (const char letter : kSegments[digit - '0']) {
        const int* r = kRects[letter - 'a'];
        box(x + r[0] * scale, y + r[1] * scale, r[2] * scale, r[3] * scale, kInk);
      }
      x += 8 * scale;
    }
  };
  if (kind == "chart") {
    Require(values.size() == 4, "wrong chart fixture");
    box(24, 490, 624, 4, kInk);
    for (int i = 0; i < 4; ++i) {
      Require(!values[i].empty() && values[i].size() <= 2, "wrong chart value");
      const int x = 52 + 156 * i, h = std::atoi(values[i].c_str()) * 4;
      box(x, 490 - h, 96, h, i % 2 ? kBlue : kRed);
      digits(values[i], x + 6, 515, 6);
    }
  } else if (kind == "invoice" || kind == "order") {
    Require(values.size() == 1, "wrong text fixture");
    if (kind == "invoice") {
      box(40, 48, 592, 32, kBlue);
      for (const int y : {144, 196, 248, 300}) box(40, y, 592, 3, kInk);
      digits(values[0], 60, 380, 12);
      box(40, 552, 592, 6, kInk);
    } else {
      box(24, 96, 624, 14, kRed);
      digits(values[0], 60, 260, 12);
      box(24, 562, 624, 14, kRed);
    }
  } else {
    throw std::runtime_error("unknown RGB primitive");
  }
  return pixels;
}

// ---- cases ----
struct Image {
  Digest sha{};              // sha256 of the pixels only (image_specs[].sha256)
  int start = 0, end = 0;    // expected_spans[i]
  std::vector<uint8_t> rgb;  // kSide * kSide * 3, row major, RGB
};
struct Case {
  uint32_t id = 0, category = 0, turn = 0, prefix = 0;
  std::string_view spans, options, tools;  // raw canonical slices
  std::vector<int> ids;                    // prefix + 8 frozen IDs; a behavior task has only its prompt
  std::vector<Axis> axes;                  // empty: text positions
  std::vector<Image> images;
};
struct Task {
  Case prompt;
  Digest pin{};
  uint32_t cap = 0;
  std::vector<uint32_t> stops;
  std::map<int, std::string> specials;  // text of the special IDs that the grader reads
};

inline std::vector<Image> Images(std::string_view specs, std::string_view spans) {
  const auto items = Array(specs), ranges = Array(spans);
  Require(items.size() == ranges.size() && items.size() <= 2, "wrong image count");
  std::vector<Image> out;
  for (size_t i = 0; i < items.size(); ++i) {
    const Fields spec = Object(items[i]), primitive = Object(At(spec, "primitive"));
    const auto range = Array(ranges[i]);
    Require(range.size() == 2 && Number(At(spec, "width")) == kSide && Number(At(spec, "height")) == kSide &&
                Text(At(spec, "format")) == "RGB", "wrong image geometry");
    std::vector<std::string> values;
    for (const auto value : Array(At(primitive, "values"))) values.push_back(Text(value));
    Image image{Unhex(Text(At(spec, "sha256"))), int(Number(range[0])), int(Number(range[1])),
                Raster(Text(At(primitive, "kind")), values)};
    Sha256 hash;
    hash.Update(image.rgb.data(), image.rgb.size());
    Require(hash.Digest() == image.sha, "rasterized pixels differ from the frozen image");
    out.push_back(std::move(image));
  }
  return out;
}

class Bundle {
 public:
  Bundle(const fs::path& root, std::string_view family, uint32_t vocab)
      : manifest_(ReadFile(root / "manifest.json")), cases_(ReadFile(root / "cases.jsonl")) {
    const Fields top = Object(manifest_);
    Require(Text(At(top, "family")) == family && Number(At(top, "V")) == vocab && Number(At(top, "N")) == 1024,
            "bundle family or geometry differs");
    const Fields source_fields = Object(At(top, "source"));
    source = Sha(At(top, "source"));
    corpus = Unhex(Text(At(top, "corpus_id")));
    vocabulary = Unhex(Text(At(source_fields, "vocabulary_sha256")));
    tokenizer = Unhex(Text(At(source_fields, "tokenizer_sha256")));
    build = Unhex(Text(At(top, "build_sha256")));
    pack = Unhex(Text(At(top, "pack_sha256")));
    kv_profile = Text(At(top, "kv_profile"));
    trunk = std::string(At(top, "trunk"));
    tower = std::string(At(top, "tower"));
    const std::string tokens = ReadFile(root / "ids.u32");
    std::string pair;  // kld_manifest.py corpus_id: both raw digests, in this order
    for (const Digest& part : {Sha(cases_), Sha(tokens)}) pair.append(reinterpret_cast<const char*>(part.data()), 32);
    Require(Sha(pair) == corpus, "cases or token IDs differ from the corpus ID");
    const std::vector<int> ids = Ids(tokens, vocab);
    Lines(cases_, [&](std::string_view line) { cases.push_back(ParseCase(line, ids)); });
    Require(cases.size() == kCases && used_ == ids.size(), "wrong case or token count");
    LoadTasks(root, Object(At(top, "files")), vocab);
  }
  Bundle(const Bundle&) = delete;  // cases hold views into manifest_ and cases_
  Bundle& operator=(const Bundle&) = delete;

  Digest source{}, corpus{}, vocabulary{}, tokenizer{}, build{}, pack{};
  std::string kv_profile, trunk, tower;  // trunk and tower: raw JSON (null or a quoted digest)
  std::vector<Case> cases;
  std::vector<Task> tasks;  // Both receipts attest to the same frozen task list.

 private:
  static std::vector<int> Ids(const std::string& raw, uint32_t vocab) {
    Require(raw.size() % 4 == 0, "token file is not u32");
    std::vector<int> ids(raw.size() / 4);
    std::memcpy(ids.data(), raw.data(), raw.size());
    for (const int id : ids) Require(id >= 0 && uint32_t(id) < vocab, "token outside the vocabulary");
    return ids;
  }
  template <class F>
  static void Lines(std::string_view raw, F&& f) {
    Require(!raw.empty() && raw.back() == '\n', "JSONL needs a final newline");
    for (size_t at = 0; at < raw.size();) {
      const size_t end = raw.find('\n', at);
      f(raw.substr(at, end - at));
      at = end + 1;
    }
  }
  static std::vector<int> Take(const Fields& f, const std::vector<int>& ids, size_t& used) {
    const uint32_t offset = Number(At(f, "ids_offset")), count = Number(At(f, "ids_count"));
    Require(offset == used && count && count <= ids.size() - offset, "token ranges are not contiguous");
    used += count;
    return {ids.begin() + offset, ids.begin() + offset + count};
  }
  Case ParseCase(std::string_view line, const std::vector<int>& ids) {
    const Fields f = Object(line);
    Case c;
    c.id = Number(At(f, "case_id"));
    c.prefix = Number(At(f, "prefix_len"));
    c.ids = Take(f, ids, used_);
    Require(c.id == cases.size() && c.prefix > 0 && c.ids.size() == size_t(c.prefix) + kRows, "unaligned case");
    const std::string category = Text(At(f, "category"));
    const auto at = std::find(kCategories.begin(), kCategories.end(), category);
    Require(at != kCategories.end(), "unknown category");
    c.category = uint32_t(at - kCategories.begin());
    const size_t messages = Array(At(f, "messages")).size();
    Require(messages > 0, "case has no messages");
    c.turn = uint32_t(messages - 1);
    c.spans = At(f, "expected_spans");
    c.options = At(f, "render_options");
    c.tools = At(f, "tools");
    c.images = Images(At(f, "image_specs"), c.spans);
    int end = 0;
    for (const Image& image : c.images) {
      Require(end <= image.start && image.start < image.end && uint32_t(image.end) <= c.prefix, "invalid image span");
      end = image.end;
    }
    if (At(f, "axes") != "null") {
      for (const auto item : Array(At(f, "axes"))) {
        const auto xyz = Array(item);
        Require(xyz.size() == 3, "position triple is not three values");
        c.axes.push_back({Number(xyz[0], UINT32_MAX), Number(xyz[1], UINT32_MAX), Number(xyz[2], UINT32_MAX)});
      }
      Require(c.axes.size() + 1 == c.ids.size(), "wrong position count");
    }
    Require(c.images.empty() || !c.axes.empty(), "image case has no position triples");
    return c;
  }
  void LoadTasks(const fs::path& root, const Fields& files, uint32_t vocab) {
    behavior_ = ReadFile(root / "behavior.jsonl");
    const std::string tokens = ReadFile(root / "behavior.u32");
    auto pinned = [&](std::string_view name, const std::string& raw) {
      return Unhex(Text(At(Object(At(files, name)), "sha256"))) == Sha(raw);
    };
    Require(pinned("behavior.jsonl", behavior_) && pinned("behavior.u32", tokens), "behavior prompts differ");
    const std::vector<int> ids = Ids(tokens, vocab);
    size_t used = 0;
    Lines(behavior_, [&](std::string_view line) {
      const Fields f = Object(line);
      Task task;
      task.prompt.ids = Take(f, ids, used);
      task.prompt.prefix = uint32_t(task.prompt.ids.size());
      task.pin = Sha({reinterpret_cast<const char*>(task.prompt.ids.data()), task.prompt.ids.size() * 4});
      static constexpr std::array<uint32_t, 3> kCaps{256, 768, 64};  // kld_behavior.py TOKEN_CAPS
      task.cap = Number(At(f, "cap"));
      Require(tasks.size() < 24 && task.cap == kCaps[tasks.size() / 8] && task.prompt.prefix <= 65536,
              "wrong behavior limit");
      Require(tasks.size() < 16 || task.prompt.prefix == 65536, "wrong recall length");
      std::vector<bool> seen(vocab);
      for (const auto stop : Array(At(f, "stop_ids"))) {
        const uint32_t id = Number(stop);
        Require(id < vocab && !seen[id], "invalid stop ID");
        seen[id] = true;
        task.stops.push_back(id);
      }
      for (const auto item : Array(At(f, "specials"))) {
        const auto pair = Array(item);
        Require(pair.size() == 2, "special text needs an ID and a text");
        const uint32_t id = Number(pair[0]);
        const std::string text = Text(pair[1]);
        Require(id < vocab && !text.empty() && task.specials.emplace(int(id), text).second, "invalid special token");
      }
      Require(Number(At(f, "index")) == tasks.size() && !task.stops.empty() &&
                  Unhex(Text(At(f, "prompt_sha256"))) == task.pin, "behavior prompt differs from its pin");
      tasks.push_back(std::move(task));
    });
    Require(tasks.size() == 24 && used == ids.size(), "wrong behavior prompt count");
  }
  std::string manifest_, cases_, behavior_;
  size_t used_ = 0;
};

// ---- fingerprints of a row: kld_rows.py conditioning(), stream.py position_digest() ----
inline Digest PositionDigest(const Case& c, uint32_t visible) {
  std::vector<Axis> triples(visible);
  for (uint32_t i = 0; i < visible; ++i) triples[i] = c.axes.empty() ? Axis{i, i, i} : c.axes[i];
  return Sha({reinterpret_cast<const char*>(triples.data()), triples.size() * sizeof(Axis)});
}
inline Digest Conditioning(const Case& c, uint32_t visible) {
  Sha256 hash;
  auto field = [&](const void* data, uint64_t size) {
    hash.Update(reinterpret_cast<const uint8_t*>(&size), sizeof size);
    hash.Update(static_cast<const uint8_t*>(data), size);
  };
  const Digest positions = PositionDigest(c, visible);
  field(c.ids.data(), uint64_t(visible) * 4);
  field(positions.data(), positions.size());
  field("causal", 6);
  field(c.spans.data(), c.spans.size());
  field(c.options.data(), c.options.size());
  field(c.tools.data(), c.tools.size());
  for (const Image& image : c.images) field(image.sha.data(), image.sha.size());
  return hash.Digest();
}

// Tower identity: tensors in name order, each as name NUL dtype NUL shape-JSON NUL raw-bytes. "null" without a tower.
// owner: a tower file that replaces the same names in the shards (Checkpoint::AddFile with wins), when it exists.
template <class IsVision>
std::string TowerDigest(const fs::path& checkpoint, IsVision&& is_vision, const char* owner = nullptr) {
  const bool owned = owner && fs::exists(checkpoint / owner);
  struct Entry { fs::path file; std::string dtype, shape; uint64_t begin = 0, bytes = 0; };
  std::map<std::string, Entry> tensors;
  for (const auto& item : fs::directory_iterator(checkpoint)) {
    if (item.path().extension() != ".safetensors" || (owned && item.path().filename() != owner)) continue;
    std::ifstream in(item.path(), std::ios::binary);
    uint64_t size = 0;
    Require(bool(in.read(reinterpret_cast<char*>(&size), 8)) && size > 1 && size <= (uint64_t(100) << 20),
            "invalid safetensors header");
    std::string raw(size, '\0');
    Require(bool(in.read(raw.data(), std::streamsize(size))), "short safetensors header");
    for (const auto& [name, value] : Object(raw)) {
      if (name == "__metadata__" || !is_vision(name)) continue;
      const Fields f = Object(value);
      st::Scanner shape(At(f, "shape"), "KLD JSON", true), range(At(f, "data_offsets"), "KLD JSON", true);
      const auto dims = shape.IntArray(), offsets = range.IntArray();
      Require(offsets.size() == 2 && offsets[0] >= 0 && offsets[1] > offsets[0], "invalid tensor range");
      std::string text = "[";
      for (size_t i = 0; i < dims.size(); ++i) text += (i ? "," : "") + std::to_string(dims[i]);
      Entry entry{item.path(), Text(At(f, "dtype")), text + "]", 8 + size + uint64_t(offsets[0]),
                  uint64_t(offsets[1] - offsets[0])};
      Require(tensors.emplace(name, std::move(entry)).second, "duplicate vision tensor");
    }
  }
  if (tensors.empty()) return "null";
  Sha256 hash;
  for (const auto& [name, t] : tensors) {
    for (const std::string* part : {&name, &t.dtype, &t.shape})
      hash.Update(reinterpret_cast<const uint8_t*>(part->c_str()), part->size() + 1);
    std::ifstream in(t.file, std::ios::binary);
    in.seekg(std::streamoff(t.begin));
    HashStream(hash, in, t.bytes);
  }
  return '"' + Hex(hash.Digest()) + '"';
}
}  // namespace crucible::kld
