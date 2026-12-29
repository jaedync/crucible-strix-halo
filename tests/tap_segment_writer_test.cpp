// Host C++20 unit, fuzz, golden-vector, and Python-interop driver for
// engine/runtime/tap_segment_writer.h and bench/tap_dump_common.h.
#include "../bench/tap_dump_common.h"
#include "../engine/runtime/tap_segment_writer.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::spec_train;
using namespace crucible::tap_dump;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

template <class Ex, class Fn>
bool Throws(Fn&& fn, const char* substr = nullptr) {
  try {
    fn();
  } catch (const Ex& e) {
    if (!substr) return true;
    return std::string(e.what()).find(substr) != std::string::npos;
  } catch (...) {
    return false;
  }
  return false;
}

struct TempDir {
  fs::path path;
  TempDir() {
    std::string tmpl = (fs::temp_directory_path() / "crucible-tsv2-test-XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* created = ::mkdtemp(buf.data());
    if (!created) throw std::runtime_error("mkdtemp failed");
    path = created;
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
};

std::vector<uint8_t> FromHex(const std::string& hex) {
  if (hex.size() % 2 != 0) throw std::invalid_argument("odd hex length");
  std::vector<uint8_t> out(hex.size() / 2);
  auto nib = [](char c) -> uint8_t {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(10 + c - 'a');
    if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(10 + c - 'A');
    throw std::invalid_argument("bad hex char");
  };
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<uint8_t>((nib(hex[2 * i]) << 4) | nib(hex[2 * i + 1]));
  }
  return out;
}

std::string ToHex(const std::vector<uint8_t>& bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (uint8_t b : bytes) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 0x0Fu]);
  }
  return out;
}

std::vector<uint8_t> ReadFileBytes(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p.string());
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

void WriteFileBytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  if (!f || !f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
    throw std::runtime_error("cannot write " + p.string());
  }
}

void AppendFileBytes(const fs::path& p, const uint8_t* data, size_t n) {
  std::ofstream f(p, std::ios::binary | std::ios::app);
  if (!f || !f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n))) {
    throw std::runtime_error("cannot append " + p.string());
  }
}

Dct3Trace MakePublicTrace(std::vector<uint32_t> prompt, std::vector<uint32_t> completion,
                          uint32_t vocab = 248320, std::vector<uint8_t> mask = {}) {
  Dct3Trace t;
  t.prompt = std::move(prompt);
  t.completion = std::move(completion);
  t.mask = mask.empty() ? Dct3Trace::DefaultMask(t.prompt.size(), t.completion.size()) : std::move(mask);
  t.vocab_size = vocab;
  t.is_public = true;
  return t;
}

// Exact PR #648 hex golden vectors (tools/spec_train/{dct,segment}.py).
const std::string kGoldenDct3Hex =
    "4443543350554231000000000000000000000000000000000400000000000000"
    "010000000100000067abdd721024f0ff34fb5c825de7ca4a0000000000000000"
    "01000000020000000001";

const std::string kGoldenTsv2Hex =
    "5453563250554231c00000000000000002000000010000000000000002000000"
    "01000000010000000100000002000000010000000000000000000000e2fdad62"
    "803f004044435433505542310000000000000000000000000000000004000000"
    "00000000010000000100000067abdd721024f0ff34fb5c825de7ca4a00000000"
    "0000000001000000020000000001000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000";

const std::string kGoldenTsi2Hex =
    "5453493250554231000000000000000000000000c000000000000000e2fdad624ab7c077";

void TestCrc32cHardwareAndTable() {
  const std::string check = "123456789";
  Crc32cUseHardware().store(false, std::memory_order_relaxed);
  CHECK(!Crc32cHardwareActive());
  const uint32_t sw = Crc32c(check.data(), check.size());
  CHECK(sw == 0xE3069283u);

  Crc32cUseHardware().store(true, std::memory_order_relaxed);
  const uint32_t hw = Crc32c(check.data(), check.size());
  CHECK(hw == 0xE3069283u);

  // Incremental splits across every cut point on both backends.
  for (size_t cut = 0; cut <= check.size(); ++cut) {
    Crc32cUseHardware().store(false, std::memory_order_relaxed);
    const uint32_t sw_inc = Crc32c(check.data() + cut, check.size() - cut, Crc32c(check.data(), cut));
    Crc32cUseHardware().store(true, std::memory_order_relaxed);
    const uint32_t hw_inc = Crc32c(check.data() + cut, check.size() - cut, Crc32c(check.data(), cut));
    CHECK(sw_inc == 0xE3069283u);
    CHECK(hw_inc == 0xE3069283u);
  }

  // Unaligned addresses and varying sizes up to 64 KiB: HW == table bit-for-bit.
  std::mt19937 rng(20261229);
  std::vector<uint8_t> buf(65536 + 16);
  for (auto& b : buf) b = static_cast<uint8_t>(rng() & 0xFFu);
  for (size_t off : {0u, 1u, 2u, 3u, 5u, 7u}) {
    for (size_t len : {0u, 1u, 2u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 31u, 63u, 64u, 137u, 4097u, 65536u}) {
      Crc32cUseHardware().store(false, std::memory_order_relaxed);
      const uint32_t a = Crc32c(buf.data() + off, len, 0x12345678u);
      Crc32cUseHardware().store(true, std::memory_order_relaxed);
      const uint32_t b = Crc32c(buf.data() + off, len, 0x12345678u);
      CHECK(a == b);
    }
  }
}

void TestGoldenVectorsByteForByte() {
  const Dct3Trace golden = MakePublicTrace({1}, {2}, 4, {0, 1});
  CHECK(PromptHash64(golden) == 0xfff0241072ddab67ULL);
  CHECK(FullHash64(golden) == 0x4acae75d825cfb34ULL);

  const auto dct_bytes = EncodeDct3Record(golden);
  CHECK(ToHex(dct_bytes) == kGoldenDct3Hex);
  CHECK(DecodeDct3Record(dct_bytes) == golden);
  CHECK(DecodeDct3Record(FromHex(kGoldenDct3Hex)) == golden);
  const auto golden_idx = UnpackTsi2Index(FromHex(kGoldenTsi2Hex));
  CHECK(golden_idx.size() == 1 && golden_idx[0].file_num == 0 && golden_idx[0].offset == 0 &&
        golden_idx[0].size == 192 && golden_idx[0].crc32c == 0x62adfde2u);

  // Every truncation and critical single-byte mutation of golden DCT3 must fail.
  for (size_t len = 0; len < dct_bytes.size(); ++len) {
    CHECK(Throws<std::exception>([&] { (void)DecodeDct3Record({dct_bytes.data(), len}); }));
  }
  for (size_t pos : {0u, 4u, 24u, 28u, 32u, 40u, 48u, 64u, 73u}) {
    auto bad = dct_bytes;
    bad[pos] = (pos == 24u) ? 0u : 255u;
    CHECK(Throws<std::exception>([&] { (void)DecodeDct3Record(bad); }));
  }

  // Exact BF16 encoding of [1.0f, 2.0f] -> [0x3F80, 0x4000].
  const std::vector<uint16_t> taps = {FloatToBf16Rne(1.0f), FloatToBf16Rne(2.0f)};
  CHECK(taps[0] == 0x3F80u && taps[1] == 0x4000u);

  TempDir tmp;
  TapSegmentWriterOptions opts;
  opts.max_segment_bytes = 384;
  TapSegmentWriter writer(tmp.path, opts);
  const Tsv2IndexEntry e0 = writer.Append(golden, taps, Tsv2Geometry{1, 1, 1, 2, 1}, /*window=*/2);
  CHECK(e0.file_num == 0 && e0.offset == 0 && e0.size == 192 && e0.crc32c == 0x62adfde2u);
  CHECK(ToHex(ReadFileBytes(tmp.path / "00000000.tsv2")) == kGoldenTsv2Hex);
  CHECK(ToHex(ReadFileBytes(tmp.path / "index.tsi2")) == kGoldenTsi2Hex);

  // Read back and verify strict corruption detection across header, taps, tail, and padding.
  const Tsv2Frame f0 = ReadTsv2Record(tmp.path, e0);
  CHECK(f0.trace == golden && f0.taps_bf16 == taps && f0.start == 0 && f0.window == 2);
  CHECK(ReadTsv2TraceOnly(tmp.path, e0) == golden);

  const auto orig = ReadFileBytes(tmp.path / "00000000.tsv2");
  for (size_t pos : {0u, 4u, 8u, 16u, 44u, 52u, 60u, 64u, 71u, 141u, 191u}) {
    auto damaged = orig;
    damaged[pos] ^= 1u;
    WriteFileBytes(tmp.path / "00000000.tsv2", damaged);
    CHECK(Throws<std::exception>([&] { (void)ReadTsv2Record(tmp.path, e0); }));
    if (pos != 64u) {  // ReadTsv2TraceOnly skips tap body bytes by design
      CHECK(Throws<std::exception>([&] { (void)ReadTsv2TraceOnly(tmp.path, e0); }));
    }
  }
  WriteFileBytes(tmp.path / "00000000.tsv2", orig);
}

void TestMultiSegmentRolloverAndAlignment() {
  TempDir tmp;
  const Dct3Trace trace = MakePublicTrace({1}, {2}, 4, {0, 1});
  TapSegmentWriterOptions opts;
  opts.max_segment_bytes = 384;  // fits exactly 2 records of 192 bytes per segment
  TapSegmentWriter writer(tmp.path, opts);
  for (uint16_t i = 0; i < 7; ++i) {
    const std::vector<uint16_t> taps = {static_cast<uint16_t>(0x3F80u + i), static_cast<uint16_t>(0x4000u + i)};
    writer.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, /*window=*/2);
  }
  CHECK(writer.CommittedEntries().size() == 7);
  CHECK(fs::file_size(tmp.path / "00000000.tsv2") == 384);
  CHECK(fs::file_size(tmp.path / "00000001.tsv2") == 384);
  CHECK(fs::file_size(tmp.path / "00000002.tsv2") == 384);
  CHECK(fs::file_size(tmp.path / "00000003.tsv2") == 192);
  for (const auto& e : writer.CommittedEntries()) CHECK((e.offset % 64u) == 0 && (e.size % 64u) == 0);
  const auto entries = ReadTsi2Index(tmp.path);
  CHECK(entries == writer.CommittedEntries());
  for (size_t i = 0; i < entries.size(); ++i) {
    const Tsv2Frame frame = ReadTsv2Record(tmp.path, entries[i]);
    CHECK(frame.taps_bf16[0] == static_cast<uint16_t>(0x3F80u + i));
    CHECK(frame.taps_bf16[1] == static_cast<uint16_t>(0x4000u + i));
  }
}

void TestWindowSlicingAndProductionGeometries() {
  TempDir tmp;
  TapSegmentWriter writer(tmp.path);
  // Sequence of length 12, first_sup = 10, window = 3 => start = 7, N = 5.
  Dct3Trace trace = MakePublicTrace({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {77, 88}, 248320);
  constexpr uint32_t L = 2, H = 1, seq = 12, C = 64, W = 3, start = 7, N = 5;
  std::vector<uint16_t> full_taps(L * H * seq * C);
  for (size_t i = 0; i < full_taps.size(); ++i) full_taps[i] = static_cast<uint16_t>(i & 0xFFFFu);
  std::vector<uint16_t> sliced_taps(L * H * N * C);
  for (uint32_t l = 0; l < L; ++l) {
    std::memcpy(sliced_taps.data() + static_cast<size_t>(l) * N * C,
                full_taps.data() + (static_cast<size_t>(l) * seq + start) * C,
                static_cast<size_t>(N) * C * sizeof(uint16_t));
  }
  const auto e_full = writer.Append(trace, full_taps, Tsv2Geometry{L, 1, H, seq, C}, W);
  const auto e_sliced = writer.Append(trace, sliced_taps, Tsv2Geometry{L, 1, H, N, C}, W);
  CHECK(e_full.size == e_sliced.size && e_full.crc32c == e_sliced.crc32c);
  const Tsv2Frame f = ReadTsv2Record(tmp.path, e_full);
  CHECK(f.start == start && f.window == W && f.length == N && f.taps_bf16 == sliced_taps);

  // Qwen4 DFlash2 shape (L=5, B=1, H=1, C=2048, W=2048) and DeepSeek-V4.1 shape (L=3, B=1, H=1, C=5120, W=128).
  const Dct3Trace qwen_t = MakePublicTrace({10, 20, 30}, {40, 50}, 248320);
  std::vector<uint16_t> qwen_taps(5u * 5u * 2048u, 0x3F80u);
  const auto eq = writer.Append(qwen_t, qwen_taps, Tsv2Geometry{5, 1, 1, 5, 2048}, 2048);
  const Tsv2Frame fq = ReadTsv2Record(tmp.path, eq);
  CHECK(fq.layers == 5 && fq.channels == 2048 && fq.length == 5 && fq.window == 2048);

  const Dct3Trace dsv_t = MakePublicTrace({10, 20, 30}, {40, 50}, 129280);
  std::vector<uint16_t> dsv_taps(3u * 5u * 5120u, 0x4000u);
  const auto ed = writer.Append(dsv_t, dsv_taps, Tsv2Geometry{3, 1, 1, 5, 5120}, 128);
  const Tsv2Frame fd = ReadTsv2Record(tmp.path, ed);
  CHECK(fd.layers == 3 && fd.channels == 5120 && fd.length == 5 && fd.window == 128);
}

void TestGroupedFdatasyncAndBudgetCap() {
  TempDir tmp;
  const Dct3Trace trace = MakePublicTrace({1}, {2}, 4, {0, 1});
  const std::vector<uint16_t> taps = {0x3F80u, 0x4000u};

  TapSegmentWriterOptions opts;
  opts.sync_group_records = 4;
  opts.sync_group_bytes = 64ULL << 20;
  opts.max_segment_bytes = 1024;
  TapSegmentWriter writer(tmp.path, opts);
  CHECK(writer.Stats().fdatasync_calls == 0);
  CHECK(writer.Stats().index_publishes == 1);

  for (int i = 0; i < 3; ++i) writer.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
  CHECK(writer.PendingCount() == 3);
  CHECK(writer.CommittedEntries().empty());
  CHECK(writer.Stats().fdatasync_calls == 0);
  CHECK(ReadTsi2Index(tmp.path).empty());

  // 4th append crosses sync_group_records == 4 -> 1 grouped fdatasync + 1 index publish.
  writer.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
  CHECK(writer.PendingCount() == 0);
  CHECK(writer.CommittedEntries().size() == 4);
  CHECK(writer.Stats().fdatasync_calls == 1);
  CHECK(writer.Stats().index_publishes == 2);

  // Explicit Flush on 1 buffered record, plus rollover auto-flush when segment cap is reached.
  writer.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
  CHECK(writer.PendingCount() == 1);
  // 5*192 = 960; adding 6th record (192) exceeds 1024 -> auto-flushes seg 0, starts seg 1.
  const auto rolled = writer.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
  CHECK(rolled.file_num == 1 && rolled.offset == 0);
  CHECK(writer.CommittedEntries().size() == 5 && writer.PendingCount() == 1);
  writer.Flush();
  CHECK(writer.CommittedEntries().size() == 6 && writer.PendingCount() == 0);

  // Hard store budget cap: allow 2 records (384 bytes) + index (8 + 2*24 + 4 = 60) = 444 bytes, reject 3rd.
  TempDir btmp;
  TapSegmentWriterOptions bopts;
  bopts.max_store_bytes = 2 * 192 + 8 + 2 * 24 + 4;
  bopts.sync_group_records = 2;
  TapSegmentWriter bwriter(btmp.path, bopts);
  bwriter.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
  bwriter.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
  CHECK(Throws<StoreBudgetExceededError>([&] { bwriter.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2); }));
  CHECK(bwriter.CommittedEntries().size() == 2);
  CHECK(fs::file_size(btmp.path / "00000000.tsv2") == 384);

  // L2: Full TSV2 index must flush pending_ buffered records before throwing.
  TempDir itmp;
  TapSegmentWriterOptions iopts;
  iopts.max_index_bytes = kTsi2Magic.size() + 2 * kTsi2RowBytes + 4u;  // room for 2 rows only
  iopts.sync_group_records = 4;  // keep first 2 records buffered in pending_
  TapSegmentWriter iwriter(itmp.path, iopts);
  iwriter.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
  iwriter.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
  CHECK(iwriter.PendingCount() == 2 && iwriter.CommittedEntries().empty());
  CHECK(Throws<std::runtime_error>([&] { iwriter.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 1}, 2); },
                                   "Full TSV2 index"));
  CHECK(iwriter.PendingCount() == 0 && iwriter.CommittedEntries().size() == 2);
  CHECK(ReadTsi2Index(itmp.path).size() == 2);
}

void TestCrashRecoveryAndFailClosedBoundaries() {
  TempDir tmp;
  const Dct3Trace trace = MakePublicTrace({1, 2}, {3, 4}, 100);
  const std::vector<uint16_t> taps(2 * 4 * 8, 0x3F80u);
  {
    TapSegmentWriter writer(tmp.path);
    writer.Append(trace, taps, Tsv2Geometry{2, 1, 1, 4, 8}, 2);
  }
  const auto committed = ReadFileBytes(tmp.path / "00000000.tsv2");
  for (size_t cut : {size_t{1}, size_t{32}, size_t{64}, size_t{123}, committed.size() - 1}) {
    AppendFileBytes(tmp.path / "00000000.tsv2", committed.data(), cut);
    // Also plant an orphan uncommitted rollover segment.
    WriteFileBytes(tmp.path / "00000001.tsv2", std::vector<uint8_t>(77, 0xAAu));
    TapSegmentWriter recovered(tmp.path);
    recovered.Recover();
    CHECK(fs::file_size(tmp.path / "00000000.tsv2") == committed.size());
    CHECK(!fs::exists(tmp.path / "00000001.tsv2"));
  }

  // Truncated committed record must be refused on Recover().
  {
    auto shorter = committed;
    shorter.pop_back();
    WriteFileBytes(tmp.path / "00000000.tsv2", shorter);
    TapSegmentWriter bad(tmp.path);
    CHECK(Throws<std::runtime_error>([&] { bad.Recover(); }, "Truncated"));
    WriteFileBytes(tmp.path / "00000000.tsv2", committed);
  }

  // H2: ComputeTsv2Layout must reject unaligned values in [UINT64_MAX - 62, UINT64_MAX] before Align64 wrap.
  CHECK(Throws<std::invalid_argument>(
      [] { (void)ComputeTsv2Layout(2, 1, 0, 2, 2147483642u, 1u, 2147483654u, 2u, 1u); }, "exceeds 4 GiB"));
  CHECK(Throws<std::invalid_argument>(
      [] { (void)ComputeTsv2Layout(2, 1, 0, 2, 1024u, 1u, 1024u, 2u, 1024u); }, "exceeds 4 GiB"));

  // Missing index.tsi2 with existing *.tsv2 must be refused (via fdopendir walk on dir_fd_).
  {
    TempDir noidx;
    WriteFileBytes(noidx.path / "00000000.tsv2", committed);
    CHECK(Throws<std::runtime_error>([&] { TapSegmentWriter w(noidx.path); }, "Missing TSV2 commit index"));
  }
  // A dotfile literally named ".tsv2" is not a segment file and must not block empty store init.
  {
    TempDir dotonly;
    WriteFileBytes(dotonly.path / ".tsv2", std::vector<uint8_t>{1, 2, 3});
    TapSegmentWriter w(dotonly.path);
    CHECK(w.CommittedEntries().empty());
  }

  // Public provenance, seed+target mask, canary refusal (contiguous, sliced, tiny-slice seam, spool seam, index).
  {
    TempDir sec;
    TapSegmentWriter writer(sec.path);
    Dct3Trace priv = trace;
    priv.is_public = false;
    CHECK(Throws<std::invalid_argument>([&] { writer.Append(priv, taps, Tsv2Geometry{2, 1, 1, 4, 8}, 2); }, "tainted"));

    Dct3Trace empty_mask = MakePublicTrace({1}, {2}, 10, {0, 0});
    CHECK(Throws<std::invalid_argument>([&] { writer.Append(empty_mask, std::vector<uint16_t>(2, 0), Tsv2Geometry{1, 1, 1, 2, 1}, 2); },
                                        "supervised target"));
    Dct3Trace seed_only = MakePublicTrace({1}, {2}, 10, {1, 0});
    CHECK(Throws<std::invalid_argument>([&] { writer.Append(seed_only, std::vector<uint16_t>(2, 0), Tsv2Geometry{1, 1, 1, 2, 1}, 2); },
                                        "supervised target"));

    // Canary inside contiguous BF16 taps.
    const std::string& canary = CaptureCanary();
    std::vector<uint16_t> tainted_taps(2 * 4 * 16, 0u);
    std::memcpy(tainted_taps.data(), canary.data(), canary.size());
    CHECK(Throws<std::invalid_argument>([&] { writer.Append(trace, tainted_taps, Tsv2Geometry{2, 1, 1, 4, 16}, 2); }, "canary"));

    // Canary spanning across tiny 2-byte layer slices when slicing full-sequence taps!
    Dct3Trace tiny_t = MakePublicTrace({0, 1, 2, 3}, {4}, 10);  // first_sup=4, W=1 => start=3, N=2
    constexpr uint32_t kTinyL = 20;                            // 20 layers * 4 bytes/layer = 80 bytes > 67-byte canary
    std::vector<uint16_t> tiny_full(kTinyL * 5 * 1, 0u);
    std::vector<uint8_t> packed_canary(kTinyL * 4, 0u);
    std::memcpy(packed_canary.data() + 3, canary.data(), canary.size());
    for (uint32_t l = 0; l < kTinyL; ++l) {
      std::memcpy(tiny_full.data() + (l * 5 + 3), packed_canary.data() + l * 4, 4);
    }
    CHECK(Throws<std::invalid_argument>([&] { writer.Append(tiny_t, tiny_full, Tsv2Geometry{kTinyL, 1, 1, 5, 1}, 1); }, "canary"));

    // Canary inside DCT3 spool crossing a 4 MiB read-chunk boundary.
    const fs::path big_spool = sec.path / "big.dct3";
    {
      std::vector<uint8_t> payload((size_t{4} << 20) + 128, 0u);
      std::memcpy(payload.data(), kDct3Magic.data(), kDct3Magic.size());
      std::memcpy(payload.data() + (size_t{4} << 20) - 20, canary.data(), canary.size());
      WriteFileBytes(big_spool, payload);
      CHECK(Throws<std::invalid_argument>([&] { (void)ReadDct3Spool(big_spool); }, "canary"));
    }

    // Symlink dir, symlink file, FIFO, and hardlink refusal.
    const fs::path sym_dir = sec.path / "symdir";
    fs::create_directory(sec.path / "realdir");
    fs::create_symlink(sec.path / "realdir", sym_dir);
    CHECK(Throws<std::exception>([&] { TapSegmentWriter w(sym_dir); }));

    const fs::path sym_spool = sec.path / "sym.dct3";
    fs::create_symlink(big_spool, sym_spool);
    CHECK(Throws<std::exception>([&] { (void)ReadDct3Spool(sym_spool); }));

    const fs::path fifo = sec.path / "pipe.dct3";
    CHECK(::mkfifo(fifo.c_str(), 0600) == 0);
    CHECK(Throws<std::exception>([&] { (void)ReadDct3Spool(fifo); }));

    // Hardlink refusal on writable segment file (st_nlink == 2).
    TempDir hltmp;
    {
      TapSegmentWriter hw(hltmp.path);
      hw.Append(trace, taps, Tsv2Geometry{2, 1, 1, 4, 8}, 2);
    }
    fs::create_hard_link(hltmp.path / "00000000.tsv2", hltmp.path / "hardlink.tsv2");
    {
      TapSegmentWriter hw(hltmp.path);
      CHECK(Throws<std::invalid_argument>([&] { hw.Append(trace, taps, Tsv2Geometry{2, 1, 1, 4, 8}, 2); }, "regular file"));
    }
  }
}

void TestRandomizedCrashAndRolloverProperty() {
  TempDir tmp;
  std::mt19937 rng(7331);
  struct Expected {
    Dct3Trace trace;
    std::vector<uint16_t> taps;
    uint32_t window;
  };
  std::vector<Expected> expected;
  constexpr uint64_t kCap = 1024;

  for (int step = 0; step < 40; ++step) {
    TapSegmentWriterOptions opts;
    opts.max_segment_bytes = kCap;
    opts.sync_group_records = static_cast<size_t>((rng() % 3) + 1);
    TapSegmentWriter writer(tmp.path, opts);
    writer.Recover();

    const uint32_t p_len = static_cast<uint32_t>((rng() % 5) + 1);
    const uint32_t c_len = static_cast<uint32_t>((rng() % 4) + 1);
    std::vector<uint32_t> prompt(p_len), comp(c_len);
    for (auto& x : prompt) x = static_cast<uint32_t>(rng() % 1000);
    for (auto& x : comp) x = static_cast<uint32_t>(rng() % 1000);
    Dct3Trace trace = MakePublicTrace(prompt, comp, 1024);
    trace.session = step + 1;
    const uint32_t window = static_cast<uint32_t>((rng() % 4) + 1);
    const uint32_t first_sup = trace.FirstSupervised();
    const uint32_t start = first_sup > window ? (first_sup - window) : 0u;
    const uint32_t N = trace.TokenCount() - start;
    const uint32_t C = static_cast<uint32_t>((rng() % 24) + 1);
    std::vector<uint16_t> taps(N * C);
    for (auto& v : taps) v = static_cast<uint16_t>(rng() & 0xFFFFu);

    const bool simulate_crash_unflushed = (opts.sync_group_records > 1) && ((rng() % 4) == 0);
    writer.Append(trace, taps, Tsv2Geometry{1, 1, 1, N, C}, window);
    if (!simulate_crash_unflushed) {
      writer.Flush();
      expected.push_back({trace, taps, window});
    }
    // Randomly inject partial garbage tail on last committed segment.
    if (!expected.empty() && (rng() % 2 == 0)) {
      const auto entries = ReadTsi2Index(tmp.path);
      const fs::path seg = tmp.path / io_detail::SegmentFileName(entries.back().file_num);
      std::vector<uint8_t> junk(static_cast<size_t>((rng() % 96) + 1), 0x5Au);
      AppendFileBytes(seg, junk.data(), junk.size());
    }
  }

  TapSegmentWriter final_w(tmp.path);
  final_w.Recover();
  const auto entries = ReadTsi2Index(tmp.path);
  CHECK(entries.size() == expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    const Tsv2Frame frame = ReadTsv2Record(tmp.path, entries[i]);
    CHECK(frame.trace == expected[i].trace);
    CHECK(frame.taps_bf16 == expected[i].taps);
    CHECK(frame.window == expected[i].window);
    CHECK(ReadTsv2TraceOnly(tmp.path, entries[i]) == expected[i].trace);
  }
}

void TestTapDumpCommonHelpers() {
  // Argument parsing (Qwen4 vs DeepSeek flags and error cases).
  {
    std::vector<std::string> raw = {"qwen4_tap_dump", "ckpt", "in.dct3", "out",
                                    "--ctx", "16384", "--window", "2048", "--resume",
                                    "--max-store-gib", "128.5", "--sync-group", "4", "--limit", "10"};
    std::vector<char*> argv;
    for (auto& s : raw) argv.push_back(s.data());
    TapDumpOptions opts;
    std::string err;
    CHECK(ParseTapDumpArgs(static_cast<int>(argv.size()), argv.data(), &opts, false, &err));
    CHECK(opts.ctx == 16384 && opts.window == 2048 && opts.resume && opts.sync_group == 4 && opts.limit == 10);
    CHECK(std::fabs(opts.max_store_gib - 128.5) < 1e-9);

    // DeepSeek-only flags rejected on Qwen4, accepted on DeepSeek.
    std::vector<std::string> dsv = {"dsv41_tap_dump", "ckpt", "in.dct3", "out", "--prefill-rows", "512", "--exact", "--no-skip"};
    std::vector<char*> dargv;
    for (auto& s : dsv) dargv.push_back(s.data());
    TapDumpOptions qopts, dopts;
    CHECK(!ParseTapDumpArgs(static_cast<int>(dargv.size()), dargv.data(), &qopts, false, &err));
    CHECK(ParseTapDumpArgs(static_cast<int>(dargv.size()), dargv.data(), &dopts, true, &err));
    CHECK(dopts.prefill_rows == 512 && dopts.exact && dopts.no_skip);
  }

  // L1: ParsePositiveInt and ParseNonNegativeDouble must guard null/empty/overflow before strtol/strtod.
  {
    int iv = 42;
    double dv = 42.0;
    CHECK(!ParsePositiveInt(nullptr, &iv) && iv == 42);
    CHECK(!ParsePositiveInt("", &iv) && iv == 42);
    CHECK(!ParsePositiveInt("123", nullptr));
    CHECK(!ParsePositiveInt("999999999999999999999999999999", &iv));
    CHECK(!ParsePositiveInt("0", &iv) && !ParsePositiveInt("-5", &iv) && !ParsePositiveInt("12x", &iv));
    CHECK(ParsePositiveInt("128", &iv) && iv == 128);

    CHECK(!ParseNonNegativeDouble(nullptr, &dv) && dv == 42.0);
    CHECK(!ParseNonNegativeDouble("", &dv) && dv == 42.0);
    CHECK(!ParseNonNegativeDouble("1.5", nullptr));
    CHECK(!ParseNonNegativeDouble("1e5000", &dv));
    CHECK(!ParseNonNegativeDouble("-0.1", &dv) && !ParseNonNegativeDouble("nan", &dv) && !ParseNonNegativeDouble("inf", &dv));
    CHECK(ParseNonNegativeDouble("0", &dv) && dv == 0.0);
    CHECK(ParseNonNegativeDouble("3.5", &dv) && std::fabs(dv - 3.5) < 1e-12);
  }

  // Resume verification (trace + window/L/H/C) and LBHNC BF16 transpose + finiteness rejection.
  {
    TempDir tmp;
    const Dct3Trace t0 = MakePublicTrace({1, 2}, {3}, 16);
    const Dct3Trace t1 = MakePublicTrace({4, 5}, {6, 7}, 16);
    const std::vector<Dct3Trace> traces = {t0, t1};
    ValidateTracesForModel(traces, 16, 32);
    CHECK(Throws<std::invalid_argument>([&] { ValidateTracesForModel(traces, 32, 32); }, "vocab_size"));

    TapSegmentWriter writer(tmp.path);
    writer.Append(t0, std::vector<uint16_t>(2 * 3 * 4, 0x3F80u), Tsv2Geometry{2, 1, 1, 3, 4}, 2);
    const ExpectedTapShape match{2u, 1u, 4u, 2u};
    // Without --resume on non-empty store: fail closed.
    CHECK(Throws<std::runtime_error>([&] { (void)PrepareResumeStartIndex(writer, traces, false, match); }, "--resume"));
    // With --resume and matching prefix + (L, H, C, window): skips record 0.
    CHECK(PrepareResumeStartIndex(writer, traces, true, match) == 1);
    // M1: With --resume and changed window, L, H, or C: fail closed.
    CHECK(Throws<std::runtime_error>(
        [&] { (void)PrepareResumeStartIndex(writer, traces, true, ExpectedTapShape{2u, 1u, 4u, 4u}); }, "metadata mismatch"));
    CHECK(Throws<std::runtime_error>(
        [&] { (void)PrepareResumeStartIndex(writer, traces, true, ExpectedTapShape{3u, 1u, 4u, 2u}); }, "metadata mismatch"));
    CHECK(Throws<std::runtime_error>(
        [&] { (void)PrepareResumeStartIndex(writer, traces, true, ExpectedTapShape{2u, 2u, 4u, 2u}); }, "metadata mismatch"));
    CHECK(Throws<std::runtime_error>(
        [&] { (void)PrepareResumeStartIndex(writer, traces, true, ExpectedTapShape{2u, 1u, 8u, 2u}); }, "metadata mismatch"));
    // With --resume and altered spool: fail closed.
    const std::vector<Dct3Trace> wrong = {t1, t0};
    CHECK(Throws<std::runtime_error>([&] { (void)PrepareResumeStartIndex(writer, wrong, true, match); }, "mismatch"));

    // PackInterleavedFloatChunkToLbhncBf16: [rows=2, L=3, C=2] -> [L=3, 1, 1, total_N=3, C=2] at dst_row0=1.
    std::vector<float> chunk = {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,   // row 0: L0=[1,2], L1=[3,4], L2=[5,6]
        7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f  // row 1: L0=[7,8], L1=[9,10], L2=[11,12]
    };
    std::vector<uint16_t> dst(3 * 3 * 2, 0u);
    float max_abs = 0.0f;
    CHECK(PackInterleavedFloatChunkToLbhncBf16(chunk.data(), 2, 3, 2, 3, 1, dst.data(), &max_abs));
    CHECK(max_abs == 12.0f);
    CHECK(dst[(0 * 3 + 1) * 2 + 0] == FloatToBf16Rne(1.0f));
    CHECK(dst[(2 * 3 + 2) * 2 + 1] == FloatToBf16Rne(12.0f));
    chunk[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!PackInterleavedFloatChunkToLbhncBf16(chunk.data(), 2, 3, 2, 3, 1, dst.data(), &max_abs));
    chunk[3] = std::numeric_limits<float>::infinity();
    CHECK(!PackInterleavedFloatChunkToLbhncBf16(chunk.data(), 2, 3, 2, 3, 1, dst.data(), &max_abs));
  }
}

// Writes a multi-record, multi-segment rollover store + DCT3 spool for Python interop verification.
int RunInteropWrite(const fs::path& dir) {
  TapSegmentWriterOptions opts;
  opts.max_segment_bytes = 640;
  opts.sync_group_records = 2;
  TapSegmentWriter writer(dir, opts);

  std::vector<Dct3Trace> spool;
  // Record 0: exact PR 4 golden record.
  const Dct3Trace g = MakePublicTrace({1}, {2}, 4, {0, 1});
  writer.Append(g, std::vector<uint16_t>{0x3F80u, 0x4000u}, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
  spool.push_back(g);

  // Records 1..6: varied fingerprints, sessions, masks, and window slicing forcing multiple segment rollovers.
  for (uint32_t i = 1; i <= 6; ++i) {
    Dct3Trace t;
    t.prompt = {10u + i, 20u + i, 30u + i, 40u + i, 50u + i};
    t.completion = {60u + i, 70u + i};
    t.mask = {0, 0, 0, 0, 0, 1, static_cast<uint8_t>(i % 2 == 0 ? 1 : 0)};
    t.vocab_size = 512;
    t.kind = static_cast<uint8_t>(i % 4);
    t.finish_reason = static_cast<uint8_t>(i);
    t.flags = static_cast<uint16_t>(i * 7);
    t.session = 1000u + i;
    for (size_t b = 0; b < 16; ++b) t.model_fingerprint[b] = static_cast<uint8_t>((i * 17 + b) & 0xFFu);
    t.is_public = true;
    constexpr uint32_t L = 2, C = 8, W = 3;  // first_sup=5, start=2, N=5 => taps=160B, dct=99B, rec=384B
    std::vector<uint16_t> full_taps(L * 7 * C);
    for (size_t k = 0; k < full_taps.size(); ++k) {
      full_taps[k] = static_cast<uint16_t>((i * 256u + k) & 0xFFFFu);
    }
    writer.Append(t, full_taps, Tsv2Geometry{L, 1, 1, 7, C}, W);
    spool.push_back(t);
  }
  writer.Close();
  WriteDct3Spool(dir / "traces.dct3", spool);
  return 0;
}

// Verifies a Python-written multi-segment store (and optional traces.dct3), then appends one C++ record.
int RunInteropVerify(const fs::path& dir, bool append_one) {
  const auto entries = ReadTsi2Index(dir);
  if (entries.empty()) {
    std::fprintf(stderr, "interop-verify: empty index\n");
    return 1;
  }
  if (fs::exists(dir / "traces.dct3")) {
    const auto spool = ReadDct3Spool(dir / "traces.dct3");
    if (spool.size() != entries.size()) {
      std::fprintf(stderr, "interop-verify: spool size %zu != index size %zu\n", spool.size(), entries.size());
      return 1;
    }
    for (size_t i = 0; i < entries.size(); ++i) {
      const Tsv2Frame frame = ReadTsv2Record(dir, entries[i]);
      const Dct3Trace meta = ReadTsv2TraceOnly(dir, entries[i]);
      if (!(frame.trace == spool[i]) || !(meta == spool[i])) {
        std::fprintf(stderr, "interop-verify: trace mismatch at %zu\n", i);
        return 1;
      }
    }
  } else {
    for (const auto& e : entries) {
      const Tsv2Frame frame = ReadTsv2Record(dir, e);
      if (!(ReadTsv2TraceOnly(dir, e) == frame.trace)) return 1;
    }
  }
  if (append_one) {
    TapSegmentWriterOptions opts;
    opts.max_segment_bytes = 640;
    TapSegmentWriter writer(dir, opts);
    writer.Recover();
    const Dct3Trace extra = MakePublicTrace({1}, {2}, 4, {0, 1});
    writer.Append(extra, std::vector<uint16_t>{0x4040u, 0x4080u}, Tsv2Geometry{1, 1, 1, 2, 1}, 2);
    writer.Close();
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "--interop-write") {
      return RunInteropWrite(argv[2]);
    }
    if ((argc == 3 || argc == 4) && std::string(argv[1]) == "--interop-verify") {
      const bool append_one = (argc == 4 && std::string(argv[3]) == "--append");
      return RunInteropVerify(argv[2], append_one);
    }

    TestCrc32cHardwareAndTable();
    TestGoldenVectorsByteForByte();
    TestMultiSegmentRolloverAndAlignment();
    TestWindowSlicingAndProductionGeometries();
    TestGroupedFdatasyncAndBudgetCap();
    TestCrashRecoveryAndFailClosedBoundaries();
    TestRandomizedCrashAndRolloverProperty();
    TestTapDumpCommonHelpers();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
    return 1;
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "tap_segment_writer_test: %d failures\n", g_failures);
    return 1;
  }
  std::printf("tap_segment_writer_test: PASS\n");
  return 0;
}
