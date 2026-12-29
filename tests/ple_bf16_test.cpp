// CRUCIBLE_PLE_BF16 on the CPU: the header check of the BF16 n-gram table and the host
// gather of its rows (320 bytes, or 256 with QWEN4_MODEL_TARGET; engine/model/flashnext/weight_validation.h, ple_host.h).
// Also the check of the pack's own n-gram table (ValidatePle) and the scope of the sidecar files of a pack.
#undef _FORTIFY_SOURCE
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

static ino_t g_negative_fstat_ino = 0;
extern "C" int fstat(int fd, struct stat* info) noexcept {
  const int rc = int(::syscall(SYS_fstat, fd, info));
  if (rc == 0 && g_negative_fstat_ino != 0 && info->st_ino == g_negative_fstat_ino) info->st_size = -1;
  return rc;
}

#include "../engine/model/flashnext/weight_validation.h"
#include "../engine/model/flashnext/ple_host.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

namespace {
using namespace crucible;

const std::string kTensor = "model.language_model." + std::string(kPleTensor) + "ple_embedding.ngram_embedding.weight";

std::string TempDir() {
  const char* dir = std::getenv("TMPDIR");
  return dir && *dir ? dir : "/tmp";
}

std::string WriteFile(const std::string& bytes) {
  std::string path = TempDir() + "/ple_bf16_testXXXXXX";
  const int fd = mkstemp(path.data());
  if (fd < 0 || write(fd, bytes.data(), bytes.size()) != (ssize_t)bytes.size()) {
    std::perror("ple_bf16_test setup");
    std::exit(1);
  }
  close(fd);
  return path;
}

// A safetensors file like tools/ngram16/convert.py writes: metadata, one tensor, 8-byte header padding.
std::string Safetensors(const std::string& tensor_json, const std::string& payload) {
  std::string json = "{\"__metadata__\":{\"format\":\"ngram_bf16_concat\"}," + tensor_json + "}";
  json.append((8 - json.size() % 8) % 8, ' ');
  std::string out(8, '\0');
  for (int b = 0; b < 8; ++b) out[b] = char((uint64_t(json.size()) >> (8 * b)) & 255);
  return out + json + payload;
}

std::string TensorJson(const std::string& name, const std::string& dtype, int64_t rows, int64_t cols,
                       uint64_t begin, uint64_t end) {
  return "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + std::to_string(rows) + "," +
         std::to_string(cols) + "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
}

// The reason of the rejection, or "" when the file passes.
std::string Reject(const std::string& bytes, int64_t rows) {
  const std::string path = WriteFile(bytes);
  std::string reason;
  try {
    CheckPleBf16File(path, kTensor, rows);
  } catch (const std::runtime_error& e) {
    reason = e.what();
  }
  unlink(path.c_str());
  return reason;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// An integer float32 -> fp16 -> float32 rounding (nearest even), independent of the compiler's _Float16.
float IntegerRound16(uint16_t bits) {
  const uint32_t x = uint32_t(bits) << 16;
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int exp = int((x >> 23) & 255);
  const uint32_t man = x & 0x7fffffu;
  uint32_t h;
  if (exp == 255) h = sign | 0x7c00u | (man ? 0x200u : 0);
  else {
    // value = 1.man * 2^(exp-127); fp16 units of 2^-24 below 2^-14, else 10 mantissa bits.
    const int e = exp - 127;
    if (exp == 0 || e < -25) h = sign;  // zero, float subnormals, and values below half of 2^-24
    else if (e < -14) {
      const uint64_t full = uint64_t(man | 0x800000u);  // 2^23 units of 2^e
      const int shift = 23 - (e + 24);                  // to units of 2^-24
      uint64_t q = full >> shift;
      const uint64_t rest = full & ((uint64_t(1) << shift) - 1), half = uint64_t(1) << (shift - 1);
      if (rest > half || (rest == half && (q & 1))) ++q;
      h = sign | uint32_t(q);  // q = 1024 gives the smallest normal, which is right
    } else {
      uint32_t q = (uint32_t(e + 15) << 10) | (man >> 13);
      const uint32_t rest = man & 0x1fffu;
      if (rest > 0x1000u || (rest == 0x1000u && (q & 1))) ++q;
      h = q >= 0x7c00u ? sign | 0x7c00u : sign | q;
    }
  }
  // fp16 bits -> float32
  const uint32_t hs = (h & 0x8000u) << 16, he = (h >> 10) & 31, hm = h & 1023;
  uint32_t out;
  if (he == 31) out = hs | 0x7f800000u | (hm << 13);
  else if (he) out = hs | ((he + 112) << 23) | (hm << 13);
  else {
    float v = float(hm) * (1.0f / 16777216.0f);
    std::memcpy(&out, &v, 4);
    out |= hs;
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

namespace fs = std::filesystem;
const std::string kPle = "model.language_model." + std::string(kPleTensor);
const std::string kNgram = kPle + "ple_embedding.ngram_embedding.";

struct Tensor {
  std::string name, dtype;
  std::vector<int64_t> shape;
  std::string head;  // the first bytes; the rest of the tensor stays a hole of the file
};

void WriteShard(const fs::path& path, const std::vector<Tensor>& tensors) {
  std::string json = "{";
  std::vector<uint64_t> begins;
  uint64_t end = 0;
  for (const Tensor& t : tensors) {
    uint64_t bytes = st::DtypeBytes(t.dtype);
    std::string shape;
    for (const int64_t d : t.shape) {
      bytes *= uint64_t(d);
      shape += (shape.empty() ? "" : ",") + std::to_string(d);
    }
    begins.push_back(end);
    end += bytes;
    json += (json.size() > 1 ? "," : "") + ("\"" + t.name) + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + shape +
            "],\"data_offsets\":[" + std::to_string(begins.back()) + "," + std::to_string(end) + "]}";
  }
  json += "}";
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  for (int b = 0; b < 8; ++b) out.put(char(uint64_t(json.size()) >> (8 * b)));
  out << json;
  for (size_t i = 0; i < tensors.size(); ++i) {
    out.seekp(std::streamoff(8 + json.size() + begins[i]));
    out << tensors[i].head;
  }
  out.close();
  CHECK(out.good());
  fs::resize_file(path, 8 + json.size() + end);
}

// A checkpoint folder with one indexed shard; removed at the end of the case.
struct Folder {
  fs::path root;
  explicit Folder(const std::vector<Tensor>& tensors) {
    std::string pattern = TempDir() + "/ple_bf16_packXXXXXX";
    CHECK(mkdtemp(pattern.data()));
    root = pattern;
    WriteShard(root / "model.safetensors", tensors);
    std::ofstream index(root / "model.safetensors.index.json");
    index << "{\"weight_map\":{";
    for (size_t i = 0; i < tensors.size(); ++i) index << (i ? "," : "") << "\"" << tensors[i].name << "\":\"model.safetensors\"";
    index << "}}";
  }
  ~Folder() { fs::remove_all(root); }
  Folder(const Folder&) = delete;
  Folder& operator=(const Folder&) = delete;
};

// The message of the fatal error that fn throws (the C ABI mode), or "" when it throws none.
std::string Fault(const std::function<void()>& fn) {
  const FatalScope scope(FatalMode::kThrow);
  try {
    fn();
  } catch (const FatalError& error) {
    return error.what();
  }
  return "";
}

std::string Words(int64_t value, int count) {
  std::string out;
  for (int i = 0; i < count; ++i) out.append(reinterpret_cast<const char*>(&value), sizeof(value));
  return out;
}

// The fault of ValidatePle on a pack with these table tensors beside the fixed tensors of the block.
std::string PleFault(std::vector<Tensor> table) {
  std::vector<Tensor> all = {{kPle + "key_proj.weight", "F16", {kWide, kHidden}, ""},
                             {kPle + "value_proj.weight", "F16", {kHidden, kHidden}, ""},
                             {kPle + "norm_key.weight", "F16", {kWide}, ""},
                             {kPle + "norm_query.weight", "F16", {kWide}, ""},
                             {kPle + "norm_conv.weight", "F16", {kWide}, ""},
                             {kPle + "conv1d.weight", "F16", {kWide, 1, 4}, ""},
                             {kNgram + "layer_multipliers", "I64", {3}, Words(1, 3)},
                             {kNgram + "head_vocab_sizes", "I64", {kPleHeads}, Words(4, kPleHeads)},
                             {kNgram + "head_offsets", "I64", {kPleHeads}, Words(0, kPleHeads)},
                             {kNgram + "head_bias", "F16", {kPleHeads, kPleRowDim}, ""}};
  all.insert(all.end(), table.begin(), table.end());
  const Folder pack(all);
  st::Checkpoint ck(pack.root.string());
  return Fault([&] { ValidatePle(ck, kPle); });
}

void PackTables() {
  const auto exl3 = [](const char* shard, int k) {
    return Tensor{kNgram + shard + ".trellis", "I16", {8, kPleRowDim / 16 * k + 1}, ""};
  };
  CHECK(PleFault({exl3("shard_0", 4), exl3("shard_1", 4)}).empty());
  // SEC-11: the host table and the gather kernel take one row width.
  const std::string mixed = PleFault({exl3("shard_0", 4), exl3("shard_1", 6)});
  CHECK(Has(mixed, "shard_1.trellis") && Has(mixed, "one row width"));
  const auto fp8 = [](std::vector<int64_t> scale) {
    return std::vector<Tensor>{{kNgram + "shard_0.weight", "F8_E4M3", {8, kPleRowDim}, ""},
                               {kNgram + "weight_scale", "F32", std::move(scale), ""}};
  };
#ifdef QWEN4_MODEL_TARGET
  CHECK(PleFault(fp8({})).empty() && PleFault(fp8({1})).empty() && PleFault(fp8({1, 1})).empty());
  CHECK(Has(PleFault(fp8({2})), "scalar") && Has(PleFault(fp8({1, 0})), "scalar"));
  CHECK(PleFault({{kNgram + "weight", "BF16", {8, kPleRowDim}, ""}}).empty());
#else
  // The Flash-Next engine has no kernel for the FP8 and BF16 tables of a Qwen4 checkpoint.
  CHECK(Has(PleFault(fp8({})), "required PLE table is missing"));
  CHECK(Has(PleFault({{kNgram + "weight", "BF16", {8, kPleRowDim}, ""}}), "required PLE table is missing"));
#endif
}

// FN-06: only the Qwen4 build runs a checkpoint of BF16 linears.
void NativeLinearsNeedTheQwen4Build() {
  const Folder pack({{"model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", {1}, ""}});
  st::Checkpoint ck(pack.root.string());
#ifdef QWEN4_MODEL_TARGET
  CHECK(CheckpointIsNativeFp8Bf16(ck) && MtpLayerIsNativeFp8Bf16(ck));
#else
  CHECK(!CheckpointIsNativeFp8Bf16(ck) && !MtpLayerIsNativeFp8Bf16(ck));
#endif
}

// SEC-16: each sidecar file of a pack holds only the tensors of its role.
void SidecarsKeepTheirScope() {
  struct Case { std::string file, good, foreign; };
  const std::string visual = "model.visual.", mixer = "mtp.hyper_connection_mixer.";
  const std::vector<Case> cases = {
      {"ngram_embedding.safetensors", kNgram + "trellis", kPle + "key_proj.weight"},
      {"ngram_embedding-00001-of-00001.safetensors", kNgram + "shard_0.trellis", "lm_head.trellis"},
      {"vision_k6.safetensors", visual + "patch_embed.proj.weight", "mtp.fc_hidden.trellis"},
      {"mtp4.safetensors", "mtp.fc_embedding.weight", "lm_head.trellis"},
      {"mtp_hyper_connection_mixer_patch.safetensors", mixer + "hc_norm.weight", "mtp.fc_embedding.weight"},
      {"mtp_fc_hidden_bf16.safetensors", "mtp.fc_hidden.weight", "mtp.fc_hidden.weight_scale"},
  };
  for (const Case& c : cases) {
    const Folder pack({{"lm_head.trellis", "I16", {4}, "head"}});
    const std::string dir = pack.root.string();
    WriteShard(pack.root / c.file, {{c.good, "BF16", {4}, "good"}});
    {
      st::Checkpoint ck(dir);
      const bool fc_hidden = AttachCheckpointSidecars(ck, dir, /*vision=*/true);
      CHECK(fc_hidden == (c.good == "mtp.fc_hidden.weight") && ck.Has(c.good));
    }
    WriteShard(pack.root / c.file, {{c.good, "BF16", {4}, "good"}, {c.foreign, "I16", {4}, "evil"}});
    st::Checkpoint ck(dir);
    const std::string fault = Fault([&] { AttachCheckpointSidecars(ck, dir, /*vision=*/true); });
    CHECK(Has(fault, c.file) && Has(fault, c.foreign) && Has(fault, "tensor is outside "));
    CHECK(!ck.Has(c.good) && ck.MappedShardCount() == 0 && !std::memcmp(ck.Data("lm_head.trellis"), "head", 4));
  }
}

int OpenFds() {
  int count = 0;
  for ([[maybe_unused]] const auto& entry : fs::directory_iterator("/proc/self/fd")) ++count;
  return count;
}

// SEC-15: the caller gets the file that passed the check. A check that fails, or that has no taker, closes it.
void CheckedFileGoesToTheCaller(const std::string& good, const std::string& payload, int64_t rows) {
  const std::string path = WriteFile(good), link = path + ".link";
  CHECK(symlink(path.c_str(), link.c_str()) == 0);  // a Hugging Face snapshot holds links
  const int before = OpenFds();
  CheckPleBf16File(path, kTensor, rows);
  int fd = -1;
  bool threw = false;
  try {
    CheckPleBf16File(path, kTensor, rows + 1, &fd);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw && fd == -1 && OpenFds() == before);
  const PleBf16File file = CheckPleBf16File(link, kTensor, rows, &fd);
  CHECK(fd >= 0 && OpenFds() == before + 1);
  const std::string other = WriteFile(std::string(good.size(), '\0'));
  CHECK(rename(other.c_str(), path.c_str()) == 0);  // another file takes the path after the check
  {
    std::vector<PleOwnedFd> files;
    files.push_back(PleOwnedFd(fd, link));
    PleHostTable table(std::move(files), kPleBf16RowBytes, {{0, file.rows, file.offset}});
    std::vector<uint8_t> row(kPleBf16RowBytes);
    const int64_t last = rows - 1;
    table.Gather(&last, 1, row.data());
    CHECK(!std::memcmp(row.data(), payload.data() + size_t(last) * kPleBf16RowBytes, kPleBf16RowBytes));
  }
  CHECK(OpenFds() == before);
  unlink(path.c_str());
  CHECK(mkfifo(path.c_str(), 0600) == 0);
  alarm(10);  // an open that waits for a writer ends the test
  std::string reason;
  try {
    CheckPleBf16File(path, kTensor, rows);
  } catch (const std::runtime_error& e) {
    reason = e.what();
  }
  alarm(0);
  CHECK(Has(reason, "not a regular file") && OpenFds() == before);
  unlink(link.c_str());
  unlink(path.c_str());
}

// A row count whose byte size has no 64-bit value: 2^58 + 1 rows fold to the size of one row.
void RowCountsDoNotFold() {
  constexpr int64_t kFolded = (int64_t(1) << 58) + 1;
  static_assert(uint64_t(kFolded) * kPleBf16RowBytes == kPleBf16RowBytes);
  const std::string row(kPleBf16RowBytes, '\1');
  const std::string folded = Safetensors(TensorJson(kTensor, "BF16", kFolded, kPleRowDim, 0, row.size()), row);
  CHECK(Has(Reject(folded, kFolded), "row count"));
  for (const int64_t rows : {int64_t(0), int64_t(-1)})
    CHECK(Has(Reject(Safetensors(TensorJson(kTensor, "BF16", rows, kPleRowDim, 0, 0), ""), rows), "row count"));
  // The end of the header plus the largest offsets of the format.
  constexpr uint64_t kTop = uint64_t(INT64_MAX);
  CHECK(Has(Reject(Safetensors(TensorJson(kTensor, "BF16", 1, kPleRowDim, kTop - row.size(), kTop), row), 1), "file size"));
}
}  // namespace

int main() {
#ifdef QWEN4_MODEL_TARGET
  static_assert(kPleBf16RowBytes == 256);
#else
  static_assert(kPleBf16RowBytes == 320);
#endif
  PackTables();
  NativeLinearsNeedTheQwen4Build();
  SidecarsKeepTheirScope();
  RowCountsDoNotFold();
  // The switch: unset or empty is off; a path needs the host table.
  CHECK(PleBf16Path(nullptr, false) == nullptr && PleBf16Path("", true) == nullptr);
  CHECK(!std::strcmp(PleBf16Path("/x/t.safetensors", true), "/x/t.safetensors"));
  {
    std::string reason;
    try {
      PleBf16Path("/x/t.safetensors", false);
    } catch (const std::invalid_argument& e) {
      reason = e.what();
    }
    CHECK(Has(reason, "needs CRUCIBLE_PLE_HOST=1"));
  }
  // The reference value of every BF16 word: equal to the integer rounding, and equal to the BF16
  // number itself in the fp16 normal range (the range of the real table values).
  {
    int exact = 0, rounded = 0, nan = 0;
    for (uint32_t b = 0; b < 65536; ++b) {
      const float got = PleBf16HostValue(uint16_t(b)), want = IntegerRound16(uint16_t(b));
      const uint32_t word = b << 16;
      float v;
      std::memcpy(&v, &word, 4);
      if (v != v) {
        CHECK(got != got);
        ++nan;
        continue;
      }
      CHECK(!std::memcmp(&got, &want, 4));
      const float a = v < 0 ? -v : v;
      if (a == 0.f || (a >= 6.103515625e-05f && a <= 65504.f)) {
        CHECK(!std::memcmp(&got, &v, 4));
        ++exact;
      } else ++rounded;
    }
    CHECK(nan == 2 * 127 && exact + rounded + nan == 65536);
  }
  // Rows of 2 synthetic shards; global row = shard * kShardRows + row in shard, as in the real file.
  constexpr int64_t kShardRows = 6421;  // a shard edge falls inside a page
  constexpr int64_t kRows = 2 * kShardRows;
  std::mt19937_64 rng(20261019);
  std::string payload(size_t(kRows) * kPleBf16RowBytes, '\0');
  for (auto& c : payload) c = char(rng());
  const std::string good = Safetensors(TensorJson(kTensor, "BF16", kRows, kPleRowDim, 0, payload.size()), payload);

  // A valid file: the offset of row 0 is the end of the header, which is not page aligned.
  const std::string path = WriteFile(good);
  const PleBf16File f = CheckPleBf16File(path, kTensor, kRows);
  CHECK(f.rows == kRows);
  CHECK(f.offset == good.size() - payload.size());
  CHECK(f.offset % PleHostTable::kPage != 0);
  // CRU-M9: CheckPleBf16File must reject st_size < 0 before casting to uint64_t.
  {
    struct stat st{};
    CHECK(::stat(path.c_str(), &st) == 0);
    const int before = OpenFds();
    int fd = -1;
    std::string reason;
    g_negative_fstat_ino = st.st_ino;
    try {
      (void)CheckPleBf16File(path, kTensor, kRows, &fd);
    } catch (const std::runtime_error& e) {
      reason = e.what();
    }
    g_negative_fstat_ino = 0;
    CHECK(Has(reason, "negative file size") && fd == -1 && OpenFds() == before);
  }
  CheckedFileGoesToTheCaller(good, payload, kRows);

  // Header checks: each case names its reason.
  const uint64_t n = payload.size();
  CHECK(Has(Reject(Safetensors(TensorJson(kTensor, "F16", kRows, kPleRowDim, 0, n), payload), kRows), "dtype is F16"));
  CHECK(Has(Reject(Safetensors(TensorJson(kTensor, "I16", kRows, kPleRowDim, 0, n), payload), kRows), "want BF16"));
  CHECK(Has(Reject(good, kRows + 1), "shape does not match"));
  CHECK(Has(Reject(Safetensors(TensorJson(kTensor, "BF16", kRows * 2, kPleRowDim / 2, 0, n), payload), kRows),
            "shape does not match"));
  CHECK(Has(Reject(Safetensors(TensorJson(kTensor, "BF16", kRows, kPleRowDim, 0, n - 2), payload), kRows),
            "data_offsets"));
  CHECK(Has(Reject(good.substr(0, good.size() - 1), kRows), "file size"));    // short file
  CHECK(Has(Reject(good + std::string(320, '\0'), kRows), "file size"));       // longer file
  CHECK(Has(Reject(Safetensors(TensorJson(kTensor + "x", "BF16", kRows, kPleRowDim, 0, n), payload), kRows),
            "want one tensor"));
  CHECK(Has(Reject(Safetensors(TensorJson(kTensor, "BF16", kRows, kPleRowDim, 0, n) + "," +
                               TensorJson("other", "BF16", 1, 1, n, n + 2), payload + "xx"), kRows),
            "want one tensor"));
  CHECK(Has(Reject(std::string("\xff\xff\xff\xff\x00\x00\x00\x00", 8) + "{}", kRows), "not plausible"));
  CHECK(Has(Reject("abc", kRows), "shorter than"));
  CHECK(Has(Reject(Safetensors("\"broken\":", payload), kRows), "bad header"));
  {
    std::string reason;
    try {
      CheckPleBf16File(TempDir() + "/ple_bf16_test_missing_file", kTensor, kRows);
    } catch (const std::runtime_error& e) {
      reason = e.what();
    }
    CHECK(Has(reason, "cannot open"));
  }

  // The host table gathers the exact file bytes of the rows: decode-sized, at the shard edge,
  // first and last row, and prefill-sized (the worker pool).
  PleHostTable t(path, kPleBf16RowBytes, {{0, f.rows, f.offset}});
  constexpr size_t kRow = kPleBf16RowBytes;
  CHECK(t.Rows() == kRows && t.Segments() == 1 && t.RowBytes() == kRow);
  auto expect = [&](int64_t r) { return good.data() + f.offset + size_t(r) * kPleBf16RowBytes; };
  for (size_t count : {size_t(16), size_t(4096 * 16)}) {
    std::vector<int64_t> rows(count);
    for (auto& r : rows) r = int64_t(rng() % kRows);
    rows[0] = 0;
    rows[1] = kShardRows - 1;
    rows[2] = kShardRows;
    rows[count - 1] = kRows - 1;
    std::vector<uint8_t> out(count * kPleBf16RowBytes, 0xa5);
    for (int pass = 0; pass < 2; ++pass) {
      t.Gather(rows.data(), count, out.data());
      for (size_t i = 0; i < count; ++i) CHECK(!std::memcmp(out.data() + i * kRow, expect(rows[i]), kRow));
    }
    std::vector<uint8_t> async(count * kPleBf16RowBytes, 0x5a);
    t.Start(rows.data(), count, async.data());
    t.Wait();
    CHECK(async == out);
  }
  // Every row that crosses a page edge reads both pages.
  int crossing = 0;
  for (int64_t r = 0; r < kRows && crossing < 64; ++r) {
    const uint64_t o = f.offset + uint64_t(r) * kRow;
    if (o / PleHostTable::kPage == (o + kRow - 1) / PleHostTable::kPage) continue;
    uint8_t row[kRow];
    t.Gather(&r, 1, row);
    CHECK(!std::memcmp(row, expect(r), kRow));
    ++crossing;
  }
  CHECK(crossing == 64);
  // Out-of-range rows fail closed.
  for (int64_t bad : {int64_t(-1), kRows}) {
    uint8_t row[kRow];
    bool threw = false;
    try {
      t.Gather(&bad, 1, row);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    CHECK(threw);
  }
  unlink(path.c_str());
  std::puts("ple_bf16_test: ok");
  return 0;
}
