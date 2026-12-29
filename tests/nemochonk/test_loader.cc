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

#include "../../engine/model/nemochonk/weights.h"
#include "../../engine/model/nemochonk/route_dump.h"
#include "../../engine/model/nemochonk/kernels/expert_scales.h"
#include "../../engine/model/nemochonk/kernels/huffman.h"
#include <cassert>
#include <chrono>
#include <csignal>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <filesystem>
#include <fstream>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace crucible::nemochonk;

template<class F> void rejects(F f) {
  try { f(); } catch (const std::runtime_error&) { return; }
  assert(false && "accepted invalid checkpoint");
}

static std::string ReadAll(const std::filesystem::path& path) {
  std::ifstream in(path,std::ios::binary);
  return {std::istreambuf_iterator<char>(in),{}};
}
static void WriteAll(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path,std::ios::binary);
  out << text;
  assert(out.good());
}
// A path can name a FIFO. Turn an open that blocks into a failure instead of a stuck test run.
struct HangGuard {
  HangGuard() { alarm(60); }
  HangGuard(const HangGuard&) = delete;
  HangGuard& operator=(const HangGuard&) = delete;
  ~HangGuard() { alarm(0); }
};
struct TempDir {
  explicit TempDir(std::string pattern) {
    assert(mkdtemp(pattern.data()));
    path = std::filesystem::absolute(pattern);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  ~TempDir() { std::error_code ec; std::filesystem::remove_all(path,ec); }
  std::filesystem::path path;
};

// Four tiny shards with one 17-byte tensor each. The third one is not resident.
static void WriteShards(const std::filesystem::path& root, char first, Layout& schema, Index& index) {
  schema.clear();
  index.clear();
  for (int i=0;i<4;++i) {
    std::string name = "x" + std::to_string(i);
    auto header = "{\"" + name + R"(":{"shape":[17],"dtype":"U8","data_offsets":[0,17]}})";
    uint64_t length = header.size();
    WriteAll(root/Shard(i), std::string(reinterpret_cast<const char*>(&length),sizeof(length)) + header +
                                std::string(17,char(first+i)));
    schema.emplace(name, Tensor{"U8",{17},i!=2});
    index.emplace(name,i);
  }
}

// SEC-20: the scan, the hash, the packers and the stream read one set of descriptors.
void RetainedShards() {
  namespace fs = std::filesystem;
  const TempDir tmp("nemo-retain-XXXXXX");
  const fs::path root = tmp.path/"snapshot", blobs = tmp.path/"blobs", other = tmp.path/"other";
  for (const auto& dir : {root,blobs,other}) fs::create_directory(dir);
  Layout schema;
  Index index;
  WriteShards(other,'A',schema,index);
  WriteShards(blobs,'a',schema,index);
  // A Hugging Face snapshot holds relative symlinks into the blob folder.
  for (int i=0;i<4;++i) fs::create_symlink("../blobs/"+Shard(i),root/Shard(i));
  auto stream=[&](const ShardFiles& shards, const std::function<void()>& during={}) {
    std::string seen;
    Stream(shards,schema,index,[&](const std::string&, size_t, const uint8_t* src, size_t n) {
      if (seen.empty() && during) during();
      seen.append(reinterpret_cast<const char*>(src),n);
    });
    return seen;
  };
  auto expect=[](char first) {
    return std::string(17,first)+std::string(17,char(first+1))+std::string(17,char(first+3));
  };
  assert(stream(OpenShards(root)) == expect('a'));
  assert(stream(OpenShards(other)) == expect('A'));

  // Replace every path after the open, and one more time between two shards of the stream.
  {
    const ShardFiles shards = OpenShards(root);
    auto swap=[&] {
      for (int i=0;i<4;++i) {
        fs::remove(root/Shard(i));
        fs::create_symlink("../other/"+Shard(i),root/Shard(i));
      }
    };
    swap();
    assert(shards[0].Header() == File((blobs/Shard(0)).string()).Header());
    assert(stream(shards,swap) == expect('a'));
    fs::remove(blobs/Shard(3));
    assert(stream(shards) == expect('a'));
    assert(stream(OpenShards(root)) == expect('A'));
  }

  // A new size or a new modification time of the open file itself invalidates the load.
  {
    const ShardFiles shards = OpenShards(other);
    rejects([&] { stream(shards,[&] { fs::resize_file(other/Shard(1),fs::file_size(other/Shard(1))+1); }); });
  }
  WriteShards(other,'A',schema,index);
  {
    const ShardFiles shards = OpenShards(other);
    assert(shards[2].Unmodified());
    fs::last_write_time(other/Shard(2),fs::last_write_time(other/Shard(2))+std::chrono::seconds(5));
    assert(!shards[2].Unmodified());
    rejects([&] { stream(shards); });
  }

  // A FIFO, a folder and a missing shard fail at once and leave no descriptor behind.
  auto open_files=[] {
    return std::distance(fs::directory_iterator("/proc/self/fd"),fs::directory_iterator{});
  };
  const HangGuard guard;
  const auto before = open_files();
  fs::remove(root/Shard(3));
  rejects([&] { OpenShards(root); });
  assert(mkfifo((root/Shard(3)).c_str(),0600) == 0);
  rejects([&] { OpenShards(root); });
  fs::remove(root/Shard(3));
  fs::create_directory(root/Shard(3));
  rejects([&] { OpenShards(root); });
  assert(open_files() == before);
}

// NC-06: the dump path is an operator setting, so a planted link or FIFO must not redirect or block the server.
void RouteDumpFiles() {
  namespace fs = std::filesystem;
  const TempDir tmp("nemo-routes-XXXXXX");
  const fs::path dump = tmp.path/"routes", victim = tmp.path/"victim";
  const RouteDumpRowMeta meta{10,0,0,42};
  std::array<int32_t,10> ids{};
  std::iota(ids.begin(),ids.end(),0);
  auto append=[&](const fs::path& path) {
    RouteDumpWriter writer(path.string());
    writer.WriteRecord(3,0,{&meta,1},ids);
  };
  const mode_t mask = umask(0);
  append(dump);
  umask(mask);
  struct stat st{};
  assert(stat(dump.c_str(),&st) == 0 && (st.st_mode & 0777) == 0600);
  append(dump);  // A second writer appends.
  const auto records = ReadRouteDump(dump.string());
  assert(records.size() == 2 && records[1].moe_layer == 3 && records[1].rows[0].token_id == 42);
  assert(std::equal(ids.begin(),ids.end(),records[1].ids.begin(),records[1].ids.end()));

  // CRU-M9: RouteDumpFile must reject st_size < 0 before casting to uint64_t.
  {
    struct stat neg_st{};
    assert(stat(dump.c_str(), &neg_st) == 0);
    struct NegGuard {
      explicit NegGuard(ino_t ino) { g_negative_fstat_ino = ino; }
      ~NegGuard() { g_negative_fstat_ino = 0; }
    } neg_guard(neg_st.st_ino);
    for (auto fn : {std::function<void()>([&] { (void)RouteDumpFile(dump.string(), O_RDONLY); }),
                    std::function<void()>([&] { (void)ReadRouteDump(dump.string()); }),
                    std::function<void()>([&] { RouteDumpWriter writer(dump.string()); })}) {
      std::string what;
      try {
        fn();
      } catch (const std::runtime_error& e) {
        what = e.what();
      }
      assert(what.find("negative file size") != std::string::npos);
    }
  }

  // A write that fails half way (here at a file size limit) keeps the complete records and accepts the next one.
  {
    const fs::path small = tmp.path/"small";
    RouteDumpWriter writer(small.string());
    writer.WriteRecord(3,0,{&meta,1},ids);
    const std::vector<RouteDumpRowMeta> rows(100,meta);
    const std::vector<int32_t> many(1000,7);
    rlimit old{};
    assert(getrlimit(RLIMIT_FSIZE,&old) == 0);
    const auto handler = std::signal(SIGXFSZ,SIG_IGN);
    const rlimit limit{1000,old.rlim_max};
    assert(setrlimit(RLIMIT_FSIZE,&limit) == 0);
    rejects([&] { writer.WriteRecord(4,0,rows,many); });
    assert(setrlimit(RLIMIT_FSIZE,&old) == 0);
    std::signal(SIGXFSZ,handler);
    assert(ReadRouteDump(small.string()).size() == 1);
    writer.WriteRecord(5,0,{&meta,1},ids);
    assert(ReadRouteDump(small.string()).size() == 2);
  }

  // A symlink is refused in both directions, and its target keeps its bytes. An empty target stays empty.
  const fs::path link = tmp.path/"link";
  for (const std::string& text : {std::string("do not touch"),std::string(),ReadAll(dump)}) {
    WriteAll(victim,text);
    fs::create_symlink("victim",link);
    rejects([&] { append(link); });
    rejects([&] { ReadRouteDump(link.string()); });
    assert(ReadAll(victim) == text);
    fs::remove(link);
  }
  fs::create_symlink("absent",link);
  rejects([&] { append(link); });
  assert(!fs::exists(tmp.path/"absent"));

  const fs::path fifo = tmp.path/"fifo";
  assert(mkfifo(fifo.c_str(),0600) == 0);
  for (const fs::path& path : {fifo,tmp.path,fs::path("/dev/null")}) {
    const HangGuard guard;
    rejects([&] { append(path); });
    rejects([&] { ReadRouteDump(path.string()); });
  }

  // A foreign file keeps its bytes. No open truncates.
  WriteAll(victim,"a file with a different format");
  rejects([&] { append(victim); });
  assert(ReadAll(victim) == "a file with a different format");

  // Every cut of a valid dump is corrupt, except at a record boundary.
  const std::string bytes = ReadAll(dump);
  const size_t record = sizeof(RouteDumpRecordHeader)+sizeof(meta)+sizeof(ids);
  assert(bytes.size() == sizeof(RouteDumpFileHeader)+2*record);
  for (size_t n=0;n<bytes.size();++n) {
    WriteAll(victim,bytes.substr(0,n));
    const bool whole = n>=sizeof(RouteDumpFileHeader) && (n-sizeof(RouteDumpFileHeader))%record==0;
    bool refused = false;
    try { ReadRouteDump(victim.string()); } catch (const std::invalid_argument&) { refused = true; }
    assert(refused == !whole);
  }
  // A sparse file above the limit fails before the reader allocates for it.
  WriteAll(victim,bytes);
  fs::resize_file(victim,kRouteDumpMaxReadBytes+1);
  rejects([&] { ReadRouteDump(victim.string()); });
}

void StreamFixture() {
  namespace fs = std::filesystem;
  const TempDir tmp("nemo-shards-XXXXXX");
  const std::string root = tmp.path.string();
  Layout schema;
  Index index;
  WriteShards(root,'a',schema,index);
  const ShardFiles shards = OpenShards(root);
  for (size_t block : {1,4,7,16,17,32}) {
    std::array<size_t,4> ends{};
    Stream(shards,schema,index,[&](const std::string& name, size_t offset, const uint8_t* src, size_t n) {
      int i = index.at(name), open = 0;
      for (const auto& fd : fs::directory_iterator("/proc/self/fd")) {
        std::error_code ec;
        if (fs::read_symlink(fd,ec).parent_path() == tmp.path) ++open;
      }
      assert(open == 4 && n && n <= block && offset == ends[i]);
      for (size_t j=0;j<n;++j) assert(src[j] == 'a'+i);
      ends[i] += n;
    },block);
    assert((ends == std::array<size_t,4>{17,17,0,17}));
  }
  auto sink = [](const auto&...) { assert(false); };
  rejects([&] { Stream(shards,schema,index,sink,kStage+1); });
  index.at("x0") = 1;
  rejects([&] { Stream(shards,schema,index,sink,32); });
}

namespace scales = crucible::nemochonk::kernels::expert_scales;

template<bool Down>
static void ScalePacking() {
  constexpr unsigned count=kInner*kLatent/32, width=Down ? 16 : 12;
  std::vector<uint8_t> raw(count);
  auto round_trip=[&]() {
    const auto packed=scales::Pack<Down>(raw);
    for (unsigned i=0;i<count;++i) {
      assert(scales::Read<Down>(packed.data(),i)==raw[i]);
      const auto word=scales::UnpackScaleQuad<Down>(packed.data(),i/4);
      assert(uint8_t(word>>(8*(i%4)))==raw[i]);
    }
    return packed.size();
  };
  // Cover every byte of four packed codes and all W1 bases for a full
  // four-value palette, including subnormal scales. W2 uses 119..122.
  for (unsigned i=0;i<count;++i) {
    int base=Down ? 119 : (i/width)%252;
    raw[i]=base+(((i/4)>>(2*(i%4)))&3);
  }
  assert(round_trip()==count/width);
  // The all-ones W2 code collides with the escape tag. Preserve it even
  // when all four codes are valid. Put escapes at both ends of the matrix.
  std::fill(raw.begin(),raw.begin()+width,Down ? 122 : 0);
  if constexpr (!Down) raw[width-1]=254;
  raw.back()=0;
  raw[count-2]=254;
  assert(round_trip()==count/width+2*(width/4));
  // The final escape offset must still fit if every block needs fallback.
  for (unsigned i=0;i<count;++i) raw[i]=i%255;
  assert(round_trip()==count/width+count/4);
  raw.back()=255;
  try { scales::Pack<Down>(raw); assert(false); } catch (const std::invalid_argument&) {}
  raw.pop_back();
  try { scales::Pack<Down>(raw); assert(false); } catch (const std::invalid_argument&) {}
}

void DraftOverlayFixture(const Layout& schema) {
  namespace fs = std::filesystem;
  const std::vector<std::string> bf16_names = {
      "mtp_linear.weight",
      "mtp_norm.weight",
      "mtp_norm_e.weight",
      "mtp_norm_h.weight",
      "mtp_layers.0.attention.wq.weight",
      "mtp_layers.0.attention.wk.weight",
      "mtp_layers.0.attention.wv.weight",
      "mtp_layers.0.attention.wo.weight",
      "mtp_layers.0.attention_norm.weight",
      "mtp_layers.0.ffn_norm.weight",
      "mtp_layers.0.gate.weight",
      "mtp_layers.0.routed_expert_down_proj.weight",
      "mtp_layers.0.routed_expert_norm.weight",
      "mtp_layers.0.routed_expert_up_proj.weight",
      "mtp_layers.0.shared_experts.w1.weight",
      "mtp_layers.0.shared_experts.w2.weight",
      "mtp_layers.0.shortcut_moe_pre_norm.weight",
  };
  constexpr const char* kBiasName = "mtp_layers.0.router_biases";

  char pattern[] = "nemo-draft-XXXXXX";
  assert(mkdtemp(pattern));
  const fs::path root = pattern;
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{root};

  auto build = [&](const std::string& filename, const std::vector<std::string>& names,
                   const std::function<void(const std::string&, std::vector<uint8_t>&)>& mutate = {}) {
    std::string header = "{";
    size_t offset = 0;
    for (size_t i = 0; i < names.size(); ++i) {
      if (i) header += ",";
      const auto& name = names[i];
      const auto it = schema.find(name);
      const std::string dtype = it != schema.end() ? it->second.dtype : "BF16";
      const auto shape = it != schema.end() ? it->second.shape : std::vector<int64_t>{2};
      const size_t bytes = it != schema.end() ? it->second.Bytes() : 4;
      header += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
      for (size_t s = 0; s < shape.size(); ++s) {
        if (s) header += ",";
        header += std::to_string(shape[s]);
      }
      header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
      offset += bytes;
    }
    header += "}";
    std::vector<uint8_t> payload(offset, 0);
    if (mutate) {
      size_t cur = 0;
      for (const auto& name : names) {
        const size_t bytes = schema.contains(name) ? schema.at(name).Bytes() : 4;
        std::vector<uint8_t> slice(bytes, 0);
        mutate(name, slice);
        std::memcpy(payload.data() + cur, slice.data(), bytes);
        cur += bytes;
      }
    }
    const uint64_t hlen = header.size();
    const fs::path p = root / filename;
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    assert(out.good());
    crucible::Sha256 d;
    d.Update(reinterpret_cast<const uint8_t*>(&hlen), sizeof(hlen));
    d.Update(reinterpret_cast<const uint8_t*>(header.data()), header.size());
    d.Update(payload.data(), payload.size());
    return std::pair{p.string(), d.HexDigest()};
  };

  // Empty-string option handling.
  {
    DraftOverlay empty(false, schema, "", "");
    assert(!empty.Loaded());
    assert(empty.Sha256Hex().empty());
    empty.Finish();
  }
  rejects([&] { DraftOverlay(false, schema, "", std::string(64, 'a')); });

  // Valid 17-tensor overlay + empty SHA-256 accepted + exact refusal + SHA mismatch.
  auto [p17, sha17] = build("ov17.safetensors", bf16_names);
  {
    DraftOverlay ok(false, schema, p17, sha17);
    assert(ok.Loaded());
    assert(ok.Sha256Hex() == sha17);
    // Non-sequential / out-of-order read rejected.
    rejects([&] { ok.Find("mtp_norm.weight", 2, 2); });
    // Slice overrun rejected.
    rejects([&] { ok.Find("mtp_norm.weight", schema.at("mtp_norm.weight").Bytes(), 2); });
    for (const auto& name : bf16_names) {
      const size_t bytes = schema.at(name).Bytes();
      assert(ok.Find(name, 0, bytes) != nullptr);
    }
    // Repeated read rejected.
    rejects([&] { ok.Find("mtp_norm.weight", 0, 2); });
    ok.Finish();
  }
  {
    DraftOverlay ok_nosha(false, schema, p17, "");
    assert(ok_nosha.Loaded() && ok_nosha.Sha256Hex() == sha17);
    // Missing one tensor read fails Finish().
    for (size_t i = 0; i + 1 < bf16_names.size(); ++i) {
      assert(ok_nosha.Find(bf16_names[i], 0, schema.at(bf16_names[i]).Bytes()) != nullptr);
    }
    rejects([&] { ok_nosha.Finish(); });
  }
  rejects([&] { DraftOverlay(true, schema, p17, sha17); });
  rejects([&] { DraftOverlay(false, schema, p17, std::string(64, '0')); });
  rejects([&] { DraftOverlay(false, schema, p17, "not-hex"); });

  // Valid 18-tensor overlay with FP32 router_biases.
  auto names18 = bf16_names;
  names18.push_back(kBiasName);
  auto [p18, sha18] = build("ov18.safetensors", names18);
  {
    DraftOverlay ok18(false, schema, p18, sha18);
    assert(ok18.Loaded() && ok18.Sha256Hex() == sha18);
    for (const auto& name : names18) {
      assert(ok18.Find(name, 0, schema.at(name).Bytes()) != nullptr);
    }
    ok18.Finish();
  }

  // Wrong tensor count: 16 and 19.
  auto names16 = bf16_names;
  names16.pop_back();
  auto [p16, sha16] = build("ov16.safetensors", names16);
  rejects([&] { DraftOverlay(false, schema, p16, sha16); });

  auto names19 = names18;
  names19.push_back("mtp_layers.0.attention.indexer.wq_b.weight");
  auto [p19, sha19] = build("ov19.safetensors", names19);
  rejects([&] { DraftOverlay(false, schema, p19, sha19); });

  // Unexpected tensor name (17 tensors, last replaced with non-allowed tensor).
  auto names_bad = bf16_names;
  names_bad.back() = "mtp_layers.0.attention.indexer.wq_b.weight";
  auto [pbad, shabad] = build("ov_badname.safetensors", names_bad);
  rejects([&] { DraftOverlay(false, schema, pbad, shabad); });

  // Non-finite BF16 weight (Inf 0x7f80 and NaN 0x7fc0).
  for (uint16_t bad_bf16 : {uint16_t{0x7f80}, uint16_t{0x7fc0}}) {
    auto [pnf, shanf] = build("ov_nf_bf16.safetensors", bf16_names, [&](const std::string& name, std::vector<uint8_t>& slice) {
      if (name == "mtp_norm.weight") std::memcpy(slice.data(), &bad_bf16, 2);
    });
    rejects([&] { DraftOverlay(false, schema, pnf, shanf); });
  }

  // Non-finite FP32 router bias (Inf and NaN).
  for (float bad_f32 : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    auto [pnfb, shanfb] = build("ov_nf_bias.safetensors", names18, [&](const std::string& name, std::vector<uint8_t>& slice) {
      if (name == kBiasName) std::memcpy(slice.data(), &bad_f32, 4);
    });
    rejects([&] { DraftOverlay(false, schema, pnfb, shanfb); });
  }
}

// Charge every Huffman group as native, including the read pad, row
// headers and table. MXFP8 savings must cover even this worst case.
static void ExactPlan(const Layout& schema) {
  namespace h = crucible::nemochonk::kernels::huffman;
  uint64_t resident = kResident + kGdp*(3072+9216+4608)*4*sizeof(uint16_t);  // stacked filters
  uint64_t target = 0, draft = 0;
  int matrices = 0;
  for (const auto& [name,t] : schema) {
    if (!t.resident) continue;
    if (t.dtype!="BF16" || t.shape.size()!=2 || !name.ends_with(".weight")) continue;
    const auto key = name.substr(0,name.size()-7);
    const auto scale = schema.find(key+".qscale_weight");
    if (scale!=schema.end()) {
      resident -= Aligned(t.Bytes()) + Aligned(scale->second.Bytes());
      resident += Aligned(t.Bytes()/2*33/32);
      continue;
    }
    const bool project = LosslessProjection(key,t.shape[1]);
    assert(project == (key!="tok_embeddings" && !key.ends_with("_conv1d")));
    if (!project) continue;
    const auto groups = t.Bytes()/(2*h::kCols);
    assert(groups && groups<=h::kMaxRows && groups*2*h::kCols==t.Bytes());
    assert(key=="output" || groups<=9216);
    resident += Aligned(t.Bytes()+16)-Aligned(t.Bytes()) + Aligned(groups*sizeof(h::Row)) + sizeof(h::Packed::table);
    ++matrices;
    if (key.starts_with("mtp_layers.")) draft += t.Bytes();
    if (key.starts_with("layers.") && (t.shape[1]!=kWidth || t.shape[0]<1536)) target += t.Bytes();
  }
  assert(matrices==330 && target==679673856 && draft==13393920);
  assert(resident<=kResident);
}

int main(int argc, char** argv) {
  StreamFixture();
  RetainedShards();
  RouteDumpFiles();
  ScalePacking<false>();
  ScalePacking<true>();
#if defined(NEMOCHONK_PREFILL_16K)
  static_assert(kPromptRows == 16384);
  static_assert(kWorkspaceBudget == (1792ULL << 20));
  static_assert(kVisionWorkspaceBytes == (528ULL << 20));
#endif
  constexpr uint64_t kExtraWs = kWorkspaceBudget - (640ULL << 20);
  constexpr uint64_t kExtraVis = kVisionWorkspaceBytes - (528ULL << 20);
  assert(Reservation(1048576, true, false) == 67637785856ULL + kExtraWs);
  assert(Reservation(1048576, false, false) == 60405969600ULL + kExtraWs);
  assert(Reservation(1048576, true, true) == 71530665216ULL + kExtraWs + kExtraVis);
  assert(Reservation(1048576, false, true) == 64298848960ULL + kExtraWs + kExtraVis);
  constexpr uint64_t mib = 1ULL << 20;
  constexpr uint64_t saved=32ULL*(8*24*64*128 + 10*16896)*sizeof(float);
  constexpr uint64_t packed=32ULL*262144*sizeof(float);
  assert(Reservation(1)>=kResident+kTables+saved+31653888);
  assert(AdditionalReservation(1048576,1,true,2048)==(2048+64+65)*mib);
  for (int n=2; n<=kMaxSlots; ++n) {
    const int ctx=1048576;
    const uint64_t extra=uint64_t(n-1)*(272*mib)+64*mib+uint64_t(n)*(64ULL*ctx+mib);
    const uint64_t peer=saved+31653888+mib+3072*sizeof(float);
    assert(AdditionalReservation(ctx,n,false,0)>=uint64_t(n-1)*peer+packed);
    assert(AdditionalReservation(ctx,n,false,0)==extra);
    assert(AdditionalReservation(ctx,n,true,2048)==extra+(2048+32*n)*mib);
  }
  rejects([] { AdditionalReservation(0,2,false,0); });
  rejects([] { AdditionalReservation(4096,0,false,0); });
  rejects([] { AdditionalReservation(4096,kMaxSlots+1,false,0); });
  rejects([] { AdditionalReservation(4096,8,true,-1); });
  rejects([] { Reservation(0); });
  rejects([] { Reservation(1048577); });
  uint8_t scale = 255;
  rejects([&] { CheckScales("w1.weight_scale", &scale, 1); });
  float invalid = .7f;
  rejects([&] { CheckScales("wk.qscale_weight", reinterpret_cast<uint8_t*>(&invalid), 4); });
  const auto schema = Schema();
  ExactPlan(schema);
  assert(schema.size() == 60861);
  // BF16 ignores the trunk scale payload, not the MXFP4 expert scales or header checks.
  const auto raw = Schema(false, true);
  assert(raw.size() == schema.size());
  for (const auto& [key, t] : schema) {
    assert(raw.at(key).resident == (t.resident && !key.ends_with(".qscale_weight")));
    assert(raw.at(key).Bytes() == t.Bytes());
  }
  assert(schema.contains("layers.5.experts.511.w1.weight_scale"));
  assert(!schema.contains("layers.6.gate.weight"));
  assert(schema.at("layers.71.ffn.ffn.w1.weight").shape[0] == 12288);
  assert(schema.at("mtp_layers.0.attention.indexer.wq_b.qscale_weight").dtype == "F32");
  assert(schema.at("layers.0.attention.wk.weight").shape[0] == 9216);
  uint64_t total = 0, resident = 0, raw_resident = 0;
  for (const auto& [key, t] : schema) {
    total += t.Bytes();
    if (t.resident) resident += Aligned(t.Bytes());
    if (raw.at(key).resident) raw_resident += Aligned(t.Bytes());
  }
  assert(total == 63283851710ULL && resident == 59944695040ULL);
  assert(raw_resident < kResident && Reservation(1, true, false) >= raw_resident + kTables);
  DraftOverlayFixture(schema);
  const std::string good = R"({"x":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]}})";
  const Layout small{{"x", {"BF16", {2}}}};
  assert(ParseNemoHeader(good, small, 4).size() == 1);
  for (auto [before, after] : {std::pair{"[2]", "[3]"}, {"BF16", "F32"}, {"[0,4]", "[1,5]"},
                               {"[2]", "[18446744073709551615]"}, {"[2]", "[2],\"shape\":[2]"}, {"[0,4]", "[0,3]"}}) {
    auto bad = good;
    bad.replace(bad.find(before), std::strlen(before), after);
    rejects([&] { ParseNemoHeader(bad, small, 4); });
  }
  rejects([&] { ParseNemoHeader(good, small, 5); });
  rejects([&] { ParseNemoHeader(good.substr(0, good.size()-1) + "," + good.substr(1), small, 4); });
  rejects([&] { ParseIndex(R"({"weight_map":{"x":"../x"}})", small); });
  rejects([&] { ValidateParams(R"({"dim":3072,"dim":4})"); });
  if (argc == 2) {
    const std::string root = argv[1];
    auto params = ReadText(root + "/params.json");
    ValidateParams(params);
    params.replace(params.find("megatron"),8,"eagle");
    rejects([&] { ValidateParams(params); });
    const auto index = ParseIndex(ReadText(root + "/consolidated.safetensors.index.json"), schema);
    const uint64_t sizes[] = {19996504714ULL,19976059410ULL,19996831516ULL,3314456070ULL};
    size_t count = 0;
    for (int i = 0; i < 4; ++i) {
      File f(root + "/shard" + std::to_string(i+1) + ".head");
      auto entries = ParseNemoHeader(f.Header(), schema, sizes[i]);
      for (const auto& e : entries) assert(index.at(e.name) == i);
      count += entries.size();
    }
    assert(count == schema.size());
    std::cout << count << " pinned tensors verified\n";
  }
}
