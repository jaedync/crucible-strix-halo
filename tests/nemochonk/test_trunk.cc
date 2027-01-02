// SPDX-License-Identifier: Apache-2.0
#include "../../engine/model/nemochonk/trunk_pack.h"
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdlib.h>

using namespace crucible;
using namespace crucible::nemochonk;

template<class F> static void Reject(F fn) {
  try { fn(); } catch (const std::exception&) { return; }
  throw std::logic_error("invalid trunk accepted");
}

static void CheckRepack(int k, int splits, int span) {
  const int A = splits * span / 16, B = 16, T = TileDwords(k);
  std::vector<uint32_t> src(A * B * T), dst(src.size());
  for (size_t i = 0; i < src.size(); ++i) src[i] = i + 1;
  auto repack = [&](int s) {
    exl3_host::RepackTrellisToFront(reinterpret_cast<const uint8_t*>(src.data()), A*16, B*16, k, s, dst.data());
  };
  Reject([&]{ repack(0); });
  Reject([&]{ repack(A); });
  repack(splits);
  // Independent traversal in physical fetch order, including the dword wraps at K=3.5 and K=5.
  size_t i = 0;
  for (int q=0; q<span/64; ++q) for (int s=0; s<splits; ++s) for (int g=0; g<B/8; ++g)
    for (int c=0; c<8; ++c) for (int f=0; f<4; ++f) for (int w=0; w<T; ++w) {
      int a=s*span/16+4*q+f, b=g*8+c;
      assert(dst.at(i++) == src.at((a*B+b)*T+w));
    }
  assert(i == dst.size());
}

// SEC-20: the base hash covers the descriptors that the packers read later, not a second open of the paths.
static void CheckRetainedBase() {
  namespace fs = std::filesystem;
  char pattern[] = "/tmp/nemo-trunk-base-XXXXXX";
  assert(mkdtemp(pattern));
  const fs::path root = pattern;
  auto write=[&](const std::string& name, const std::string& text) {
    std::ofstream out(root/name,std::ios::binary);
    out << text;
    assert(out.good());
  };
  auto digest=[](const std::string& text) {
    Sha256 hash;
    hash.Update(reinterpret_cast<const uint8_t*>(text.data()),text.size());
    return hash.HexDigest();
  };
  write("params.json","{}");
  write("consolidated.safetensors.index.json","{}");
  std::array<std::string,4> sums;
  for (int i=0;i<4;++i) {
    const std::string text(100+i,char('a'+i));
    write(Shard(i),text);
    sums[i]=digest(text);
  }
  const BaseCheckpoint base(root.string());
  // The attacker replaces every path after the open.
  for (int i=0;i<4;++i) {
    write("next","other bytes");
    fs::rename(root/"next",root/Shard(i));
  }
  const std::array<const char*,4> expected{sums[0].c_str(),sums[1].c_str(),sums[2].c_str(),sums[3].c_str()};
  trunk::VerifyShards(base.shards,expected);
  assert(trunk::ShardDigest(base.shards[0]) == sums[0]);
  assert(trunk::ShardDigest((root/Shard(0)).string()) == digest("other bytes"));
  Reject([&]{ trunk::VerifyShards(OpenShards(root.string()),expected); });
  for (int i=0;i<4;++i) {
    auto wrong=expected;
    wrong[i]=expected[(i+1)%4];
    Reject([&]{ trunk::VerifyShards(base.shards,wrong); });
  }

  // Inside the scope, VerifyBase(root) opens no path: it still reaches the pinned params hash without the files.
  fs::remove_all(root);
  auto reason=[&](const std::string& path) -> std::string {
    try { trunk::VerifyBase(path); } catch (const std::runtime_error& e) { return e.what(); }
    return "accepted";
  };
  const std::string outside=reason(root.string());
  assert(outside.find("cannot open") != std::string::npos);
  {
    const trunk::BaseScope scope(base);
    assert(reason(root.string()).find("incompatible params.json") != std::string::npos);
    assert(reason(root.string()+"-other") == outside);
  }
  assert(reason(root.string()) == outside);
}

// Exercise the file reader with one matrix. The full schedule and header
// have an independent golden check below. Keep the fixture anonymous.
static void CheckPayload() {
  trunk::Pack pack;
  const auto marker=pack.tensors[3*pack.matrices.size()];
  pack.tensors.resize(3);
  pack.tensors.push_back(marker);
  auto& last=pack.tensors.back();
  last.offset=pack.tensors[2].offset+pack.tensors[2].bytes;
  pack.payload=last.offset+last.bytes;
  const uint64_t n=pack.header.size(), base=8+n;
  std::vector<uint8_t> bytes(base+pack.payload);
  std::memcpy(bytes.data(),&n,8);
  std::memcpy(bytes.data()+8,pack.header.data(),n);
  std::memcpy(bytes.data()+base+last.offset,&kMul1,4);
  Sha256 hash;
  hash.Update(bytes.data(),bytes.size());
  const auto digest=hash.HexDigest();
  auto close=[](FILE* file) { std::fclose(file); };
  std::unique_ptr<FILE,decltype(close)> tmp(std::tmpfile(),close);
  assert(tmp);
  const auto path="/proc/self/fd/"+std::to_string(fileno(tmp.get()));
  auto read=[&] {
    std::rewind(tmp.get());
    assert(std::fwrite(bytes.data(),1,bytes.size(),tmp.get())==bytes.size());
    assert(std::fflush(tmp.get())==0);
    File file(path);
    pack.ValidateFile(file);
    size_t total=0;
    pack.Upload(file,digest,[&](const auto& field,const void*) { total+=field.bytes; });
    assert(total==last.offset);
  };
  read();
  for (size_t offset : {size_t(8),size_t(base),size_t(base+pack.tensors[1].offset+1),size_t(base+last.offset)}) {
    bytes[offset]^=0x7c;
    Reject(read);
    bytes[offset]^=0x7c;
  }
  // Negative non-finite F16 scale (0xfc = -Inf / -NaN), truncated file, and trailing bytes must all be rejected.
  bytes[base + pack.tensors[1].offset + 1] = 0xfc;
  Reject(read);
  bytes[base + pack.tensors[1].offset + 1] = 0x00;
  {
    auto trunc = bytes;
    trunc.pop_back();
    std::unique_ptr<FILE,decltype(close)> t2(std::tmpfile(),close);
    assert(t2 && std::fwrite(trunc.data(),1,trunc.size(),t2.get())==trunc.size() && std::fflush(t2.get())==0);
    const auto p2="/proc/self/fd/"+std::to_string(fileno(t2.get()));
    Reject([&]{ File f(p2); pack.ValidateFile(f); });
  }
  {
    auto extra = bytes;
    extra.push_back(0);
    std::unique_ptr<FILE,decltype(close)> t3(std::tmpfile(),close);
    assert(t3 && std::fwrite(extra.data(),1,extra.size(),t3.get())==extra.size() && std::fflush(t3.get())==0);
    const auto p3="/proc/self/fd/"+std::to_string(fileno(t3.get()));
    Reject([&]{ File f(p3); pack.ValidateFile(f); });
  }
}

// Traverse the four independent matrices in checkpoint order. Each split
// must reach the same counter and a distinct 128-column partial per row.
static void CheckGdpGrid(const trunk::Pack& pack) {
  constexpr int groups = 18432 / 128, splits = 3;
  for (int rows = 1; rows <= 8; ++rows) {
    int next = 0, start = 0, parts = rows <= 4 ? 2 : 1;
    std::vector<int> counts(groups), visits(splits * rows * groups);
    for (int i = 0; i < 4; ++i) {
      const auto& m = pack.matrices.at(i);
      assert(m.in == 3072 && m.splits == splits && pack.Width(m) == (i == 1 ? 4 : 5));
      for (int local = 0; local < splits * (m.out / 128); ++local) {
        const auto [first, width, index] = trunk::GdpSlice(next++);
        assert(first == start && width == m.out && index == local);
        const int group = index % (width / 128);
        const int split = index / (width / 128);
        counts.at(first / 128 + group) += parts;
        for (int r = 0; r < rows; ++r) {
          const int offset = first * splits * rows + (split * rows + r) * width;
          ++visits.at(offset / 128 + group);
        }
      }
      start += m.out;
    }
    assert(start == trunk::kGdpStride && next == splits * groups);
    for (int n : counts) assert(n == splits * parts);
    for (int n : visits) assert(n == 1);
  }
}

int main() {
  CheckRetainedBase();
  CheckPayload();
  static_assert(TileDwords(5)==40 && TileDwords(35)==28);
  for (int k : kFusedMul1K) for (int s : {3,6,8,12}) for (int span : {512,1024}) CheckRepack(k,s,span);
  const trunk::Pack pack;
  CheckGdpGrid(pack);
  auto schema = Schema();
  assert(pack.matrices.size()==240 && pack.tensors.size()==960);
  assert(pack.Resident()==1879973888 && pack.Displaced()==2007760896);
  size_t wk=0, weights=0;
  for (const auto& m:pack.matrices) {
    int outputs=0;
    for (const auto& name:m.sources) {
      auto& t=schema.at(name+".weight");
      assert(t.resident && t.shape.size()==2 && t.shape[1]==m.in);
      t.resident=false;
      outputs+=t.shape[0];
    }
    assert(outputs==m.out && m.in%(m.splits*128)==0 && m.out%128==0);
    assert(m.in/m.splits<=1024 && m.in<=kDenseWidth && m.out<=kDenseWidth);
    assert(pack.Width(m)==(m.prefix.ends_with(".wk") ? 4 : 5));
    wk+=pack.Width(m)==4;
    weights+=m.in*m.out;
  }
  assert(wk==32 && weights==3183476736ULL);
  constexpr size_t kSplitXhBytes = Aligned(4ULL * 32 * kWidth * 2);
  constexpr size_t kWorkspace = 512ULL * kDenseWidth * 2;
  assert(32ULL * kDenseWidth * 2 <= kSplitXhBytes);
  assert(kSplitXhBytes + 32ULL * trunk::kGdpSplits * trunk::kGdpStride * sizeof(float) <= kWorkspace);
  for (const auto& m : pack.matrices)
    assert(kSplitXhBytes + 32ULL * size_t(m.splits) * size_t(m.out) * sizeof(float) <= kWorkspace);
  for (const auto& field : pack.tensors) if (field.dtype!="I32") assert(field.offset%256==0);
  const std::string digest(64,'a');
  const auto index=pack.IndexJson(digest);
  // Golden header and canonical index from the full-k54 encoder, with a synthetic digest.
  Sha256 hash;
  for (auto* s : {&pack.header,&index}) hash.Update(reinterpret_cast<const uint8_t*>(s->data()),s->size());
  assert(hash.HexDigest()=="3b4eead398b3448b844ba886b760698aa607bb31c3223a6ce227aeab2b209fb4");
  assert(pack.ValidateIndex(index)==digest);
  for (auto key:{"policy","base_revision","shards_sha256","beam","sigma_reg","splits","code",
                 "layers.0.attention.wk","calibration_sha256","weight_map"}) {
    auto bad=index;
    bad.at(index.find(key))='!';
    Reject([&]{ pack.ValidateIndex(bad); });
  }
  Reject([&]{ pack.ValidateIndex(pack.IndexJson(std::string(64,'z'))); });
  Reject([&]{ pack.ValidateIndex(index+" "); });
  Reject([]{ trunk::CheckOption("",false); });
  Reject([]{ trunk::CheckOption("",true); });
  Reject([]{ trunk::CheckOption("pack",true); });
  trunk::CheckOption(nullptr,true);
  trunk::CheckOption(nullptr,false);
  trunk::CheckOption("pack",false);
  // Native prefill option parser and reservation bounds (default kAll for non-exact, kOff for exact).
  {
    const auto exact_default = trunk::ParseOption(nullptr, true);
    assert(exact_default.dir.empty() && exact_default.native_prefill == trunk::NativePrefill::kOff);

    const auto non_exact_default = trunk::ParseOption(nullptr, false);
    assert(non_exact_default.dir.empty() && non_exact_default.native_prefill == trunk::NativePrefill::kAll);

    const auto plain_dir = trunk::ParseOption("pack", false);
    assert(plain_dir.dir == "pack" && plain_dir.native_prefill == trunk::NativePrefill::kAll);

    const auto stock_off = trunk::ParseOption("native_prefill=off", false);
    assert(stock_off.dir.empty() && stock_off.native_prefill == trunk::NativePrefill::kOff);
    assert(trunk::NativePrefillTag(stock_off.native_prefill).empty());
    assert(trunk::NativePrefillReservation(stock_off.native_prefill) == 0);

    const auto pack_off = trunk::ParseOption("pack,native_prefill=off", false);
    assert(pack_off.dir == "pack" && pack_off.native_prefill == trunk::NativePrefill::kOff);
    assert(trunk::NativePrefillTag(pack_off.native_prefill).empty());
    assert(trunk::NativePrefillReservation(pack_off.native_prefill) == 0);

    const auto all = trunk::ParseOption("pack,native_prefill", false);
    assert(all.dir == "pack" && all.native_prefill == trunk::NativePrefill::kAll);
    assert(trunk::NativePrefillTag(all.native_prefill) == "all");
    assert(trunk::NativePrefillNeedsMx8(all.native_prefill) && trunk::NativePrefillNeedsBf16(all.native_prefill));
    assert(trunk::NativePrefillReservation(all.native_prefill) == ((1280ULL + 1408ULL) << 20));

    const auto pack_all = trunk::ParseOption("pack,native_prefill=all", false);
    assert(pack_all.dir == "pack" && pack_all.native_prefill == trunk::NativePrefill::kAll);
    const auto stock_all = trunk::ParseOption("native_prefill", false);
    assert(stock_all.dir.empty() && stock_all.native_prefill == trunk::NativePrefill::kAll);
    const auto mx8 = trunk::ParseOption("pack,native_prefill=mx8", false);
    assert(mx8.dir == "pack" && mx8.native_prefill == trunk::NativePrefill::kMx8);
    assert(trunk::NativePrefillNeedsMx8(mx8.native_prefill) && !trunk::NativePrefillNeedsBf16(mx8.native_prefill));
    const auto bf16 = trunk::ParseOption("pack,native_prefill=bf16", false);
    assert(bf16.dir == "pack" && bf16.native_prefill == trunk::NativePrefill::kBf16);
    assert(!trunk::NativePrefillNeedsMx8(bf16.native_prefill) && trunk::NativePrefillNeedsBf16(bf16.native_prefill));
    const auto fp32 = trunk::ParseOption("native_prefill=fp32_gdp", false);
    assert(fp32.dir.empty() && fp32.native_prefill == trunk::NativePrefill::kAllFp32Gdp);
    assert(trunk::NativePrefillTag(fp32.native_prefill) == "fp32_gdp");

    const auto comma_dir = trunk::ParseOption("/models/a,b", false);
    assert(comma_dir.dir == "/models/a,b" && comma_dir.native_prefill == trunk::NativePrefill::kAll);
    const auto comma_off = trunk::ParseOption("/models/a,b,native_prefill=off", false);
    assert(comma_off.dir == "/models/a,b" && comma_off.native_prefill == trunk::NativePrefill::kOff);
    const auto comma_with_opt = trunk::ParseOption("/models/a,b,native_prefill=mx8", false);
    assert(comma_with_opt.dir == "/models/a,b" && comma_with_opt.native_prefill == trunk::NativePrefill::kMx8);

    Reject([]{ (void)trunk::ParseOption("pack,native_prefill", true); });
    Reject([]{ (void)trunk::ParseOption("native_prefill", true); });
    Reject([]{ (void)trunk::ParseOption("native_prefill=off", true); });
    Reject([]{ (void)trunk::ParseOption("pack,native_prefill=off", true); });
    Reject([]{ (void)trunk::ParseOption(",native_prefill", false); });
    Reject([]{ (void)trunk::ParseOption(",native_prefill=off", false); });
    Reject([]{ (void)trunk::ParseOption("native_prefill=bogus", false); });
    Reject([]{ (void)trunk::ParseOption("pack,native_prefill=bogus", false); });
    Reject([]{ (void)trunk::ParseOption("/models/a,b,native_prefill=bogus", false); });

    // Real spill identity formatter shared with Network::SpillIdentityKey.
    const auto k_off = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc", trunk::NativePrefillTag(trunk::NativePrefill::kOff), {}});
    const auto k_all = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc", trunk::NativePrefillTag(trunk::NativePrefill::kAll), {}});
    const auto k_mx8 = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc", trunk::NativePrefillTag(trunk::NativePrefill::kMx8), {}});
    const auto k_bf16 = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc", trunk::NativePrefillTag(trunk::NativePrefill::kBf16), {}});
    const auto k_fp32 = trunk::FormatSpillIdentityKey(
        {"/ckpt", false, false, false, false, {}, false, {}, true, "abc", trunk::NativePrefillTag(trunk::NativePrefill::kAllFp32Gdp), {}});
    assert(k_off.starts_with("nemochonk-kv-v3|"));
    const auto key = [](std::string_view fp, bool ablate, bool request, std::string_view native) {
      return trunk::FormatSpillIdentityKey(
          {"/ckpt", false, false, ablate, request, "sidecar", false, {}, true, "abc", native, {}}, fp);
    };
    const std::string adapter(64, 'a'), rescaled(64, 'b'), other(64, 'c');
    assert(key({}, false, false, {}) == k_off);
    assert(key(adapter, false, false, {}) == k_off + "|peft_lora=" + adapter);
    assert(key(adapter, false, false, "all") == k_all + "|peft_lora=" + adapter);
    assert(key(adapter, true, false, {}) != key(adapter, true, true, {}));
    for (const bool ablate : {false, true}) {
      const auto active = key(adapter, ablate, false, {});
      assert(active != key({}, ablate, false, {}));
      assert(active != key(rescaled, ablate, false, {}));
      assert(active != key(other, ablate, false, {}));
      assert(active != key(adapter, !ablate, false, {}));
    }
    assert(k_off.find("|native_prefill=") == std::string::npos);
    assert(k_all.find("|native_prefill=all") != std::string::npos);
    assert(k_mx8.find("|native_prefill=mx8") != std::string::npos);
    assert(k_bf16.find("|native_prefill=bf16") != std::string::npos);
    assert(k_fp32.find("|native_prefill=fp32_gdp") != std::string::npos);
    assert(k_off != k_all && k_all != k_mx8 && k_all != k_bf16 && k_all != k_fp32);
  }
  std::cout << "PASS: 144 projections, 240 matrices, " << weights << " weights, "
            << pack.Resident() << " bytes; FrontTile, provenance and option checks\n";
}
