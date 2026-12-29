// Host unit tests for Qwen4-35B-A3B-FP8 checkpoint validation (matching live index_fp8.json names)
// and multi-file PleHostTable. Compiled with -DQWEN4_MODEL_TARGET=1 on CPU (zero HIP dependency).
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "../engine/model/flashnext/static_layout.h"
#include "../engine/model/flashnext/ple_host.h"
#include "../engine/model/flashnext/weight_validation.h"

namespace {

using namespace crucible;

void TestMultiFilePleHostTable() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "crucible_qwen4_ple_test";
  fs::create_directories(dir);
  const fs::path f0 = dir / "shard0.bin";
  const fs::path f1 = dir / "shard1.bin";

  constexpr size_t kRowBytes = 128;  // Qwen4 FP8 PLE row: 128 bytes
  constexpr size_t kRows0 = 10;
  constexpr size_t kRows1 = 14;
  constexpr size_t kOff0 = 64;
  constexpr size_t kOff1 = 128;

  std::vector<uint8_t> buf0(kOff0 + kRows0 * kRowBytes, 0);
  std::vector<uint8_t> buf1(kOff1 + kRows1 * kRowBytes, 0);
  for (size_t r = 0; r < kRows0; ++r)
    for (size_t c = 0; c < kRowBytes; ++c) buf0[kOff0 + r * kRowBytes + c] = static_cast<uint8_t>((r * 13 + c) & 0xff);
  for (size_t r = 0; r < kRows1; ++r)
    for (size_t c = 0; c < kRowBytes; ++c)
      buf1[kOff1 + r * kRowBytes + c] = static_cast<uint8_t>(((r + kRows0) * 13 + c) & 0xff);

  {
    std::ofstream out0(f0, std::ios::binary);
    out0.write(reinterpret_cast<const char*>(buf0.data()), static_cast<std::streamsize>(buf0.size()));
    std::ofstream out1(f1, std::ios::binary);
    out1.write(reinterpret_cast<const char*>(buf1.data()), static_cast<std::streamsize>(buf1.size()));
  }

  std::vector<PleSegment> segs = {
      {0, kRows0, kOff0, 0},
      {kRows0, kRows1, kOff1, 1},
  };
  PleHostTable tbl({f0.string(), f1.string()}, kRowBytes, std::move(segs));
  assert(tbl.RowBytes() == kRowBytes);

  const std::vector<int64_t> query = {0, 9, 10, 23, 5, 17};
  std::vector<uint8_t> gathered(query.size() * kRowBytes, 0);
  tbl.Gather(query.data(), query.size(), gathered.data());

  for (size_t qi = 0; qi < query.size(); ++qi) {
    const size_t r = static_cast<size_t>(query[qi]);
    for (size_t c = 0; c < kRowBytes; ++c) {
      const uint8_t want = static_cast<uint8_t>((r * 13 + c) & 0xff);
      assert(gathered[qi * kRowBytes + c] == want);
    }
  }

  std::vector<uint8_t> gathered2(query.size() * kRowBytes, 0);
  tbl.Start(query.data(), query.size(), gathered2.data());
  tbl.Wait();
  assert(gathered2 == gathered);

  fs::remove_all(dir);
}

void TestSyntheticQwen4Validation() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "crucible_qwen4_ckpt_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  std::ostringstream hdr;
  hdr << "{";
  bool first = true;
  uint64_t offset = 0;
  auto elem_bytes = [](const std::string& dt) -> uint64_t {
    if (dt == "F8_E4M3") return 1;
    if (dt == "BF16" || dt == "F16" || dt == "I16") return 2;
    if (dt == "F32" || dt == "I32") return 4;
    if (dt == "I64") return 8;
    std::abort();
  };
  struct Spec {
    std::string name, dtype;
    std::vector<int64_t> shape;
    uint64_t begin, end;
  };
  std::vector<Spec> specs;
  auto add = [&](const std::string& name, const std::string& dtype, std::vector<int64_t> shape) {
    uint64_t elems = 1;
    for (int64_t d : shape) elems *= static_cast<uint64_t>(d);
    const uint64_t bytes = elems * elem_bytes(dtype);
    const uint64_t b = offset;
    offset += bytes;
    if (!first) hdr << ",";
    first = false;
    hdr << "\"" << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) hdr << (i ? "," : "") << shape[i];
    hdr << "],\"data_offsets\":[" << b << "," << offset << "]}";
    specs.push_back({name, dtype, std::move(shape), b, offset});
  };
  auto add_hc = [&](const std::string& p, bool has_inject) {
    add(p + ".hc_norm.weight", "BF16", {kWide});
    add(p + ".input_mix_weight_down.weight", "BF16", {kRank, kWide});
    add(p + ".input_mix_weight_up.weight", "BF16", {kWide, kRank});
    if (has_inject) add(p + ".block_inject_weight.weight", "BF16", {kStreams, kWide});
  };
  auto add_bf16 = [&](const std::string& p, int O, int I) { add(p + ".weight", "BF16", {O, I}); };
  auto add_fp8 = [&](const std::string& p, int O, int I) {
    add(p + ".weight", "F8_E4M3", {O, I});
    add(p + ".weight_scale_inv", "F32", {(O + 127) / 128, (I + 127) / 128});
  };
  auto add_layer = [&](const std::string& p, bool qsa) {
    add_hc(p + ".attn_hyper_connection", true);
    if (qsa) {
      add_bf16(p + ".self_attn.q_proj", kQsaQWidth, kHidden);
      add_bf16(p + ".self_attn.k_proj", kQsaKvWidth, kHidden);
      add_bf16(p + ".self_attn.v_proj", kQsaKvWidth, kHidden);
      add_bf16(p + ".self_attn.indexer.index_qk_proj", kQsaIdxWidth, kHidden);
      add_bf16(p + ".self_attn.o_proj", kHidden, kQsaOutWidth);
      add(p + ".self_attn.q_norm.weight", "BF16", {kHeadDim});
      add(p + ".self_attn.k_norm.weight", "BF16", {kHeadDim});
      add(p + ".self_attn.indexer.q_layernorm.weight", "BF16", {kIdxDim});
      add(p + ".self_attn.indexer.k_layernorm.weight", "BF16", {kIdxDim});
    } else {
      add_bf16(p + ".linear_attn.in_proj_qkv", kGdnQkvWidth, kHidden);
      add_bf16(p + ".linear_attn.in_proj_z", kGdnValueWidth, kHidden);
      add_bf16(p + ".linear_attn.out_proj", kHidden, kGdnValueWidth);
      add(p + ".linear_attn.in_proj_a.weight", "BF16", {kGdnHeads, kHidden});
      add(p + ".linear_attn.in_proj_b.weight", "BF16", {kGdnHeads, kHidden});
      add(p + ".linear_attn.conv1d.weight", "BF16", {kGdnQkvWidth, 1, 4});
      add(p + ".linear_attn.A_log", "F32", {kGdnHeads});
      add(p + ".linear_attn.dt_bias", "BF16", {kGdnHeads});
      add(p + ".linear_attn.norm.weight", "F32", {kGdnDim});
    }
    add_hc(p + ".mlp_hyper_connection", true);
    add(p + ".mlp.gate.weight", "BF16", {kExperts, kHidden});
    add(p + ".mlp.shared_expert_gate.weight", "BF16", {1, kHidden});
    add_bf16(p + ".mlp.shared_expert.gate_proj", kMoeInter, kHidden);
    add_bf16(p + ".mlp.shared_expert.up_proj", kMoeInter, kHidden);
    add_bf16(p + ".mlp.shared_expert.down_proj", kHidden, kMoeInter);
    for (int e = 0; e < kExperts; ++e) {
      const std::string ep = p + ".mlp.experts." + std::to_string(e);
      add_fp8(ep + ".gate_proj", kMoeInter, kHidden);
      add_fp8(ep + ".up_proj", kMoeInter, kHidden);
      add_fp8(ep + ".down_proj", kHidden, kMoeInter);
    }
  };

  add("model.language_model.embed_tokens.weight", "BF16", {kVocab, kHidden});
  add_bf16("lm_head", kVocab, kHidden);
  add_hc("model.language_model.hyper_connection_mixer", false);
  for (int l = 0; l < kLayers; ++l)
    add_layer("model.language_model.layers." + std::to_string(l), IsQsa(l));

  // PLE at layer 1 (exact Qwen4 live naming, FP8 shards + scalar weight_scale)
  const std::string ple = "model.language_model.layers.1.ple";
  add(ple + ".ple_embedding.layer_multipliers", "I64", {3});
  add(ple + ".ple_embedding.ngram_heads_vocab_sizes", "I64", {kPleHeads});
  add(ple + ".ple_embedding.ngram_heads_offsets", "I64", {kPleHeads});
  add(ple + ".ple_embedding.ngram_embedding.weight_scale", "F32", {});
  add(ple + ".ple_embedding.ngram_embedding.shard_0.weight", "F8_E4M3", {1024, kPleRowDim});
  add(ple + ".ple_embedding.ngram_embedding.shard_1.weight", "F8_E4M3", {2048, kPleRowDim});
  add(ple + ".key_proj.weight", "BF16", {kWide, kHidden});
  add(ple + ".value_proj.weight", "BF16", {kHidden, kHidden});
  add(ple + ".norm_key.weight", "BF16", {kWide});
  add(ple + ".norm_query.weight", "BF16", {kWide});
  add(ple + ".norm_conv.weight", "BF16", {kWide});
  add(ple + ".conv1d.weight", "BF16", {kWide, 1, 4});

  // MTP
  add("mtp.pre_fc_norm_embedding.weight", "BF16", {kHidden});
  add("mtp.pre_fc_norm_hidden.weight", "BF16", {kWide});
  add_bf16("mtp.fc_embedding", kHidden, kHidden);
  add_bf16("mtp.fc_hidden", kHidden, kHidden);
  add_hc("mtp.hyper_connection_mixer", false);
  add_layer("mtp.layers.0", true);
  hdr << "}";

  const std::string header = hdr.str();
  const uint64_t hlen = header.size();
  const fs::path sf = dir / "model.safetensors";
  const int fd = ::open(sf.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  assert(fd >= 0);
  assert(::write(fd, &hlen, 8) == 8);
  size_t written = 0;
  while (written < header.size()) {
    const ssize_t n = ::write(fd, header.data() + written, header.size() - written);
    assert(n > 0);
    written += static_cast<size_t>(n);
  }
  assert(::ftruncate(fd, static_cast<off_t>(8 + hlen + offset)) == 0);
  const uint64_t payload0 = 8 + hlen;
  for (const auto& sp : specs) {
    if (sp.name == ple + ".ple_embedding.ngram_heads_vocab_sizes") {
      int64_t vs[kPleHeads];
      for (int i = 0; i < kPleHeads; ++i) vs[i] = 128;
      assert(::pwrite(fd, vs, sizeof(vs), static_cast<off_t>(payload0 + sp.begin)) == sizeof(vs));
    } else if (sp.name == ple + ".ple_embedding.ngram_heads_offsets") {
      int64_t offs[kPleHeads];
      for (int i = 0; i < kPleHeads; ++i) offs[i] = i * 128;
      assert(::pwrite(fd, offs, sizeof(offs), static_cast<off_t>(payload0 + sp.begin)) == sizeof(offs));
    } else if (sp.name == ple + ".ple_embedding.ngram_embedding.weight_scale") {
      const float sc = 0.015625f;
      assert(::pwrite(fd, &sc, sizeof(sc), static_cast<off_t>(payload0 + sp.begin)) == sizeof(sc));
    }
  }
  ::close(fd);
  {
    std::ofstream idx(dir / "model.safetensors.index.json");
    idx << "{\"weight_map\":{";
    for (size_t i = 0; i < specs.size(); ++i) {
      if (i) idx << ",";
      idx << "\"" << specs[i].name << "\":\"model.safetensors\"";
    }
    idx << "}}";
  }

  st::Checkpoint ck(dir.string());
#ifdef QWEN4_MODEL_TARGET
  assert(CheckpointIsNativeFp8Bf16(ck));
  ValidateCheckpoint(ck);
#else
  assert(!CheckpointIsNativeFp8Bf16(ck));
  const pid_t pid = ::fork();
  assert(pid >= 0);
  if (pid == 0) {
    std::freopen("/dev/null", "w", stderr);
    ValidateCheckpoint(ck);
    ::_exit(0);
  }
  int status = 0;
  assert(::waitpid(pid, &status, 0) == pid);
  assert(WIFEXITED(status) && WEXITSTATUS(status) != 0);
#endif

  fs::remove_all(dir);
}

void TestSyntheticQwen4Exl3Validation() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "crucible_qwen4_exl3_ckpt_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  std::ostringstream hdr;
  hdr << "{";
  bool first = true;
  uint64_t offset = 0;
  auto elem_bytes = [](const std::string& dt) -> uint64_t {
    if (dt == "F8_E4M3") return 1;
    if (dt == "BF16" || dt == "F16" || dt == "I16") return 2;
    if (dt == "F32" || dt == "I32") return 4;
    if (dt == "I64") return 8;
    std::abort();
  };
  struct Spec {
    std::string name, dtype;
    std::vector<int64_t> shape;
    uint64_t begin, end;
  };
  std::vector<Spec> specs;
  auto add = [&](const std::string& name, const std::string& dtype, std::vector<int64_t> shape) {
    uint64_t elems = 1;
    for (int64_t d : shape) elems *= static_cast<uint64_t>(d);
    const uint64_t bytes = elems * elem_bytes(dtype);
    const uint64_t b = offset;
    offset += bytes;
    if (!first) hdr << ",";
    first = false;
    hdr << "\"" << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) hdr << (i ? "," : "") << shape[i];
    hdr << "],\"data_offsets\":[" << b << "," << offset << "]}";
    specs.push_back({name, dtype, std::move(shape), b, offset});
  };
  auto add_hc = [&](const std::string& p, bool has_inject) {
    add(p + ".hc_norm.weight", "F16", {kWide});
    add(p + ".input_mix_weight_down.weight", "F16", {kRank, kWide});
    add(p + ".input_mix_weight_up.weight", "F16", {kWide, kRank});
    if (has_inject) add(p + ".block_inject_weight.weight", "F16", {kStreams, kWide});
  };
  auto add_exl3 = [&](const std::string& p, int I, int O, int K) {
    add(p + ".trellis", "I16", {I / 16, O / 16, K * 16});
    add(p + ".suh", "F16", {I});
    add(p + ".svh", "F16", {O});
    add(p + ".mul1", "I32", {});
  };
  auto add_layer = [&](const std::string& p, bool qsa) {
    add_hc(p + ".attn_hyper_connection", true);
    if (qsa) {
      add_exl3(p + ".self_attn.q_proj", kHidden, kQsaQWidth, 6);
      add_exl3(p + ".self_attn.k_proj", kHidden, kQsaKvWidth, 6);
      add_exl3(p + ".self_attn.v_proj", kHidden, kQsaKvWidth, 6);
      add_exl3(p + ".self_attn.indexer.index_qk_proj", kHidden, kQsaIdxWidth, 4);
      add_exl3(p + ".self_attn.o_proj", kQsaOutWidth, kHidden, 6);
      add(p + ".self_attn.q_norm.weight", "BF16", {kHeadDim});
      add(p + ".self_attn.k_norm.weight", "BF16", {kHeadDim});
      add(p + ".self_attn.indexer.q_layernorm.weight", "BF16", {kIdxDim});
      add(p + ".self_attn.indexer.k_layernorm.weight", "BF16", {kIdxDim});
    } else {
      add_exl3(p + ".linear_attn.in_proj_qkv", kHidden, kGdnQkvWidth, 6);
      add_exl3(p + ".linear_attn.in_proj_z", kHidden, kGdnValueWidth, 6);
      add_exl3(p + ".linear_attn.out_proj", kGdnValueWidth, kHidden, 6);
      add(p + ".linear_attn.in_proj_a.weight", "F16", {kGdnHeads, kHidden});
      add(p + ".linear_attn.in_proj_b.weight", "F16", {kGdnHeads, kHidden});
      add(p + ".linear_attn.conv1d.weight", "F16", {kGdnQkvWidth, 1, 4});
      add(p + ".linear_attn.A_log", "F32", {kGdnHeads});
      add(p + ".linear_attn.dt_bias", "F32", {kGdnHeads});
      add(p + ".linear_attn.norm.weight", "F32", {kGdnDim});
    }
    add_hc(p + ".mlp_hyper_connection", true);
    add(p + ".mlp.gate.weight", "F16", {kExperts, kHidden});
    add(p + ".mlp.shared_expert_gate.weight", "F16", {1, kHidden});
    add_exl3(p + ".mlp.shared_expert.gate_proj", kHidden, kMoeInter, 6);
    add_exl3(p + ".mlp.shared_expert.up_proj", kHidden, kMoeInter, 6);
    add_exl3(p + ".mlp.shared_expert.down_proj", kMoeInter, kHidden, 6);
    for (int e = 0; e < kExperts; ++e) {
      const std::string ep = p + ".mlp.experts." + std::to_string(e);
      add_exl3(ep + ".gate_proj", kHidden, kMoeInter, 4);
      add_exl3(ep + ".up_proj", kHidden, kMoeInter, 4);
      add_exl3(ep + ".down_proj", kMoeInter, kHidden, 4);
    }
  };

  add("model.language_model.embed_tokens.weight", "BF16", {kVocab, kHidden});
  add_exl3("lm_head", kHidden, kVocab, 6);
  add_hc("model.language_model.hyper_connection_mixer", false);
  for (int l = 0; l < kLayers; ++l)
    add_layer("model.language_model.layers." + std::to_string(l), IsQsa(l));

  // EXL3 K6 PLE table without head_bias (Qwen4 has no head_bias tensor).
  const std::string ple = "model.language_model.layers.1.ple";
  add(ple + ".ple_embedding.layer_multipliers", "I64", {3});
  add(ple + ".ple_embedding.ngram_heads_vocab_sizes", "I64", {kPleHeads});
  add(ple + ".ple_embedding.ngram_heads_offsets", "I64", {kPleHeads});
  add(ple + ".ple_embedding.ngram_embedding.trellis", "I16", {2048, (kPleRowDim / 16) * 6 + 1});
  add(ple + ".key_proj.weight", "F16", {kWide, kHidden});
  add(ple + ".value_proj.weight", "F16", {kHidden, kHidden});
  add(ple + ".norm_key.weight", "F16", {kWide});
  add(ple + ".norm_query.weight", "F16", {kWide});
  add(ple + ".norm_conv.weight", "F16", {kWide});
  add(ple + ".conv1d.weight", "F16", {kWide, 1, 4});

  add("mtp.pre_fc_norm_embedding.weight", "BF16", {kHidden});
  add("mtp.pre_fc_norm_hidden.weight", "F16", {kWide});
  add_exl3("mtp.fc_embedding", kHidden, kHidden, 5);
  add_exl3("mtp.fc_hidden", kHidden, kHidden, 5);
  add_hc("mtp.hyper_connection_mixer", false);
  add_layer("mtp.layers.0", true);
  hdr << "}";

  const std::string header = hdr.str();
  const uint64_t hlen = header.size();
  const fs::path sf = dir / "model.safetensors";
  const int fd = ::open(sf.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  assert(fd >= 0);
  assert(::write(fd, &hlen, 8) == 8);
  size_t written = 0;
  while (written < header.size()) {
    const ssize_t n = ::write(fd, header.data() + written, header.size() - written);
    assert(n > 0);
    written += static_cast<size_t>(n);
  }
  assert(::ftruncate(fd, static_cast<off_t>(8 + hlen + offset)) == 0);
  const uint64_t payload0 = 8 + hlen;
  const uint32_t mul1 = 0x83DCD12Du;
  for (const auto& sp : specs) {
    if (sp.name.size() > 5 && sp.name.compare(sp.name.size() - 5, 5, ".mul1") == 0) {
      assert(::pwrite(fd, &mul1, sizeof(mul1), static_cast<off_t>(payload0 + sp.begin)) == sizeof(mul1));
    } else if (sp.name == ple + ".ple_embedding.ngram_heads_vocab_sizes") {
      int64_t vs[kPleHeads];
      for (int i = 0; i < kPleHeads; ++i) vs[i] = 128;
      assert(::pwrite(fd, vs, sizeof(vs), static_cast<off_t>(payload0 + sp.begin)) == sizeof(vs));
    } else if (sp.name == ple + ".ple_embedding.ngram_heads_offsets") {
      int64_t offs[kPleHeads];
      for (int i = 0; i < kPleHeads; ++i) offs[i] = i * 128;
      assert(::pwrite(fd, offs, sizeof(offs), static_cast<off_t>(payload0 + sp.begin)) == sizeof(offs));
    }
  }
  ::close(fd);
  {
    std::ofstream idx(dir / "model.safetensors.index.json");
    idx << "{\"weight_map\":{";
    for (size_t i = 0; i < specs.size(); ++i) {
      if (i) idx << ",";
      idx << "\"" << specs[i].name << "\":\"model.safetensors\"";
    }
    idx << "}}";
  }

  st::Checkpoint ck(dir.string());
  assert(!CheckpointIsNativeFp8Bf16(ck));
  ValidateCheckpoint(ck);
  const size_t sb_f16 = ExpectedStaticBytes(ck, kLayers, false, false);
  const size_t sb_hc8 = ExpectedStaticBytes(ck, kLayers, true, false);
  assert(sb_f16 > sb_hc8 && sb_hc8 > 0);

  // Also verify mixed EXL3 + BF16 mtp.fc_hidden.weight (both native and patch file).
  {
    const fs::path patch = dir / "mtp_fc_hidden_bf16.safetensors";
    const uint64_t bf16_bytes = uint64_t(kHidden) * uint64_t(kHidden) * 2;
    const std::string phdr = "{\"mtp.fc_hidden.weight\":{\"dtype\":\"BF16\",\"shape\":[" +
                             std::to_string(kHidden) + "," + std::to_string(kHidden) +
                             "],\"data_offsets\":[0," + std::to_string(bf16_bytes) + "]}}";
    const uint64_t phlen = phdr.size();
    const int pfd = ::open(patch.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    assert(pfd >= 0);
    assert(::write(pfd, &phlen, 8) == 8);
    assert(::write(pfd, phdr.data(), phdr.size()) == ssize_t(phdr.size()));
    assert(::ftruncate(pfd, static_cast<off_t>(8 + phlen + bf16_bytes)) == 0);
    ::close(pfd);

    ck.AddFile("mtp_fc_hidden_bf16.safetensors", /*wins=*/true);
    assert(!CheckpointIsNativeFp8Bf16(ck));
    ValidateCheckpoint(ck);
    const size_t sb_bf16_fh = ExpectedStaticBytes(ck, kLayers, false, false);
    const size_t trellis_bytes = size_t(kHidden / 16) * (kHidden / 16) * (16 * 5) * 2;
    const size_t suh_bytes = size_t(kHidden) * 2;
    const size_t expected_delta = AlignWeightBytes(bf16_bytes) -
                                  (AlignWeightBytes(trellis_bytes) + 2 * AlignWeightBytes(suh_bytes));
    assert(sb_bf16_fh == sb_f16 + expected_delta);
  }

  // Also verify EXL3-quantized embed_tokens (.trellis + .signs, no .weight, as in turboderp packs).
  {
    const fs::path edir = dir.parent_path() / (dir.filename().string() + "_exl3_embed");
    fs::remove_all(edir);
    fs::create_directories(edir);
    const fs::path esf = edir / "model.safetensors";
    std::ostringstream ehdr;
    ehdr << "{";
    uint64_t eoff = 0;
    bool efirst = true;
    std::vector<std::string> enames;
    auto eadd = [&](const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape) {
      uint64_t n = 1;
      for (int64_t d : shape) n *= static_cast<uint64_t>(d);
      const uint64_t bytes = n * elem_bytes(dtype);
      if (!efirst) ehdr << ",";
      efirst = false;
      ehdr << "\"" << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
      for (size_t i = 0; i < shape.size(); ++i) ehdr << (i ? "," : "") << shape[i];
      ehdr << "],\"data_offsets\":[" << eoff << "," << (eoff + bytes) << "]}";
      enames.push_back(name);
      eoff += bytes;
    };
    const int egroups = EmbedTrellisGroups(kHidden);
    eadd("model.language_model.embed_tokens.trellis", "I16", {kVocab, EmbedTrellisRowWords(egroups, 6)});
    eadd("model.language_model.embed_tokens.signs", "F16", {egroups, kEmbedGroupDim});
    ehdr << "}";
    const std::string eh = ehdr.str();
    const uint64_t ehlen = eh.size();
    const int efd = ::open(esf.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    assert(efd >= 0);
    assert(::write(efd, &ehlen, 8) == 8);
    assert(::write(efd, eh.data(), eh.size()) == ssize_t(eh.size()));
    assert(::ftruncate(efd, static_cast<off_t>(8 + ehlen + eoff)) == 0);
    ::close(efd);
    fs::create_hard_link(sf, edir / "base.safetensors");
    {
      std::ofstream idx(edir / "model.safetensors.index.json");
      idx << "{\"weight_map\":{";
      bool comma = false;
      for (const auto& sp : specs) {
        if (sp.name == "model.language_model.embed_tokens.weight") continue;
        if (comma) idx << ",";
        comma = true;
        idx << "\"" << sp.name << "\":\"base.safetensors\"";
      }
      for (const auto& nm : enames) {
        if (comma) idx << ",";
        comma = true;
        idx << "\"" << nm << "\":\"model.safetensors\"";
      }
      idx << "}}";
    }
    st::Checkpoint eck(edir.string());
    assert(!CheckpointIsNativeFp8Bf16(eck));
    ValidateCheckpoint(eck);
    assert(ExpectedStaticBytes(eck, kLayers, false, false) == sb_f16);
    assert(ExpectedStaticBytes(eck, kLayers, true, false) == sb_hc8);
    // Negative case: missing .signs must exit non-zero inside ValidateCheckpoint.
    {
      std::ofstream idx(edir / "model.safetensors.index.json");
      idx << "{\"weight_map\":{";
      bool comma = false;
      for (const auto& sp : specs) {
        if (sp.name == "model.language_model.embed_tokens.weight") continue;
        if (comma) idx << ",";
        comma = true;
        idx << "\"" << sp.name << "\":\"base.safetensors\"";
      }
      idx << ",\"model.language_model.embed_tokens.trellis\":\"model.safetensors\"}}";
    }
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) {
      std::freopen("/dev/null", "w", stderr);
      st::Checkpoint bad(edir.string());
      ValidateCheckpoint(bad);
      ::_exit(0);
    }
    int status = 0;
    assert(::waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) != 0);
    fs::remove_all(edir);
  }

  // Verify mtp4.safetensors overrides a stale model.safetensors.index.json (turboderp 4.17bpw e13beea67c layout),
  // and coexists cleanly with mtp_fc_hidden_bf16.safetensors when mtp.fc_hidden is EXL3-quantized.
  {
    const fs::path mdir = dir.parent_path() / (dir.filename().string() + "_mtp4_stale_idx");
    fs::remove_all(mdir);
    fs::create_directories(mdir);
    auto write_subset_sf = [&](const fs::path& path, const std::vector<Spec>& subset) {
      std::ostringstream hdr;
      hdr << "{";
      uint64_t off = 0;
      for (size_t i = 0; i < subset.size(); ++i) {
        const auto& sp = subset[i];
        uint64_t n = 1;
        for (int64_t d : sp.shape) n *= static_cast<uint64_t>(d);
        const uint64_t bytes = n * elem_bytes(sp.dtype);
        if (i) hdr << ",";
        hdr << "\"" << sp.name << "\":{\"dtype\":\"" << sp.dtype << "\",\"shape\":[";
        for (size_t j = 0; j < sp.shape.size(); ++j) hdr << (j ? "," : "") << sp.shape[j];
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
        off += bytes;
      }
      hdr << "}";
      const std::string h = hdr.str();
      const uint64_t hlen = h.size();
      const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
      assert(fd >= 0);
      assert(::write(fd, &hlen, 8) == 8);
      assert(::write(fd, h.data(), h.size()) == ssize_t(h.size()));
      assert(::ftruncate(fd, static_cast<off_t>(8 + hlen + off)) == 0);
      const uint32_t mul1_magic = 0x83DCD12D;
      uint64_t cur = 0;
      for (const auto& sp : subset) {
        uint64_t n = 1;
        for (int64_t d : sp.shape) n *= static_cast<uint64_t>(d);
        const uint64_t bytes = n * elem_bytes(sp.dtype);
        if (sp.name.size() >= 5 && sp.name.compare(sp.name.size() - 5, 5, ".mul1") == 0) {
          assert(::pwrite(fd, &mul1_magic, 4, static_cast<off_t>(8 + hlen + cur)) == 4);
        } else if (sp.name == ple + ".ple_embedding.ngram_heads_vocab_sizes") {
          int64_t vs[kPleHeads];
          for (int i = 0; i < kPleHeads; ++i) vs[i] = 128;
          assert(::pwrite(fd, vs, sizeof(vs), static_cast<off_t>(8 + hlen + cur)) == sizeof(vs));
        } else if (sp.name == ple + ".ple_embedding.ngram_heads_offsets") {
          int64_t offs[kPleHeads];
          for (int i = 0; i < kPleHeads; ++i) offs[i] = i * 128;
          assert(::pwrite(fd, offs, sizeof(offs), static_cast<off_t>(8 + hlen + cur)) == sizeof(offs));
        }
        cur += bytes;
      }
      ::close(fd);
    };
    std::vector<Spec> main_specs, mtp_specs;
    for (const auto& sp : specs) {
      if (sp.name.rfind("mtp.", 0) == 0) mtp_specs.push_back(sp);
      else main_specs.push_back(sp);
    }
    write_subset_sf(mdir / "model.safetensors", main_specs);
    write_subset_sf(mdir / "mtp4.safetensors", mtp_specs);
    // Stale index points every tensor (including mtp.*) to model.safetensors, which has 0 mtp.* tensors.
    {
      std::ofstream idx(mdir / "model.safetensors.index.json");
      idx << "{\"weight_map\":{";
      for (size_t i = 0; i < specs.size(); ++i) {
        if (i) idx << ",";
        idx << "\"" << specs[i].name << "\":\"model.safetensors\"";
      }
      idx << "}}";
    }
    st::Checkpoint mck(mdir.string());
    assert(!AttachCheckpointSidecars(mck, mdir.string(), /*vision=*/false));
    assert(!CheckpointIsNativeFp8Bf16(mck));
    ValidateCheckpoint(mck);
    assert(ExpectedStaticBytes(mck, kLayers, false, false) == sb_f16);

    // Coexistence with mtp_fc_hidden_bf16.safetensors when mtp4.safetensors quantizes mtp.fc_hidden.
    const uint64_t bf16_bytes = uint64_t(kHidden) * uint64_t(kHidden) * 2;
    const std::string phdr = "{\"mtp.fc_hidden.weight\":{\"dtype\":\"BF16\",\"shape\":[" +
                             std::to_string(kHidden) + "," + std::to_string(kHidden) +
                             "],\"data_offsets\":[0," + std::to_string(bf16_bytes) + "]}}";
    const uint64_t phlen = phdr.size();
    const int pfd = ::open((mdir / "mtp_fc_hidden_bf16.safetensors").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    assert(pfd >= 0);
    assert(::write(pfd, &phlen, 8) == 8);
    assert(::write(pfd, phdr.data(), phdr.size()) == ssize_t(phdr.size()));
    assert(::ftruncate(pfd, static_cast<off_t>(8 + phlen + bf16_bytes)) == 0);
    ::close(pfd);
    st::Checkpoint mck_patched(mdir.string());
    assert(AttachCheckpointSidecars(mck_patched, mdir.string(), /*vision=*/false));
    ValidateCheckpoint(mck_patched);
    assert(mck_patched.Info("mtp.fc_hidden.weight").file == "mtp_fc_hidden_bf16.safetensors");
    assert(mck_patched.Info("mtp.pre_fc_norm_embedding.weight").file == "mtp4.safetensors");

    // H1 direction 1 + M1: Stale index lists EXL3 mtp.fc_hidden.{trellis,suh,svh,mul1} in model.safetensors
    // (which has 0 mtp.* tensors), while mtp4.safetensors replaces mtp.fc_hidden with native BF16 .weight (no .mul1).
    // AttachCheckpointSidecars must prune stale mtp.fc_hidden.* so Prefetch(".mul1") succeeds, AND skip any stray
    // mtp_fc_hidden_bf16.safetensors (returning false so model.h does not emit a misleading patch log).
    {
      std::vector<Spec> mtp_bf16_specs;
      for (const auto& sp : mtp_specs) {
        if (sp.name.rfind("mtp.fc_hidden.", 0) == 0) continue;
        mtp_bf16_specs.push_back(sp);
      }
      mtp_bf16_specs.push_back({"mtp.fc_hidden.weight", "BF16", {kHidden, kHidden}, 0, 0});
      write_subset_sf(mdir / "mtp4.safetensors", mtp_bf16_specs);

      // Keep the stray mtp_fc_hidden_bf16.safetensors in mdir to test M1 precedence and return value.
      st::Checkpoint mck_bf16(mdir.string());
      assert(!AttachCheckpointSidecars(mck_bf16, mdir.string(), /*vision=*/false));
      assert(!mck_bf16.Has("mtp.fc_hidden.mul1"));
      assert(!mck_bf16.Has("mtp.fc_hidden.trellis"));
      ValidateCheckpoint(mck_bf16);
      assert(mck_bf16.Info("mtp.fc_hidden.weight").file == "mtp4.safetensors");
    }

    // H1 direction 2 (symmetric): Stale index lists BF16 mtp.fc_hidden.weight in model.safetensors (missing),
    // while mtp4.safetensors ships EXL3 mtp.fc_hidden.{trellis,suh,svh,mul1} (no .weight).
    {
      fs::remove(mdir / "mtp_fc_hidden_bf16.safetensors");
      write_subset_sf(mdir / "mtp4.safetensors", mtp_specs);
      std::ofstream idx(mdir / "model.safetensors.index.json");
      idx << "{\"weight_map\":{";
      bool comma = false;
      for (const auto& sp : specs) {
        if (sp.name.rfind("mtp.fc_hidden.", 0) == 0) continue;
        if (comma) idx << ",";
        comma = true;
        idx << "\"" << sp.name << "\":\"model.safetensors\"";
      }
      idx << ",\"mtp.fc_hidden.weight\":\"model.safetensors\"}}";
      idx.close();

      st::Checkpoint mck_sym(mdir.string());
      assert(!AttachCheckpointSidecars(mck_sym, mdir.string(), /*vision=*/false));
      assert(!mck_sym.Has("mtp.fc_hidden.weight"));
      assert(!MtpLayerIsNativeFp8Bf16(mck_sym));
      ValidateCheckpoint(mck_sym);
      assert(mck_sym.Info("mtp.fc_hidden.trellis").file == "mtp4.safetensors");
    }

    // Mixed EXL3 main checkpoint + official Dec 7 (1207) BF16/FP8 mtp4.safetensors sidecar.
    // Qwen4 accepts and sizes it cleanly; Flash-Next rejects it; missing required FP8/BF16 tensors fail closed.
    {
      auto build_fp8_mtp_specs = [&](bool drop_scale_inv, bool drop_q_proj, bool drop_fc_hidden) {
        std::vector<Spec> out;
        auto add_s = [&](const std::string& name, const std::string& dtype, std::vector<int64_t> shape) {
          out.push_back({name, dtype, std::move(shape), 0, 0});
        };
        auto add_bf16 = [&](const std::string& p, int I, int O) { add_s(p + ".weight", "BF16", {O, I}); };
        auto add_fp8 = [&](const std::string& p, int I, int O, bool omit_scale) {
          add_s(p + ".weight", "F8_E4M3", {O, I});
          if (!omit_scale) add_s(p + ".weight_scale_inv", "F32", {(O + 127) / 128, (I + 127) / 128});
        };
        auto add_hc_s = [&](const std::string& p, bool inject) {
          add_s(p + "hc_norm.weight", "BF16", {kWide});
          add_s(p + "input_mix_weight_down.weight", "BF16", {kRank, kWide});
          add_s(p + "input_mix_weight_up.weight", "BF16", {kWide, kRank});
          if (inject) add_s(p + "block_inject_weight.weight", "BF16", {kStreams, kWide});
        };
        add_bf16("mtp.fc_embedding", kHidden, kHidden);
        if (!drop_fc_hidden) add_bf16("mtp.fc_hidden", kHidden, kHidden);
        add_s("mtp.pre_fc_norm_embedding.weight", "BF16", {kHidden});
        add_s("mtp.pre_fc_norm_hidden.weight", "BF16", {kWide});
        const std::string mp = "mtp.layers.0.";
        add_hc_s(mp + "attn_hyper_connection.", true);
        add_hc_s(mp + "mlp_hyper_connection.", true);
        const std::string a = mp + "self_attn.";
        if (!drop_q_proj) add_bf16(a + "q_proj", kHidden, kQsaQWidth);
        add_bf16(a + "k_proj", kHidden, kQsaKvWidth);
        add_bf16(a + "v_proj", kHidden, kQsaKvWidth);
        add_bf16(a + "indexer.index_qk_proj", kHidden, kQsaIdxWidth);
        add_bf16(a + "o_proj", kQsaOutWidth, kHidden);
        add_s(a + "q_norm.weight", "BF16", {kHeadDim});
        add_s(a + "k_norm.weight", "BF16", {kHeadDim});
        add_s(a + "indexer.q_layernorm.weight", "BF16", {kIdxDim});
        add_s(a + "indexer.k_layernorm.weight", "BF16", {kIdxDim});
        const std::string m = mp + "mlp.";
        add_s(m + "gate.weight", "BF16", {kExperts, kHidden});
        add_s(m + "shared_expert_gate.weight", "BF16", {1, kHidden});
        add_bf16(m + "shared_expert.gate_proj", kHidden, kMoeInter);
        add_bf16(m + "shared_expert.up_proj", kHidden, kMoeInter);
        add_bf16(m + "shared_expert.down_proj", kMoeInter, kHidden);
        for (int e = 0; e < kExperts; ++e) {
          const std::string ep = m + "experts." + std::to_string(e) + ".";
          add_fp8(ep + "gate_proj", kHidden, kMoeInter, drop_scale_inv && e == 0);
          add_fp8(ep + "up_proj", kHidden, kMoeInter, false);
          add_fp8(ep + "down_proj", kMoeInter, kHidden, false);
        }
        add_hc_s("mtp.hyper_connection_mixer.", false);
        return out;
      };

      // Reset index to full EXL3 (with stale mtp.* entries pointing to model.safetensors).
      {
        std::ofstream idx(mdir / "model.safetensors.index.json");
        idx << "{\"weight_map\":{";
        for (size_t i = 0; i < specs.size(); ++i) {
          if (i) idx << ",";
          idx << "\"" << specs[i].name << "\":\"model.safetensors\"";
        }
        idx << "}}";
      }
      // Place a stray mtp_fc_hidden_bf16.safetensors alongside official BF16/FP8 mtp4.safetensors:
      // AttachCheckpointSidecars must skip it because mtp4.safetensors already ships mtp.fc_hidden.weight.
      {
        const uint64_t bf16_bytes = uint64_t(kHidden) * uint64_t(kHidden) * 2;
        const std::string phdr = "{\"mtp.fc_hidden.weight\":{\"dtype\":\"BF16\",\"shape\":[" +
                                 std::to_string(kHidden) + "," + std::to_string(kHidden) +
                                 "],\"data_offsets\":[0," + std::to_string(bf16_bytes) + "]}}";
        const uint64_t phlen = phdr.size();
        const int pfd = ::open((mdir / "mtp_fc_hidden_bf16.safetensors").c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        assert(pfd >= 0);
        assert(::write(pfd, &phlen, 8) == 8);
        assert(::write(pfd, phdr.data(), phdr.size()) == ssize_t(phdr.size()));
        assert(::ftruncate(pfd, static_cast<off_t>(8 + phlen + bf16_bytes)) == 0);
        ::close(pfd);
      }
      write_subset_sf(mdir / "mtp4.safetensors", build_fp8_mtp_specs(false, false, false));

      st::Checkpoint mck_fp8(mdir.string());
      assert(!AttachCheckpointSidecars(mck_fp8, mdir.string(), /*vision=*/false));
      assert(!CheckpointIsNativeFp8Bf16(mck_fp8));
      assert(!mck_fp8.Has("mtp.layers.0.self_attn.q_proj.trellis"));
      assert(!mck_fp8.Has("mtp.layers.0.self_attn.q_proj.mul1"));
      assert(mck_fp8.Info("mtp.fc_hidden.weight").file == "mtp4.safetensors");
#ifdef QWEN4_MODEL_TARGET
      assert(MtpLayerIsNativeFp8Bf16(mck_fp8));
      ValidateCheckpoint(mck_fp8);
      // Verify ExpectedStaticBytes matches the exact analytical delta from replacing EXL3 MTP static linears
      // (fe, fh, q/k/v/idx/o, sg/su/sd) with BF16 .weight tensors (routed experts stay in the dynamic arena).
      auto exl3_lin_static = [](int I, int O, int K) {
        const size_t t = size_t(I / 16) * (O / 16) * (16 * K) * 2;
        return AlignWeightBytes(t) + AlignWeightBytes(size_t(I) * 2) + AlignWeightBytes(size_t(O) * 2);
      };
      auto bf16_lin_static = [](int I, int O) { return AlignWeightBytes(size_t(I) * size_t(O) * 2); };
      size_t exl3_mtp_static = 0, bf16_mtp_static = 0;
      auto swap_lin = [&](int I, int O, int K) {
        exl3_mtp_static += exl3_lin_static(I, O, K);
        bf16_mtp_static += bf16_lin_static(I, O);
      };
      swap_lin(kHidden, kHidden, 5);      // mtp.fc_embedding
      swap_lin(kHidden, kHidden, 5);      // mtp.fc_hidden
      swap_lin(kHidden, kQsaQWidth, 6);   // q_proj
      swap_lin(kHidden, kQsaKvWidth, 6);  // k_proj
      swap_lin(kHidden, kQsaKvWidth, 6);  // v_proj
      swap_lin(kHidden, kQsaIdxWidth, 4); // index_qk_proj
      swap_lin(kQsaOutWidth, kHidden, 6); // o_proj
      swap_lin(kHidden, kMoeInter, 6);    // shared gate_proj
      swap_lin(kHidden, kMoeInter, 6);    // shared up_proj
      swap_lin(kMoeInter, kHidden, 6);    // shared down_proj
      const size_t sb_mixed_f16 = ExpectedStaticBytes(mck_fp8, kLayers, false, false);
      const size_t sb_mixed_hc8 = ExpectedStaticBytes(mck_fp8, kLayers, true, false);
      assert(sb_mixed_f16 == sb_f16 - exl3_mtp_static + bf16_mtp_static);
      assert(sb_mixed_hc8 == sb_hc8 - exl3_mtp_static + bf16_mtp_static);
#else
      assert(!MtpLayerIsNativeFp8Bf16(mck_fp8));
#endif

      // Negative fail-closed tests: missing weight_scale_inv, missing q_proj.weight, or missing mtp.fc_hidden.weight.
      fs::remove(mdir / "mtp_fc_hidden_bf16.safetensors");
      auto expect_validate_fail = [&](bool drop_scale, bool drop_q, bool drop_fh) {
        write_subset_sf(mdir / "mtp4.safetensors", build_fp8_mtp_specs(drop_scale, drop_q, drop_fh));
        const pid_t pid = ::fork();
        assert(pid >= 0);
        if (pid == 0) {
          std::freopen("/dev/null", "w", stderr);
          st::Checkpoint bad(mdir.string());
          AttachCheckpointSidecars(bad, mdir.string(), /*vision=*/false);
          ValidateCheckpoint(bad);
          ::_exit(0);
        }
        int status = 0;
        assert(::waitpid(pid, &status, 0) == pid);
        assert(WIFEXITED(status) && WEXITSTATUS(status) != 0);
      };
      expect_validate_fail(true, false, false);   // missing experts.0.gate_proj.weight_scale_inv
      expect_validate_fail(false, true, false);   // missing q_proj.weight
      expect_validate_fail(false, false, true);   // missing mtp.fc_hidden.weight
    }
    fs::remove_all(mdir);
  }

  fs::remove_all(dir);
}

void TestNewExl3FormatsAndShardedPle() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "crucible_new_exl3_formats_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  auto elem_bytes = [](const std::string& dt) -> uint64_t {
    if (dt == "BF16" || dt == "F16" || dt == "I16") return 2;
    if (dt == "F32" || dt == "I32") return 4;
    if (dt == "I64") return 8;
    std::abort();
  };
  auto tile_words = [](int K) -> int64_t {
    return HalfDecodeK(K) ? int64_t(8 * (2 * (K / 10) + 1)) : int64_t(16 * K);
  };
  struct Spec {
    std::string name, dtype;
    std::vector<int64_t> shape;
  };
  auto write_sf = [&](const fs::path& path, const std::vector<Spec>& list, const std::string& ple_prefix) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < list.size(); ++i) {
      const auto& sp = list[i];
      uint64_t n = 1;
      for (int64_t d : sp.shape) n *= static_cast<uint64_t>(d);
      const uint64_t bytes = n * elem_bytes(sp.dtype);
      if (i) hdr << ",";
      hdr << "\"" << sp.name << "\":{\"dtype\":\"" << sp.dtype << "\",\"shape\":[";
      for (size_t j = 0; j < sp.shape.size(); ++j) hdr << (j ? "," : "") << sp.shape[j];
      hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
      off += bytes;
    }
    hdr << "}";
    const std::string h = hdr.str();
    const uint64_t hlen = h.size();
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0);
    assert(::write(fd, &hlen, 8) == 8);
    assert(::write(fd, h.data(), h.size()) == ssize_t(h.size()));
    assert(::ftruncate(fd, static_cast<off_t>(8 + hlen + off)) == 0);
    const uint32_t mul1_magic = 0x83DCD12Du;
    uint64_t cur = 0;
    for (const auto& sp : list) {
      uint64_t n = 1;
      for (int64_t d : sp.shape) n *= static_cast<uint64_t>(d);
      const uint64_t bytes = n * elem_bytes(sp.dtype);
      if (sp.name.size() >= 5 && sp.name.compare(sp.name.size() - 5, 5, ".mul1") == 0) {
        assert(::pwrite(fd, &mul1_magic, 4, static_cast<off_t>(8 + hlen + cur)) == 4);
      } else if (sp.name == ple_prefix + ".ple_embedding.ngram_heads_vocab_sizes") {
        int64_t vs[kPleHeads];
        for (int i = 0; i < kPleHeads; ++i) vs[i] = 128;
        assert(::pwrite(fd, vs, sizeof(vs), static_cast<off_t>(8 + hlen + cur)) == sizeof(vs));
      } else if (sp.name == ple_prefix + ".ple_embedding.ngram_heads_offsets") {
        int64_t offs[kPleHeads];
        for (int i = 0; i < kPleHeads; ++i) offs[i] = i * 128;
        assert(::pwrite(fd, offs, sizeof(offs), static_cast<off_t>(8 + hlen + cur)) == sizeof(offs));
      }
      cur += bytes;
    }
    ::close(fd);
  };

  auto build_ckpt = [&](const fs::path& cdir, int l0_gu, int l0_up, int l0_dn, int l0_sh,
                        int l1_gu, int l1_up, int l1_dn, int l1_sh, int mtp_r, int mtp_s, bool sharded_ple) {
    fs::remove_all(cdir);
    fs::create_directories(cdir);
    std::vector<Spec> main_specs;
    auto add = [&](std::vector<Spec>& dst, const std::string& name, const std::string& dtype,
                   std::vector<int64_t> shape) { dst.push_back({name, dtype, std::move(shape)}); };
    auto add_hc = [&](const std::string& p, bool inject) {
      add(main_specs, p + ".hc_norm.weight", "F16", {kWide});
      add(main_specs, p + ".input_mix_weight_down.weight", "F16", {kRank, kWide});
      add(main_specs, p + ".input_mix_weight_up.weight", "F16", {kWide, kRank});
      if (inject) add(main_specs, p + ".block_inject_weight.weight", "F16", {kStreams, kWide});
    };
    auto add_exl3 = [&](const std::string& p, int I, int O, int K) {
      add(main_specs, p + ".trellis", "I16", {I / 16, O / 16, tile_words(K)});
      add(main_specs, p + ".suh", "F16", {I});
      add(main_specs, p + ".svh", "F16", {O});
      add(main_specs, p + ".mul1", "I32", {});
    };
    auto add_layer = [&](const std::string& p, bool qsa, int kg, int ku, int kd, int ks) {
      add_hc(p + ".attn_hyper_connection", true);
      if (qsa) {
        add_exl3(p + ".self_attn.q_proj", kHidden, kQsaQWidth, 6);
        add_exl3(p + ".self_attn.k_proj", kHidden, kQsaKvWidth, 6);
        add_exl3(p + ".self_attn.v_proj", kHidden, kQsaKvWidth, 6);
        add_exl3(p + ".self_attn.indexer.index_qk_proj", kHidden, kQsaIdxWidth, 4);
        add_exl3(p + ".self_attn.o_proj", kQsaOutWidth, kHidden, 6);
        add(main_specs, p + ".self_attn.q_norm.weight", "BF16", {kHeadDim});
        add(main_specs, p + ".self_attn.k_norm.weight", "BF16", {kHeadDim});
        add(main_specs, p + ".self_attn.indexer.q_layernorm.weight", "BF16", {kIdxDim});
        add(main_specs, p + ".self_attn.indexer.k_layernorm.weight", "BF16", {kIdxDim});
      } else {
        add_exl3(p + ".linear_attn.in_proj_qkv", kHidden, kGdnQkvWidth, 6);
        add_exl3(p + ".linear_attn.in_proj_z", kHidden, kGdnValueWidth, 6);
        add_exl3(p + ".linear_attn.out_proj", kGdnValueWidth, kHidden, 6);
        add(main_specs, p + ".linear_attn.in_proj_a.weight", "F16", {kGdnHeads, kHidden});
        add(main_specs, p + ".linear_attn.in_proj_b.weight", "F16", {kGdnHeads, kHidden});
        add(main_specs, p + ".linear_attn.conv1d.weight", "F16", {kGdnQkvWidth, 1, 4});
        add(main_specs, p + ".linear_attn.A_log", "F32", {kGdnHeads});
        add(main_specs, p + ".linear_attn.dt_bias", "F32", {kGdnHeads});
        add(main_specs, p + ".linear_attn.norm.weight", "F32", {kGdnDim});
      }
      add_hc(p + ".mlp_hyper_connection", true);
      add(main_specs, p + ".mlp.gate.weight", "F16", {kExperts, kHidden});
      add(main_specs, p + ".mlp.shared_expert_gate.weight", "F16", {1, kHidden});
      add_exl3(p + ".mlp.shared_expert.gate_proj", kHidden, kMoeInter, ks);
      add_exl3(p + ".mlp.shared_expert.up_proj", kHidden, kMoeInter, ks);
      add_exl3(p + ".mlp.shared_expert.down_proj", kMoeInter, kHidden, ks);
      for (int e = 0; e < kExperts; ++e) {
        const std::string ep = p + ".mlp.experts." + std::to_string(e);
        add_exl3(ep + ".gate_proj", kHidden, kMoeInter, kg);
        add_exl3(ep + ".up_proj", kHidden, kMoeInter, ku);
        add_exl3(ep + ".down_proj", kMoeInter, kHidden, kd);
      }
    };

    add(main_specs, "model.language_model.embed_tokens.weight", "BF16", {kVocab, kHidden});
    add_exl3("lm_head", kHidden, kVocab, 6);
    add_hc("model.language_model.hyper_connection_mixer", false);
    for (int l = 0; l < kLayers; ++l) {
      const std::string lp = "model.language_model.layers." + std::to_string(l);
      if (l == 0) add_layer(lp, IsQsa(l), l0_gu, l0_up, l0_dn, l0_sh);
      else if (l == 1) add_layer(lp, IsQsa(l), l1_gu, l1_up, l1_dn, l1_sh);
      else add_layer(lp, IsQsa(l), 4, 4, 4, 8);
    }
    const std::string ple = "model.language_model.layers.1.ple";
    add(main_specs, ple + ".ple_embedding.layer_multipliers", "I64", {3});
    add(main_specs, ple + ".ple_embedding.ngram_heads_vocab_sizes", "I64", {kPleHeads});
    add(main_specs, ple + ".ple_embedding.ngram_heads_offsets", "I64", {kPleHeads});
    add(main_specs, ple + ".key_proj.weight", "F16", {kWide, kHidden});
    add(main_specs, ple + ".value_proj.weight", "F16", {kHidden, kHidden});
    add(main_specs, ple + ".norm_key.weight", "F16", {kWide});
    add(main_specs, ple + ".norm_query.weight", "F16", {kWide});
    add(main_specs, ple + ".norm_conv.weight", "F16", {kWide});
    add(main_specs, ple + ".conv1d.weight", "F16", {kWide, 1, 4});
    const int64_t ple_cols = (kPleRowDim / 16) * 8 + 1;
    if (sharded_ple) {
      std::vector<Spec> s1, s2;
      add(s1, ple + ".ple_embedding.ngram_embedding.shard_0.trellis", "I16", {1024, ple_cols});
      add(s1, ple + ".ple_embedding.ngram_embedding.shard_1.trellis", "I16", {1024, ple_cols});
      add(s2, ple + ".ple_embedding.ngram_embedding.shard_2.trellis", "I16", {1024, ple_cols});
      add(s2, ple + ".ple_embedding.ngram_embedding.shard_3.trellis", "I16", {1024, ple_cols});
      write_sf(cdir / "ngram_embedding-00001-of-00002.safetensors", s1, ple);
      write_sf(cdir / "ngram_embedding-00002-of-00002.safetensors", s2, ple);
    } else {
      add(main_specs, ple + ".ple_embedding.ngram_embedding.trellis", "I16", {2048, ple_cols});
    }
    add(main_specs, "mtp.pre_fc_norm_embedding.weight", "BF16", {kHidden});
    add(main_specs, "mtp.pre_fc_norm_hidden.weight", "F16", {kWide});
    add_exl3("mtp.fc_embedding", kHidden, kHidden, 5);
    add_exl3("mtp.fc_hidden", kHidden, kHidden, 5);
    add_hc("mtp.hyper_connection_mixer", false);
    add_layer("mtp.layers.0", true, mtp_r, mtp_r, mtp_r, mtp_s);

    write_sf(cdir / "model.safetensors", main_specs, ple);
    std::ofstream idx(cdir / "model.safetensors.index.json");
    idx << "{\"weight_map\":{";
    for (size_t i = 0; i < main_specs.size(); ++i) {
      if (i) idx << ",";
      idx << "\"" << main_specs[i].name << "\":\"model.safetensors\"";
    }
    idx << "}}";
  };

  // 1. Qwen4 EXL3 v2-24GB (4+5) + v2-16GB (2.5+5) + MTP0 (4+4).
  {
    const fs::path cdir = dir / "qwen4_v2_widths";
    build_ckpt(cdir, 4, 4, 4, 5, 25, 25, 25, 5, 4, 4, false);
    st::Checkpoint ck(cdir.string());
    AttachCheckpointSidecars(ck, cdir.string(), false);
    ValidateCheckpoint(ck);
  }
  // 2. Flash-Next sc mixed routed widths (3/5+8, 3.5/5+8) + MTP0 (4+4) + sharded PLE sidecars.
  {
    const fs::path cdir = dir / "flashnext_sc_sharded_ple";
    build_ckpt(cdir, 3, 3, 5, 8, 35, 35, 5, 8, 4, 4, true);
    st::Checkpoint ck(cdir.string());
    AttachCheckpointSidecars(ck, cdir.string(), false);
    assert(ck.Has("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis"));
    assert(ck.Has("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.trellis"));
    assert(ck.Info("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis").file ==
           "ngram_embedding-00001-of-00002.safetensors");
    assert(ck.Info("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.trellis").file ==
           "ngram_embedding-00002-of-00002.safetensors");
    ValidateCheckpoint(ck);
  }
  // 3. Fail-closed negative cases: gate!=up, unsupported split (35/4+8), unsupported split (3/5+6).
  auto expect_fail = [&](const std::string& tag, int l0_gu, int l0_up, int l0_dn, int l0_sh) {
    const fs::path cdir = dir / tag;
    build_ckpt(cdir, l0_gu, l0_up, l0_dn, l0_sh, 4, 4, 4, 8, 4, 4, false);
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) {
      std::freopen("/dev/null", "w", stderr);
      st::Checkpoint bad(cdir.string());
      AttachCheckpointSidecars(bad, cdir.string(), false);
      ValidateCheckpoint(bad);
      ::_exit(0);
    }
    int status = 0;
    assert(::waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) != 0);
  };
  expect_fail("bad_gate_ne_up", 3, 5, 5, 8);
  expect_fail("bad_split_35_4_8", 35, 35, 4, 8);
  expect_fail("bad_split_3_5_6", 3, 3, 5, 6);

  fs::remove_all(dir);
}

}  // namespace

int main() {
  TestMultiFilePleHostTable();
  TestSyntheticQwen4Validation();
  TestSyntheticQwen4Exl3Validation();
  TestNewExl3FormatsAndShardedPle();
  std::printf("qwen4_loader_test: ALL PASS (multi-file PLE + Qwen4 FP8/BF16 + Qwen4 EXL3 + split/sharded PLE validation)\n");
  return 0;
}
