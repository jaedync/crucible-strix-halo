// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <random>

#include "../../engine/ffi/hy4flash_backend.h"
#include "../../engine/model/hy4flash/gpu_weights.h"
#include "tables.h"

namespace hf = crucible::ffi::hy4flash;
namespace h = crucible::hy4flash;
using crucible::ffi::ServeConfig;

static h::Hy4ArenaPlan Plan(std::vector<std::string> flags) {
  const auto opts = hf::ParseFlags({"model", std::move(flags)});
  return hf::Arena(opts, opts.session, h::kHonkwareTextBytes,
                   opts.vision ? h::kPackedVisionBytes : 0,
                   opts.load.mtp_window ? h::kExl3DraftBytes : 0, 6);
}

// Use the production loader's bounded staging path without a HIP allocation.
// Both matrices cross a strip boundary; the second strip is shorter.
struct Transport {
  std::vector<uint8_t> input = std::vector<uint8_t>(h::weight_detail::kStageBytes);
  std::vector<uint8_t> output;
  uint8_t* Allocate(size_t n) { output.resize(n); return output.data(); }
  uint8_t* Stage() { return input.data(); }
  void Copy(uint8_t* dst, size_t bytes) { std::memcpy(dst, input.data(), bytes); }
  void CopyColumns(uint8_t* dst, size_t pitch, size_t width, int columns) {
    for (int i = 0; i < columns; ++i) std::memcpy(dst + i * pitch, input.data() + i * width, width);
  }
};

static void Projection(int k, int splits) {
  constexpr int in = 4352, out = 8192;
  const auto shape = h::Hy4Exl3Shape(in, out, k, splits);
  const size_t size = size_t(in) * out * k / 8;
  std::vector<uint32_t> source(size / 4);
  std::iota(source.begin(), source.end(), 1u);
  std::string dir = "hy4-projection-XXXXXX";
  assert(mkdtemp(dir.data()));
  const auto file = std::filesystem::path(dir) / "part.safetensors";
  {
    h::test::Shard shard;
    shard.Add("q.trellis", "I16", "272,512," + std::to_string(k * 16), source);
    shard.Write(file);
  }
  {
    st::Checkpoint checkpoint(dir, st::Checkpoint::Unindexed{});
    checkpoint.AddFile("part.safetensors");
    Transport transport;
    h::weight_detail::Layout layout;
    layout.Begin();
    layout.Put(size);
    layout.Put(4);
    h::weight_detail::Upload upload(transport, layout);
    upload.Begin();
    upload.Put(size, checkpoint, "q.trellis", &shape);
    const uint32_t marker = 0xaabbaabb;
    upload.Put(sizeof(marker), &marker);
    upload.Finish();
    const auto* got = reinterpret_cast<const uint32_t*>(transport.output.data());
    const int a = in / 16, b = out / 16, words = crucible::TileDwords(k);
    for (int i = 0; i < a; ++i) for (int j = 0; j < b; ++j) {
      const size_t tile = splits ? crucible::FrontTile(j, i, a, b, splits) : j * a + i;
      assert(std::equal(source.data() + (i * b + j) * words, source.data() + (i * b + j + 1) * words,
                        got + tile * words));
    }
    assert(got[size / 4] == marker);
  }
  assert(std::filesystem::remove(file));
  assert(std::filesystem::remove(dir));
}

int main() {
  Projection(6, 1);
  Projection(8, 0);
  setenv("CRUCIBLE_EXACT", "0", 1);
  setenv("CRUCIBLE_HEAD_SCREEN", "1", 1);
  const auto p = Plan({"--streams", "16", "--ctx", "65536", "--prefill", "1", "--vision", "1"});
  assert(p.fits() && p.segments == 4 && p.slab_bytes == 4 * p.segment_bytes);
  assert(p.slot_bytes == 17860352 && p.rollback_bytes == 442368);
  assert(p.workspace.rows == 128 && p.workspace.vision_embeddings.bytes > 0 && p.screen_bytes > 0);
  assert(p.staging_bytes == 4 * 128 * 1536 * 4 && !p.engram_gpu_bytes);
  assert(p.workspace.linear_partial.bytes < p.workspace.head_partial.bytes);
  const auto wide = Plan({"--streams", "16", "--ctx", "262144"});
  assert(wide.fits() && wide.slab_bytes == Plan({"--ctx", "262144"}).slab_bytes);
  assert(wide.max_segments == h::kHy4FlashKvMaxSegments);
  assert(Plan({"--ctx", "64", "--kv-pool-tokens", "1048576"}).segments == 64);
  const auto shared = Plan({"--streams", "16", "--ctx", "262144", "--kv-pool-tokens", "1048576"});
  assert(shared.fits() && shared.segments == 64 && shared.max_segments == 64);
  const auto spill = Plan({"--streams", "16", "--ctx", "1048576", "--state-dir", "state"});
  assert(spill.fits() && spill.segments == 64);
  const auto read_only = Plan({"--streams", "16", "--ctx", "1048576", "--state-dir", "state",
                               "--state-disk-write-gib-per-day", "0"});
  assert(read_only.fits() && read_only.slab_bytes == spill.slab_bytes);
  const auto small = Plan({"--ctx", "64", "--kv-pages-per-segment", "1", "--mtp-window", "0", "--kv-tier", "q8"});
  assert(small.fits() && small.geometry.page_payload_bytes == 529152 && small.slab_bytes == 531456 && !small.rollback_bytes);
  assert(small.geometry.tier == h::Hy4KvTier::kQ8Latent && small.geometry.compact_index);
  assert(Plan({"--ctx", "64", "--kv-min-segments", "3"}).segments == 3);
  assert(!Plan({"--ctx", "64", "--kv-pool-tokens", "128", "--kv-min-segments", "3"}).fits());
  assert(!Plan({"--ctx", "1048576", "--kv-pages-per-segment", "1"}).fits());
  assert(!Plan({"--conversation-cache-mib", "65536"}).fits());
  // Four stored turn checkpoints and the one in capture. A larger cache budget replaces the four, not the one.
  const auto uma = [](const char* mib, const char* window) {
    const auto plan = Plan({"--host-reserve-mib", "1024", "--conversation-cache-mib", mib, "--mtp-window", window});
    const auto fixed = plan.resident_bytes + plan.workspace.total_bytes + plan.screen_bytes + plan.staging_bytes + plan.cache_bytes;
    return plan.uma_bytes - fixed - (1ull << 30);
  };
  assert(uma("0", "4096") == 5 * 17766424 && uma("0", "0") == 5 * 17713176);
  assert(uma("67", "4096") == 5 * 17766424 && uma("1024", "4096") == (1ull << 30) + 17766424);
  setenv("CRUCIBLE_EXACT", "1", 1);
  const auto exact = Plan({"--kv-tier", "fp8", "--streams", "2", "--short-streams", "1", "--short-ctx", "32"});
  assert(exact.fits() && !exact.screen_bytes && exact.geometry.tier == h::Hy4KvTier::kBf16);
  assert(!exact.geometry.compact_index);

  // Compare a replay from any prefix against absolute coordinates. The fourth column is a newline.
  std::vector<crucible::ImageSpanDesc> spans{{3, 11, 64, 96}, {17, 23, 96, 32}};
  std::vector<h::Hy4Axes> ref;
  int time = 0;
  for (int pos = 0; pos < 77;) {
    if (pos == 3 || pos == 17) {
      const int height = pos == 3 ? 2 : 3, width = pos == 3 ? 4 : 2;
      for (int row = 0; row < height; ++row)
        for (int col = 0; col < width; ++col) ref.push_back({time, time + row, time + col});
      time += std::max(height, width);
      pos += height * width;
    } else {
      ref.push_back({time, time, time});
      ++time;
      ++pos;
    }
  }
  std::mt19937 rng(1234);
  for (int i = 0; i < 4096; ++i) {
    const int n = rng() % ref.size();
    const auto state = hf::RotaryAt(spans, n);
    assert(state.next_time == ref[n].time);
    assert(state.group_start == ref[n - n % h::kIdxGroup]);
    const int begin = rng() % (n + 1);
    const auto rows = hf::AxesFor(spans, begin, n + 1);
    assert(std::equal(rows.begin(), rows.end(), ref.begin() + begin, ref.begin() + n + 1));
  }
  std::cout << "Hy4.1 arena and image rotary checks passed\n";
}
