#pragma once
#include "backend.h"
#include "../switches.h"
#include "nemochonk_prompt_fifo.h"
#include "../model/nemochonk/flash_state.h"
#include "../model/nemochonk/flash_schema.h"

namespace crucible::nemochonk {
inline bool FitsNano(uint64_t need, uint64_t available, int reserve_mib) {
  return reserve_mib >= 0 && available >= need && available-need >= (uint64_t(reserve_mib) << 20);
}

inline bool FitsSession(uint64_t extra, int cache_mib, uint64_t host, uint64_t device, int reserve_mib) {
  const uint64_t cache=uint64_t(cache_mib)<<20;
  return cache_mib>=0 && host>=cache && device>=extra && FitsNano(extra,host-cache,reserve_mib);
}

struct NemoLayout {
  bool flash, draft;
  uint64_t PagePayload() const { return flash ? flash::State::PageBytes(draft) : kNemoPagePayloadBytes; }
  uint64_t PageBudget() const { return PagePayload() + kKvPageTokens * kNemoScoreSlotBytesPerToken; }
  uint64_t Checkpoint() const { return flash ? flash::State::kCheckpointBytes : kNemoGdpCheckpointBytes; }
  int Width() const { return flash ? flash::kDim : kWidth; }
};

inline std::string FlashTower(const ffi::LoadConfig& cfg) {
  if (!cfg.vision_tower.empty()) return cfg.vision_tower;
  return cfg.vision ? cfg.checkpoint+"/vision-tower.safetensors" : "";
}

inline void CheckFlashProfile() {
  const auto enabled = [](const char* value) { return value && *value; };
  if (enabled(SwitchText("CRUCIBLE_ABLATE")) || enabled(SwitchText("CRUCIBLE_ABLATE_MODE")) ||
      enabled(SwitchText("CRUCIBLE_ROUTER_BIAS")))
    throw ffi::Failure(CRUCIBLE_E_CONFIG,"NemoChonk Flash does not support ablation or router bias sidecars");
}

// Read only the index and file lengths before the loader maps any payload.
inline uint64_t FlashPayload(const ffi::LoadConfig& cfg, bool draft) {
  st::Checkpoint ckpt(cfg.checkpoint);
  std::unordered_set<std::string> shards;
  for (const auto& [name,file] : ckpt.IndexMap()) {
    if (file != "model-mtp.safetensors" && file != "vision-tower.safetensors") shards.insert(file);
  }
  uint64_t total = 0;
  const auto add = [&](const std::string& path) {
    File file(path);
    uint64_t header;
    file.Read(0,&header,sizeof(header));
    Require(header && header <= st::kMaxHeaderBytes && header <= file.size-8,"invalid Flash shard header");
    const uint64_t bytes = file.size-8-header;
    Require(bytes <= (1ULL<<40)-total,"Flash payload exceeds 1 TiB");
    total += bytes;
  };
  for (const auto& file : shards) add(ckpt.PathOf(file));
  if (draft) add(cfg.mtp_file.empty() ? cfg.checkpoint+"/model-mtp.safetensors" : cfg.mtp_file);
  if (const auto tower = FlashTower(cfg); !tower.empty()) add(tower);
  return total;
}

// Match Pack::price in the Rust preflight. The live bank for slot zero already
// exists at CreateSession. The verification panel is shared across slots.
inline uint64_t FlashSessionExtra(int context, int slots, bool resume, int cache_mib) {
  constexpr uint64_t mib = 1ULL<<20, bank = flash::State::kCheckpointBytes;
  Require(context>0 && context<=kNemoContext && slots>=1 && slots<=kMaxSlots && cache_mib>=0,
          "invalid Flash session memory plan");
  const uint64_t slot = 2*bank + 64ULL*context + mib + (resume && slots>1 ? 32*mib : 0);
  const uint64_t cache = uint64_t(cache_mib)*mib;
  // FitsSession charges the cache budget, and PlanNemoPool charges each overflow page.
  const uint64_t peak = std::max(cache,4*bank)+bank;
  return 64*mib + 3*flash::State::kGdpBankBytes + slots*slot - bank + peak-cache;
}

// Load precedes session creation, so budget one slot and its overflow page here.
inline uint64_t FlashStartupBytes(const ffi::LoadConfig& cfg, bool draft) {
  const uint64_t weights = FlashPayload(cfg,draft);
  const uint64_t workspace = (2048ULL + (FlashTower(cfg).empty() ? 0 : 576)) << 20;
  const uint64_t pages = KvPagePool::PagesForTokens(size_t(cfg.context));
  const uint64_t segment = kKvDefaultPagesPerSegment;
  const uint64_t pool = ((pages+segment-1)/segment*segment+1)*NemoLayout{true,draft}.PageBudget();
  return weights + workspace + pool + flash::State::kCheckpointBytes +
      FlashSessionExtra(cfg.context,1,false,0);
}

inline void PlanNemoPool(const ffi::SessionConfig& cfg, int cap, const NemoLayout& layout,
                         uint64_t need, uint64_t host_avail, uint64_t available,
                         int reserve_mib, NemoPagedOptions& paged_opts) {
  const uint64_t min_pages = KvPagePool::PagesForTokens(size_t(cap));
  const uint32_t min_ctx_segs = std::clamp<uint32_t>(
      uint32_t((min_pages + kKvDefaultPagesPerSegment - 1) / kKvDefaultPagesPerSegment),
      1u, kKvMaxSegments);
  const uint64_t reserve_bytes = uint64_t(std::max(0, reserve_mib)) << 20;
  const uint64_t cache_bytes = uint64_t(std::max(0, cfg.cache_mib)) << 20;
  const uint64_t fixed_extra = need + cache_bytes + reserve_bytes;
  const uint64_t uma_avail = std::min<uint64_t>(host_avail, available);
  const uint64_t kv_avail = uma_avail > fixed_extra ? (uma_avail - fixed_extra) : 0;
  const uint64_t raw_pages = kv_avail / layout.PageBudget();
  const uint64_t max_uma_pages = raw_pages > uint64_t(cfg.slots) ? (raw_pages - uint64_t(cfg.slots)) : 0;
  const uint64_t max_uma_segs = max_uma_pages / kKvDefaultPagesPerSegment;
  if (max_uma_pages < min_pages || max_uma_segs < uint64_t(min_ctx_segs)) {
    throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk unified KV pool needs more free UMA memory for this context");
  }
  // The fit option controls startup fallback, not how much spare UMA a live pool may use.
  // Reserve only the floor now. Each growth step checks host pressure again.
  const auto max_segs = uint32_t(std::min<uint64_t>(max_uma_segs, kKvMaxSegments));
  if (cfg.kv_min_segments > max_segs)
    throw ffi::Failure(CRUCIBLE_E_REFUSED,"NemoChonk KV segment floor exceeds available UMA memory");
  paged_opts.kv_pages_per_segment = kKvDefaultPagesPerSegment;
  paged_opts.kv_max_segments = max_segs;
  paged_opts.kv_min_segments = cfg.kv_min_segments ? cfg.kv_min_segments : 1u;
}
}  // namespace crucible::nemochonk
