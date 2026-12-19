#pragma once
#include "model.h"
#include "weights.h"
#include "ops.h"
#include "kernels/dsa.h"
#include "kernels/batch_decode.h"
#include "../../layers/numerics.h"
#include "../../layers/keyed_noise.h"

namespace crucible::nemochonk::gpu {
namespace k = kernels;
constexpr int kMaxVerify = 4;
constexpr int kBatchRows = kPackedRows;
static_assert(kLookupRows==k::kGdpWindowRows);
struct CacheRow {
  void* kv;
  k::DsaIndexPage* pages;
  const int32_t* page_ids;
  int pos;
};
constexpr size_t kSnapshotFloats = k::kGdpWindowFloats;
constexpr size_t kSnapshots = kGdp*kSnapshotFloats*sizeof(float);
constexpr int kCandidates = 256;

struct AttentionScratch {
  static constexpr int kScoreCount = 8*kNemoContext;
  static constexpr int kSplits = 64;
  static constexpr size_t kBytes = k::dsa_workspace_bytes(kBatchRows,kSplits);
  // Selection finishes before the first MQA block writes partials.
  union {
    alignas(16) uint8_t partials[kBytes];
    float scores[kScoreCount];
  };
  CacheRow batch[kBatchRows];
  // An attention panel consumes at most 256 queries per pass.
  int ids[8*kSplits/2*k::kDsaTopK];
  k::DsaIndexQuery queries[kChunk];
};

struct Scratch {
  // Input preparation, exact GDP expansion, attention and routed W2 run
  // in disjoint phases. Each consumer finishes before the next write.
  union {
    float prepared[kChunk*kDenseWidth];
    uint16_t expanded[9216*kWidth];
    AttentionScratch attention;
    float expert_out[kChunk*kTop*kLatent];
    float draft_logits[kVocab];
    Packet packets[kBatchRows];
  };
  int perm[kTop*kChunk], ordinal[kTop*kChunk];
  k::Tile tiles[kTop*kChunk];  // At most one descriptor per route.
  int tokens[kChunk];
  uint16_t activation[k::linear::kActivationCount], dense_activation[k::linear::kActivationCount];
  float maxima[kBatchRows*kCandidates];
  int winners[kBatchRows*kCandidates], winner, target[kBatchRows];
  unsigned output_done;
};

// The same tree selects a block winner and the final token. Ties use the
// first vocabulary position, independent of the order of blocks and waves.
template<bool Final,bool Target=false,bool Sample=false,bool Batch=false>
__global__ void Argmax(const float* scores, const int* ids, float* maxima, int* winners,
                       Race race={}, int position=0, const Race* policies=nullptr, const int* positions=nullptr) {
  if constexpr (Batch) {
    race=policies[blockIdx.y];
    position=positions[blockIdx.y];
    // A mixed batch already has the greedy maxima for this row.
    if (!race.temperature) return;
    ids+=blockIdx.y;
  }
  __shared__ float values[8];
  __shared__ int indices[8];
  int t = threadIdx.x;
  const int base = blockIdx.y*kCandidates;
  scores += Final ? base : blockIdx.y*kVocab;
  float best = -INFINITY;
  int index = 0;  // A degenerate row still needs an in-range embedding index.
  for (int i=blockIdx.x*256+t; i<(Final ? kCandidates : kVocab); i+=gridDim.x*256) {
    int id = Final ? ids[base+i] : i;
    float value = scores[i];
    if constexpr (Target) value=isnan(value) ? INFINITY : value;
    if constexpr (Sample) {
      const double delta = double(value)-scores[*ids];
      if (delta<race.margin) continue;
      const double u = sampling::KeyedUniform(race.seed,position,id);
      value = float(delta/race.temperature-log(-log(u)));
    }
    if (value>best || (value==best && id<index)) { best=value; index=id; }
  }
  for (int round=0;round<2;++round) {
    for (int d=16;d;d/=2) {
      float v = __shfl_down(best,d,32);
      int j = __shfl_down(index,d,32);
      if (v>best || (v==best && j<index)) { best=v; index=j; }
    }
    if (round) break;
    if (!(t%32)) { values[t/32]=best; indices[t/32]=index; }
    __syncthreads();
    if (t>=32) return;
    best = t<8 ? values[t] : -INFINITY;
    index = t<8 ? indices[t] : kVocab;
  }
  if (!t) {
    if constexpr (!Final) {
      maxima[base+blockIdx.x]=best;
      winners[base+blockIdx.x]=index;
    } else winners[blockIdx.y]=Target && !isfinite(best) ? -1 : index;
  }
}

inline void Select(Scratch* a, const float* logits, int* token, Race race={}, int position=0) {
  Argmax<false><<<kCandidates,256>>>(logits,nullptr,a->maxima,a->winners);
  Argmax<true><<<1,256>>>(a->maxima,a->winners,nullptr,token);
  if (race.temperature>0) {
    Argmax<false,false,true><<<kCandidates,256>>>(logits,token,a->maxima,a->winners,race,position);
    Argmax<true><<<1,256>>>(a->maxima,a->winners,nullptr,token);
  }
}

// A packet includes all ties at the conservative threshold. Overflow,
// nonfinite peaks and empty packets fall back to the full target row.
template<bool Batch=false>
__global__ void Gather(const float* logits, const int* winners, Packet* packets, double margin,
                       const Race* policies=nullptr) {
  const int row = blockIdx.y;
  if constexpr (Batch) {
    if (!policies[row].temperature) return;
    margin=policies[row].margin;
  }
  const int winner = winners[row];
  if (winner<0) return;
  logits += row*kVocab;
  const double peak = logits[winner];
  for (int i=blockIdx.x*256+threadIdx.x;i<kVocab;i+=gridDim.x*256) {
    if (double(logits[i])-peak<margin) continue;
    int slot = atomicAdd(&packets[row].count,1);
    if (slot<Packet::capacity) packets[row].items[slot]={i,logits[i]};
  }
}

inline void SelectTarget(Scratch* a, const float* logits, int rows, int* ids, Packet* packets=nullptr, Race race={}) {
  Argmax<false,true><<<dim3(kCandidates,rows),256>>>(logits,nullptr,a->maxima,a->winners);
  Argmax<true,true><<<dim3(1,rows),256>>>(a->maxima,a->winners,nullptr,a->target);
  if (race.temperature>0) {
    HIP_OK(hipMemsetAsync(a->packets,0,rows*sizeof(Packet),0));
    Gather<><<<dim3(kCandidates,rows),256>>>(logits,a->target,a->packets,race.margin);
    Buffer::Fetch(packets,a->packets,rows*sizeof(Packet));
  } else Buffer::Fetch(ids,a->target,rows*sizeof(int));
}

inline int Winner(Scratch* a, const float* logits) {
  Select(a,logits,&a->winner);
  int result;
  Buffer::Fetch(&result,&a->winner,sizeof(result));
  return result;
}

template<class Storage>
__global__ void EmbedRows(Storage* dst, const uint16_t* table, const int* ids, int streams) {
  int row = blockIdx.y, col = blockIdx.x*256+threadIdx.x;
  Storage val;
  if constexpr (std::is_same_v<Storage,uint16_t>) val=table[ids[row]*kWidth+col];
  else val=UnpackBf(table[ids[row]*kWidth+col]);
  for (int s=0;s<streams;++s) dst[(row*streams+s)*kWidth+col]=val;
}

__global__ void Concat(float* dst, const float* embeddings, const float* hidden) {
  int row = blockIdx.y, col = blockIdx.x*256+threadIdx.x;
  dst[row*2*kWidth+col] = embeddings[row*kWidth+col];
  dst[row*2*kWidth+kWidth+col] = hidden[row*kWidth+col];
}

// Each layer owns disjoint matrix and history ranges. The selected history
// follows the accepted node's three conv1d ancestor taps.
__global__ void AcceptPrefix(float* live, const float* snapshots, int last, int s0, int s1, int s2) {
  constexpr int matrix = k::kGdpMatrix, ch = k::kGdpChannels, words = matrix + 3 * ch;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= words) return;
  const float* layer = snapshots + blockIdx.y * kSnapshotFloats;
  if (i < matrix) {
    live[blockIdx.y * words + i] = layer[last * matrix + i];
  } else {
    const int rem = i - matrix;
    const int slot = rem < ch ? s0 : (rem < 2 * ch ? s1 : s2);
    live[blockIdx.y * words + i] = layer[kLookupRows * matrix + slot * ch + (rem % ch)];
  }
}

inline void Accept(uint8_t* state, const uint8_t* snapshots, int kept, int last = -1, TreeFork fork = {}) {
  constexpr int words = k::kGdpMatrix + 3 * k::kGdpChannels;
  const int row = last < 0 ? kept - 1 : last;
  int s0, s1, s2;
  fork.HistorySlots(row, s0, s1, s2);
  AcceptPrefix<<<dim3((words + 255) / 256, kGdp), 256>>>(
      reinterpret_cast<float*>(state), reinterpret_cast<const float*>(snapshots), row, s0, s1, s2);
}

// Materialize the live matrix and three history rows back into canonical live
// layout before host transfer, prompt save, or non-mapped prefill/exact paths.
// One thread handles all three history rows for a channel so in-place swaps
// within live history never race.
__global__ void MaterializeGdp(float* live, const float* saved, k::GdpBankMap map) {
  constexpr int matrix = k::kGdpMatrix, total = matrix + k::kGdpChannels;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int layer = blockIdx.y;
  float* dst = live + size_t(layer) * k::kGdpLiveFloats;
  if (i < matrix) {
    if (map.live_mat != k::kGdpWindowRows) {
      const float* src = saved + size_t(layer) * k::kGdpWindowFloats + size_t(map.live_mat) * matrix;
      dst[i] = src[i];
    }
  } else {
    const int c = i - matrix;
    auto read_row = [&](int idx) -> float {
      if (idx >= k::kGdpWindowRows + 2)
        return dst[matrix + (idx - (k::kGdpWindowRows + 2)) * k::kGdpChannels + c];
      return saved[size_t(layer) * k::kGdpWindowFloats + size_t(k::kGdpWindowRows) * matrix +
                   size_t(idx) * k::kGdpChannels + c];
    };
    const float h0 = read_row(map.live_hist[0]);
    const float h1 = read_row(map.live_hist[1]);
    const float h2 = read_row(map.live_hist[2]);
    dst[matrix + c] = h0;
    dst[matrix + k::kGdpChannels + c] = h1;
    dst[matrix + 2 * k::kGdpChannels + c] = h2;
  }
}

inline void Materialize(uint8_t* state, const uint8_t* snapshots, k::GdpBankMap map) {
  if (map.Canonical()) return;
  constexpr int total = k::kGdpMatrix + k::kGdpChannels;
  MaterializeGdp<<<dim3((total + 255) / 256, kGdp), 256>>>(
      reinterpret_cast<float*>(state), reinterpret_cast<const float*>(snapshots), map);
  HIP_OK(hipGetLastError());
}

inline k::GdpState State(uint8_t* base, int layer, bool snapshot) {
  constexpr size_t live = k::kGdpMatrix+3*k::kGdpChannels;
  float* matrix = reinterpret_cast<float*>(base)+layer*(snapshot ? kSnapshotFloats : live);
  return {matrix,matrix+(snapshot ? kLookupRows : 1)*k::kGdpMatrix};
}

inline void Experts(Scratch* a, k::ExpertTable table, const int* ids, float* down, float* mid,
                    float* out, int m, bool exact, bool prefill, bool batched=false) {
  const int slots = m*kTop;
  const bool grouped = (prefill || (!batched && m>kMaxVerify)) && !exact;
  if (exact) HIP_OK(k::PrepareInput(down,down,m*kLatent,true,nullptr));
  if (batched && m>kMaxVerify && m<=kBatchRows) {
    HIP_OK(k::GroupRoutes<true>(ids,slots,a->tiles,a->perm,a->ordinal,nullptr));
    auto project=exact ? k::ExpertDecodeGrouped<true> : k::ExpertDecodeGrouped<true,2,true>;
    HIP_OK(project(table,a->tiles,a->perm,slots,down,mid,false,true,nullptr));
    HIP_OK(k::PrepareInput(mid,mid,slots*kInner,true,nullptr));
    HIP_OK(project(table,a->tiles,a->perm,slots,mid,out,true,false,nullptr));
    return;
  }
  if (grouped) {
    HIP_OK((k::GroupRoutes<false,128>(ids,slots,a->tiles,a->perm,a->ordinal,nullptr)));
    // The first panel rounds the activation and packs it for W2. Its
    // destination can reuse the larger FP32 decode/verification buffer.
    auto* packed=reinterpret_cast<uint16_t*>(mid);
    const int bound=k::TileBound<128>(slots);
    // W2 first writes out after W1 has finished reading the grouped rows.
    auto* grouped_x=reinterpret_cast<uint16_t*>(out);
    k::linear::GroupInput<<<(slots*(kLatent/8)+255)/256,256>>>(down,grouped_x,a->perm,slots);
    HIP_OK(hipGetLastError());
    k::linear::PackedW1<true><<<dim3(kInner/128,bound),128>>>(table,a->tiles,grouped_x,packed,a->activation,slots);
    HIP_OK(hipGetLastError());
    k::linear::PackedW2<true><<<dim3(kLatent/64,bound),128>>>(table,a->tiles,a->perm,packed,out,slots);
    HIP_OK(hipGetLastError());
    return;
  }
  auto project=exact ? k::ExpertDecode<true> : k::ExpertDecode<true,2,true>;
  HIP_OK(project(table,ids,m,down,mid,false,true,nullptr));
  HIP_OK(k::PrepareInput(mid,mid,slots*kInner,true,nullptr));
  HIP_OK(project(table,ids,m,mid,out,true,false,nullptr));
}

inline void Dense(BfWeight weights, const float* x, float* y, int m, int n, int width, bool exact) {
  if (exact || m<=kMaxVerify) HIP_OK(k::DenseDecode(weights,x,y,m,n,width,n,nullptr));
  else HIP_OK(k::DensePanel(weights,x,y,m,n,width,n,nullptr));
}

inline void ProjectLossless(Scratch* a, Lossless view, const float* x, float* y, int m, bool exact) {
  if (m<=kMaxVerify) {
    HIP_OK(k::huffman::Project(view,x,y,m,nullptr));
    return;
  }
  HIP_OK(k::huffman::ExpandRows(view,0,view.rows,a->expanded,nullptr));
  Dense(a->expanded,x,y,m,view.rows,kWidth,exact);
}

__global__ void PackDraft(const float* key, const float* value, k::DsaDraftRow* rows,
                          const int32_t* page_ids = nullptr, int first = 0) {
  const int i = blockIdx.x*256 + threadIdx.x;
  const int sp = first + blockIdx.x + (page_ids ? 1 : 0);
  const size_t dst = page_ids ? (size_t(page_ids[sp >> 6]) * 64 + size_t(sp & 63)) : size_t(blockIdx.x);
  rows[dst].kv[0][threadIdx.x] = k::format::Bfloat(key[i]);
  rows[dst].kv[1][threadIdx.x] = k::format::Bfloat(value[i]);
}

// Copies `count` rows [src_slot..src_slot+count) from `src_page` to [dst_slot..dst_slot+count)
// in `dst_page` across all 8 target DSA layers and optional MTP draft layer in one launch.
__global__ void __launch_bounds__(256) CopyKvPageRowsKernel(
    k::DsaKvRow* __restrict__ target_kv, k::DsaIndexPage* __restrict__ target_idx,
    k::DsaDraftRow* __restrict__ draft_kv, k::DsaIndexPage* __restrict__ draft_idx,
    size_t slab_pages, int32_t dst_page, int dst_slot, int32_t src_page, int src_slot, int count) {
  const int layer = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  if (r >= count) return;
  const int ds = dst_slot + r, ss = src_slot + r;
  if (layer < kDsa) {
    const size_t base = size_t(layer) * slab_pages;
    auto* dst_row = reinterpret_cast<uint32_t*>(target_kv + (base + size_t(dst_page)) * 64 + size_t(ds));
    const auto* src_row = reinterpret_cast<const uint32_t*>(target_kv + (base + size_t(src_page)) * 64 + size_t(ss));
    if (t < int(sizeof(k::DsaKvRow) / 4)) dst_row[t] = src_row[t];
    auto& dp = target_idx[base + size_t(dst_page)];
    const auto& sp = target_idx[base + size_t(src_page)];
    if (t < 32) reinterpret_cast<uint32_t*>(dp.k[ds])[t] = reinterpret_cast<const uint32_t*>(sp.k[ss])[t];
    if (t == 0) dp.scale[ds] = sp.scale[ss];
  } else {
    auto* dst_row = reinterpret_cast<uint32_t*>(draft_kv + size_t(dst_page) * 64 + size_t(ds));
    const auto* src_row = reinterpret_cast<const uint32_t*>(draft_kv + size_t(src_page) * 64 + size_t(ss));
    if (t < int(sizeof(k::DsaDraftRow) / 4)) dst_row[t] = src_row[t];
    auto& dp = draft_idx[size_t(dst_page)];
    const auto& sp = draft_idx[size_t(src_page)];
    if (t < 32) reinterpret_cast<uint32_t*>(dp.k[ds])[t] = reinterpret_cast<const uint32_t*>(sp.k[ss])[t];
    if (t == 0) dp.scale[ds] = sp.scale[ss];
  }
}

// Packs (restore=false) or unpacks (restore=true) one full 64-token physical page (411,904 bytes)
// between the unified GPU slabs and a flat staging buffer for SSD spill/reload.
__global__ void __launch_bounds__(256) SerializeKvPageKernel(
    k::DsaKvRow* __restrict__ target_kv, k::DsaIndexPage* __restrict__ target_idx,
    k::DsaDraftRow* __restrict__ draft_kv, k::DsaIndexPage* __restrict__ draft_idx,
    size_t slab_pages, int32_t page_id, uint8_t* __restrict__ flat, bool restore) {
  constexpr size_t kTargetKvOff = 0;
  constexpr size_t kTargetIdxOff = size_t(kDsa) * 64 * sizeof(k::DsaKvRow);                // 270,336
  constexpr size_t kDraftKvOff = kTargetIdxOff + size_t(kDsa) * sizeof(k::DsaIndexPage);  // 337,920
  constexpr size_t kDraftIdxOff = kDraftKvOff + 64 * sizeof(k::DsaDraftRow);              // 403,456
  const int layer = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
  if (layer < kDsa) {
    const size_t base = size_t(layer) * slab_pages + size_t(page_id);
    auto* slab_row = reinterpret_cast<uint32_t*>(target_kv + base * 64 + size_t(s));
    auto* flat_row = reinterpret_cast<uint32_t*>(flat + kTargetKvOff + (size_t(layer) * 64 + size_t(s)) * sizeof(k::DsaKvRow));
    if (t < int(sizeof(k::DsaKvRow) / 4)) {
      if (restore) slab_row[t] = flat_row[t];
      else flat_row[t] = slab_row[t];
    }
    auto& slab_idx = target_idx[base];
    auto& flat_idx = *reinterpret_cast<k::DsaIndexPage*>(flat + kTargetIdxOff + size_t(layer) * sizeof(k::DsaIndexPage));
    if (t < 32) {
      if (restore) reinterpret_cast<uint32_t*>(slab_idx.k[s])[t] = reinterpret_cast<uint32_t*>(flat_idx.k[s])[t];
      else reinterpret_cast<uint32_t*>(flat_idx.k[s])[t] = reinterpret_cast<uint32_t*>(slab_idx.k[s])[t];
    }
    if (t == 0) {
      if (restore) slab_idx.scale[s] = flat_idx.scale[s];
      else flat_idx.scale[s] = slab_idx.scale[s];
    }
  } else {
    auto* slab_row = reinterpret_cast<uint32_t*>(draft_kv + size_t(page_id) * 64 + size_t(s));
    auto* flat_row = reinterpret_cast<uint32_t*>(flat + kDraftKvOff + size_t(s) * sizeof(k::DsaDraftRow));
    if (t < int(sizeof(k::DsaDraftRow) / 4)) {
      if (restore) slab_row[t] = flat_row[t];
      else flat_row[t] = slab_row[t];
    }
    auto& slab_idx = draft_idx[size_t(page_id)];
    auto& flat_idx = *reinterpret_cast<k::DsaIndexPage*>(flat + kDraftIdxOff);
    if (t < 32) {
      if (restore) reinterpret_cast<uint32_t*>(slab_idx.k[s])[t] = reinterpret_cast<uint32_t*>(flat_idx.k[s])[t];
      else reinterpret_cast<uint32_t*>(flat_idx.k[s])[t] = reinterpret_cast<uint32_t*>(slab_idx.k[s])[t];
    }
    if (t == 0) {
      if (restore) slab_idx.scale[s] = flat_idx.scale[s];
      else flat_idx.scale[s] = slab_idx.scale[s];
    }
  }
}

inline constexpr size_t kUnifiedPageBytes =
    size_t(kDsa) * (64 * sizeof(k::DsaKvRow) + sizeof(k::DsaIndexPage)) +
    64 * sizeof(k::DsaDraftRow) + sizeof(k::DsaIndexPage);
static_assert(kUnifiedPageBytes == 411904);

// One unified GPU UMA slab of 64-token physical pages shared across all active slots and cached prefixes.
// Physical pages [0, pool_pages) are managed by KvPagePool; [pool_pages, pool_pages + max_slots) are
// private per-slot speculative overflow pages so speculative lookahead never mutates shared pages.
class UnifiedKvSlab {
 public:
  void Allocate(uint32_t pool_pages, int max_slots) {
    Require(pool_pages > 0 && max_slots >= 1 && max_slots <= kMaxSlots &&
                pool_pages <= uint32_t(std::numeric_limits<int32_t>::max() - max_slots),
            "invalid unified KV slab size");
    pool_pages_ = pool_pages;
    max_slots_ = max_slots;
    slab_pages_ = size_t(pool_pages) + size_t(max_slots);
    target_kv_.Allocate(size_t(kDsa) * slab_pages_ * 64 * sizeof(k::DsaKvRow));
    target_idx_.Allocate(size_t(kDsa) * slab_pages_ * sizeof(k::DsaIndexPage));
    draft_kv_.Allocate(slab_pages_ * 64 * sizeof(k::DsaDraftRow));
    draft_idx_.Allocate(slab_pages_ * sizeof(k::DsaIndexPage));
    staging_.Allocate(kUnifiedPageBytes);
  }
  bool Allocated() const noexcept { return slab_pages_ > 0; }
  uint32_t PoolPages() const noexcept { return pool_pages_; }
  size_t SlabPages() const noexcept { return slab_pages_; }
  int32_t OverflowPage(int slot) const noexcept { return int32_t(pool_pages_) + slot; }
  k::DsaKvRow* TargetKv(int layer) const noexcept {
    return reinterpret_cast<k::DsaKvRow*>(target_kv_.Data()) + size_t(layer) * slab_pages_ * 64;
  }
  k::DsaIndexPage* TargetIdx(int layer) const noexcept {
    return reinterpret_cast<k::DsaIndexPage*>(target_idx_.Data()) + size_t(layer) * slab_pages_;
  }
  k::DsaDraftRow* DraftKv() const noexcept { return reinterpret_cast<k::DsaDraftRow*>(draft_kv_.Data()); }
  k::DsaIndexPage* DraftIdx() const noexcept { return reinterpret_cast<k::DsaIndexPage*>(draft_idx_.Data()); }

  void CopyPageRows(int32_t dst_page, int dst_slot, int32_t src_page, int src_slot, int count, bool include_draft) {
    if (count <= 0) return;
    Require(dst_page >= 0 && size_t(dst_page) < slab_pages_ && src_page >= 0 && size_t(src_page) < slab_pages_,
            "CopyPageRows page out of range");
    Require(dst_slot >= 0 && src_slot >= 0 && dst_slot + count <= 64 && src_slot + count <= 64,
            "CopyPageRows slot out of range");
    CopyKvPageRowsKernel<<<dim3(include_draft ? (kDsa + 1) : kDsa, count), 256>>>(
        reinterpret_cast<k::DsaKvRow*>(target_kv_.Data()),
        reinterpret_cast<k::DsaIndexPage*>(target_idx_.Data()),
        DraftKv(), DraftIdx(), slab_pages_, dst_page, dst_slot, src_page, src_slot, count);
    HIP_OK(hipGetLastError());
  }

  void ExtractPage(int32_t page_id, uint8_t* dst_host) {
    Require(page_id >= 0 && size_t(page_id) < slab_pages_ && dst_host, "invalid ExtractPage");
    SerializeKvPageKernel<<<dim3(kDsa + 1, 64), 256>>>(
        reinterpret_cast<k::DsaKvRow*>(target_kv_.Data()),
        reinterpret_cast<k::DsaIndexPage*>(target_idx_.Data()),
        DraftKv(), DraftIdx(), slab_pages_, page_id, staging_.Data(), /*restore=*/false);
    HIP_OK(hipGetLastError());
    Buffer::Fetch(dst_host, staging_.Data(), kUnifiedPageBytes);
  }

  void RestorePage(int32_t page_id, const uint8_t* src_host) {
    Require(page_id >= 0 && size_t(page_id) < slab_pages_ && src_host, "invalid RestorePage");
    Buffer::Upload(staging_.Data(), src_host, kUnifiedPageBytes);
    SerializeKvPageKernel<<<dim3(kDsa + 1, 64), 256>>>(
        reinterpret_cast<k::DsaKvRow*>(target_kv_.Data()),
        reinterpret_cast<k::DsaIndexPage*>(target_idx_.Data()),
        DraftKv(), DraftIdx(), slab_pages_, page_id, staging_.Data(), /*restore=*/true);
    HIP_OK(hipGetLastError());
  }

 private:
  uint32_t pool_pages_ = 0;
  int max_slots_ = 0;
  size_t slab_pages_ = 0;
  Buffer target_kv_, target_idx_, draft_kv_, draft_idx_, staging_;
};

// All positions fit in the selection before the first eviction. The MQA
// visibility mask still excludes future tokens in the current window.
__global__ void ConsecutiveIds(int* ids, int count) {
  int i = blockIdx.x*256+threadIdx.x;
  if (i<count) ids[blockIdx.y*count+i] = i;
}

// Keep the selected positions in serial order. A hole in the middle
// would move terms to different lanes in the exact MQA reduction.
__global__ void TreeIds(int* ids,int count,int pos,TreeFork fork) {
  const int i=blockIdx.x*256+threadIdx.x, r=blockIdx.y;
  if (i<count) {
    const int key=fork.Key(r,i-pos);
    ids[r*count+i]=i>=pos && key<0 ? -1 : pos+key;
  }
}

// Sparse selection skips nonfinite scores before the cutoff and compacts
// in position order. Mask every non-ancestor before either operation.
__global__ void MaskSiblings(float* scores,int context,int pos,TreeFork fork) {
  const int row=blockIdx.x, j=threadIdx.x;
  if (j<row && !fork.IsAncestor(j,row)) scores[size_t(row)*context+pos+j]=-INFINITY;
}

class Cache {
 public:
  void Bind(void* rows, k::DsaIndexPage* pages, const int32_t* dev_page_ids,
            const std::vector<int32_t>* host_page_ids) {
    rows_ = rows;
    pages_ = pages;
    dev_page_ids_ = dev_page_ids;
    host_page_ids_ = host_page_ids;
  }
  template<class Copy> void Transfer(size_t n, bool draft, Copy copy) {
    if (!n) return;
    Require(host_page_ids_ && !host_page_ids_->empty(), "unbound paged cache");
    const size_t row_bytes = draft ? sizeof(k::DsaDraftRow) : sizeof(k::DsaKvRow);
    // 1. Transfer KV rows in logical order [0..n), using shifted slot (j+1) for draft.
    if (!draft) {
      for (size_t base = 0; base < n; base += 64) {
        const size_t cnt = std::min<size_t>(64, n - base);
        const int32_t phys = host_page_ids_->at(base >> 6);
        copy(Target() + size_t(phys) * 64, cnt * row_bytes);
      }
      // 2. Transfer target index pages in contiguous wire layout.
      const size_t full_pages = n / 64;
      for (size_t b = 0; b < full_pages; ++b) {
        copy(Pages() + size_t(host_page_ids_->at(b)), sizeof(k::DsaIndexPage));
      }
      if (n % 64) {
        auto& tail = Pages()[size_t(host_page_ids_->at(full_pages))];
        copy(tail.k, (n % 64) * sizeof(tail.k[0]));
        copy(tail.scale, (n % 64) * sizeof(float));
      }
    } else {
      for (size_t base = 0; base < n;) {
        const size_t sp = base + 1;
        const int32_t phys = host_page_ids_->at(sp >> 6);
        const size_t slot = sp & 63;
        const size_t cnt = std::min<size_t>(64 - slot, n - base);
        copy(Draft() + size_t(phys) * 64 + slot, cnt * row_bytes);
        base += cnt;
      }
      // Draft index pages: logical row j lives at storage position j + 1.
      const size_t full_pages = n / 64;
      for (size_t b = 0; b < full_pages; ++b) {
        auto& p0 = Pages()[size_t(host_page_ids_->at(b))];
        auto& p1 = Pages()[size_t(host_page_ids_->at(b + 1))];
        copy(&p0.k[1][0], 63 * sizeof(p0.k[0]));
        copy(&p1.k[0][0], sizeof(p1.k[0]));
        copy(&p0.scale[1], 63 * sizeof(float));
        copy(&p1.scale[0], sizeof(float));
      }
      if (n % 64) {
        const size_t rem = n % 64;
        auto& p0 = Pages()[size_t(host_page_ids_->at(full_pages))];
        copy(&p0.k[1][0], rem * sizeof(p0.k[0]));
        copy(&p0.scale[1], rem * sizeof(float));
      }
    }
  }
  template<class Copy> void TransferPartialPage(int page_idx, int rem_tokens, bool draft, Copy copy) {
    Require(host_page_ids_ && size_t(page_idx) < host_page_ids_->size(), "invalid partial page index");
    const int32_t phys = host_page_ids_->at(size_t(page_idx));
    if (!draft) {
      copy(Target() + size_t(phys) * 64, size_t(rem_tokens) * sizeof(k::DsaKvRow));
      auto& pg = Pages()[size_t(phys)];
      copy(pg.k, size_t(rem_tokens) * sizeof(pg.k[0]));
      copy(pg.scale, size_t(rem_tokens) * sizeof(float));
    } else {
      const int start_slot = (page_idx == 0) ? 1 : 0;
      const int cnt = rem_tokens - start_slot;
      if (cnt <= 0) return;
      copy(Draft() + size_t(phys) * 64 + size_t(start_slot), size_t(cnt) * sizeof(k::DsaDraftRow));
      auto& pg = Pages()[size_t(phys)];
      copy(&pg.k[start_slot][0], size_t(cnt) * sizeof(pg.k[0]));
      copy(&pg.scale[start_slot], size_t(cnt) * sizeof(float));
    }
  }
  CacheRow Row(int pos) const { return {rows_, pages_, dev_page_ids_, pos}; }
  void Promote(int dst, int src) {
    const int32_t dst_pg = host_page_ids_->at(size_t(dst >> 6));
    const int32_t src_pg = host_page_ids_->at(size_t(src >> 6));
    const int dst_sl = dst & 63, src_sl = src & 63;
    Buffer::Copy(Target() + size_t(dst_pg) * 64 + size_t(dst_sl),
                 Target() + size_t(src_pg) * 64 + size_t(src_sl), sizeof(k::DsaKvRow));
    Buffer::Copy(Pages()[dst_pg].k[dst_sl], Pages()[src_pg].k[src_sl], 128);
    Buffer::Copy(&Pages()[dst_pg].scale[dst_sl], &Pages()[src_pg].scale[src_sl], sizeof(float));
  }
  void StoreDraft(const float* key, const float* value, const float* ik, int pos, int m) {
    PackDraft<<<m, 256>>>(key, value, Draft(), dev_page_ids_, pos);
    k::dsa_detail::pack_index<><<<m, 160>>>(nullptr, ik, nullptr, nullptr, Pages(), pos, dev_page_ids_, 1);
  }
  void Attend(AttentionScratch* a, const float* q, const float* key, const float* value,
              const float* iq, const float* ik, const float* iw, float* out,
              int pos, int m, bool draft, bool exact, bool prefill, uint16_t* scratch, TreeFork fork = {}) {
    if (draft) PackDraft<<<m, 256>>>(key, value, Draft(), dev_page_ids_, pos);
    else HIP_OK(k::launch_dsa_pack_kv(key, value, Target(), m, nullptr, dev_page_ids_, pos));
    const int context = pos + m, count = std::min(context, k::kDsaTopK);
    const int shift = draft ? 1 : 0;
    if (context <= k::kDsaTopK)
      k::dsa_detail::pack_index<><<<m, 160>>>(nullptr, ik, nullptr, nullptr, Pages(), pos, dev_page_ids_, shift);
    else HIP_OK(k::launch_dsa_pack_index(iq, ik, iw, a->queries, Pages(), m, pos, nullptr, dev_page_ids_, shift));
    // Keep the reduction identical across verify widths. Limit temporary
    // scores at 1M to eight queries, independent of the prefill chunk size.
    const bool panel = !exact && (prefill || m > kLookupRows);
    const int splits = panel ? 2 : AttentionScratch::kSplits;
    const int limit = std::min(AttentionScratch::kScoreCount / context, 8 * AttentionScratch::kSplits / splits);
    // Split on absolute positions, not pass size. Appending to a restored
    // prefix must use the same reduction as prefilling it in one pass.
    using namespace k::dsa_detail;
    const int first = panel && !draft ? std::max(0, kPanelStart - pos) : m;
    const int end = std::min(m, kPanelLimit - pos);
    auto* decoded = reinterpret_cast<Decoded*>(scratch);
    if (first < end) {
      DecodeKV<<<(pos + end + 3) / 4, 256>>>(Target(), decoded, pos + end, dev_page_ids_);
      HIP_OK(hipGetLastError());
    }
    for (int r = 0; r < m;) {
      const bool tiled = r >= first && r < end;
      const int boundary = tiled ? end : r < first ? std::min(m, first) : m;
      k::DsaBatch batch{std::min(limit, boundary - r), context, pos + r, dev_page_ids_};
      if (fork.Branched()) {
        // An eight-row tree fits in a single score batch, even at 1M.
        Require(!panel && batch.queries == m, "invalid tree attention pass");
        if (context <= k::kDsaTopK) TreeIds<<<dim3((count + 255) / 256, m), 256>>>(a->ids, count, pos, fork);
        else {
          if (draft) HIP_OK((k::launch_dsa_index_scores<6, true>(a->queries, Pages(), a->scores, batch, nullptr)));
          else HIP_OK((k::launch_dsa_index_scores<6, false>(a->queries, Pages(), a->scores, batch, nullptr)));
          MaskSiblings<<<m, 32>>>(a->scores, context, pos, fork);
          HIP_OK(k::launch_dsa_select(a->scores, a->ids, batch, count, nullptr));
        }
      } else if (context <= k::kDsaTopK) {
        ConsecutiveIds<<<dim3((count + 255) / 256, batch.queries), 256>>>(a->ids, count);
      } else {
        if (tiled && context <= kPanelLimit) {
          // Use the unused tail of the projection buffer. Keep the decoded
          // prefix live until all the score batches finish this layer.
          constexpr size_t panels = kPanelLimit / 16 + (kChunk + 3) / 4;
          static_assert(kPanelLimit * sizeof(Decoded) + panels * sizeof(IndexPanel) <=
                        size_t(k::kGdpInput) * kWidth * sizeof(uint16_t));
          auto* packed = reinterpret_cast<IndexPanel*>(decoded + kPanelLimit);
          HIP_OK(k::launch_dsa_panel_scores(a->queries + r, Pages(), a->scores, batch, packed, r == first, nullptr));
        } else {
          if (draft) HIP_OK((k::launch_dsa_index_scores<6, true>(a->queries + r, Pages(), a->scores, batch, nullptr)));
          else HIP_OK((k::launch_dsa_index_scores<6, false>(a->queries + r, Pages(), a->scores, batch, nullptr)));
        }
        HIP_OK(k::launch_dsa_select(a->scores, a->ids, batch, count, nullptr));
      }
      auto attend = [&]<bool Prefill = false>(auto* rows) {
        HIP_OK(k::launch_dsa_mqa<Prefill>(q + r * 4096, rows, a->ids, out + r * 4096, nullptr, batch, count, splits,
                                          a->partials, sizeof(a->partials), nullptr));
      };
      if (draft) attend(Draft());
      else if (!panel) attend(Target());
      else if (tiled) {
        HIP_OK(k::launch_dsa_panel(q + r * 4096, decoded, a->ids, out + r * 4096, batch, count,
                                   reinterpret_cast<Partial*>(a->partials), nullptr));
      } else attend.template operator()<true>(Target());
      r += batch.queries;
    }
  }
 private:
  k::DsaIndexPage* Pages() const { return pages_; }
  k::DsaKvRow* Target() const { return reinterpret_cast<k::DsaKvRow*>(rows_); }
  k::DsaDraftRow* Draft() const { return reinterpret_cast<k::DsaDraftRow*>(rows_); }
  void* rows_ = nullptr;
  k::DsaIndexPage* pages_ = nullptr;
  const int32_t* dev_page_ids_ = nullptr;
  const std::vector<int32_t>* host_page_ids_ = nullptr;
};
}  // namespace crucible::nemochonk::gpu

#include "batch_attention.h"
#include "fused_mixture.h"
#include "fused_decode.h"
#include "batch_pass.h"
#include "decode_rows.h"
