#pragma once
#include "final_rows.h"
#include "model.h"
#include "weights.h"
#include "workspace_layout.h"
#include "ops.h"
#include "kernels/dsa.h"
#include "kernels/dsa_decode_fast.h"
#include "kernels/native_attend.h"
#include "kernels/native_gather.h"
#include "kernels/native_select.h"
#include "kernels/native_select_stream.h"
#include "kernels/batch_decode.h"
#include "kernels/sparse_decode.h"
#include "kernels/sparse_prompt.h"
#include "kernels/routed_grouped_decode.h"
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
  void* const* kv_segs;
  k::DsaIndexPage* const* idx_segs;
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
    alignas(32) uint8_t partials[kBytes];
    float scores[kScoreCount];
  };
  CacheRow batch[kBatchRows];
  // An attention panel consumes at most 256 queries per pass.
  int ids[8*kSplits/2*k::kDsaTopK];
  k::DsaIndexQuery queries[kChunk];
  // The score/partial union is overwritten between batches, but this tail
  // remains valid until the next projection. Keep it inside the same allocation.
  alignas(32) k::dsa_detail::IndexPanel retained[k::dsa_detail::kRetainedKeys / 16];
};

struct Scratch {
  using P = workspace_layout::ActivePhasePlan;
  // Input preparation, exact weight expansion, attention and routed W2 run
  // in disjoint phases inside Workspace's phase arena. Each consumer finishes before the next write.
  union {
    alignas(256) uint8_t phase_tail[P::kGpuUnionBytes];
    float expert_out[P::kExpertOutBytes / sizeof(float)];
    struct {
      uint8_t _att_pad[P::kGpuAttOffset];
      AttentionScratch attention;
    };
    struct {
      uint8_t _prep_pad[P::kGpuPrepOffset];
      union {
        float prepared[P::kPreparedBytes / sizeof(float)];
        uint16_t expanded[9216*kWidth];
        float draft_logits[kVocab];
        Packet packets[kBatchRows];
      };
    };
  };
  static_assert(sizeof(AttentionScratch) <= workspace_layout::kAttentionScratchBudget);
  static_assert(P::kGpuAttOffset + sizeof(AttentionScratch) <= P::kGpuUnionBytes);
  static_assert(P::kGpuPrepOffset + P::kPreparedBytes <= P::kGpuUnionBytes);
  static_assert(P::kGpuPrepOffset + sizeof(uint16_t) * 9216 * kWidth <= P::kGpuUnionBytes);
  int perm[kTop*kChunk], ordinal[kTop*kChunk];
  k::Tile tiles[kTop*kChunk];  // At most one descriptor per route.
  int tokens[kChunk];
  uint16_t activation[k::linear::kActivationCount], dense_activation[k::linear::kActivationCount];
  float maxima[kBatchRows*kCandidates];
  int winners[kBatchRows*kCandidates], winner, target[kBatchRows];
  unsigned output_done;
};
static_assert(offsetof(Scratch, expert_out) == 0);
static_assert(offsetof(Scratch, attention) == Scratch::P::kGpuAttOffset);
static_assert(offsetof(Scratch, prepared) == Scratch::P::kGpuPrepOffset);
static_assert(offsetof(Scratch, expanded) == Scratch::P::kGpuPrepOffset);
static_assert(offsetof(Scratch, perm) == Scratch::P::kGpuUnionBytes);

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

// Only W1 broadcasts its input across ranks. Keep the stock grouped and
// fused kernels specialized for ten, including their merge-mask limits.
__global__ void GroupDynamicInput(const float* x,uint16_t* dst,const int* perm,int slots,int top_k) {
  constexpr int vectors=kLatent/8;
  const int i=blockIdx.x*256+threadIdx.x,r=i/vectors,col=i%vectors;
  if (r<slots) reinterpret_cast<U32x4*>(dst)[col*slots+r]=
      k::linear::Prepared(x+(perm[r]/top_k)*kLatent+col*8);
}

inline void PanelExperts(Scratch* a,k::ExpertTable table,const int* ids,float* down,float* mid,
                         float* out,int slots,int top_k) {
  HIP_OK((k::GroupRoutes<false,128>(ids,slots,a->tiles,a->perm,a->ordinal,nullptr)));
  // The first panel rounds the activation and packs it for W2. Its
  // destination can reuse the larger FP32 decode/verification buffer.
  auto* packed=reinterpret_cast<uint16_t*>(mid);
  // W2 first writes out after W1 has finished reading the grouped rows.
  auto* grouped_x=reinterpret_cast<uint16_t*>(out);
  const int blocks=(slots*(kLatent/8)+255)/256;
  if (top_k==kTop) k::linear::GroupInput<<<blocks,256>>>(down,grouped_x,a->perm,slots);
  else GroupDynamicInput<<<blocks,256>>>(down,grouped_x,a->perm,slots,top_k);
  HIP_OK(hipGetLastError());
  // An expert holds at most one route of each row.
  const int rows=slots/top_k;
  HIP_OK(k::brief::First(table,a->tiles,grouped_x,packed,a->activation,slots,rows));
  HIP_OK(k::sparse::Prompt(table,a->tiles,a->perm,packed,out,slots,rows));
}

template<int Cols,bool Packed>
__global__ void __launch_bounds__(k::linear::kNemoThreads) DynamicW1(
    k::ExpertTable table,const int* ids,const float* down,float* mid,int top_k) {
  const int slot=blockIdx.y, zero=0;
  k::linear::ExpertRows<k::linear::kCold,kLatent,kInner,false,1,false,Cols,Packed>(
      table,ids[slot],&zero,down+(slot/top_k)*kLatent,mid+slot*kInner,true);
}

template<int Cols,bool Packed>
inline void DynamicDecode(k::ExpertTable table,const int* ids,float* down,float* mid,float* out,int slots,int top_k) {
  namespace l=k::linear;
  constexpr int tile=l::kWaves*Cols;
  DynamicW1<Cols,Packed><<<dim3(kInner/tile,slots),l::kNemoThreads>>>(table,ids,down,mid,top_k);
  HIP_OK(hipGetLastError());
  HIP_OK(k::PrepareInput(mid,mid,slots*kInner,true,nullptr));
  if constexpr (Packed) HIP_OK(k::sparse::Decode(table,ids,slots,mid,out,nullptr));
  else {
    l::ExpertKernel<l::kCold,kInner,kLatent,true,false,true,Cols>
        <<<dim3(kLatent/tile,slots),l::kNemoThreads>>>(table,ids,mid,out,false);
    HIP_OK(hipGetLastError());
  }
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
    if (!exact) {
      HIP_OK((k::sparse::DecodeGrouped<4>(table,a->tiles,a->perm,slots,mid,out,nullptr)));
      HIP_OK(k::sparse::DecodeGroupedWide(table,a->tiles,a->perm,slots,mid,out,nullptr));
    } else HIP_OK(project(table,a->tiles,a->perm,slots,mid,out,true,false,nullptr));
    return;
  }
  if (grouped) return PanelExperts(a,table,ids,down,mid,out,slots,kTop);
  auto project=exact ? k::ExpertDecode<true> : k::ExpertDecode<true,2,true>;
  HIP_OK(project(table,ids,m,down,mid,false,true,nullptr));
  HIP_OK(k::PrepareInput(mid,mid,slots*kInner,true,nullptr));
  if (exact) {
    HIP_OK(project(table,ids,m,mid,out,true,false,nullptr));
    return;
  }
  if (m==1) {
    HIP_OK(k::sparse::Decode(table,ids,slots,mid,out,nullptr));
    return;
  }
  HIP_OK(k::GroupRoutes<true>(ids,slots,a->tiles,a->perm,a->ordinal,nullptr));
  HIP_OK(k::sparse::DecodeGrouped(table,a->tiles,a->perm,slots,mid,out,nullptr));
}

inline void ProjectLossless(Scratch* a, Lossless view, const float* x, float* y, int m, int n, int width=kWidth) {
  HIP_OK(k::huffman::ProjectExact(view,x,y,m,n,width,a->expanded,std::size(a->expanded),nullptr));
}

__global__ void PackDraft(const float* key, const float* value, k::DsaDraftRow* rows,
                          const int32_t* page_ids = nullptr, int first = 0, void* const* kv_segs = nullptr) {
  const int i = blockIdx.x*256 + threadIdx.x;
  const int sp = first + blockIdx.x + (page_ids ? 1 : 0);
  k::DsaDraftRow& dst = page_ids
      ? *k::dsa_detail::resolve_seg_row(rows, kv_segs, page_ids[sp >> 6], sp & 63)
      : rows[size_t(blockIdx.x)];
  dst.kv[0][threadIdx.x] = k::format::Bfloat(key[i]);
  dst.kv[1][threadIdx.x] = k::format::Bfloat(value[i]);
}

// Device pointer tables for chunked dynamic GPU KV segments (slot 256 is dedicated overflow).
struct KvSegTables {
  void* const* target_kv[kDsa];
  k::DsaIndexPage* const* target_idx[kDsa];
  void* const* draft_kv;
  k::DsaIndexPage* const* draft_idx;
};

// Copies `count` rows [src_slot..src_slot+count) from `src_page` to [dst_slot..dst_slot+count)
// in `dst_page` across all 8 target DSA layers and optional MTP draft layer in one launch.
// Works across arbitrary segment pairs (including overflow -> pool and retiring -> active relocation).
__global__ void __launch_bounds__(256) CopyKvPageRowsKernel(
    const KvSegTables* __restrict__ segs, int32_t dst_page, int dst_slot, int32_t src_page, int src_slot, int count) {
  const int layer = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  if (r >= count) return;
  const int ds = dst_slot + r, ss = src_slot + r;
  const uint32_t dseg = uint32_t(dst_page) >> k::kDsaSegShift, dloc = uint32_t(dst_page) & k::kDsaSegMask;
  const uint32_t sseg = uint32_t(src_page) >> k::kDsaSegShift, sloc = uint32_t(src_page) & k::kDsaSegMask;
  if (layer < kDsa) {
    auto* dst_row = reinterpret_cast<uint32_t*>(
        static_cast<k::DsaKvRow*>(segs->target_kv[layer][dseg]) + size_t(dloc) * 64 + size_t(ds));
    const auto* src_row = reinterpret_cast<const uint32_t*>(
        static_cast<const k::DsaKvRow*>(segs->target_kv[layer][sseg]) + size_t(sloc) * 64 + size_t(ss));
    if (t < int(sizeof(k::DsaKvRow) / 4)) dst_row[t] = src_row[t];
    auto& dp = segs->target_idx[layer][dseg][dloc];
    const auto& sp = segs->target_idx[layer][sseg][sloc];
    if (t < 32) reinterpret_cast<uint32_t*>(dp.k[ds])[t] = reinterpret_cast<const uint32_t*>(sp.k[ss])[t];
    if (t == 0) dp.scale[ds] = sp.scale[ss];
  } else {
    auto* dst_row = reinterpret_cast<uint32_t*>(
        static_cast<k::DsaDraftRow*>(segs->draft_kv[dseg]) + size_t(dloc) * 64 + size_t(ds));
    const auto* src_row = reinterpret_cast<const uint32_t*>(
        static_cast<const k::DsaDraftRow*>(segs->draft_kv[sseg]) + size_t(sloc) * 64 + size_t(ss));
    if (t < int(sizeof(k::DsaDraftRow) / 4)) dst_row[t] = src_row[t];
    auto& dp = segs->draft_idx[dseg][dloc];
    const auto& sp = segs->draft_idx[sseg][sloc];
    if (t < 32) reinterpret_cast<uint32_t*>(dp.k[ds])[t] = reinterpret_cast<const uint32_t*>(sp.k[ss])[t];
    if (t == 0) dp.scale[ds] = sp.scale[ss];
  }
}

// Packs (restore=false) or unpacks (restore=true) one full 64-token physical page (411,904 bytes)
// between chunked GPU segments and a flat staging buffer for SSD spill/reload.
__global__ void __launch_bounds__(256) SerializeKvPageKernel(
    const KvSegTables* __restrict__ segs, int32_t page_id, uint8_t* __restrict__ flat, bool restore) {
  constexpr size_t kTargetKvOff = 0;
  constexpr size_t kTargetIdxOff = size_t(kDsa) * 64 * sizeof(k::DsaKvRow);                // 270,336
  constexpr size_t kDraftKvOff = kTargetIdxOff + size_t(kDsa) * sizeof(k::DsaIndexPage);  // 337,920
  constexpr size_t kDraftIdxOff = kDraftKvOff + 64 * sizeof(k::DsaDraftRow);              // 403,456
  const int layer = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
  const uint32_t seg = uint32_t(page_id) >> k::kDsaSegShift, loc = uint32_t(page_id) & k::kDsaSegMask;
  if (layer < kDsa) {
    auto* slab_row = reinterpret_cast<uint32_t*>(
        static_cast<k::DsaKvRow*>(segs->target_kv[layer][seg]) + size_t(loc) * 64 + size_t(s));
    auto* flat_row = reinterpret_cast<uint32_t*>(flat + kTargetKvOff + (size_t(layer) * 64 + size_t(s)) * sizeof(k::DsaKvRow));
    if (t < int(sizeof(k::DsaKvRow) / 4)) {
      if (restore) slab_row[t] = flat_row[t];
      else flat_row[t] = slab_row[t];
    }
    auto& slab_idx = segs->target_idx[layer][seg][loc];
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
    auto* slab_row = reinterpret_cast<uint32_t*>(
        static_cast<k::DsaDraftRow*>(segs->draft_kv[seg]) + size_t(loc) * 64 + size_t(s));
    auto* flat_row = reinterpret_cast<uint32_t*>(flat + kDraftKvOff + size_t(s) * sizeof(k::DsaDraftRow));
    if (t < int(sizeof(k::DsaDraftRow) / 4)) {
      if (restore) slab_row[t] = flat_row[t];
      else flat_row[t] = slab_row[t];
    }
    auto& slab_idx = segs->draft_idx[seg][loc];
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

// Chunked dynamic GPU KV pool: allocates fixed-stride segments (default 1024 pages = 421,789,696 B = 402.25 MiB)
// on demand via hipMalloc and releases retired segments back to the OS via hipFree after relocation sync.
// Segment slot 256 holds dedicated per-slot speculative overflow pages so they never move or bloat pool segments.
class UnifiedKvSlab {
 public:
  static constexpr uint32_t kMaxSegments = k::kDsaMaxSegments;          // 256
  static constexpr uint32_t kOverflowSegId = kMaxSegments;              // 256
  static constexpr uint32_t kTableSlots = k::kDsaSegmentTableSlots;     // 257
  static constexpr uint32_t kMaxPagesPerSeg = 1u << k::kDsaSegShift;    // 1024

  // Legacy fixed-capacity entry point (used by direct non-session GPU tests like test_tree.hip / test_kld.hip).
  void Allocate(uint32_t pool_pages, int max_slots) {
    Require(pool_pages > 0 && max_slots >= 1 && max_slots <= kMaxSlots, "invalid unified KV slab size");
    const uint32_t pps = std::min<uint32_t>(pool_pages, kMaxPagesPerSeg);
    const uint32_t segs = (pool_pages + pps - 1) / pps;
    ConfigureDynamic(pps, segs, segs, max_slots);
  }

  void ConfigureDynamic(uint32_t pages_per_segment, uint32_t initial_segments, uint32_t max_segments, int max_slots) {
    Require(pages_per_segment > 0 && pages_per_segment <= kMaxPagesPerSeg &&
                initial_segments >= 1 && max_segments >= initial_segments && max_segments <= kMaxSegments &&
                max_slots >= 1 && max_slots <= kMaxSlots,
            "invalid dynamic KV segment config");
    pages_per_segment_ = pages_per_segment;
    max_segments_ = max_segments;
    max_slots_ = max_slots;
    configured_ = true;

    for (int l = 0; l < kDsa; ++l) {
      host_target_kv_[l].fill(nullptr);
      host_target_idx_[l].fill(nullptr);
      dev_target_kv_[l].Allocate(kTableSlots * sizeof(void*));
      dev_target_idx_[l].Allocate(kTableSlots * sizeof(k::DsaIndexPage*));
      dev_target_kv_[l].Zero(kTableSlots * sizeof(void*));
      dev_target_idx_[l].Zero(kTableSlots * sizeof(k::DsaIndexPage*));
    }
    host_draft_kv_.fill(nullptr);
    host_draft_idx_.fill(nullptr);
    dev_draft_kv_.Allocate(kTableSlots * sizeof(void*));
    dev_draft_idx_.Allocate(kTableSlots * sizeof(k::DsaIndexPage*));
    dev_draft_kv_.Zero(kTableSlots * sizeof(void*));
    dev_draft_idx_.Zero(kTableSlots * sizeof(k::DsaIndexPage*));

    // Dedicated tiny overflow segment in slot 256 (max_slots * 411,904 B <= 6.59 MiB).
    overflow_buf_.Allocate(size_t(max_slots) * kUnifiedPageBytes);
    BindSegmentBuffer(kOverflowSegId, overflow_buf_.Data(), size_t(max_slots));
    staging_.Allocate(kUnifiedPageBytes);

    KvSegTables host_tables{};
    for (int l = 0; l < kDsa; ++l) {
      host_tables.target_kv[l] = DevTargetKvSegs(l);
      host_tables.target_idx[l] = DevTargetIdxSegs(l);
    }
    host_tables.draft_kv = DevDraftKvSegs();
    host_tables.draft_idx = DevDraftIdxSegs();
    dev_seg_tables_.Allocate(sizeof(KvSegTables));
    Buffer::Upload(dev_seg_tables_.Data(), &host_tables, sizeof(KvSegTables));

    for (uint32_t s = 0; s < initial_segments; ++s) {
      AllocateSegment(s);
    }
  }

  bool TryAllocateSegment(uint32_t seg_id) {
    if (!configured_ || seg_id >= max_segments_ || segments_[seg_id].Data()) return false;
    if (!segments_[seg_id].TryAllocate(size_t(pages_per_segment_) * kUnifiedPageBytes)) {
      return false;
    }
    BindSegmentBuffer(seg_id, segments_[seg_id].Data(), size_t(pages_per_segment_));
    ++allocated_segments_;
    return true;
  }

  void AllocateSegment(uint32_t seg_id) {
    Require(TryAllocateSegment(seg_id), "invalid or OOM AllocateSegment");
  }

  void FreeSegment(uint32_t seg_id) {
    Require(configured_ && seg_id < max_segments_ && segments_[seg_id].Data(), "invalid FreeSegment");
    // Synchronize all in-flight GPU work BEFORE clearing segment pointers to nullptr (H3).
    HIP_OK(hipStreamSynchronize(0));
    UnbindSegmentSlot(seg_id);
    --allocated_segments_;
    segments_[seg_id].Reset();
  }

  bool Allocated() const noexcept { return configured_; }
  uint32_t PoolPages() const noexcept { return allocated_segments_ * pages_per_segment_; }
  uint32_t PagesPerSegment() const noexcept { return pages_per_segment_; }
  uint32_t AllocatedSegments() const noexcept { return allocated_segments_; }
  uint32_t MaxSegments() const noexcept { return max_segments_; }

  // Translates a dense KvPagePool page ID into the kernel bitshift-addressed ID `(seg << 10) | local`.
  // When pages_per_segment_ == 1024 (production), this is the identity function!
  int32_t EncodeGpuPageId(int32_t pool_pid) const noexcept {
    if (pages_per_segment_ == kMaxPagesPerSeg) return pool_pid;
    const uint32_t seg = uint32_t(pool_pid) / pages_per_segment_;
    const uint32_t local = uint32_t(pool_pid) % pages_per_segment_;
    return int32_t((seg << k::kDsaSegShift) | local);
  }

  int32_t OverflowPage(int slot) const noexcept {
    return int32_t((kOverflowSegId << k::kDsaSegShift) | uint32_t(slot));
  }

  void* const* DevTargetKvSegs(int layer) const noexcept {
    return reinterpret_cast<void* const*>(dev_target_kv_[layer].Data());
  }
  k::DsaIndexPage* const* DevTargetIdxSegs(int layer) const noexcept {
    return reinterpret_cast<k::DsaIndexPage* const*>(dev_target_idx_[layer].Data());
  }
  void* const* DevDraftKvSegs() const noexcept {
    return reinterpret_cast<void* const*>(dev_draft_kv_.Data());
  }
  k::DsaIndexPage* const* DevDraftIdxSegs() const noexcept {
    return reinterpret_cast<k::DsaIndexPage* const*>(dev_draft_idx_.Data());
  }
  void* const* HostTargetKvSegs(int layer) const noexcept { return host_target_kv_[layer].data(); }
  k::DsaIndexPage* const* HostTargetIdxSegs(int layer) const noexcept { return host_target_idx_[layer].data(); }
  void* const* HostDraftKvSegs() const noexcept { return host_draft_kv_.data(); }
  k::DsaIndexPage* const* HostDraftIdxSegs() const noexcept { return host_draft_idx_.data(); }

  const KvSegTables* DeviceTablesPtr() const noexcept {
    return reinterpret_cast<const KvSegTables*>(dev_seg_tables_.Data());
  }

  void CopyPageRows(int32_t dst_gpu_page, int dst_slot, int32_t src_gpu_page, int src_slot, int count,
                    bool include_draft) {
    if (count <= 0) return;
    Require(ValidGpuPage(dst_gpu_page) && ValidGpuPage(src_gpu_page), "CopyPageRows page out of range");
    Require(dst_slot >= 0 && src_slot >= 0 && dst_slot + count <= 64 && src_slot + count <= 64,
            "CopyPageRows slot out of range");
    CopyKvPageRowsKernel<<<dim3(include_draft ? (kDsa + 1) : kDsa, count), 256>>>(
        DeviceTablesPtr(), dst_gpu_page, dst_slot, src_gpu_page, src_slot, count);
    HIP_OK(hipGetLastError());
  }

  void ExtractPage(int32_t gpu_page_id, uint8_t* dst_host) {
    Require(ValidGpuPage(gpu_page_id) && dst_host, "invalid ExtractPage");
    SerializeKvPageKernel<<<dim3(kDsa + 1, 64), 256>>>(
        DeviceTablesPtr(), gpu_page_id, staging_.Data(), /*restore=*/false);
    HIP_OK(hipGetLastError());
    Buffer::Fetch(dst_host, staging_.Data(), kUnifiedPageBytes);
  }

  void RestorePage(int32_t gpu_page_id, const uint8_t* src_host) {
    Require(ValidGpuPage(gpu_page_id) && src_host, "invalid RestorePage");
    Buffer::Upload(staging_.Data(), src_host, kUnifiedPageBytes);
    SerializeKvPageKernel<<<dim3(kDsa + 1, 64), 256>>>(
        DeviceTablesPtr(), gpu_page_id, staging_.Data(), /*restore=*/true);
    HIP_OK(hipGetLastError());
  }

 private:
  bool ValidGpuPage(int32_t gpu_pid) const noexcept {
    if (gpu_pid < 0) return false;
    const uint32_t seg = uint32_t(gpu_pid) >> k::kDsaSegShift;
    const uint32_t local = uint32_t(gpu_pid) & k::kDsaSegMask;
    if (seg == kOverflowSegId) return local < uint32_t(max_slots_);
    return seg < max_segments_ && segments_[seg].Data() != nullptr && local < pages_per_segment_;
  }

  void BindSegmentBuffer(uint32_t seg_slot, uint8_t* base, size_t seg_pages) {
    const size_t target_kv_layer_bytes = seg_pages * 64 * sizeof(k::DsaKvRow);
    const size_t target_idx_layer_bytes = seg_pages * sizeof(k::DsaIndexPage);
    const size_t draft_kv_bytes = seg_pages * 64 * sizeof(k::DsaDraftRow);
    size_t off = 0;
    for (int l = 0; l < kDsa; ++l) {
      void* p = base + off;
      host_target_kv_[l][seg_slot] = p;
      Buffer::Upload(reinterpret_cast<void**>(dev_target_kv_[l].Data()) + seg_slot, &p, sizeof(void*));
      off += target_kv_layer_bytes;
    }
    for (int l = 0; l < kDsa; ++l) {
      auto* p = reinterpret_cast<k::DsaIndexPage*>(base + off);
      host_target_idx_[l][seg_slot] = p;
      Buffer::Upload(reinterpret_cast<k::DsaIndexPage**>(dev_target_idx_[l].Data()) + seg_slot, &p, sizeof(p));
      off += target_idx_layer_bytes;
    }
    {
      void* p = base + off;
      host_draft_kv_[seg_slot] = p;
      Buffer::Upload(reinterpret_cast<void**>(dev_draft_kv_.Data()) + seg_slot, &p, sizeof(void*));
      off += draft_kv_bytes;
    }
    {
      auto* p = reinterpret_cast<k::DsaIndexPage*>(base + off);
      host_draft_idx_[seg_slot] = p;
      Buffer::Upload(reinterpret_cast<k::DsaIndexPage**>(dev_draft_idx_.Data()) + seg_slot, &p, sizeof(p));
    }
  }

  void UnbindSegmentSlot(uint32_t seg_slot) {
    void* null_kv = nullptr;
    k::DsaIndexPage* null_idx = nullptr;
    for (int l = 0; l < kDsa; ++l) {
      host_target_kv_[l][seg_slot] = nullptr;
      host_target_idx_[l][seg_slot] = nullptr;
      Buffer::Upload(reinterpret_cast<void**>(dev_target_kv_[l].Data()) + seg_slot, &null_kv, sizeof(void*));
      Buffer::Upload(reinterpret_cast<k::DsaIndexPage**>(dev_target_idx_[l].Data()) + seg_slot, &null_idx, sizeof(null_idx));
    }
    host_draft_kv_[seg_slot] = nullptr;
    host_draft_idx_[seg_slot] = nullptr;
    Buffer::Upload(reinterpret_cast<void**>(dev_draft_kv_.Data()) + seg_slot, &null_kv, sizeof(void*));
    Buffer::Upload(reinterpret_cast<k::DsaIndexPage**>(dev_draft_idx_.Data()) + seg_slot, &null_idx, sizeof(null_idx));
  }

  bool configured_ = false;
  uint32_t pages_per_segment_ = 0;
  uint32_t max_segments_ = 0;
  uint32_t allocated_segments_ = 0;
  int max_slots_ = 0;

  std::array<Buffer, kMaxSegments> segments_;
  Buffer overflow_buf_, staging_;

  std::array<std::array<void*, kTableSlots>, kDsa> host_target_kv_{};
  std::array<std::array<k::DsaIndexPage*, kTableSlots>, kDsa> host_target_idx_{};
  std::array<void*, kTableSlots> host_draft_kv_{};
  std::array<k::DsaIndexPage*, kTableSlots> host_draft_idx_{};

  std::array<Buffer, kDsa> dev_target_kv_;
  std::array<Buffer, kDsa> dev_target_idx_;
  Buffer dev_draft_kv_, dev_draft_idx_, dev_seg_tables_;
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
  void Bind(void* kv, k::DsaIndexPage* pages,
            const int32_t* dev_page_ids, const std::vector<int32_t>* host_page_ids) {
    kv_ = kv;
    pages_ = pages;
    dev_kv_segs_ = nullptr;
    dev_idx_segs_ = nullptr;
    host_kv_segs_ = nullptr;
    host_idx_segs_ = nullptr;
    dev_page_ids_ = dev_page_ids;
    host_page_ids_ = host_page_ids;
  }
  void Bind(void* const* dev_kv_segs, k::DsaIndexPage* const* dev_idx_segs,
            void* const* host_kv_segs, k::DsaIndexPage* const* host_idx_segs,
            const int32_t* dev_page_ids, const std::vector<int32_t>* host_page_ids) {
    kv_ = nullptr;
    pages_ = nullptr;
    dev_kv_segs_ = dev_kv_segs;
    dev_idx_segs_ = dev_idx_segs;
    host_kv_segs_ = host_kv_segs;
    host_idx_segs_ = host_idx_segs;
    dev_page_ids_ = dev_page_ids;
    host_page_ids_ = host_page_ids;
  }
  template<class Copy> void Transfer(size_t n, bool draft, Copy copy) {
    if (!n) return;
    Require(host_page_ids_ && !host_page_ids_->empty() &&
                ((host_kv_segs_ && host_idx_segs_) || (kv_ && pages_)),
            "unbound paged cache");
    const size_t row_bytes = draft ? sizeof(k::DsaDraftRow) : sizeof(k::DsaKvRow);
    // 1. Transfer KV rows in logical order [0..n), using shifted slot (j+1) for draft.
    if (!draft) {
      for (size_t base = 0; base < n; base += 64) {
        const size_t cnt = std::min<size_t>(64, n - base);
        const int32_t phys = host_page_ids_->at(base >> 6);
        copy(HostTarget(phys, 0), cnt * row_bytes);
      }
      // 2. Transfer target index pages in contiguous wire layout.
      const size_t full_pages = n / 64;
      for (size_t b = 0; b < full_pages; ++b) {
        copy(HostPage(host_page_ids_->at(b)), sizeof(k::DsaIndexPage));
      }
      if (n % 64) {
        auto& tail = *HostPage(host_page_ids_->at(full_pages));
        copy(tail.k, (n % 64) * sizeof(tail.k[0]));
        copy(tail.scale, (n % 64) * sizeof(float));
      }
    } else {
      for (size_t base = 0; base < n;) {
        const size_t sp = base + 1;
        const int32_t phys = host_page_ids_->at(sp >> 6);
        const size_t slot = sp & 63;
        const size_t cnt = std::min<size_t>(64 - slot, n - base);
        copy(HostDraft(phys, slot), cnt * row_bytes);
        base += cnt;
      }
      // Draft index pages: logical row j lives at storage position j + 1.
      const size_t full_pages = n / 64;
      for (size_t b = 0; b < full_pages; ++b) {
        auto& p0 = *HostPage(host_page_ids_->at(b));
        auto& p1 = *HostPage(host_page_ids_->at(b + 1));
        copy(&p0.k[1][0], 63 * sizeof(p0.k[0]));
        copy(&p1.k[0][0], sizeof(p1.k[0]));
        copy(&p0.scale[1], 63 * sizeof(float));
        copy(&p1.scale[0], sizeof(float));
      }
      if (n % 64) {
        const size_t rem = n % 64;
        auto& p0 = *HostPage(host_page_ids_->at(full_pages));
        copy(&p0.k[1][0], rem * sizeof(p0.k[0]));
        copy(&p0.scale[1], rem * sizeof(float));
      }
    }
  }
  template<class Copy> void TransferPartialPage(int page_idx, int rem_tokens, bool draft, Copy copy) {
    Require(host_page_ids_ && size_t(page_idx) < host_page_ids_->size() &&
                ((host_kv_segs_ && host_idx_segs_) || (kv_ && pages_)),
            "invalid partial page index");
    const int32_t phys = host_page_ids_->at(size_t(page_idx));
    if (!draft) {
      copy(HostTarget(phys, 0), size_t(rem_tokens) * sizeof(k::DsaKvRow));
      auto& pg = *HostPage(phys);
      copy(pg.k, size_t(rem_tokens) * sizeof(pg.k[0]));
      copy(pg.scale, size_t(rem_tokens) * sizeof(float));
    } else {
      const int start_slot = (page_idx == 0) ? 1 : 0;
      const int cnt = rem_tokens - start_slot;
      if (cnt <= 0) return;
      copy(HostDraft(phys, size_t(start_slot)), size_t(cnt) * sizeof(k::DsaDraftRow));
      auto& pg = *HostPage(phys);
      copy(&pg.k[start_slot][0], size_t(cnt) * sizeof(pg.k[0]));
      copy(&pg.scale[start_slot], size_t(cnt) * sizeof(float));
    }
  }
  CacheRow Row(int pos) const { return {kv_, pages_, dev_kv_segs_, dev_idx_segs_, dev_page_ids_, pos}; }
  void Promote(int dst, int src) {
    const int32_t dst_pg = host_page_ids_->at(size_t(dst >> 6));
    const int32_t src_pg = host_page_ids_->at(size_t(src >> 6));
    const int dst_sl = dst & 63, src_sl = src & 63;
    Buffer::Copy(HostTarget(dst_pg, size_t(dst_sl)), HostTarget(src_pg, size_t(src_sl)), sizeof(k::DsaKvRow));
    Buffer::Copy(HostPage(dst_pg)->k[dst_sl], HostPage(src_pg)->k[src_sl], 128);
    Buffer::Copy(&HostPage(dst_pg)->scale[dst_sl], &HostPage(src_pg)->scale[src_sl], sizeof(float));
  }
  void StoreDraft(const float* key, const float* value, const float* ik, int pos, int m) {
    PackDraft<<<m, 256>>>(key, value, static_cast<k::DsaDraftRow*>(kv_), dev_page_ids_, pos, dev_kv_segs_);
    k::dsa_detail::pack_index<><<<m, 160>>>(nullptr, ik, nullptr, nullptr, pages_, pos, dev_page_ids_, 1, dev_idx_segs_);
  }
  void Attend(AttentionScratch* a, const float* q, const float* key, const float* value,
              const float* iq, const float* ik, const float* iw, float* out,
              int pos, int m, bool draft, bool exact, bool prefill, uint16_t* scratch, TreeFork fork = {}) {
    if (draft) PackDraft<<<m, 256>>>(key, value, static_cast<k::DsaDraftRow*>(kv_), dev_page_ids_, pos, dev_kv_segs_);
    else HIP_OK(k::launch_dsa_pack_kv(key, value, static_cast<k::DsaKvRow*>(kv_), m, nullptr, dev_page_ids_, pos, dev_kv_segs_));
    const int context = pos + m, count = std::min(context, k::kDsaTopK);
    const int shift = draft ? 1 : 0;
    if (context <= k::kDsaTopK)
      k::dsa_detail::pack_index<><<<m, 160>>>(nullptr, ik, nullptr, nullptr, pages_, pos, dev_page_ids_, shift, dev_idx_segs_);
    else HIP_OK(k::launch_dsa_pack_index(iq, ik, iw, a->queries, pages_, m, pos, nullptr, dev_page_ids_, shift, dev_idx_segs_));
    // Keep the reduction identical across verify widths (including M = 9..32 wide linear verify).
    using namespace k::dsa_detail;
    const bool panel = !exact && (prefill || m > kBatchRows);
    const int splits = panel ? 2 : AttentionScratch::kSplits;
    // Past one 16K window, direct FP8 windowed scoring reads raw DsaIndexPage keys without
    // key-panel DRAM writes across the full 1,048,576-token context range, keeping running
    // top-k state in a->retained (48.25 MiB) and window scores + candidates in kDsaFrontBytes (84 MiB).
    // Legacy FP16 retention held 180,224 keys (11 x 16K windows) in a->retained.
    constexpr size_t kScratchBytes = size_t(k::kGdpInput) * kWidth * sizeof(uint16_t);
    constexpr size_t kDsaFrontBytes =
        (size_t(k::kGdpInput) * kWidth - size_t(kWidth) * 4096u) * sizeof(uint16_t);
    constexpr int kStreamWin = k::native_select_stream::kFilteredWindowF16;
    constexpr int kFp8MaxBatch = k::native_select_stream::kFilteredFp8MaxQueries;
    const bool wide = final_rows::UseAttendWide(panel, draft, scratch != nullptr, pos, context, kStreamWin);
    static_assert(k::native_select_stream::FilteredFp8ScratchBytes(kFp8MaxBatch, kStreamWin) <= kDsaFrontBytes);
    static_assert(k::native_select_stream::FilteredFp8ScratchBytes(
                      k::native_select_stream::kFilteredMaxQueries, kStreamWin) <= kDsaFrontBytes);
    static_assert(k::native_select_stream::FilteredFp8ScratchBytes(
                      k::native_select_stream::kFilteredFp8SinglePassMaxQ, kStreamWin) <= kDsaFrontBytes);
    static_assert(k::native_select_stream::FilteredFp8RetainedBytes(kFp8MaxBatch, k::kDsaTopK) <=
                  sizeof(a->retained));
    static_assert(size_t((kFp8MaxBatch + 3) / 4) * sizeof(IndexPanelF16) <= sizeof(a->scores));
    static_assert(size_t(k::dsa_detail::kRetainedKeysF16 / 16) * sizeof(IndexPanelF16) <= sizeof(a->retained));
    static_assert(alignof(AttentionScratch) >= alignof(IndexPanelF16));
    static_assert(offsetof(AttentionScratch, scores) % alignof(IndexPanelF16) == 0);
    static_assert(offsetof(AttentionScratch, retained) % alignof(IndexPanelF16) == 0);
    const int mqa_limit = 8 * AttentionScratch::kSplits / splits;
    const int limit = std::min(AttentionScratch::kScoreCount / context, mqa_limit);
    // Split on absolute positions, not pass size. Appending to a restored
    // prefix must use the same reduction as prefilling it in one pass.
    // GatherAttentionFp8 reads paged DsaKvRow directly, so it runs past 32K through 1M.
    const int first = panel && !draft ? std::max(0, kPanelStart - pos) : m;
    auto* retained_f16 = reinterpret_cast<IndexPanelF16*>(a->retained);
    bool packed_keys = false;
    for (int r = 0; r < m;) {
      if (wide) {
        const int q_batch = std::min(k::native_select_stream::FilteredFp8BatchQueries(context), m - r);
        k::DsaBatch score_batch{q_batch, context, pos + r, dev_page_ids_, dev_kv_segs_, dev_idx_segs_};
        auto* packed_q = reinterpret_cast<IndexPanelF16*>(a->scores);
        int* selected_ids = nullptr;
        HIP_OK(k::native_select_stream::LaunchPanelSelectFilteredFp8(
            a->queries + r, pages_, score_batch, count, packed_q, scratch, kDsaFrontBytes,
            a->retained, sizeof(a->retained), &selected_ids, nullptr, kStreamWin));
        for (int sub = 0; sub < q_batch; sub += mqa_limit) {
          const int sub_q = std::min(mqa_limit, q_batch - sub);
          k::DsaBatch sub_batch{sub_q, context, pos + r + sub, dev_page_ids_, dev_kv_segs_, dev_idx_segs_};
          HIP_OK(k::launch_dsa_gather_fp8(q + size_t(r + sub) * 4096, static_cast<const k::DsaKvRow*>(kv_),
                                          selected_ids + size_t(sub) * count, out + size_t(r + sub) * 4096, sub_batch,
                                          count, reinterpret_cast<Partial*>(a->partials), nullptr));
        }
        r += q_batch;
        continue;
      }
      const bool tiled = r >= first;
      const int boundary = tiled ? m : std::min(m, first);
      k::DsaBatch batch{std::min(limit, boundary - r), context, pos + r, dev_page_ids_, dev_kv_segs_, dev_idx_segs_};
      if (fork.Branched()) {
        // An eight-row tree fits in a single score batch, even at 1M.
        Require(!panel && batch.queries == m, "invalid tree attention pass");
        if (context <= k::kDsaTopK) TreeIds<<<dim3((count + 255) / 256, m), 256>>>(a->ids, count, pos, fork);
        else {
          if (!exact && !draft)
            HIP_OK(k::dsa_decode_fast::LaunchFastIndexScoresF16<false>(a->queries, pages_, a->scores, batch, nullptr));
          else if (draft) HIP_OK((k::launch_dsa_index_scores<6, true>(a->queries, pages_, a->scores, batch, nullptr)));
          else HIP_OK((k::launch_dsa_index_scores<6, false>(a->queries, pages_, a->scores, batch, nullptr)));
          MaskSiblings<<<m, 32>>>(a->scores, context, pos, fork);
          HIP_OK(k::launch_dsa_select_fast(a->scores, a->ids, batch, batch.queries, count,
                                           a->retained, sizeof(a->retained), nullptr));
        }
      } else if (context <= k::kDsaTopK) {
        ConsecutiveIds<<<dim3((count + 255) / 256, batch.queries), 256>>>(a->ids, count);
      } else {
        const bool single_panel = tiled && context <= kPanelLimit;
        // Keep FP16 WMMA scoring uniform across all batch sizes >= 1 for tiled prefill past 32K.
        const bool window_panel =
            tiled && panel && !draft && scratch != nullptr && context > kPanelLimit;
        if (single_panel || window_panel) {
          constexpr size_t panels = k::dsa_panel_scratch_panels(kPanelLimit, kChunk);
          static_assert(panels * sizeof(IndexPanelF16) <= kScratchBytes);
          constexpr size_t window = k::dsa_panel_scratch_panels(kNemoContext, kChunk, kStreamWin);
          static_assert(window <= panels && window * sizeof(IndexPanelF16) <= sizeof(a->scores));
          auto* packed = reinterpret_cast<IndexPanelF16*>(scratch);
          HIP_OK(k::launch_dsa_panel_scores_f16(a->queries + r, pages_, a->scores, batch, packed,
                                                !packed_keys, nullptr, window_panel ? kStreamWin : 0,
                                                window_panel ? retained_f16 : nullptr));
          packed_keys = true;
          HIP_OK(k::launch_dsa_select(a->scores, a->ids, batch, count, nullptr));
        } else {
          if (!exact && !draft && !panel)
            HIP_OK(k::dsa_decode_fast::LaunchFastIndexScoresF16<false>(a->queries + r, pages_, a->scores, batch, nullptr));
          else if (draft) HIP_OK((k::launch_dsa_index_scores<6, true>(a->queries + r, pages_, a->scores, batch, nullptr)));
          else HIP_OK((k::launch_dsa_index_scores<6, false>(a->queries + r, pages_, a->scores, batch, nullptr)));
          const bool scratch_free = (wide || (!packed_keys && scratch != nullptr));
          void* mwg_scratch = !panel ? static_cast<void*>(a->retained) : (scratch_free ? scratch : nullptr);
          const size_t mwg_bytes = !panel ? sizeof(a->retained) : (scratch_free ? kScratchBytes : 0);
          HIP_OK(k::launch_dsa_select_fast(a->scores, a->ids, batch, batch.queries, count,
                                           mwg_scratch, mwg_bytes, nullptr));
        }
      }
      auto attend = [&]<bool Prefill = false, class Row>() {
        HIP_OK((k::launch_dsa_mqa<Prefill, Row>(q + r * 4096, static_cast<const Row*>(kv_), a->ids, out + r * 4096, nullptr, batch, count, splits,
                                                a->partials, sizeof(a->partials), nullptr)));
      };
      if (draft) attend.template operator()<false, k::DsaDraftRow>();
      else if (!panel && !exact) {
        HIP_OK(k::dsa_decode_fast::LaunchFastMqaDecode(
            q + r * 4096, static_cast<const k::DsaKvRow*>(kv_), a->ids, out + r * 4096,
            batch, batch.queries, count, a->partials, sizeof(a->partials), nullptr));
      } else if (!panel) attend.template operator()<false, k::DsaKvRow>();
      else if (tiled) {
        HIP_OK(k::launch_dsa_gather_fp8(q + r * 4096, static_cast<const k::DsaKvRow*>(kv_), a->ids, out + r * 4096,
                                        batch, count, reinterpret_cast<Partial*>(a->partials), nullptr));
      } else attend.template operator()<true, k::DsaKvRow>();
      r += batch.queries;
    }
  }
  // Native prefill attention path (Arm 3): compact prefill partials (D), direct BF16 K=4096
  // MX-prepared panel merge (F), larger launches up to 1024 queries (E), and optional pow2 Q scale (H).
  template <bool Pow2Q = false>
  void AttendNative(AttentionScratch* a, const float* q, const float* key, const float* value,
                    const float* iq, const float* ik, const float* iw, float* out,
                    uint16_t* panel_out, int pos, int m, uint16_t* scratch, int max_queries = 256) {
    HIP_OK(k::launch_dsa_pack_kv(key, value, static_cast<k::DsaKvRow*>(kv_), m, nullptr, dev_page_ids_, pos, dev_kv_segs_));
    const int context = pos + m, count = std::min(context, k::kDsaTopK);
    if (context <= k::kDsaTopK) {
      k::dsa_detail::pack_index<><<<m, 160>>>(nullptr, ik, nullptr, nullptr, pages_, pos, dev_page_ids_, 0, dev_idx_segs_);
    } else {
      HIP_OK(k::launch_dsa_pack_index(iq, ik, iw, a->queries, pages_, m, pos, nullptr, dev_page_ids_, 0, dev_idx_segs_));
    }
    using namespace k::dsa_detail;
    namespace na = k::native_attend;
    namespace ng = k::native_gather;
    constexpr size_t kDsaFrontBytes =
        (size_t(k::kGdpInput) * kWidth - size_t(kWidth) * 4096u) * sizeof(uint16_t);
    constexpr int kStreamWin = k::native_select_stream::kFilteredWindowF16;
    constexpr int kFp8MaxBatch = k::native_select_stream::kFilteredFp8MaxQueries;
    constexpr int kExtMaxQ = 512;
    constexpr size_t kExtIdsBytes = size_t(kExtMaxQ) * k::kDsaTopK * sizeof(int);
    constexpr size_t kExtScoreFloats = (sizeof(a->retained) - kExtIdsBytes) / sizeof(float);
    static_assert(kExtIdsBytes % 32 == 0 && kExtScoreFloats >= size_t(kExtMaxQ) * 16384u);
    static_assert(na::CompactWorkspaceBytes(kExtMaxQ, 2) <= sizeof(a->partials));
    static_assert(k::native_select::kSelectContext == kPanelLimit);
    static_assert(k::native_select_stream::FilteredFp8ScratchBytes(kFp8MaxBatch, kStreamWin) <= kDsaFrontBytes);
    static_assert(k::native_select_stream::FilteredFp8ScratchBytes(
                      k::native_select_stream::kFilteredMaxQueries, kStreamWin) <= kDsaFrontBytes);
    static_assert(k::native_select_stream::FilteredFp8ScratchBytes(
                      k::native_select_stream::kFilteredFp8SinglePassMaxQ, kStreamWin) <= kDsaFrontBytes);
    static_assert(k::native_select_stream::FilteredFp8RetainedBytes(kFp8MaxBatch, k::kDsaTopK) <=
                  sizeof(a->retained));
    static_assert(size_t((kFp8MaxBatch + 3) / 4) * sizeof(IndexPanelF16) <= sizeof(a->scores));
    static_assert(size_t((kExtMaxQ + 3) / 4) * sizeof(IndexPanelF16) <= kDsaFrontBytes);

    const bool wide = final_rows::UseAttendNativeWide(scratch != nullptr, context, kStreamWin);
    const int first = std::max(0, kPanelStart - pos);
    auto* retained_f16 = reinterpret_cast<IndexPanelF16*>(a->retained);
    auto* compact_ws = reinterpret_cast<na::CompactPartial*>(a->partials);
    auto* kv_rows = static_cast<const k::DsaKvRow*>(kv_);
    bool packed_keys = false;

    for (int r = 0; r < m;) {
      if (wide && r >= first) {
        const int q_batch = std::min(k::native_select_stream::FilteredFp8BatchQueries(context), m - r);
        k::DsaBatch sb{q_batch, context, pos + r, dev_page_ids_, dev_kv_segs_, dev_idx_segs_};
        int* selected_ids = nullptr;
        HIP_OK(k::native_select_stream::LaunchPanelSelectFilteredFp8(
            a->queries + r, pages_, sb, count, reinterpret_cast<IndexPanelF16*>(a->scores),
            scratch, kDsaFrontBytes, a->retained, sizeof(a->retained), &selected_ids, nullptr, kStreamWin));
        const int g_step = std::min(q_batch, std::min(kExtMaxQ, std::max(256, max_queries)));
        for (int sub = 0; sub < q_batch; sub += g_step) {
          const int sub_q = std::min(g_step, q_batch - sub);
          k::DsaBatch gb{sub_q, context, pos + r + sub, dev_page_ids_, dev_kv_segs_, dev_idx_segs_};
          if (panel_out) {
            HIP_OK(ng::LaunchGatherPanel<Pow2Q>(q + size_t(r + sub) * 4096, kv_rows,
                                                selected_ids + size_t(sub) * count, panel_out, r + sub,
                                                gb, count, compact_ws, nullptr));
          } else {
            HIP_OK(na::LaunchGatherFp8Compact<Pow2Q>(q + size_t(r + sub) * 4096, kv_rows,
                                                     selected_ids + size_t(sub) * count, out + size_t(r + sub) * 4096,
                                                     gb, count, compact_ws, nullptr));
          }
        }
        r += q_batch;
        continue;
      }

      const bool tiled = r >= first;
      const bool use_ext = tiled && context <= kPanelLimit && max_queries > 256;
      const int max_q = use_ext ? std::min(max_queries, kExtMaxQ) : 256;
      const size_t score_cap = use_ext ? kExtScoreFloats : size_t(AttentionScratch::kScoreCount);
      const int limit = std::max(1, std::min(int(score_cap / size_t(context)), max_q));
      const int boundary = tiled ? m : std::min(m, first);
      k::DsaBatch batch{std::min(limit, boundary - r), context, pos + r, dev_page_ids_, dev_kv_segs_, dev_idx_segs_};
      int* ids_buf = use_ext ? reinterpret_cast<int*>(a->retained) : a->ids;
      float* scores_buf = use_ext ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(a->retained) + kExtIdsBytes)
                                  : a->scores;

      if (context <= k::kDsaTopK) {
        ConsecutiveIds<<<dim3((count + 255) / 256, batch.queries), 256>>>(ids_buf, count);
      } else if (use_ext && scratch != nullptr) {
        // No query of the batch sees a later key, so the batch ends the context.
        namespace ns = k::native_select;
        const k::DsaBatch seen = ns::CausalBatch(batch);
        if (seen.context <= k::kDsaTopK) {
          ConsecutiveIds<<<dim3((count + 255) / 256, batch.queries), 256>>>(ids_buf, count);
        } else {
          HIP_OK(k::native_select_stream::LaunchCausalScoresTiledFp8(
              a->queries + r, pages_, scores_buf, batch, reinterpret_cast<IndexPanelF16*>(scratch), nullptr));
          HIP_OK(ns::LaunchSelect(scores_buf, ids_buf, seen, count, nullptr));
        }
        batch = seen;
      } else if (tiled && (context <= kPanelLimit || scratch != nullptr)) {
        const bool window_panel = context > kPanelLimit;
        HIP_OK(k::launch_dsa_panel_scores_f16(a->queries + r, pages_, scores_buf, batch,
                                              reinterpret_cast<IndexPanelF16*>(scratch), !packed_keys, nullptr,
                                              window_panel ? kStreamWin : 0, window_panel ? retained_f16 : nullptr));
        packed_keys = true;
        HIP_OK(k::launch_dsa_select(scores_buf, ids_buf, batch, count, nullptr));
      } else {
        HIP_OK((k::launch_dsa_index_scores<6, false>(a->queries + r, pages_, scores_buf, batch, nullptr)));
        const bool scratch_free = (!packed_keys && scratch != nullptr);
        HIP_OK(k::launch_dsa_select_fast(scores_buf, ids_buf, batch, batch.queries, count,
                                         scratch_free ? scratch : nullptr, scratch_free ? kDsaFrontBytes : 0, nullptr));
      }

      if (tiled) {
        if (panel_out) {
          HIP_OK(ng::LaunchGatherPanel<Pow2Q>(q + size_t(r) * 4096, kv_rows, ids_buf, panel_out, r,
                                              batch, count, compact_ws, nullptr));
        } else {
          HIP_OK(na::LaunchGatherFp8Compact<Pow2Q>(q + size_t(r) * 4096, kv_rows, ids_buf, out + size_t(r) * 4096,
                                                   batch, count, compact_ws, nullptr));
        }
      } else if (panel_out) {
        HIP_OK(na::LaunchMqaPanel(q + size_t(r) * 4096, kv_rows, ids_buf, panel_out, r, batch, count,
                                  reinterpret_cast<Partial*>(a->partials), nullptr));
      } else {
        HIP_OK((k::launch_dsa_mqa<true, k::DsaKvRow>(q + size_t(r) * 4096, kv_rows, ids_buf, out + size_t(r) * 4096,
                                                     nullptr, batch, count, 2, a->partials, sizeof(a->partials),
                                                     nullptr)));
      }
      r += batch.queries;
    }
    if (panel_out && (m & 127) != 0) {
      HIP_OK(na::LaunchZeroAttendPanelTail(panel_out, m, nullptr));
    }
  }
 private:
  k::DsaKvRow* HostTarget(int32_t phys, size_t slot) const {
    if (host_kv_segs_) {
      return static_cast<k::DsaKvRow*>(host_kv_segs_[uint32_t(phys) >> k::kDsaSegShift]) +
             size_t(uint32_t(phys) & k::kDsaSegMask) * 64 + slot;
    }
    return static_cast<k::DsaKvRow*>(kv_) + size_t(phys) * 64 + slot;
  }
  k::DsaDraftRow* HostDraft(int32_t phys, size_t slot) const {
    if (host_kv_segs_) {
      return static_cast<k::DsaDraftRow*>(host_kv_segs_[uint32_t(phys) >> k::kDsaSegShift]) +
             size_t(uint32_t(phys) & k::kDsaSegMask) * 64 + slot;
    }
    return static_cast<k::DsaDraftRow*>(kv_) + size_t(phys) * 64 + slot;
  }
  k::DsaIndexPage* HostPage(int32_t phys) const {
    if (host_idx_segs_) {
      return host_idx_segs_[uint32_t(phys) >> k::kDsaSegShift] + size_t(uint32_t(phys) & k::kDsaSegMask);
    }
    return pages_ + size_t(phys);
  }
  void* kv_ = nullptr;
  k::DsaIndexPage* pages_ = nullptr;
  void* const* dev_kv_segs_ = nullptr;
  k::DsaIndexPage* const* dev_idx_segs_ = nullptr;
  void* const* host_kv_segs_ = nullptr;
  k::DsaIndexPage* const* host_idx_segs_ = nullptr;
  const int32_t* dev_page_ids_ = nullptr;
  const std::vector<int32_t>* host_page_ids_ = nullptr;
};
}  // namespace crucible::nemochonk::gpu

#include "batch_attention.h"
#include "fused_mixture.h"
#include "fused_decode.h"
#include "batch_pass.h"
#include "decode_rows.h"
