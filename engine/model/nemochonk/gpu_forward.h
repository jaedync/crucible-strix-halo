#pragma once
#include "weights.h"
#include "ops.h"
#include "kernels/dsa.h"
#include "../../layers/numerics.h"

namespace crucible::nemochonk::gpu {
namespace k = kernels;
constexpr int kMaxVerify = 4;
constexpr size_t kSnapshotFloats = kMaxVerify*k::kGdpMatrix + (kMaxVerify+2)*k::kGdpChannels;
constexpr size_t kSnapshots = kGdp*kSnapshotFloats*sizeof(float);
constexpr int kCandidates = 256;

struct Scratch {
  float prepared[kChunk*kDenseWidth];
  uint16_t expanded[9216*kWidth];
  float gdp_input[kChunk*k::kGdpInput], gdp_logits[kChunk*k::kGdpLogits];
  int perm[kTop*kChunk], ordinal[kTop*kChunk];
  k::Tile tiles[kTop*kChunk];  // At most one descriptor per route.
  int tokens[kChunk];
  float maxima[kCandidates];
  int winners[kCandidates], winner;
};

// The same tree selects a block winner and the final token. Ties use the
// first vocabulary position, independent of the order of blocks and waves.
template<bool Final>
__global__ void Argmax(const float* scores, const int* ids, float* maxima, int* winners) {
  __shared__ float values[8];
  __shared__ int indices[8];
  int t = threadIdx.x;
  float best = -INFINITY;
  int index = kVocab;
  for (int i=blockIdx.x*256+t; i<(Final ? kCandidates : kVocab); i+=gridDim.x*256) {
    int id = Final ? ids[i] : i;
    float value = scores[i];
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
    if constexpr (!Final) maxima[blockIdx.x]=best;
    winners[blockIdx.x]=index;
  }
}

inline int Winner(Scratch* a, const float* logits) {
  Argmax<false><<<kCandidates,256>>>(logits,nullptr,a->maxima,a->winners);
  Argmax<true><<<1,256>>>(a->maxima,a->winners,nullptr,&a->winner);
  int result;
  Buffer::Fetch(&result,&a->winner,sizeof(result));
  return result;
}

__global__ void EmbedRows(float* dst, const uint16_t* table, const int* ids, int streams) {
  int row = blockIdx.y, col = blockIdx.x*256+threadIdx.x;
  float val = UnpackBf(table[ids[row]*kWidth+col]);
  for (int s=0;s<streams;++s) dst[(row*streams+s)*kWidth+col]=val;
}

__global__ void Concat(float* dst, const float* embeddings, const float* hidden) {
  int row = blockIdx.y, col = blockIdx.x*256+threadIdx.x;
  dst[row*2*kWidth+col] = embeddings[row*kWidth+col];
  dst[row*2*kWidth+kWidth+col] = hidden[row*kWidth+col];
}

__global__ void StackGdp(float* input, float* logits, const float* q, const float* key,
                         const float* value, const float* gate, const float* decay, const float* beta) {
  const int r = blockIdx.y, i = blockIdx.x*256+threadIdx.x;
  float x = i<3072 ? q[r*3072+i] : i<k::gdp_detail::kQK ? key[r*9216+i-3072] :
            i<k::kGdpChannels ? value[r*4608+i-k::gdp_detail::kQK] : gate[r*1536+i-k::kGdpChannels];
  input[r*k::kGdpInput+i] = RoundBf(x);
  if (i<k::kGdpLogits) logits[r*k::kGdpLogits+i] = RoundBf(i<24 ? decay[r*24+i] : beta[r*72+i-24]);
}

inline k::GdpState State(uint8_t* base, int layer, bool snapshot) {
  constexpr size_t live = k::kGdpMatrix+3*k::kGdpChannels;
  float* matrix = reinterpret_cast<float*>(base)+layer*(snapshot ? kSnapshotFloats : live);
  return {matrix,matrix+(snapshot ? kMaxVerify : 1)*k::kGdpMatrix};
}

inline void Experts(Scratch* a, k::ExpertTable table, const int* ids, float* down, float* mid,
                    float* out, int m, bool exact) {
  const int slots = m*kTop;
  const bool grouped = m>kMaxVerify && !exact;
  if (grouped) HIP_OK(k::GroupRoutes(ids,slots,a->tiles,a->perm,a->ordinal,nullptr));
  auto project = [&](const float* x, float* y, bool second) {
    if (grouped) HIP_OK(k::ExpertPrefillPacked(table,a->tiles,a->perm,slots,x,y,second,!second,nullptr));
    else HIP_OK(k::ExpertDecode(table,ids,m,x,y,second,!second,nullptr));
  };
  HIP_OK(k::PrepareInput(down,down,m*kLatent,true,nullptr));
  project(down,mid,false);
  HIP_OK(k::PrepareInput(mid,mid,slots*kInner,true,nullptr));
  project(mid,out,true);
}

inline void Dense(Scratch* a, const Weights& w, const std::string& key, const float* x,
                  float* y, int m, int n, int width, bool exact) {
  const uint16_t* weights;
  if (width==kWidth && (n==9216 || n==4608)) {
    auto view = w.Lossless(key);
    if (m<=kMaxVerify) {
      HIP_OK(k::huffman::Project(view,x,y,m,nullptr));
      return;
    }
    HIP_OK(k::huffman::ExpandRows(view,0,n,a->expanded,nullptr));
    weights = a->expanded;
  } else {
    weights = w.Bf(key+".weight");
  }
  if (exact || m<=kMaxVerify) HIP_OK(k::DenseDecode(weights,x,y,m,n,width,n,nullptr));
  else HIP_OK(k::DensePrefillLds(weights,x,y,m,n,width,n,nullptr));
}

__global__ void PackDraft(const float* key, const float* value, k::DsaDraftRow* rows) {
  int i = blockIdx.x*256 + threadIdx.x;
  rows[blockIdx.x].kv[0][threadIdx.x] = k::format::Bfloat(key[i]);
  rows[blockIdx.x].kv[1][threadIdx.x] = k::format::Bfloat(value[i]);
}

// All positions fit in the selection before the first eviction. The MQA
// visibility mask still excludes future tokens in the current window.
__global__ void ConsecutiveIds(int* ids, int count) {
  int i = blockIdx.x*256+threadIdx.x;
  if (i<count) ids[blockIdx.y*count+i] = i;
}

struct AttentionScratch {
  static constexpr int kScoreCount = 8*kNemoContext;
  static constexpr int kSplits = 64;
  static constexpr size_t kBytes = k::dsa_workspace_bytes(8,kSplits);
  alignas(16) uint8_t partials[kBytes];
  float scores[kScoreCount];
  int ids[kChunk*k::kDsaTopK];
  k::DsaIndexQuery queries[kChunk];
};

class Cache {
 public:
  void Allocate(int capacity, bool draft) {
    rows_.Allocate(size_t(capacity)*(draft ? sizeof(k::DsaDraftRow) : sizeof(k::DsaKvRow)));
    index_.Allocate(((capacity+63)/64)*sizeof(k::DsaIndexPage));
  }
  void StoreDraft(const float* key, const float* value, const float* ik, int pos, int m) {
    PackDraft<<<m,256>>>(key,value,Draft()+pos);
    k::dsa_detail::pack_index<><<<m,160>>>(nullptr,ik,nullptr,nullptr,Pages(),pos);
  }
  void Attend(AttentionScratch* a, const float* q, const float* key, const float* value,
              const float* iq, const float* ik, const float* iw, float* out,
              int pos, int m, bool draft, bool exact) {
    if (draft) PackDraft<<<m,256>>>(key,value,Draft()+pos);
    else HIP_OK(k::launch_dsa_pack_kv(key,value,Target()+pos,m,nullptr));
    HIP_OK(k::launch_dsa_pack_index(iq,ik,iw,a->queries,Pages(),m,pos,nullptr));
    const int context = pos+m, count = std::min(context,k::kDsaTopK);
    // Keep the reduction identical across verify widths. Limit temporary
    // scores at 1M to eight queries, independent of the prefill chunk size.
    const int splits = exact || m<=kMaxVerify ? AttentionScratch::kSplits : 2;
    const int limit = std::min(AttentionScratch::kScoreCount/context,8*AttentionScratch::kSplits/splits);
    for (int r=0;r<m;r+=limit) {
      k::DsaBatch batch{std::min(limit,m-r),context,pos+r};
      if (context<=k::kDsaTopK) {
        ConsecutiveIds<<<dim3((count+255)/256,batch.queries),256>>>(a->ids,count);
      } else {
        HIP_OK(k::launch_dsa_index_scores(a->queries+r,Pages(),a->scores,batch,nullptr));
        HIP_OK(k::launch_dsa_select(a->scores,a->ids,batch,count,nullptr));
      }
      auto attend = [&](auto* rows) {
        HIP_OK(k::launch_dsa_mqa(q+r*4096,rows,a->ids,out+r*4096,nullptr,batch,count,splits,
                                 a->partials,sizeof(a->partials),nullptr));
      };
      if (draft) attend(Draft()); else attend(Target());
    }
  }
 private:
  k::DsaIndexPage* Pages() const { return reinterpret_cast<k::DsaIndexPage*>(index_.Data()); }
  k::DsaKvRow* Target() const { return reinterpret_cast<k::DsaKvRow*>(rows_.Data()); }
  k::DsaDraftRow* Draft() const { return reinterpret_cast<k::DsaDraftRow*>(rows_.Data()); }
  Buffer rows_, index_;
};
}  // namespace crucible::nemochonk::gpu
