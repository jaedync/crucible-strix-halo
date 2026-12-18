#pragma once

namespace crucible::nemochonk::gpu {
// Request order remains fixed. Draft passes compact only the still-active
// lanes. Target passes concatenate the resulting variable-length windows.
struct Window {
  int input[kLookupRows];
  int first=0, count=1, kept=0;
  const float* feedback=nullptr;
  bool stopped=false;
};
using Windows=std::array<Window,kMaxSlots>;

struct Pass {
  AttentionMap attention[kDsa+1];
  k::GdpWindow gdp[kMaxSlots];
  Race races[kBatchRows];
  int positions[kBatchRows], tokens[kBatchRows];
  const float* source[kBatchRows];
  const float* prior[kMaxSlots];
  int sequences=0, count=0;
  bool sampled=false, verify=false;

  void Append(int token, int pos, Race race) {
    Require(count<kBatchRows,"too many decode rows");
    tokens[count]=token;
    positions[count]=pos;
    races[count++]=race;
    sampled|=race.temperature>0;
  }
};

// The source pointers are to the previous pass. Read the entire batch
// before the next draft step reuses any of those locations.
__global__ void GatherRows(float* out, const float* const* sources, int width) {
  const int i=blockIdx.x*256+threadIdx.x;
  out[blockIdx.y*width+i]=sources[blockIdx.y][i];
}

inline void DraftInputs(const Pass* plan, const uint16_t* embedding,
                        float* tokens, float* hidden, int count) {
  const dim3 grid(kWidth/256,count);
  EmbedRows<<<grid,256>>>(tokens,embedding,plan->tokens,1);
  GatherRows<<<grid,256>>>(hidden,plan->source,kWidth);
  HIP_OK(hipGetLastError());
}

// Use the same four-row Huffman kernel as the exact oracle. Expanding the
// weights into a dense matrix would change the summation order.
inline void ExactHead(Lossless head, const float* h, float* out, int count) {
  for (int i=0;i<count;i+=kMaxVerify)
    HIP_OK(k::huffman::Project(head,h+i*kWidth,out+i*kVocab,std::min(kMaxVerify,count-i),nullptr));
}

inline void SelectDraft(Scratch* a, const float* logits, int n, const Pass* plan, bool sampled) {
  const dim3 first(kCandidates,n), last(1,n);
  Argmax<false><<<first,256>>>(logits,nullptr,a->maxima,a->winners);
  Argmax<true><<<last,256>>>(a->maxima,a->winners,nullptr,a->target);
  if (sampled) {
    Argmax<false,false,true,true><<<first,256>>>(logits,a->target,a->maxima,a->winners,{},0,plan->races,plan->positions);
    Argmax<true><<<last,256>>>(a->maxima,a->winners,nullptr,a->target);
  }
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::gpu
