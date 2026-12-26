#pragma once

namespace crucible::nemochonk::gpu {
struct AttentionMap {
  CacheRow rows[kBatchRows];
  int count=0, context=0;
  void Add(const Cache& cache, int pos) {
    Require(count<kBatchRows && pos>=0 && pos<kNemoContext,"invalid attention row");
    rows[count++]=cache.Row(pos);
    context=std::max(context,pos+1);
  }
};
struct AttentionView {
  const CacheRow* rows;
  int context;
  __device__ int visible(int r) const { return rows[r].pos+1; }
};

// Write every KV and index key before any query can use it. Each block
// owns one absolute position, including the provisional verification tail.
template<bool Draft>
__device__ __forceinline__ void PackRow(CacheRow row, const float* key, const float* value,
                                       const float* iq, const float* index, const float* iw,
                                       k::DsaIndexQuery* queries) {
  const int r=blockIdx.x, t=threadIdx.x, wave=t/32;
  using k::dsa_detail::pack_group;
  const int sp = row.pos + (Draft && row.page_ids ? 1 : 0);
  const int lp = sp >> 6, sl = sp & 63;
  const int phys_page = row.page_ids ? row.page_ids[lp] : lp;
  if (wave<4) {
    if constexpr (Draft) {
      auto& dest = *k::dsa_detail::resolve_seg_row(
          static_cast<k::DsaDraftRow*>(row.kv), row.page_ids ? row.kv_segs : nullptr, phys_page, sl);
      for (int i=t;i<256;i+=128) {
        dest.kv[0][i]=k::format::Bfloat(key[r*256+i]);
        dest.kv[1][i]=k::format::Bfloat(value[r*256+i]);
      }
    } else {
      auto& dest = *k::dsa_detail::resolve_seg_row(
          static_cast<k::DsaKvRow*>(row.kv), row.page_ids ? row.kv_segs : nullptr, phys_page, sl);
      const int offset=(wave&1)*128;
      float scale=pack_group((wave<2 ? key : value)+r*256+offset,(wave<2 ? dest.k : dest.v)+offset);
      if (!(t&31)) dest.scale[wave]=scale;
    }
  } else if (wave==4) {
    auto& page = *k::dsa_detail::resolve_seg_page(row.pages, row.page_ids ? row.idx_segs : nullptr, phys_page);
    float scale=pack_group(index,page.k[sl]);
    if (!(t&31)) page.scale[sl]=scale;
  } else {
    const int h=wave-5;
    float scale=pack_group(iq+(r*4+h)*128,queries[r].q[h]);
    if (!(t&31)) queries[r].weight[h]=(iw[r*4+h]*scale)*0.04419417382415922f;
  }
}

template<bool Draft>
__global__ void PackRows(const CacheRow* rows, const float* key, const float* value,
                         const float* iq, const float* ik, const float* iw, k::DsaIndexQuery* queries) {
  PackRow<Draft>(rows[blockIdx.x],key,value,iq,ik+blockIdx.x*128,iw,queries);
}

inline void AttendBatch(const AttentionMap& map, AttentionScratch* a, const float* q,
                        const float* key, const float* value, const float* iq, const float* ik,
                        const float* iw, float* out, bool draft, const CacheRow* rows=nullptr, bool exact=false) {
  using namespace k::dsa_detail;
  if (!rows) {
    Buffer::Upload(a->batch,map.rows,map.count*sizeof(CacheRow));
    rows=a->batch;
  }
  const bool sparse=map.context>k::kDsaTopK;
  auto launch=[&]<class Row>() {
    constexpr bool kDraft = std::is_same_v<Row, k::DsaDraftRow>;
    PackRows<kDraft><<<map.count,sparse ? 288 : 160>>>(
        rows,key,value,iq,ik,iw,a->queries);
    HIP_OK(hipGetLastError());
    const int count=std::min(map.context,k::kDsaTopK);
    const int limit=AttentionScratch::kScoreCount/map.context;
    // Omit only empty splits. The order within a nonempty split and the
    // lane of every term in the final sum stay identical to scalar decode.
    const int splits=std::min(AttentionScratch::kSplits,(count+7)/8);
    auto* partials=reinterpret_cast<Partial*>(a->partials);
    for (int i=0;i<map.count;i+=limit) {
      const int n=std::min(limit,map.count-i);
      AttentionView view{rows+i,map.context};
      if (sparse) {
        if constexpr (!kDraft) {
          if (!exact) {
            HIP_OK((k::dsa_decode_fast::LaunchFastIndexScoresF16Batch<AttentionView, false>(
                a->queries+i,a->scores,view,n,nullptr)));
          } else {
            index_scores<6, AttentionView, kDraft><<<dim3((map.context+63)/64,n),128>>>(a->queries+i,nullptr,a->scores,view);
          }
        } else {
          index_scores<6, AttentionView, kDraft><<<dim3((map.context+63)/64,n),128>>>(a->queries+i,nullptr,a->scores,view);
        }
        HIP_OK(k::launch_dsa_select_fast(a->scores,a->ids,view,n,count,a->retained,sizeof(a->retained),nullptr));
      }
      if constexpr (!kDraft) {
        if (!exact) {
          HIP_OK(k::dsa_decode_fast::LaunchFastMqaDecode<AttentionView>(
              q+i*4096,nullptr,sparse ? a->ids : nullptr,out+i*4096,view,n,count,a->partials,sizeof(a->partials),nullptr));
          continue;
        }
      }
      mqa<Row,false><<<dim3(splits,n),512>>>(q+i*4096,nullptr,sparse ? a->ids : nullptr,
          out+i*4096,nullptr,view,count,splits,partials);
      if (splits>1) merge<><<<n*16,256>>>(partials,out+i*4096,nullptr,splits);
      HIP_OK(hipGetLastError());
    }
  };
  if (draft) launch.template operator()<k::DsaDraftRow>();
  else launch.template operator()<k::DsaKvRow>();
}
}  // namespace crucible::nemochonk::gpu
