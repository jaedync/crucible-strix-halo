// Startup scan: which groups carrying the wide K7/K8 widths cannot fuse.
// The model owns the tensor walk (tests/test_layer_loops.py keeps layer loops
// out of engine/runtime/); Engine::PrefillWideGroupIssue wraps this result
// into the ChoosePrefillRows fallback contract.
#pragma once
#include <string>
#include "model.h"
#include "../../exl3/prefill_items.h"

namespace crucible {

// in_packed/out_packed: PrefillGemmShape::packed for the In/Out plan shapes.
// A group that cannot fuse (unpacked activations, or an output width that is
// not a multiple of 16 * kFusedWaves) cannot carry K7/K8: only the fused
// packed GEMM implements them, and PrefillLinear::Build fails there.
// loop_loaded: PrefillPlansFor builds the shared-expert groups only inside
// the loop window. The groups mirror PrefillPlansFor and MtpPrefillPlanFor
// by the real Lin widths and outputs; bf16 tensors build no GEMM jobs. MTP
// QSA carries its own widths, independent of the trunk's L.qsa.
inline std::string ModelPrefillWideIssue(const Model& m, bool in_packed, bool out_packed, bool loop_loaded) {
  std::string bad;
  auto group=[&](const std::string& name,const int* ks,const int* outs,int n,bool packed){
    if (bad.size()>=200) return;
    bool wide=false;
    for (int i=0;i<n;++i) if (ks[i]>=7) wide=true;
    if (!wide || PrefillGroupFusable(packed,outs,n)) return;
    bad+=" "+name;
  };
  for (int l=0;l<kLayers && bad.size()<200;++l) {
    const auto& L=m.L[l]; const std::string p="L"+std::to_string(l)+".";
    if (L.attn) {
      const int ks[4]={L.qsa.q.K,L.qsa.k.K,L.qsa.v.K,L.qsa.idx.K};
      const int outs[4]={L.qsa.q.O,L.qsa.k.O,L.qsa.v.O,L.qsa.idx.O};
      group(p+"qsa-input",ks,outs,4,in_packed);
    } else {
      const int ks[2]={L.gdn.qkv.K,L.gdn.z.K};
      const int outs[2]={L.gdn.qkv.O,L.gdn.z.O};
      group(p+"gdn-input",ks,outs,2,in_packed);
    }
    const Lin& o=L.attn ? L.qsa.o : L.gdn.out;
    const int ok[1]={o.K}, oo[1]={o.O};
    group(p+"output",ok,oo,1,out_packed);
    if (loop_loaded) {
      const int gk[2]={L.moe.sg.K,L.moe.su.K}, go[2]={L.moe.sg.O,L.moe.su.O};
      group(p+"shared-gate-up",gk,go,2,in_packed);
      const int dk[1]={L.moe.sd.K}, dofs[1]={L.moe.sd.O};
      group(p+"shared-down",dk,dofs,1,out_packed);
    }
  }
  const Lin* fc[2]={&m.mtp.fe,&m.mtp.fh};
  int ks[2]={0,0}, os[2]={0,0}, n=0;
  for (const Lin* l : fc) if (!l->IsBf16()) { ks[n]=l->K; os[n]=l->O; ++n; }
  if (n) group("mtp-fc",ks,os,n,in_packed);
  if (const auto& q=m.mtp.L.qsa; !q.k.IsBf16()) {
    const int qk[3]={q.k.K,q.v.K,q.idx.K}, qo[3]={q.k.O,q.v.O,q.idx.O};
    group("mtp-qsa-input",qk,qo,3,in_packed);
  }
  return bad;
}

}  // namespace crucible
