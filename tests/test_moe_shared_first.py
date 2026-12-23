import hashlib
import pathlib
import subprocess
import tempfile
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[1]


class SharedFirstTests(unittest.TestCase):
    def test_rotation_keeps_all_fields_and_old_input(self):
        source=r'''
#include "engine/layers/moe_shared_first.h"
#include <cassert>
struct Item {int job,s,b0,nb;bool operator==(const Item&)const=default;};
int main() {
  for(int jobs:{2,22,82,162,324})for(int shared:{1,2}) {
    std::vector<Item> original;
    for(int job=0;job<jobs;++job)for(int b=0;b<40;b+=16)
      original.push_back({job,1,b,std::min(16,40-b)});
    const auto before=original;
    const int first=jobs-shared;
    const auto result=crucible::MoeSharedFirstItems(original,first);
    std::vector<Item> expected;
    for(const auto& item:original)if(item.job>=first)expected.push_back(item);
    for(const auto& item:original)if(item.job<first)expected.push_back(item);
    assert(result==expected);assert(original==before);
    assert(crucible::MoeSharedFirstItems(original,-1)==original);
    assert(crucible::MoeSharedFirstItems(original,jobs)==original);
    assert(crucible::MoeSharedFirstItems(original,0)==original);
  }
}
'''
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d);(p/"test.cc").write_text(source)
            result=subprocess.run(["g++","-std=c++20","-O2","-I",str(ROOT),str(p/"test.cc"),"-o",str(p/"test")],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            subprocess.run([str(p/"test")],check=True)

    def test_device_header_matches_pinned_abliterate(self):
        # A moving remote ref cannot identify the device code used by this packet.
        # Repinned on purpose for the StoreY switch; the stock
        # instantiation passed tools/gates.py against crucible-t8 (gates-stock-c8).
        # Repinned on purpose by the decode-kernel work (input slots, chunked staging,
        # packed passes, padded last shared chunk); its gates run against
        # crucible-t12. Repinned on purpose by dead-kern104: the bench-only
        # kernels and their helpers moved to bench/kernels/moe_rows.h; every
        # remaining kernel keeps its ISA. Repinned on purpose
        # by packs: MoeFusedKernelWide (KS 7/8) and TileDwords; isa_same against train 23
        # shows every MoeFusedKernel unchanged. Repinned on purpose by packs
        # (KS 6 in MoeFusedKernelWide for 2.18 and 2.68).
        # Repinned on purpose for v0.41.0 modular TU guards (#ifdef MODULAR_BUILD declarations only; default
        # non-modular Make build preprocesses and compiles identical MoE kernel ISA).
        # Repinned on purpose by Qwen4 geometry generalization (constexpr kMidBlocks = kMoeInter / 128 and
        # kCombBlocks = kHidden / 128; Flash-Next compiles identical constants 5 and 20 with identical MoE ISA).
        # Repinned on purpose by Wht128Dpp in MoeRowsInSlots/MoeFused/MoeRowsCombine (bit-exact wave-uniform
        # DPP Hadamard replacing LDS ds_bpermute; verified 128/128 exact tokens and -0.045 ms/fwd on Qwen4 EXL3).
        # Repinned on purpose by v0.44.9 Qwen4 expert-ordered route compaction (MoeExpertOrder in moe_rows.h;
        # 1,155/1,155 zero-spill ROCm 10.2 kernels, 100% CRUCIBLE_EXACT=1 raw token-ID parity across 16 streams,
        # +3.73% C12 and +4.34% C16 on Qwen4 4.08 HQ; Flash-Next MoE kernels unchanged).
        # Repinned on purpose by Flash-Next expert-ordered route compaction (MoeExpertOrder generalized to
        # kExperts with 512-int occ in moe_rows.h; 974/974 zero-spill ROCm 10.2 kernels, 11/11 CRUCIBLE_EXACT=1
        # SHA-256 parity across 16K/C1/C8, packed_moe_map_gpu_test PASS; Qwen4 MoE kernels unchanged).
        # Repinned on purpose by v0.44.24 runtime MoE top_k override (MoeRowsUniqueDynKernel, MoeRowsInSlotsDynKernel,
        # MoeRowsCombineDynKernel added for CRUCIBLE_MOE_TOP_K != kTopK; all native kTopK kernels unchanged, 0-ULP
        # default invariance verified, 0 scratch/VGPR/SGPR spills across Qwen4 and Flash-Next plugins).
        # Repinned on purpose by v0.44.25 EXL3 format unlocks (MoeFusedKernelWide adds trailing KRDN=KR and KS in 4..8,
        # MoeAnyBody/MoeAnyBodyChunked guard KS!=KR for K4+K4 MTP0, kWideMoeGroupASize balances Group A/B; ROCm 10.2
        # isa_diff verifies 26/26 narrow and 46/46 existing wide R1-2 kernels ISA- and resource-identical on both Qwen4
        # and Flash-Next, with 0 scratch/VGPR/SGPR spills across 1,353 Qwen4 and 1,121 Flash-Next kernels).
        # Repinned on purpose by v0.46.0 gfx1151 cache-hint refinement (MoeGemvCols and MoeGemvColsChunked route
        # raw_buffer_load_b32 through DecodeStreamCacheHint(CACHE) so streaming decode loads use aux=6 SLC/DLC bypass;
        # verified 0-ULP on live gfx1151 silicon and 0 scratch/VGPR/SGPR spills across 1,615 Qwen4 Bookworm ROCm 10.2 kernels).
        # Repinned on purpose by Issue #356 (explicit IEEE-754 fmaf() in MoeRowsCombineKernel and MoeRowsCombineDynKernel;
        # ROCm 10.2 tools/isa_diff.py against trunk ee73cf3 confirms MoeRowsCombineKernel<false/true>, all 16/16
        # MoeFusedKernel K4 instances, and all 72/72 MoeFusedKernelWide R1-2 instances are SAME ISA on both Qwen4 and
        # Flash-Next, with only MoeRowsCombineDynKernel<false/true> and MoeStageKernel<1,3/4> text changing and 0 spills).
        expected="650206739e4c87b2ab95f59b2908af582f8e26b6fa6234dda4828d462ff513d7"
        # A LIVE contract, not the bytes of one commit: this pin must change only with an ISA review. It stays a working-tree
        # check on purpose.
        self.assertEqual(hashlib.sha256((ROOT/"engine/layers/moe_rows.h").read_bytes()).hexdigest(),expected,
            "engine/layers/moe_rows.h changed. This pin guards the MoE device code. To accept the change: compare the ISA "
            "against trunk (tools/isa_diff.py), record the result, add a 'Repinned on purpose by ...' "
            "line above, then set expected to the new sha256.")


if __name__=="__main__":unittest.main()
