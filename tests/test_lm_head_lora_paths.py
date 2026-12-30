"""Contract tests ensuring unified PEFT LoRA paths cover lm_head, internal trunk targets, DFlash2, teardown, and device guards."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _slice(text: str, start: str, end: str) -> str:
    first = text.index(start)
    return text[first:text.index(end, first)]


class PeftLoraPathsTest(unittest.TestCase):
    def test_prefill_applies_lm_head_lora_before_argmax(self):
        prefill_inc = (ROOT / "engine/runtime/prefill_engine.inc").read_text()
        body = _slice(prefill_inc, "std::vector<int> Engine::Prefill(", "void Engine::PleBatch(")
        head_to_argmax = _slice(body, "RunGroup(pf_head_,", "LaunchHeadArgmax(")
        self.assertIn("PeftLoraTarget::kLmHead", head_to_argmax)
        self.assertIn("LaunchPeftLoraAddF32(", head_to_argmax)

    def test_prefill_batch_applies_lm_head_lora_before_argmax(self):
        prefill_inc = (ROOT / "engine/runtime/prefill_engine.inc").read_text()
        body = _slice(prefill_inc, "std::vector<int> Engine::PrefillBatch(", "const Engine::MtpPrefillPlan* Engine::MtpPrefillPlanFor(")
        head_to_argmax = _slice(body, "RunGroup(pf_head_,", "LaunchHeadArgmax(")
        self.assertIn("PeftLoraTarget::kLmHead", head_to_argmax)
        self.assertIn("LaunchPeftLoraAddF32(", head_to_argmax)

    def test_head_applies_lm_head_lora_before_argmax_and_preserves_head_screen_for_trunk_only(self):
        engine_hip = (ROOT / "engine/engine.hip").read_text()
        body = _slice(engine_hip, "std::vector<int> Head(", "static bool CanUseVerifyWmma(")
        head_to_argmax = _slice(body, "RunGroup(P.head,", "LaunchHeadArgmax(")
        self.assertIn("LaunchPeftLoraAddF32(", head_to_argmax)
        self.assertIn("PeftLoraTarget::kLmHead", _slice(body, "std::vector<int> Head(", "if (use_screen)"))
        self.assertIn("!lm_lora", _slice(body, "const bool use_screen", "if (use_screen)"))

    def test_async_head_applies_lm_head_lora_before_argmax(self):
        overlap = (ROOT / "engine/runtime/draft_overlap.h").read_text()
        self.assertIn("const crucible::PeftLoraDev* lora", overlap)
        begin = _slice(overlap, "void Begin(", "void BeginBf16(")
        self.assertIn("(!lora || !lora->Valid())", begin)
        self.assertIn("RunExact(", begin)
        run_exact = _slice(overlap, "void RunExact(", "template <int R> void Gemv(")
        self.assertIn("LaunchPeftLoraAddF32(", _slice(run_exact, "LinOutKernel<<<", "LaunchHeadArgmax("))
        begin_bf16 = _slice(overlap, "void BeginBf16(", "const float* Stacks()")
        self.assertIn("LaunchPeftLoraAddF32(", _slice(begin_bf16, "LaunchBf16LinearView(", "LaunchHeadArgmax("))

        engine_hip = (ROOT / "engine/engine.hip").read_text()
        forward_async = _slice(engine_hip, "OverlapScope overlap_guard(overlap_active_);", "ids = overlap_->Finish(")
        self.assertIn("const crucible::PeftLoraDev* const lora_dev = peft_lora_.Find(-1, crucible::PeftLoraTarget::kLmHead);", forward_async)
        self.assertIn("overlap_->BeginBf16(m_.head.bf16, m_.head.huff, x_, H_, R, lora_dev);", forward_async)
        self.assertIn("overlap_->Begin(P.head, x_, H_, R, lora_dev,", forward_async)

    def test_persistent_gdn_gate_respects_peft_lora_gdn_layer(self):
        engine_hip = (ROOT / "engine/engine.hip").read_text()
        block = _slice(engine_hip, "void Block(int li,", "void MtpScoreLastRow(")
        gate = _slice(block, "if (li < kLayers && !L.attn", "PersistentGdnSide(")
        self.assertIn("!peft_lora_.HasGdnLayer(li)", gate)

    def test_prefill_block_and_batch_wire_internal_peft_targets(self):
        prefill_inc = (ROOT / "engine/runtime/prefill_engine.inc").read_text()
        pf_block = _slice(prefill_inc, "void Engine::PrefillBlock(", "void Engine::PrefillMoeHalf(")
        self.assertIn("PeftLoraTarget::kGdnQkv", pf_block)
        self.assertIn("PeftApplyPrefillAttnIn(", pf_block)
        self.assertIn("PeftApplyPrefillAttnOut(", pf_block)
        self.assertIn("PeftApplyPrefillGdnAb(", pf_block)

        pf_batch = _slice(prefill_inc, "void Engine::PrefillBlockBatch(", "std::vector<int> Engine::PrefillBatch(")
        self.assertIn("PeftApplyPrefillAttnIn(", pf_batch)
        self.assertIn("PeftApplyPrefillAttnOut(", pf_batch)
        self.assertIn("PeftApplyPrefillGdnAb(", pf_batch)

        pf_moe = _slice(prefill_inc, "void Engine::PrefillMoeHalf(", "void Engine::BeginPrefillJoin(")
        self.assertIn("PeftLoraTarget::kMoeGate", pf_moe)
        self.assertIn("PeftApplySharedDownFastPrefill(", pf_moe)
        self.assertIn("RunSharedExpertFallbackPrefill(", pf_moe)

    def test_raii_teardown_syncs_and_frees_peft_lora(self):
        spec_fwd = (ROOT / "engine/runtime/batch_spec_forward.h").read_text()
        rel = _slice(spec_fwd, "void ReleaseOwnedResources() noexcept", "#ifndef BATCH_SPEC_CLEANUP_ONLY_TEST")
        self.assertIn("HasPeftGpuResources()", rel)
        self.assertLess(rel.index("HasPeftGpuResources()"), rel.index("hipDeviceSynchronize()"))
        self.assertLess(rel.index("hipDeviceSynchronize()"), rel.index("peft_lora_.Free()"))

    def test_peft_lora_device_fail_closed_guards(self):
        dev = (ROOT / "engine/layers/peft_lora_device.h").read_text()
        load_fn = _slice(dev, "void Load(const PeftLoraHost& host,", "const PeftLoraDev* Find(")
        self.assertIn("rotated_trunk_a->size() != host.trunk.size()", load_fn)
        proj_b = _slice(dev, "void LaunchPeftLoraProjBAdd(", "// Two-stage convenience wrappers")
        self.assertIn("epilogue == PeftLoraEpilogue::kAddF32 && w_gate != nullptr", proj_b)

    def test_shared_down_fast_decode_uses_host_capacity_and_device_topk_offsets(self):
        batch_fwd = (ROOT / "engine/runtime/batch_forward.h").read_text()
        fn = _slice(batch_fwd, "void PeftApplySharedDownFastDecode(", "void PeftApplySharedDownFastPrefill(")
        self.assertIn("MoeSharedDeviceJobOffset(R, moe_top_k_)", fn)
        self.assertIn("MoeSharedHostJobOffset(R, moe_capacity_)", fn)
        self.assertIn("PeftMaterializeSharedXhKernel<<<", fn)
        self.assertIn("dev_first_u", _slice(fn, "PeftMaterializeSharedXhKernel<<<", ");"))
        self.assertIn("G.dn.jobs[static_cast<size_t>(host_first_u + c)].xh", fn)

    def test_shared_fallback_plans_reload_without_uaf_or_owned_leak(self):
        batch_fwd = (ROOT / "engine/runtime/batch_forward.h").read_text()
        build_fn = _slice(batch_fwd, "void BuildSharedFallbackGroups(", "void PeftAddF32If(")
        self.assertIn("/*tracked=*/false", build_fn)
        load_fn = _slice(batch_fwd, "void LoadPeftLora(const crucible::PeftLoraHost& host)", "void LoadPeftLora(const std::string& dir)")
        self.assertIn("ClearPeftSharedFallbackPlans()", load_fn)
        self.assertLess(load_fn.index("ClearPeftSharedFallbackPlans()"), load_fn.index("FreePeftScratch()"))
        self.assertIn("if (had_exl3_sh_fallback) FreePrefillPlans(false);", load_fn)
        self.assertIn("if (!loop_loaded_ || plan->L[li].sh_gu.jobs.empty())", load_fn)
        spec_fwd = (ROOT / "engine/runtime/batch_spec_forward.h").read_text()
        rel = _slice(spec_fwd, "void ReleaseOwnedResources() noexcept", "#ifndef BATCH_SPEC_CLEANUP_ONLY_TEST")
        self.assertIn("ReleaseSharedFallbackPlans()", rel)
        self.assertLess(rel.index("hipDeviceSynchronize()"), rel.index("ReleaseSharedFallbackPlans()"))
        engine_hip = (ROOT / "engine/engine.hip").read_text()
        plans_dtor = _slice(engine_hip, "~Plans()", "RowPolicy policy;")
        self.assertIn("FreeGroupBuffers(layer.sh_gu)", plans_dtor)
        self.assertIn("FreeGroupBuffers(layer.sh_dn)", plans_dtor)

    def test_load_peft_lora_validates_geometry_and_gdn_ab_delta_has_no_const_cast(self):
        batch_fwd = (ROOT / "engine/runtime/batch_forward.h").read_text()
        load_fn = _slice(batch_fwd, "void LoadPeftLora(const crucible::PeftLoraHost& host)", "void LoadPeftLora(const std::string& dir)")
        self.assertIn("PeftLoraGeometry::FromCompileTarget()", load_fn)
        self.assertIn("host.geom == expected", load_fn)
        self.assertNotIn("const_cast<float*>(gdn_ab_delta_)", batch_fwd)
        self.assertIn("float* gdn_ab_delta_ = nullptr;", batch_fwd)
        self.assertNotIn("const float* gdn_ab_delta_", batch_fwd)

    def test_peft_lora_gpu_storage_uses_single_aligned_arena_and_prefill_fuses_proj_b(self):
        dev = (ROOT / "engine/layers/peft_lora_device.h").read_text()
        self.assertIn("inline constexpr size_t kPeftLoraArenaAlign = 64;", dev)
        storage_load = _slice(dev, "void Load(const PeftLoraHost& host,", "const PeftLoraDev* Find(")
        self.assertEqual(storage_load.count("ops_.alloc("), 1)
        self.assertIn("AlignUpArena(", storage_load)

        prefill_inc = (ROOT / "engine/runtime/prefill_engine.inc").read_text()
        pf_block = _slice(prefill_inc, "void Engine::PrefillBlock(", "void Engine::PrefillMoeHalf(")
        self.assertIn("PeftPrefillAttnOutFusedDev(", pf_block)
        self.assertIn("PeftRunPrefillAttnOutFused(", pf_block)
        pf_moe = _slice(prefill_inc, "void Engine::PrefillMoeHalf(", "void Engine::BeginPrefillJoin(")
        self.assertIn("PeftPrefillShDownFusedDev(", pf_moe)
        self.assertIn("LaunchPrefillMoeCombineLoraStep(", pf_moe)

        batch_fwd = (ROOT / "engine/runtime/batch_forward.h").read_text()
        attn_gate = _slice(batch_fwd, "PeftPrefillAttnOutFusedDev(", "PeftLaunchPrefillAttnOutProjA(")
        self.assertIn("NumericsExact()", attn_gate)
        moe_gate = _slice(batch_fwd, "PeftPrefillShDownFusedDev(", "LaunchPrefillMoeCombineLoraStep(")
        self.assertIn("NumericsExact()", moe_gate)

    def test_peft_lora_wmma_overflow_exact_hilo_tail_and_bench_guards(self):
        # H1: kAMode == 0 stays on PeftLoraProjATiledKernel; kAMode == 1 WMMA checks |A| <= 65280.f at load time.
        dev = (ROOT / "engine/layers/peft_lora_device.h").read_text()
        self.assertIn("bool a_bf16_wmma_safe = false;", dev)
        self.assertIn("65280.f", _slice(dev, "Bf16FitsF16Wmma(", "PackAF32ToHiLo("))
        wmma = _slice(dev, "PeftLoraProjAWmmaKernel(", "PeftLoraProjATiledKernel(")
        self.assertIn("static_assert(kAMode == 1 || kAMode == 2", wmma)
        # L1: k_blocks == 1 tail loop must not read uninitialized x1/a1 registers.
        tail = _slice(wmma, "for (; kb < k_blocks; ++kb)", "acc_hi += hi_c;")
        self.assertIn("if (has_next) {", tail)
        dispatch_a = _slice(dev, "DispatchProjA(", "DispatchProjBEpilogue(")
        self.assertIn("kM == 2 || kM == 1", dispatch_a)
        self.assertIn("lora.a_bf16_wmma_safe", dispatch_a)

        # H2: NumericsExact() disables a_hilo packing in PeftLoraGpuStorage::Load.
        self.assertIn("bool allow_hilo_pack = true", _slice(dev, "void Upload(", "class PeftLoraGpuStorage"))
        self.assertIn("bool allow_hilo_pack = true", _slice(dev, "void Load(const PeftLoraHost& host,", "const PeftLoraDev* Find("))
        batch_fwd = (ROOT / "engine/runtime/batch_forward.h").read_text()
        load_fn = _slice(batch_fwd, "void LoadPeftLora(const crucible::PeftLoraHost& host)", "void LoadPeftLora(const std::string& dir)")
        self.assertIn("!NumericsExact()", _slice(load_fn, "peft_lora_.Load(", ");"))

        # M1: bench/prefill_dense_gemm.hip passes the updated HalfGemmOutBody template/runtime parameters.
        bench = (ROOT / "bench/prefill_dense_gemm.hip").read_text()
        self.assertIn("HalfGemmOutBody<DG, EP, PP, false, 0>(lin, jobs, items, n, nullptr, nullptr, 0, epi...);", bench)


if __name__ == "__main__":
    unittest.main()
