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


if __name__ == "__main__":
    unittest.main()
