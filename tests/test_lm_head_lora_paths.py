"""Contract tests ensuring every target lm_head scoring path applies startup --lora delta before the greedy or confidence readout."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _slice(text: str, start: str, end: str) -> str:
    first = text.index(start)
    return text[first:text.index(end, first)]


class LmHeadLoraPathsTest(unittest.TestCase):
    def test_prefill_applies_lm_head_lora_before_argmax(self):
        prefill_inc = (ROOT / "engine/runtime/prefill_engine.inc").read_text()
        body = _slice(prefill_inc, "std::vector<int> Engine::Prefill(", "void Engine::PrefillBlockBatch(")
        head_to_argmax = _slice(body, "RunGroup(pf_head_,", "LaunchHeadArgmax(")
        self.assertIn("lm_head_lora_.dev.Valid()", head_to_argmax)
        self.assertIn("LaunchLmHeadLoraAdd(", head_to_argmax)

    def test_prefill_batch_applies_lm_head_lora_before_argmax(self):
        prefill_inc = (ROOT / "engine/runtime/prefill_engine.inc").read_text()
        body = _slice(prefill_inc, "std::vector<int> Engine::PrefillBatch(", "const Engine::MtpPrefillPlan* Engine::MtpPrefillPlanFor(")
        head_to_argmax = _slice(body, "RunGroup(pf_head_,", "LaunchHeadArgmax(")
        self.assertIn("lm_head_lora_.dev.Valid()", head_to_argmax)
        self.assertIn("LaunchLmHeadLoraAdd(", head_to_argmax)

    def test_head_applies_lm_head_lora_before_argmax(self):
        engine_hip = (ROOT / "engine/engine.hip").read_text()
        body = _slice(engine_hip, "std::vector<int> Head(", "static bool CanUseVerifyWmma(")
        head_to_argmax = _slice(body, "RunGroup(P.head,", "LaunchHeadArgmax(")
        self.assertIn("lm_head_lora_.dev.Valid()", head_to_argmax)
        self.assertIn("LaunchLmHeadLoraAdd(", head_to_argmax)
        self.assertIn("!lm_head_lora_.dev.Valid()", _slice(body, "const bool use_screen", "if (use_screen)"))

    def test_async_head_applies_lm_head_lora_before_argmax(self):
        overlap = (ROOT / "engine/runtime/draft_overlap.h").read_text()
        begin = _slice(overlap, "void Begin(", "void BeginBf16(")
        self.assertIn("(!lora || !lora->Valid())", begin)
        self.assertIn("RunExact(", begin)
        run_exact = _slice(overlap, "void RunExact(", "template <int R> void Gemv(")
        self.assertIn("LaunchLmHeadLoraAdd(", _slice(run_exact, "LinOutKernel<<<", "LaunchHeadArgmax("))
        begin_bf16 = _slice(overlap, "void BeginBf16(", "const float* Stacks()")
        self.assertIn("LaunchLmHeadLoraAdd(", _slice(begin_bf16, "LaunchBf16LinearView(", "LaunchHeadArgmax("))

        engine_hip = (ROOT / "engine/engine.hip").read_text()
        forward_async = _slice(engine_hip, "OverlapScope overlap_guard(overlap_active_);", "ids = overlap_->Finish(")
        self.assertIn("overlap_->BeginBf16(m_.head.bf16, m_.head.huff, x_, H_, R, lora_dev);", forward_async)
        self.assertIn("overlap_->Begin(P.head, x_, H_, R, lora_dev,", forward_async)


if __name__ == "__main__":
    unittest.main()
