"""Static regression guard for explicit IEEE-754 fmaf() in decode MoE combine paths.

On AMDGPU gfx1151, a CFG edge inside an unrolled combine loop (such as the optional
ablation capture branch in MoeSgStageCombineBlock) can cause LLVM to hoist a multiply
above the branch and emit unfused v_mul_f32 + v_add_f32 instead of single-rounding
v_fmac_f32/v_fma_f32, creating a 1-ULP rounding divergence against MoeRowsCombineKernel
(Issue #356).

All decode EXL3 MoE combine paths must therefore use explicit fmaf() for both weighted
slot accumulation and residual stream updates, with zero unfused `y[i] += ... * ...`
or `h += gs * y` expressions.
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_model_geometry import blank_lexemes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Target (relative path, function name, min expected fmaf() calls in body).
TARGETS = (
    ("engine/layers/moe_sg_stage.h", "MoeSgStageCombineBlock", 5),
    ("engine/layers/moe_rows.h", "MoeRowsCombineKernel", 2),
    ("engine/layers/moe_rows.h", "MoeRowsCombineDynKernel", 2),
    ("engine/layers/moe_stage.h", "MoeStageCombine", 5),
)

FMAF_CALL = re.compile(r"\b(?:std::)?fmaf\s*\(")
UNFUSED_Y_ACCUM = re.compile(r"\by\s*\[\s*\w+\s*\]\s*\+=")
UNFUSED_H_ACCUM = re.compile(r"\bh\s*\[\s*\w+\s*\]\s*\+=\s*gs\b|\bh\.[xyzw]\s*=\s*hv\b")


def extract_function_body(bare_source: str, func_name: str) -> str:
    """Return the brace-delimited body of `func_name` from comment/string-stripped source."""
    match = re.search(rf"\b{re.escape(func_name)}\s*\(", bare_source)
    if not match:
        raise AssertionError(f"function {func_name} not found")
    brace = bare_source.find("{", match.end())
    if brace < 0:
        raise AssertionError(f"opening brace for {func_name} not found")
    depth = 0
    for idx in range(brace, len(bare_source)):
        ch = bare_source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return bare_source[brace : idx + 1]
    raise AssertionError(f"unbalanced braces in {func_name}")


def check_combine_body(func_name: str, body: str, min_fmaf: int) -> list[str]:
    """Return a list of contract violations for one combine function body."""
    errors = []
    fmaf_count = len(FMAF_CALL.findall(body))
    if fmaf_count < min_fmaf:
        errors.append(f"{func_name}: expected >= {min_fmaf} explicit fmaf() calls, found {fmaf_count}")
    if UNFUSED_Y_ACCUM.search(body):
        errors.append(f"{func_name}: found unfused y[i] += accumulation (must use fmaf)")
    if UNFUSED_H_ACCUM.search(body):
        errors.append(f"{func_name}: found unfused residual h += gs * y update (must use fmaf)")
    return errors


class TestMoeCombineFma(unittest.TestCase):
    def test_decode_moe_combine_paths_enforce_fmaf(self):
        all_errors = []
        for rel_path, func_name, min_fmaf in TARGETS:
            text = (ROOT / rel_path).read_text()
            _, bare = blank_lexemes(text)
            body = extract_function_body(bare, func_name)
            all_errors.extend(check_combine_body(f"{rel_path}:{func_name}", body, min_fmaf))
        self.assertEqual(all_errors, [], "\n".join(all_errors))

    def test_checker_rejects_unfused_accumulation_and_residual(self):
        bad_y = "{ for (int i = 0; i < 4; ++i) y[i] += wk[q] * v[i]; }"
        errs_y = check_combine_body("SyntheticY", bad_y, 1)
        self.assertTrue(any("unfused y[i] +=" in e for e in errs_y), errs_y)

        bad_h = "{ h.x = hv[s][0] + gs[s] * y[0]; h[i] += gs * y[i]; }"
        errs_h = check_combine_body("SyntheticH", bad_h, 1)
        self.assertTrue(any("unfused residual" in e for e in errs_h), errs_h)

        good = (
            "{ for (int i = 0; i < 4; ++i) y[i] = fmaf(wk[q], v[i], y[i]); "
            "h.x = fmaf(gs[s], y[0], hv[s][0]); }"
        )
        self.assertEqual(check_combine_body("SyntheticGood", good, 2), [])


if __name__ == "__main__":
    unittest.main()
