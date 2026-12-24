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

# Target (relative path, function name, min expected fmaf() calls in body, require fmaf before abl_ys).
TARGETS = (
    ("engine/layers/moe_sg_stage.h", "MoeSgStageCombineBlock", 10, True),
    ("engine/layers/moe_rows.h", "MoeRowsCombineKernel", 2, False),
    ("engine/layers/moe_rows.h", "MoeRowsCombineDynKernel", 2, False),
    ("engine/layers/moe_stage.h", "MoeStageCombine", 5, True),
)

FMAF_CALL = re.compile(r"\b(?:std::)?fmaf\s*\(")
ABL_YS_BRANCH = re.compile(r"\bif\s*\([^)]*\babl_ys\b")
UNFUSED_Y_ACCUM = re.compile(r"\by\s*\[\s*\w+\s*\]\s*\+=")
UNFUSED_H_ACCUM = re.compile(r"\bh\s*\[\s*\w+\s*\]\s*\+=\s*gs\b|\bh\.[xyzw]\s*=\s*hv\b")


def _skip_balanced_parens(source: str, open_idx: int) -> int:
    """Return index immediately after the ')' matching '(' at `open_idx`, or -1."""
    depth = 0
    for idx in range(open_idx, len(source)):
        ch = source[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx + 1
    return -1


def extract_function_body(bare_source: str, func_name: str) -> str:
    """Return the brace-delimited definition body of `func_name`, skipping declarations and calls."""
    pattern = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    n = len(bare_source)
    for match in pattern.finditer(bare_source):
        pos = _skip_balanced_parens(bare_source, match.end() - 1)
        if pos < 0:
            raise AssertionError(f"unbalanced parameter list in {func_name}")
        # Advance past whitespace and optional post-parameter qualifiers (const, noexcept, -> T) to '{' or ';'.
        brace = -1
        while pos < n:
            ch = bare_source[pos]
            if ch.isspace():
                pos += 1
            elif ch == ";":
                break  # forward declaration or call statement
            elif ch == "{":
                brace = pos
                break
            elif ch == "(":
                pos = _skip_balanced_parens(bare_source, pos)
                if pos < 0:
                    break
            elif ch in "),=?&|+-*/.":
                break  # call inside another expression (e.g. `if (Foo(x)) {`)
            else:
                pos += 1
        if brace < 0:
            continue
        depth = 0
        for idx in range(brace, n):
            ch = bare_source[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return bare_source[brace : idx + 1]
        raise AssertionError(f"unbalanced braces in {func_name}")
    raise AssertionError(f"function definition for {func_name} not found")


def check_combine_body(
    func_name: str, body: str, min_fmaf: int, *, require_fmaf_before_abl_ys: bool = False
) -> list[str]:
    """Return a list of contract violations for one combine function body."""
    errors = []
    fmaf_matches = list(FMAF_CALL.finditer(body))
    if len(fmaf_matches) < min_fmaf:
        errors.append(f"{func_name}: expected >= {min_fmaf} explicit fmaf() calls, found {len(fmaf_matches)}")
    if UNFUSED_Y_ACCUM.search(body):
        errors.append(f"{func_name}: found unfused y[i] += accumulation (must use fmaf)")
    if UNFUSED_H_ACCUM.search(body):
        errors.append(f"{func_name}: found unfused residual h += gs * y update (must use fmaf)")
    if require_fmaf_before_abl_ys:
        abl_matches = list(ABL_YS_BRANCH.finditer(body))
        if not abl_matches:
            errors.append(f"{func_name}: expected abl_ys branch in combine body")
        else:
            # Verify every abl_ys branch (including each if constexpr branch such as !DynK and DynK)
            # has an explicit fmaf() call after the prior branch boundary and strictly before abl_ys.
            else_starts = [m.end() for m in re.finditer(r"\belse\b\s*\{", body)]
            prev_abl_end = 0
            for idx, abl_match in enumerate(abl_matches):
                branch_floor = max([prev_abl_end] + [pos for pos in else_starts if pos < abl_match.start()])
                has_prior_fmaf = any(branch_floor <= m.start() < abl_match.start() for m in fmaf_matches)
                if not has_prior_fmaf:
                    errors.append(
                        f"{func_name}: explicit fmaf() must precede abl_ys branch #{idx + 1} "
                        "so LLVM cannot hoist multiply across CFG"
                    )
                prev_abl_end = abl_match.end()
    return errors


class TestMoeCombineFma(unittest.TestCase):
    def test_decode_moe_combine_paths_enforce_fmaf(self):
        all_errors = []
        for rel_path, func_name, min_fmaf, require_order in TARGETS:
            text = (ROOT / rel_path).read_text()
            _, bare = blank_lexemes(text)
            body = extract_function_body(bare, func_name)
            all_errors.extend(
                check_combine_body(
                    f"{rel_path}:{func_name}",
                    body,
                    min_fmaf,
                    require_fmaf_before_abl_ys=require_order,
                )
            )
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
            "if (k == kTopK && a.abl_ys) { *p = sv; } "
            "h.x = fmaf(gs[s], y[0], hv[s][0]); }"
        )
        self.assertEqual(check_combine_body("SyntheticGood", good, 2, require_fmaf_before_abl_ys=True), [])

        bad_order = (
            "{ if (k == kTopK && a.abl_ys) { *p = sv; } "
            "for (int i = 0; i < 4; ++i) y[i] = fmaf(wk[q], v[i], y[i]); "
            "h.x = fmaf(gs[s], y[0], hv[s][0]); }"
        )
        errs_order = check_combine_body("SyntheticOrder", bad_order, 2, require_fmaf_before_abl_ys=True)
        self.assertTrue(any("abl_ys" in e for e in errs_order), errs_order)

        bad_second_branch = (
            "{ if constexpr (!DynK) { y[0] = fmaf(wk, v[0], y[0]); if (k == kTopK && a.abl_ys) {} } "
            "else { if (k == top_k && a.abl_ys) {} y[0] = fmaf(wk, v[0], y[0]); } }"
        )
        errs_second = check_combine_body(
            "SyntheticSecondBranch", bad_second_branch, 2, require_fmaf_before_abl_ys=True
        )
        self.assertTrue(any("branch #2" in e for e in errs_second), errs_second)

    def test_extract_function_body_skips_forward_declarations(self):
        src = (
            "void Foo(int a, float (*cb)(int));\n"
            "void Other() { int x = 1; }\n"
            "void Foo(int a, float (*cb)(int)) noexcept { y[0] = fmaf(a, 1.f, y[0]); }\n"
        )
        body = extract_function_body(src, "Foo")
        self.assertIn("fmaf", body)
        self.assertNotIn("int x = 1", body)


if __name__ == "__main__":
    unittest.main()
