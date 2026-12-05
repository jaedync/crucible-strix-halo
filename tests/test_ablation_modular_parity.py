"""The modular (release) Qwen4 build runs the same extended ablation as the single-TU build.

CMake passes -DMODULAR_BUILD=1 to every TU, and the shipped crucible-qwen4 is that build. Before v0.42.6's rebase
of Track A the extended write was compiled only without MODULAR_BUILD, so every Qwen4 sidecar exited 2 on the
release binary. These checks read the source:
- the define of QWEN4_ABLATE_EXT_WRITE does not depend on MODULAR_BUILD;
- in every #ifdef MODULAR_BUILD / #else pair of the engine that touches the ablation, both branches make the same
  ablation calls in the same order (a launcher name and its kernel count as one call);
- the CMake Qwen4 build links the TU that defines the extended kernels.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_FILES = ("engine/engine.hip", "engine/runtime/prefill_engine.inc")
# An ablation call: a launcher name and its kernel name count as one call.
CALL = re.compile(r"\b (?: Launch )? ( AblateWrite \w* | MoeRowsSharedY | PrefillMoeSharedY ) (?: Kernel )? \b",
                  re.VERBOSE)
DIRECTIVES = ("if", "ifdef", "ifndef", "elif", "else", "endif")
DIRECTIVE = re.compile(r"^ \s* \# \s* (" + "|".join(DIRECTIVES) + r") \b (.*) $", re.VERBOSE)


def modular_pairs(text):
    """(line, modular branch, other branch) of each '#ifdef MODULAR_BUILD' or '#ifndef MODULAR_BUILD' with an #else."""
    stack, out = [], []
    for n, line in enumerate(text.splitlines(), 1):
        m = DIRECTIVE.match(line)
        if m:
            kind, rest = m.group(1), m.group(2).strip()
            if kind in ("if", "ifdef", "ifndef"):
                mod = kind in ("ifdef", "ifndef") and rest == "MODULAR_BUILD"
                stack.append({"line": n, "mod": mod, "neg": kind == "ifndef", "branches": [[]]})
            elif kind in ("elif", "else"):
                stack[-1]["branches"].append([])
            else:
                block = stack.pop()
                if block["mod"] and len(block["branches"]) == 2:
                    first, second = ("\n".join(b) for b in block["branches"])
                    out.append((block["line"],) + ((second, first) if block["neg"] else (first, second)))
                if stack:
                    stack[-1]["branches"][-1].append(line)
            continue
        for block in stack:
            block["branches"][-1].append(line)
    return out


def calls(text):
    return [m.group(1) for m in CALL.finditer(text)]


class AblationModularParity(unittest.TestCase):
    def test_ext_write_define_does_not_depend_on_modular_build(self):
        text = (ROOT / "engine/engine.hip").read_text()
        lines = text.splitlines()
        at = [i for i, line in enumerate(lines) if re.match(r"\s*#\s*define\s+QWEN4_ABLATE_EXT_WRITE\b", line)]
        self.assertEqual(len(at), 1)
        guard = next(line for line in reversed(lines[:at[0]]) if re.match(r"\s*#\s*if", line))
        self.assertIn("QWEN4_MODEL_TARGET", guard)
        self.assertNotIn("MODULAR_BUILD", guard, "the release build is the modular build")

    def test_both_builds_make_the_same_ablation_calls(self):
        checked = 0
        for rel in ENGINE_FILES:
            for line, modular, single in modular_pairs((ROOT / rel).read_text()):
                if not calls(modular) and not calls(single):
                    continue
                checked += 1
                self.assertEqual(calls(modular), calls(single), f"{rel}:{line}: MODULAR_BUILD branch vs single-TU")
        self.assertGreater(checked, 0, "no MODULAR_BUILD pair with an ablation call: the check reads nothing")

    def test_cmake_qwen4_build_links_the_ext_tu(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        m = re.search(r"add_hip_tu\(\s*(\w+)\s+engine/layers/ablation_ext_tu\.hip\s+(\w+)\)", cmake)
        self.assertIsNotNone(m, "add_hip_tu for engine/layers/ablation_ext_tu.hip")
        self.assertRegex(cmake, r"if\(QWEN4_MODEL_TARGET\)\s*\n\s*add_hip_tu\(\s*" + m.group(1))
        self.assertRegex(cmake, r"list\(APPEND CRUCIBLE_KERNEL_TU_OBJS \"\$\{" + m.group(2) + r"\}\"\)")
        tu = (ROOT / "engine/layers/ablation_ext_tu.hip").read_text()
        self.assertIn("#define MODULAR_ABLATE_EXT_TU", tu)

    def test_parser_reads_pairs(self):
        text = "#ifdef MODULAR_BUILD\nLaunchMoeRowsSharedY(a);\n#else\nMoeRowsSharedYKernel<<<1,1>>>(a);\n" \
               "#ifdef X\nAblateWrite(b);\n#endif\n#endif\n#ifndef MODULAR_BUILD\nAblateWriteMoe();\n#else\nAblateWrite();\n#endif\n"
        pairs = modular_pairs(text)
        self.assertEqual([(calls(m), calls(s)) for _, m, s in pairs],
                         [(["MoeRowsSharedY"], ["MoeRowsSharedY", "AblateWrite"]), (["AblateWrite"], ["AblateWriteMoe"])])


if __name__ == "__main__":
    unittest.main()
