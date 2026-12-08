"""Review M1 H2: no destructor in the engine calls HIP_OK, directly or through a function of the same file.

Inside a C ABI call HIP_OK throws (engine/runtime/fatal.h, FatalMode::kThrow). A destructor is noexcept, so a throw
from one at a normal scope exit ends the host process (std::terminate). Destructors use HIP_OK_CLEANUP, which prints
and counts a failure and never throws; the C layer then returns CRUCIBLE_E_DEVICE and poisons the engine. A noexcept
function (an allocator's deallocate) has the same rule. Round 2 of the review found three destructors that reached
HIP_OK through a helper (Wait, Stop, Give): the scan follows the calls of a destructor through the functions that the
same file defines.
Round 3 found a destructor that reached HIP_OK through a std::function: a release lambda that a cache transaction
keeps and calls from its destructor. The scan does not follow calls through a function object, so a lambda that takes
one pointer (the form of a release or a deleter) may not free device or host memory with HIP_OK.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (".h", ".hip", ".cc", ".cpp")
DTOR = re.compile(r"~\s*([A-Za-z_]\w*)\s*\(\s*(?:void)?\s*\)\s*(?:noexcept\s*(?:\([^)]*\))?\s*)?"
                  r"(?:override\s*)?(?:final\s*)?\{")


def destructor_bodies(text):
    """(name, body, offset) of each destructor defined with a body; comments do not count."""
    code = re.sub(r"//[^\n]*", lambda m: " " * len(m.group()), text)
    for match in DTOR.finditer(code):
        depth, i = 1, match.end()
        while depth and i < len(code):
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            i += 1
        yield match.group(1), code[match.end():i - 1], match.end()


FUNCTION = re.compile(r"\b([A-Za-z_]\w*)\s*\([^;{}()]*(?:\([^;{}()]*\)[^;{}()]*)*\)\s*(const\s*)?(noexcept\s*)?"
                      r"(?:override\s*)?\{")
CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
NOT_CALLS = {"if", "for", "while", "switch", "return", "sizeof", "HIP_OK", "HIP_OK_CLEANUP", "catch"}


def bodies(code, match):
    depth, i = 1, match.end()
    while depth and i < len(code):
        depth += {"{": 1, "}": -1}.get(code[i], 0)
        i += 1
    return code[match.end():i - 1]


def functions(code):
    """{name: [body]} of the functions that a file defines (a rough scan: every name( ... ) { ... })."""
    found = {}
    for match in FUNCTION.finditer(code):
        if match.group(1) not in NOT_CALLS:
            found.setdefault(match.group(1), []).append((bodies(code, match), match.group(3) is not None))
    return found


def reaches_hip_ok(body, defined, seen):
    """The chain of calls from body to a HIP_OK, through the functions of the same file, or None."""
    if re.search(r"\bHIP_OK\(", body):
        return []
    for name in CALL.findall(body):
        if name in NOT_CALLS or name in seen or name not in defined:
            continue
        seen.add(name)
        for inner, _ in defined[name]:
            chain = reaches_hip_ok(inner, defined, seen)
            if chain is not None:
                return [name] + chain
    return None


RELEASE_LAMBDA = re.compile(r"\[[^\[\]]*\]\s*\(\s*(?:const\s+)?\w+\s*\*\s*\w*\s*\)\s*(?:mutable\s*)?(?:noexcept\s*)?"
                            r"(?:->\s*[^{;]*)?\{")
FREE_WITH_HIP_OK = re.compile(r"\bHIP_OK\(\s*hip(?:Host)?Free(?:Host|Async)?\(")


def lambda_frees_with_hip_ok(root):
    """path:line of each one-pointer lambda that frees memory with HIP_OK (a release or deleter runs in destructors)."""
    found = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in SOURCES or not path.is_file():
            continue
        text = path.read_text(errors="replace")
        code = re.sub(r"//[^\n]*", lambda m: " " * len(m.group()), text)
        for match in RELEASE_LAMBDA.finditer(code):
            if FREE_WITH_HIP_OK.search(bodies(code, match)):
                found.append(f"{path.relative_to(ROOT)}:{text.count(chr(10), 0, match.start()) + 1}")
    return found


def hip_ok_in_destructors(root):
    found = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in SOURCES or not path.is_file():
            continue
        text = path.read_text(errors="replace")
        code = re.sub(r"//[^\n]*", lambda m: " " * len(m.group()), text)
        defined = functions(code)
        for name, body, offset in destructor_bodies(text):
            chain = reaches_hip_ok(body, defined, set())
            if chain is not None:
                line = text.count("\n", 0, offset) + 1
                found.append(f"{path.relative_to(ROOT)}:{line}: ~{name}" + "".join(f" -> {c}" for c in chain))
        for function, entries in defined.items():
            for body, noexcept in entries:
                if noexcept and reaches_hip_ok(body, defined, set()) is not None:
                    found.append(f"{path.relative_to(ROOT)}: noexcept {function}")
    return found


class HipOkCleanupTests(unittest.TestCase):
    def test_no_destructor_calls_hip_ok(self):
        self.assertEqual(hip_ok_in_destructors(ROOT / "engine"), [])

    def test_no_lambda_frees_with_hip_ok(self):
        self.assertEqual(lambda_frees_with_hip_ok(ROOT / "engine"), [])

    def test_the_lambda_scan_finds_a_release(self):
        sample = ("auto a = [](void* p) { HIP_OK(hipFree(p)); };\n"
                  "auto b = [&](size_t n) -> void* { void* p; HIP_OK(hipMalloc(&p, n)); return p; };\n"
                  "auto c = [](void* p) { HIP_OK_CLEANUP(hipHostFree(p)); };\n"
                  "auto w = [&]() { HIP_OK(hipHostFree(stage)); };\n"
                  "auto e = [](uint8_t *p) noexcept { HIP_OK(hipHostFree(p)); };\n"
                  "// auto d = [](void* p) { HIP_OK(hipFree(p)); };\n")
        code = re.sub(r"//[^\n]*", lambda m: " " * len(m.group()), sample)
        hits = [bool(FREE_WITH_HIP_OK.search(bodies(code, m))) for m in RELEASE_LAMBDA.finditer(code)]
        self.assertEqual(hits, [True, False, True])

    def test_the_scan_finds_a_destructor_call(self):
        sample = "struct A {\n  ~A() { if (p) { HIP_OK(hipFree(p)); } }\n};\n// ~B() { HIP_OK(x); }\n"
        self.assertEqual([(n, "HIP_OK(" in b) for n, b, _ in destructor_bodies(sample)], [("A", True)])

    def test_the_scan_follows_calls_and_noexcept(self):
        sample = ("struct A {\n  void Wait() { if (p) HIP_OK(hipEventSynchronize(e)); }\n  ~A() { Wait(); }\n};\n"
                  "struct B { void deallocate(int* p) noexcept { HIP_OK(hipHostFree(p)); } };\n")
        defined = functions(sample)
        self.assertEqual([reaches_hip_ok(b, defined, set()) for _, b, _ in destructor_bodies(sample)], [["Wait"]])
        self.assertTrue(any(noexcept for _, noexcept in defined["deallocate"]))

    def test_cleanup_macro_never_throws(self):
        common = (ROOT / "engine/gfx1151/common.h").read_text()
        self.assertRegex(common, r"#define HIP_OK_CLEANUP\(x\)[^\n]*\\\n(?:[^\n]*\\\n)*[^\n]*HipCleanupFailed\(")
        fatal = (ROOT / "engine/runtime/fatal.h").read_text()
        body = fatal[fatal.index("inline void HipCleanupFailed("):]
        body = body[:body.index("\n}\n")]
        self.assertNotIn("throw", body)
        self.assertNotIn("Fatal(", body)


if __name__ == "__main__":
    unittest.main()
