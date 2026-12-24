"""CI maintainability ratchet tests and temp-dir canaries.

Enforces four deterministic ratchets via tools/maintainability_ratchet.py:
1. Production file size ceiling (1,500 prod LOC, excluding Rust #[cfg(test)]).
2. Production function length ceiling (150 lines in Rust and C++/HIP).
3. Rust FamilyId / arch == scatter outside rust/crucible-server/src/cli/family.rs.
4. Cross-file token clones in engine/ffi/ (>= 20 shared winnowed 45-token shingles).

Run `python3 tools/maintainability_ratchet.py --report` to inspect current metrics and
`python3 tools/maintainability_ratchet.py --print-baselines` to regenerate tightened ceilings.
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import maintainability_ratchet as mr  # noqa: E402


def _git_env() -> dict[str, str]:
    email = "test" + chr(64) + "example.org"
    return {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": email,
    }


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _make_cpp_clone_block(seed: int = 0, statements: int = 26) -> str:
    """Build a realistic C++ block with > 180 tokens so winnowed 45-token shingles exceed 20."""
    lines = [f"int compute_block_{seed}(const int* src, int* dst, int count, int scale) {{"]
    lines.append("  int acc = 0;")
    for i in range(statements):
        lines.append(f"  dst[{i}] = (src[{i}] * scale + {i + 3}) ^ (acc + count);")
        lines.append(f"  acc += dst[{i}] + (src[{i}] & 0xff);")
    lines.append("  return acc;")
    lines.append("}")
    return "\n".join(lines) + "\n"


class RepoMaintainabilityRatchetTest(unittest.TestCase):
    """Enforce all four maintainability ceilings against the real repository."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.metrics = mr.scan_all(ROOT)

    def test_file_loc_ratchet(self) -> None:
        violations, stale = mr.check_file_loc(self.metrics.file_loc, mr.FILE_LOC_CEILINGS)
        self.assertEqual(
            violations,
            [],
            "Production file size ratchet exceeded. Split the file below 1,500 prod LOC:\n  "
            + "\n  ".join(violations),
        )
        self.assertEqual(
            stale,
            [],
            "FILE_LOC_CEILINGS has stale entries. Run `python3 tools/maintainability_ratchet.py --print-baselines`:\n  "
            + "\n  ".join(stale),
        )

    def test_func_loc_ratchet(self) -> None:
        violations, stale = mr.check_func_loc(self.metrics.func_loc, mr.FUNC_LOC_CEILINGS)
        self.assertEqual(
            violations,
            [],
            "Production function length ratchet exceeded. Extract helpers to stay <= 150 lines:\n  "
            + "\n  ".join(violations),
        )
        self.assertEqual(
            stale,
            [],
            "FUNC_LOC_CEILINGS has stale entries. Run `python3 tools/maintainability_ratchet.py --print-baselines`:\n  "
            + "\n  ".join(stale),
        )

    def test_rust_family_ref_ratchet(self) -> None:
        violations, stale = mr.check_rust_family_refs(
            self.metrics.rust_family_refs, mr.RUST_FAMILY_REF_CEILINGS
        )
        self.assertEqual(
            violations,
            [],
            "Rust family scatter outside cli/family.rs grew. Route through FamilyCapabilities:\n  "
            + "\n  ".join(violations),
        )
        self.assertEqual(
            stale,
            [],
            "RUST_FAMILY_REF_CEILINGS has stale entries. Tighten ceilings via --print-baselines:\n  "
            + "\n  ".join(stale),
        )

    def test_ffi_clone_ratchet(self) -> None:
        violations, stale = mr.check_ffi_clones(self.metrics.ffi_clones, mr.FFI_CLONE_PAIR_CEILINGS)
        self.assertEqual(
            violations,
            [],
            "Cross-file engine/ffi/ clone ratchet exceeded. Extract shared helpers instead of copying:\n  "
            + "\n  ".join(violations),
        )
        self.assertEqual(
            stale,
            [],
            "FFI_CLONE_PAIR_CEILINGS has stale entries. Run `python3 tools/maintainability_ratchet.py --print-baselines`:\n  "
            + "\n  ".join(stale),
        )

    def test_report_and_print_baselines_formatting(self) -> None:
        report = mr.format_report(self.metrics)
        self.assertIn("File LOC", report)
        self.assertIn("Function LOC", report)
        self.assertIn("Rust family refs", report)
        self.assertIn("FFI clone pairs", report)
        self.assertIn("PASS", report)

        baselines = mr.format_baselines(self.metrics)
        for symbol in (
            "FILE_LOC_CEILINGS",
            "FUNC_LOC_CEILINGS",
            "RUST_FAMILY_REF_CEILINGS",
            "FFI_CLONE_PAIR_CEILINGS",
        ):
            self.assertIn(symbol, baselines)


class MaintainabilityCanaryTest(unittest.TestCase):
    """Isolated temp-dir canaries proving each parser, exclusion, violation, and stale rule."""

    def test_exclusions_and_tracked_files_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = _git_env()
            subprocess.run(["git", "-C", str(root), "init", "-q"], env=env, check=True)

            big_lines = "int x = 1;\n" * 1600
            _write(root, "engine/runtime/tracked_ok.h", "int ok = 1;\n")
            _write(root, "engine/runtime/untracked_big.h", big_lines)
            _write(root, "third_party/vendored.h", big_lines)
            _write(root, "vendor/vendored.rs", "fn v() {}\n" * 1600)
            _write(root, "tests/big_test.py", "x = 1\n" * 1600)
            _write(root, "bench/big_bench.hip", big_lines)
            _write(root, "eval/big_eval.py", "x = 1\n" * 1600)
            _write(root, "engine/runtime/foo_test.cpp", big_lines)
            _write(root, "rust/crucible-server/src/sched/bar_tests.rs", "fn t() {}\n" * 1600)
            _write(root, "rust/crucible-server/src/handler/tests.rs", "fn t() {}\n" * 1600)
            _write(root, "tools/crucible_cli/test_big.py", "x = 1\n" * 1600)

            tracked_paths = [
                "engine/runtime/tracked_ok.h",
                "third_party/vendored.h",
                "vendor/vendored.rs",
                "tests/big_test.py",
                "bench/big_bench.hip",
                "eval/big_eval.py",
                "engine/runtime/foo_test.cpp",
                "rust/crucible-server/src/sched/bar_tests.rs",
                "rust/crucible-server/src/handler/tests.rs",
                "tools/crucible_cli/test_big.py",
            ]
            subprocess.run(["git", "-C", str(root), "add", *tracked_paths], env=env, check=True)

            metrics = mr.scan_all(root)
            self.assertEqual(metrics.file_loc, {"engine/runtime/tracked_ok.h": 1})
            self.assertEqual(metrics.func_loc, {})
            self.assertEqual(metrics.rust_family_refs, {})
            self.assertEqual(metrics.ffi_clones, {})

    def test_rust_cfg_test_excluded_from_file_loc_func_loc_and_family_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prod_body = "".join(f"pub fn f_{i}() -> usize {{ {i} }}\n" for i in range(600))
            inline_test_helper = (
                "#[cfg(test)]\n"
                "#[allow(dead_code)]\n"
                "fn test_only_helper() {\n"
                + "    let _x = FamilyId::Qwen4Moe;\n" * 200
                + "}\n"
            )
            trailing_tests = (
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    fn giant_test_fn() {\n"
                + '        if arch == "nemochonk" { let _ = FamilyId::NemoChonk; }\n' * 1200
                + "    }\n"
                "}\n"
            )
            _write(
                root,
                "rust/crucible-server/src/sample.rs",
                prod_body + inline_test_helper + trailing_tests,
            )

            metrics = mr.scan_all(root)
            self.assertEqual(metrics.file_loc["rust/crucible-server/src/sample.rs"], 600)
            self.assertEqual(
                {k: v for k, v in metrics.func_loc.items() if v > mr.FUNC_LOC_LIMIT}, {}
            )
            self.assertEqual(metrics.rust_family_refs, {})

    def test_comments_and_strings_excluded_from_rust_and_cpp_parsers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rust_src = (
                '// FamilyId::Glm arch == "nemochonk" fn fake() {\n'
                '/* outer /* nested } { fn fake2() { FamilyId::Hy4 */ still comment */\n'
                "pub fn short_rust<'a>(s: &'a str) -> &'a str {\n"
                '    let _a = "FamilyId::Qwen4Moe arch == \\"nemochonk\\" {{{";\n'
                '    let _b = r#"fn inside_raw() { {{{ FamilyId::Glm "#;\n'
                '    let _c = r##" "# } { arch == "nemochonk" "##;\n'
                "    let _d = '{';\n"
                "    let _e = '\\''; let _e2 = '{';\n"
                "    let _f = \"nemochonk\";\n"
                "    s\n"
                "}\n"
            )
            _write(root, "rust/crucible-server/src/clean.rs", rust_src)

            cpp_src = (
                "// void FakeComment() {\n"
                "/* void FakeBlock() { {{{ */\n"
                "#define TRICKY_MACRO(x) \\\n"
                "  do { if (x) { break; } } while (0)\n"
                "struct Widget {\n"
                "  int a;\n"
                "  int b;\n"
                "  Widget() : a{1}, b{2} {\n"
                "    const char* raw = R\"delim(\n"
                "      void FakeRaw() {\n"
                "      }}}} {{{{\n"
                "    )delim\";\n"
                "    int64_t ns = 5'000'000'000;\n"
                "    char8_t u8c = u8'a'; char8_t u8b = u8'{';\n"
                "    char brace = '{';\n"
                "    auto lam = [&]() { return a + b + (int)ns + (int)u8c + (int)u8b + brace + raw[0]; };\n"
                "    if (lam() > 0) { a = 3; }\n"
                "  }\n"
                "};\n"
            )
            _write(root, "engine/runtime/clean.h", cpp_src)

            metrics = mr.scan_all(root)
            self.assertEqual(metrics.rust_family_refs, {})
            self.assertEqual(
                metrics.func_loc.get(("rust/crucible-server/src/clean.rs", "short_rust")), 9
            )
            self.assertNotIn(("rust/crucible-server/src/clean.rs", "fake"), metrics.func_loc)
            self.assertNotIn(("rust/crucible-server/src/clean.rs", "inside_raw"), metrics.func_loc)
            self.assertEqual(
                metrics.func_loc.get(("engine/runtime/clean.h", "Widget::Widget")), 11
            )
            # Verify escaped single-quote char literal is fully blanked in Rust bare output.
            _, bare_quote = mr.lex_rust("let q = '\\''; let b = '{';")
            self.assertEqual(bare_quote, "let q =     ; let b =    ;")
            self.assertNotIn(("engine/runtime/clean.h", "FakeRaw"), metrics.func_loc)
            self.assertNotIn(("engine/runtime/clean.h", "FakeComment"), metrics.func_loc)

    def test_file_loc_violations_and_stale_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "engine/runtime/ok_1500.h", "int x = 0;\n" * 1500)
            _write(root, "engine/runtime/too_big.h", "int x = 0;\n" * 1501)
            _write(root, "tools/crucible_cli/cli_big.py", "x = 1\n" * 1502)

            measured = mr.scan_file_loc(root)
            self.assertEqual(measured["engine/runtime/ok_1500.h"], 1500)
            self.assertEqual(measured["engine/runtime/too_big.h"], 1501)
            self.assertEqual(measured["tools/crucible_cli/cli_big.py"], 1502)

            # Unlisted > 1500 fails.
            violations, stale = mr.check_file_loc(measured, {})
            self.assertEqual(len(violations), 2)
            self.assertTrue(any("too_big.h" in v for v in violations))
            self.assertTrue(any("cli_big.py" in v for v in violations))
            self.assertEqual(stale, [])

            # Growth above ceiling fails.
            violations, stale = mr.check_file_loc(
                {"engine/runtime/a.h": 1701},
                {"engine/runtime/a.h": 1700},
            )
            self.assertEqual(len(violations), 1)
            self.assertEqual(stale, [])

            # Drop of exactly 100 lines passes; drop of 101 lines fails stale with lower hint.
            self.assertEqual(
                mr.check_file_loc({"engine/runtime/a.h": 1600}, {"engine/runtime/a.h": 1700}),
                ([], []),
            )
            violations, stale = mr.check_file_loc(
                {"engine/runtime/a.h": 1599}, {"engine/runtime/a.h": 1700}
            )
            self.assertEqual(violations, [])
            self.assertEqual(len(stale), 1)
            self.assertIn("lower", stale[0].lower())

            # Drop to <= 1500 or deleted file fails stale with remove hint.
            _, stale_below = mr.check_file_loc(
                {"engine/runtime/a.h": 1500}, {"engine/runtime/a.h": 1550}
            )
            self.assertEqual(len(stale_below), 1)
            self.assertIn("remove", stale_below[0].lower())

            _, stale_gone = mr.check_file_loc({}, {"engine/runtime/missing.h": 1600})
            self.assertEqual(len(stale_gone), 1)
            self.assertIn("remove", stale_gone[0].lower())

    def test_func_loc_violations_disambiguation_and_stale_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rust_ok = "pub fn ok_150() {\n" + "    let _ = 1;\n" * 148 + "}\n"
            rust_big = "pub fn too_long_rust() {\n" + "    let _ = 1;\n" * 149 + "}\n"
            _write(root, "rust/crucible-server/src/funcs.rs", rust_ok + rust_big)

            cpp_src = (
                "struct Ops {\n"
                "  int Process(int x) {\n"
                + "    x += 1;\n" * 148
                + "    return x;\n"
                "  }\n"
                "  double Process(double x) {\n"
                + "    x += 1.0;\n" * 149
                + "    return x;\n"
                "  }\n"
                "};\n"
            )
            _write(root, "engine/serve/funcs.h", cpp_src)

            measured = mr.scan_func_loc(root)
            self.assertEqual(measured[("rust/crucible-server/src/funcs.rs", "ok_150")], 150)
            self.assertEqual(measured[("rust/crucible-server/src/funcs.rs", "too_long_rust")], 151)
            self.assertEqual(measured[("engine/serve/funcs.h", "Ops::Process")], 151)
            self.assertEqual(measured[("engine/serve/funcs.h", "Ops::Process#2")], 152)

            violations, stale = mr.check_func_loc(measured, {})
            self.assertEqual(len(violations), 3)
            self.assertEqual(stale, [])

            # Ceiling check: growth fails, drop of 49 passes, drop of 50 fails stale (lower),
            # drop to <= 150 or disappeared fails stale (remove).
            key = ("engine/serve/funcs.h", "Ops::Process")
            self.assertEqual(len(mr.check_func_loc({key: 221}, {key: 220})[0]), 1)
            self.assertEqual(mr.check_func_loc({key: 171}, {key: 220}), ([], []))
            _, stale_50 = mr.check_func_loc({key: 170}, {key: 220})
            self.assertEqual(len(stale_50), 1)
            self.assertIn("lower", stale_50[0].lower())
            _, stale_150 = mr.check_func_loc({key: 150}, {key: 180})
            self.assertEqual(len(stale_150), 1)
            self.assertIn("remove", stale_150[0].lower())
            _, stale_gone = mr.check_func_loc({}, {key: 180})
            self.assertEqual(len(stale_gone), 1)
            self.assertIn("remove", stale_gone[0].lower())

    def test_rust_family_refs_canary_and_exemption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Authoritative table cli/family.rs is exempt.
            _write(
                root,
                "rust/crucible-server/src/cli/family.rs",
                'pub fn table(f: FamilyId, arch: &str) -> bool { f == FamilyId::Glm || arch == "nemochonk" }\n',
            )
            # Pure constant definitions and non-control-flow strings must NOT trigger.
            _write(
                root,
                "rust/crucible-chat/src/consts.rs",
                'pub const NAME: &str = "nemochonk";\npub fn label() -> &\'static str { "qwen4" }\n',
            )
            # Real scatter outside cli/family.rs MUST trigger (including multi-line match arms).
            _write(
                root,
                "rust/crucible-server/src/scatter.rs",
                "pub fn check(family: FamilyId, arch: &str, name: &str) -> bool {\n"
                "    let a = family == FamilyId::Qwen4Moe;\n"
                "    let b = matches!(name, \"glm5next\" | \"deepseekv41\");\n"
                "    let c = match name {\n"
                '        "hy4"\n'
                '        | "qwen4" => true,\n'
                "        _ => false,\n"
                "    };\n"
                '    let d = arch == "nemochonk";\n'
                '    let e = name == "inkling2";\n'
                '    let f = self.flag("muse_glimmer");\n'
                "    a || b || c || d || e || f\n"
                "}\n",
            )

            measured = mr.scan_rust_family_refs(root)
            self.assertNotIn("rust/crucible-server/src/cli/family.rs", measured)
            self.assertNotIn("rust/crucible-chat/src/consts.rs", measured)
            # 1 (family == FamilyId::) + 2 (matches! lits) + 2 (multi-line arm lits) + 1 (arch ==) + 1 (cmp lit) + 1 (.flag) = 8
            self.assertEqual(measured.get("rust/crucible-server/src/scatter.rs"), 8)

            violations, stale = mr.check_rust_family_refs(measured, {})
            self.assertEqual(len(violations), 1)
            self.assertEqual(stale, [])

            # Growth fails; any drop fails stale (tighten/remove).
            k = "rust/crucible-server/src/scatter.rs"
            self.assertEqual(len(mr.check_rust_family_refs({k: 9}, {k: 8})[0]), 1)
            _, stale_tight = mr.check_rust_family_refs({k: 7}, {k: 8})
            self.assertEqual(len(stale_tight), 1)
            self.assertIn("lower", stale_tight[0].lower())
            _, stale_zero = mr.check_rust_family_refs({}, {k: 2})
            self.assertEqual(len(stale_zero), 1)
            self.assertIn("remove", stale_zero[0].lower())

    def test_ffi_clone_canary_phase_invariance_and_stale_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            block = _make_cpp_clone_block(seed=1, statements=26)
            # File A has comments and strings; File B shifts phase by 3 tokens and swaps comments/strings.
            _write(
                root,
                "engine/ffi/alpha_backend.h",
                '// comment A\nconst char* msg = "hello alpha";\n' + block,
            )
            _write(
                root,
                "engine/ffi/beta_backend.h",
                'int phase_shift;\n/* completely different comment */\nconst char* msg = "other beta";\n'
                + block,
            )
            # File C only duplicates comments and string literals -> must NOT count as clone!
            comment_only = "// " + " ".join(f"tok_{i}" for i in range(300)) + "\n"
            str_only = 'const char* s = "' + " ".join(f"str_{i}" for i in range(300)) + '";\n'
            _write(root, "engine/ffi/gamma_a.h", comment_only + str_only + "int a = 1;\n")
            _write(root, "engine/ffi/gamma_b.h", comment_only + str_only + "int b = 2;\n")

            measured = mr.scan_ffi_clones(root)
            pair = ("engine/ffi/alpha_backend.h", "engine/ffi/beta_backend.h")
            self.assertIn(pair, measured)
            self.assertGreaterEqual(measured[pair], mr.FFI_CLONE_MIN_BLOCKS)
            self.assertNotIn(("engine/ffi/gamma_a.h", "engine/ffi/gamma_b.h"), measured)

            violations, stale = mr.check_ffi_clones(measured, {})
            self.assertEqual(len(violations), 1)
            self.assertEqual(stale, [])

            # Growth fails; drop of 24 passes; drop of 25 fails stale (lower); drop < 20 fails stale (remove).
            self.assertEqual(len(mr.check_ffi_clones({pair: 81}, {pair: 80})[0]), 1)
            self.assertEqual(mr.check_ffi_clones({pair: 56}, {pair: 80}), ([], []))
            _, stale_25 = mr.check_ffi_clones({pair: 55}, {pair: 80})
            self.assertEqual(len(stale_25), 1)
            self.assertIn("lower", stale_25[0].lower())
            _, stale_below = mr.check_ffi_clones({}, {pair: 30})
            self.assertEqual(len(stale_below), 1)
            self.assertIn("remove", stale_below[0].lower())

    def test_cli_entrypoint_against_temp_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "engine/runtime/small.h", "int ok() { return 1; }\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mr.main(["--root", str(root), "--print-baselines"])
            self.assertEqual(rc, 0)
            self.assertIn("FILE_LOC_CEILINGS: dict[str, int] = {}", buf.getvalue())
            self.assertIn("FUNC_LOC_CEILINGS: dict[tuple[str, str], int] = {}", buf.getvalue())
            self.assertIn("RUST_FAMILY_REF_CEILINGS: dict[str, int] = {}", buf.getvalue())
            self.assertIn("FFI_CLONE_PAIR_CEILINGS: dict[tuple[str, str], int] = {}", buf.getvalue())

            # Subprocess --report fails non-zero when a temp root does not match repo ceilings.
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools/maintainability_ratchet.py"), "--root", str(root), "--report"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("STALE:", proc.stdout)

    def test_r1_h1_rust_cfg_test_field_variant_arm_and_if_else(self) -> None:
        """H1: #[cfg(test)] on struct fields, enum variants, match arms, and if/else must not eat prod code."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = (
                "pub struct State {\n"
                "    pub a: usize,\n"
                "    #[cfg(test)]\n"
                "    pub b: std::collections::HashMap<String, usize>,\n"
                "    #[cfg(test)]\n"
                "    pub c: usize\n"
                "}\n"
                "pub enum Kind {\n"
                "    Prod,\n"
                "    #[cfg(test)]\n"
                "    TestOnly(usize),\n"
                "    #[cfg(test)]\n"
                "    TestBrace { x: usize }\n"
                "}\n"
                "pub fn prod_after_types(x: usize) -> usize {\n"
                "    #[cfg(test)]\n"
                "    if x > 0 {\n"
                "        let _ = FamilyId::Glm;\n"
                "    } else if x == 0 {\n"
                "        let _ = FamilyId::Hy4;\n"
                "    } else {\n"
                "        let _ = FamilyId::NemoChonk;\n"
                "    }\n"
                "    match x {\n"
                "        #[cfg(test)]\n"
                "        99 => { let _ = FamilyId::Inkling; 99 }\n"
                "        #[cfg(test)]\n"
                "        98 => 98,\n"
                "        #[cfg(test)]\n"
                "        Kind::TestBrace { x: 1 } => { let _ = FamilyId::Glm; 1 }\n"
                "        _ => x + 1\n"
                "    }\n"
                "}\n"
                "pub fn prod_tail() -> usize {\n"
                + "    let _ = 1;\n" * 155
                + "    42\n"
                "}\n"
            )
            _write(root, "rust/crucible-server/src/h1.rs", src)
            metrics = mr.scan_all(root)
            self.assertEqual(metrics.rust_family_refs, {})
            self.assertIn(("rust/crucible-server/src/h1.rs", "prod_after_types"), metrics.func_loc)
            self.assertEqual(metrics.func_loc.get(("rust/crucible-server/src/h1.rs", "prod_tail")), 158)

    def test_r1_h2_l2_rust_cfg_test_all_inner_space_and_trailing_comment(self) -> None:
        """H2 + L2: all(..., test), nested not(...), #![cfg(test)], #[cfg (test)], not(test), and '} // end'."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root,
                "rust/crucible-server/src/h2_attrs.rs",
                "#[cfg(not(test))]\n"
                "pub fn prod_not_test() -> bool {\n"
                "    FamilyId::Glm == FamilyId::Glm\n"
                "}\n"
                "#[cfg(any(test, feature = \"extra\"))]\n"
                "pub fn prod_any_test() -> bool {\n"
                "    FamilyId::Hy4 == FamilyId::Hy4\n"
                "}\n"
                "#[cfg(all(feature = \"foo\", test))]\n"
                "fn test_all_second() { let _ = FamilyId::NemoChonk; }\n"
                "#[cfg(all(test, not(target_os = \"windows\")))]\n"
                "fn test_all_nested() { let _ = FamilyId::Inkling; }\n"
                "#[cfg (test)]\n"
                "mod spaced {\n"
                "    fn t() { let _ = FamilyId::Qwen4Moe; }\n"
                "} // end tests\n",
            )
            _write(
                root,
                "rust/crucible-server/src/h2_inner.rs",
                "#![cfg(test)]\n"
                "fn entire_file_test() {\n"
                "    let _ = FamilyId::DeepseekV41;\n"
                "}\n",
            )
            _write(
                root,
                "rust/crucible-server/src/h2_inner_mod.rs",
                "pub fn live() -> usize { 1 }\n"
                "mod inner_tests {\n"
                "    #![cfg(test)]\n"
                "    fn hidden() { let _ = FamilyId::Glm; }\n"
                "}\n"
                "pub fn live_after() -> usize { 2 }\n",
            )
            # Also verify non-server/chat Rust file with `#[cfg (test)]` strips test LOC.
            _write(
                root,
                "rust/crucible-ffi/src/spaced_cfg.rs",
                "pub fn a() {}\n"
                "#[cfg (test)]\n"
                "mod t {\n"
                + "    fn x() {}\n" * 10
                + "} // end t\n",
            )
            metrics = mr.scan_all(root)
            # Only prod_not_test (2 refs) + prod_any_test (2 refs) = 4 refs; all test attrs stripped.
            self.assertEqual(metrics.rust_family_refs.get("rust/crucible-server/src/h2_attrs.rs"), 4)
            self.assertNotIn("rust/crucible-server/src/h2_inner.rs", metrics.rust_family_refs)
            self.assertEqual(metrics.file_loc.get("rust/crucible-server/src/h2_inner.rs"), 0)
            self.assertNotIn("rust/crucible-server/src/h2_inner_mod.rs", metrics.rust_family_refs)
            self.assertIn(("rust/crucible-server/src/h2_inner_mod.rs", "live"), metrics.func_loc)
            self.assertIn(("rust/crucible-server/src/h2_inner_mod.rs", "live_after"), metrics.func_loc)
            self.assertNotIn(("rust/crucible-server/src/h2_inner_mod.rs", "hidden"), metrics.func_loc)
            # L2: '} // end tests' and '} // end t' must not count as extra prod LOC.
            self.assertEqual(metrics.file_loc.get("rust/crucible-server/src/h2_attrs.rs"), 8)
            self.assertEqual(metrics.file_loc.get("rust/crucible-ffi/src/spaced_cfg.rs"), 1)

    def test_r1_h3_m1_l1_rust_family_refs_strings_struct_arms_and_qualified(self) -> None:
        """H3 + M1 + L1: ignore code-like raw strings, count struct arms & model_types, deduplicate qualified FamilyId."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # H3: raw strings containing ==, matches!(, .flag( must produce 0 refs and not spill over!
            _write(
                root,
                "rust/crucible-server/src/h3_raw.rs",
                'pub const DOC: &str = r#"if x == "nemochonk" || matches!("a", "qwen4") || s.flag("hy4") {}"#;\n'
                'pub const TRIG: &str = "matches!(";\n'
                'pub const DATA: &[&str] = &["qwen4", "glm5next", "nemochonk"];\n',
            )
            # M1 + L1: struct match arm, model_type literals, and qualified crate::cli::family::FamilyId::Hy4.
            _write(
                root,
                "rust/crucible-server/src/m1_l1.rs",
                "pub fn dispatch(cfg: Cfg, family: FamilyId, mt: &str) -> bool {\n"
                "    let q = family == crate::cli::family::FamilyId::Hy4;\n"
                "    let m = match cfg {\n"
                '        Cfg { arch: "nemochonk", .. } => true,\n'
                '        Cfg { arch: "glm5_next", .. } => true,\n'
                "        _ => false,\n"
                "    };\n"
                '    let t = matches!(mt, "deepseek_v41" | "inkling2_loop" | "qwen4_moe" | "qwen4_exp" | "hy_v4_flash");\n'
                "    q || m || t\n"
                "}\n",
            )
            # Also verify previous match arm block body does NOT bleed into next arm pattern.
            _write(
                root,
                "rust/crucible-server/src/m1_no_bleed.rs",
                "pub fn no_bleed(x: usize) -> &'static str {\n"
                "    match x {\n"
                '        1 => { let _s = "nemochonk"; "qwen4" }\n'
                '        _ => "other",\n'
                "    }\n"
                "}\n",
            )
            metrics = mr.scan_all(root)
            self.assertNotIn("rust/crucible-server/src/h3_raw.rs", metrics.rust_family_refs)
            self.assertNotIn("rust/crucible-server/src/m1_no_bleed.rs", metrics.rust_family_refs)
            # 1 (qualified family == ...FamilyId::Hy4) + 2 (struct arms) + 5 (matches! model_types) = 8.
            self.assertEqual(metrics.rust_family_refs.get("rust/crucible-server/src/m1_l1.rs"), 8)

    def test_r1_h5_rust_fn_generics_with_arrow(self) -> None:
        """H5: Rust generic Fn(...) -> Ret bounds must not break parse_rust_functions."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = (
                "pub fn higher_order<F: Fn(usize) -> bool>(f: F) -> bool {\n"
                + "    let _ = f(1);\n" * 155
                + "    f(0)\n"
                "}\n"
            )
            _write(root, "rust/crucible-server/src/h5.rs", src)
            metrics = mr.scan_all(root)
            self.assertEqual(metrics.func_loc.get(("rust/crucible-server/src/h5.rs", "higher_order")), 158)

    def test_r1_h4_h6_m2_cpp_hex_dsep_alignas_ops_enum_ret_ctor_macros_fnptr(self) -> None:
        """H4 + H6 + M2: hex digit separators, alignas struct, operator+=, enum return, is_final{}, macros, fnptr."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = (
                "uint32_t kMask = 0xDEAD'BEEF;\n"
                "alignas(64) struct Aligned {\n"
                "  bool is_final;\n"
                "  Aligned() : is_final{false} {\n"
                + "    is_final = !is_final;\n" * 152
                + "  }\n"
                "  Aligned& operator+=(const Aligned& rhs) {\n"
                + "    is_final = is_final || rhs.is_final;\n" * 151
                + "    return *this;\n"
                "  }\n"
                "};\n"
                "enum Status { Ok = 0 };\n"
                "enum Status compute_status(int x) {\n"
                + "  x += 1;\n" * 151
                + "  return Ok;\n"
                "}\n"
                "MY_ALIGN(16) void macro_decorated(int x) {\n"
                + "  x += 2;\n" * 151
                + "}\n"
                "int (*get_handler(int mode))(int) {\n"
                + "  mode += 1;\n" * 151
                + "  return nullptr;\n"
                "}\n"
            )
            _write(root, "engine/runtime/h4_h6_m2.h", src)
            metrics = mr.scan_all(root)
            self.assertEqual(metrics.func_loc.get(("engine/runtime/h4_h6_m2.h", "Aligned::Aligned")), 154)
            self.assertEqual(metrics.func_loc.get(("engine/runtime/h4_h6_m2.h", "Aligned::operator+=")), 154)
            self.assertEqual(metrics.func_loc.get(("engine/runtime/h4_h6_m2.h", "compute_status")), 154)
            self.assertEqual(metrics.func_loc.get(("engine/runtime/h4_h6_m2.h", "macro_decorated")), 153)
            self.assertEqual(metrics.func_loc.get(("engine/runtime/h4_h6_m2.h", "get_handler")), 154)


if __name__ == "__main__":
    unittest.main()
