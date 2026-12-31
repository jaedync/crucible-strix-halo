# third_party: charter

External libraries vendored at pinned versions.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Policy and build

Engine code never includes third-party headers directly.
One engine wrapper per library includes those headers (`engine/runtime/constraint_xgr.cc` for xgrammar).
Targeted guard tests (`tests/constraint_guard_test.cpp`) also include `<xgrammar/xgrammar.h>` directly so they can compare helper output against in-process compilation.

The Makefile compiles each library into its own archive under `build/third_party/`.
Engine and test binaries link that archive with a host-linker flag (`-Wl,-L...,-l...`), not hipcc `-l`.
Hipcc unbundles `-l` archives for device linking, and `tools/devsplit.py` does not run that step.

## xgrammar

| Item | Value |
| --- | --- |
| Upstream | https://github.com/mlc-ai/xgrammar |
| Version | v0.2.9, commit `8f9a1279` |
| License | Apache-2.0 (`xgrammar/LICENSE`, `xgrammar/NOTICE`); see top-level `NOTICE` |
| Use | Structured output: JSON schema and structural tag grammars, token masks |
| Wrapper | `engine/runtime/constraint_xgr.cc` (only engine includer; `tests/constraint_guard_test.cpp` also includes `<xgrammar/xgrammar.h>` directly); interface `engine/runtime/constraint_vocab.h` |
| Archive | `build/third_party/libcrucible_constraint.a` (C++17, `-O2 -fPIC`, no cpptrace, custom logging) |

Vendored subset: `cpp/` (excluding `cpp/tvm_ffi/` and CMake files), `include/`, `3rdparty/picojson/picojson.h` (BSD-2-Clause), and `3rdparty/dlpack/include/dlpack/dlpack.h` with `3rdparty/dlpack/LICENSE` (Apache-2.0).
Python packages, upstream tests, and CUDA kernels are omitted.

## Local patches, logging, and updates

Every file under `third_party/xgrammar/` matches upstream commit `8f9a1279` byte for byte.
The leak guard checks each file's SHA-256 and git blob ID against the upstream pin, so patched files never live in `third_party/xgrammar/`.
Local patches live in `third_party/patches/xgrammar/`.
`tools/vendor_patch.py` applies each patch with exact context (no offset, no fuzz) to a copy under `build/patched/`.
The copy compiles with `-iquote` and `-fmacro-prefix-map=build/patched/=`.

1. `0001-bounded-string-control-characters.patch` (`cpp/json_schema_converter.cc`): excludes raw control characters (`U+0000` to `U+001F`) from length-bounded strings (`maxLength`, `minLength`) so `json.loads` accepts the output. Tested by `tests/constraint_test.cpp` (rejects raw TAB).
2. `0002-single-leaf-replay.patch` (`cpp/grammar_matcher.cc`): reuses the last mask for a single parser state with the same continuation. Test: `tests/constraint_guard_test.cpp`.
3. `0003-xml-bounded-repeat-functor.patch` (`cpp/grammar_functor.cc`): keeps whole-rule bounded Unicode repetitions with literal caller delimiters as counted repeat edges (backported from upstream `mlc-ai/xgrammar` PR `#1196`, Apache-2.0). Test: `tests/constraint_guard_test.cpp`.
4. `0004-xml-bounded-repeat-bitsets.patch` (`cpp/compiled_grammar.cc`): builds repeat-interior bitsets for whole-rule bounded Unicode repetitions and leaves delimiter crossings on Earley replay (backported from upstream `mlc-ai/xgrammar` PR `#1196` and `#1199` bounds checks, Apache-2.0). Test: `tests/constraint_guard_test.cpp`.
5. `0005-repeat-bound-overflow.patch` (`cpp/grammar_parser.cc`): rejects repetition bounds above `INT32_MAX` during EBNF parsing (adapted from upstream `mlc-ai/xgrammar` PR `#1196`, Apache-2.0). Test: `tests/constraint_guard_test.cpp`.
6. `0006-compile-dfa-and-parser-reuse.patch` (`cpp/grammar_compiler.cc`): reuses parser state and a per-batch configuration DFA during eager mask compilation (backported from upstream `mlc-ai/xgrammar` PRs `#1084` and `#1231`, Apache-2.0). Test: `tests/constraint_guard_test.cpp`.

Logging: the wrapper sets `XGRAMMAR_LOG_CUSTOMIZE=1`, drops warnings so schema text never enters logs, and converts fatal checks into `std::runtime_error` mapped to fixed error codes.

To update a library, copy the same file subset from the new upstream tag.
Regenerate the leak-guard pin from a fresh tag clone and its `dlpack` submodule commit without running downloaded code.
Rebase patches, run `make test-fast`, and update the version here and in `engine/runtime/constraint_xgr.cc` (`ConstraintLibraryVersion`).
