# third_party: charter

External libraries vendored at pinned versions.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Policy and build

Engine code never includes third-party headers directly.
One engine wrapper per library includes those headers (`engine/runtime/constraint_xgr.cc` for xgrammar).
Targeted guard tests (`tests/constraint_guard_test.cpp`, `tests/constraint_backport_test.cpp`) also include `<xgrammar/xgrammar.h>` directly so they can compare helper output against in-process compilation.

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
| Wrapper | `engine/runtime/constraint_xgr.cc` (only engine includer; `tests/constraint_guard_test.cpp` and `tests/constraint_backport_test.cpp` also include `<xgrammar/xgrammar.h>` directly); interface `engine/runtime/constraint_vocab.h` |
| Archive | `build/third_party/libcrucible_constraint.a` (C++17, `-O2 -fPIC`, no cpptrace, custom logging) |

Vendored subset: `cpp/` (excluding `cpp/tvm_ffi/` and CMake files), `include/`, `3rdparty/picojson/picojson.h` (BSD-2-Clause), and `3rdparty/dlpack/include/dlpack/dlpack.h` with `3rdparty/dlpack/LICENSE` (Apache-2.0).
Python packages, upstream tests, and CUDA kernels are omitted.

## Local patches, logging, and updates

Every file under `third_party/xgrammar/` matches upstream commit `8f9a1279` byte for byte.
The leak guard checks each file's SHA-256 and git blob ID against the upstream pin, so patched files never live in `third_party/xgrammar/`.
Local patches live in `third_party/patches/xgrammar/`.
`tools/vendor_patch.py` applies each patch with exact context (no offset, no fuzz) to a copy under `build/patched/`.
When a file has more than one patch, they apply in the order of the list in the `Makefile`, `CMakeLists.txt`, and `rust/crucible-ffi/build.rs`.
The copy compiles with `-iquote` and `-fmacro-prefix-map=build/patched/=`.

1. `0001-bounded-string-control-characters.patch` (`cpp/json_schema_converter.cc`): excludes raw control characters (`U+0000` to `U+001F`) from length-bounded strings (`maxLength`, `minLength`) so `json.loads` accepts the output. Tested by `tests/constraint_test.cpp` (rejects raw TAB).
2. `0002-single-leaf-replay.patch` (`cpp/grammar_matcher.cc`): reuses the last mask for a single parser state with the same continuation. Test: `tests/constraint_guard_test.cpp`.
3. `0003-xml-bounded-repeat-functor.patch` (`cpp/grammar_functor.cc`): keeps whole-rule bounded Unicode repetitions with literal caller delimiters as counted repeat edges (backported from upstream `mlc-ai/xgrammar` PR `#1196`, Apache-2.0). Test: `tests/constraint_guard_test.cpp`.
4. `0004-xml-bounded-repeat-bitsets.patch` (`cpp/compiled_grammar.cc`): builds repeat-interior bitsets for whole-rule bounded Unicode repetitions and leaves delimiter crossings on Earley replay (backported from upstream `mlc-ai/xgrammar` PR `#1196` and `#1199` bounds checks, Apache-2.0). Test: `tests/constraint_guard_test.cpp`.
5. `0005-repeat-bound-overflow.patch` (`cpp/grammar_parser.cc`): rejects repetition bounds above `INT32_MAX` during EBNF parsing (adapted from upstream `mlc-ai/xgrammar` PR `#1196`, Apache-2.0). Test: `tests/constraint_guard_test.cpp`.
6. `0006-compile-dfa-and-parser-reuse.patch` (`cpp/grammar_compiler.cc`): reuses parser state and a per-batch configuration DFA during eager mask compilation (backported from upstream `mlc-ai/xgrammar` PRs `#1084` and `#1231`, Apache-2.0). Test: `tests/constraint_guard_test.cpp`.
7. `0007-accepted-mask-in-output.patch` (`cpp/grammar_matcher.cc`, after `0002`): writes accepted tokens straight into the output mask when no state has a rejected list. Adapted from upstream PR [`#1091`](https://github.com/mlc-ai/xgrammar/pull/1091), commit `57aff571a1a0fc32a9374d89062630e153ffd0cb`, Apache-2.0.
8. `0008-configuration-mask-cache.patch` (`cpp/grammar_matcher.cc`, after `0007`): keeps at most 32 token masks in each matcher, keyed by the parser configuration. Adapted from upstream PR [`#1136`](https://github.com/mlc-ai/xgrammar/pull/1136), commit `0d77f8293ae6506939f81df4e06bdd683a01f025` (the cache) and commit `3162db38f23b3d3b463f6ea7a6372895b8423723` (`SerializeConfiguration`, also in PR [`#1084`](https://github.com/mlc-ai/xgrammar/pull/1084)), Apache-2.0.
9. `0009-trie-subtree-prefix.patch` (`cpp/tokenizer_info.cc`): puts a token in the trie subtree of an earlier token only when it starts with that token. v0.2.9 uses a substring test, so its masks refuse some legal tokens that contain a refused token. Backported from upstream PR [`#1006`](https://github.com/mlc-ai/xgrammar/pull/1006), commit `44bd13795e6209f5ef364034be4b487d5355451d`, merged as `1adf8ea699469f624be2a23887de11e5b919178e`, Apache-2.0.
10. `0010-optional-property-separator.patch` (`cpp/json_schema_converter.cc`, after `0001`): matches the separator and the key quote once before a choice of optional JSON properties. It applies to objects without additional properties and without `minProperties`, when the whitespace is bounded (Crucible always bounds it). Adapted from upstream PR [`#1052`](https://github.com/mlc-ai/xgrammar/pull/1052), commits `4cc82fa5de9df47c664bc2d58f260aadff85db20` and `3c80206a78edc9c88b42ca5b80e140f8d099f4fc`, Apache-2.0.
11. `0011-shared-tag-prefix.patch` (`cpp/structural_tag.cc`): matches the shared begin prefix of separated tags once. The shared prefix has no NUL byte, and it does not end at a character outside printable ASCII or in the hex digits after it. Adapted from upstream PR [`#1069`](https://github.com/mlc-ai/xgrammar/pull/1069), commits `1b1a44a63922c685881a8e2caf8775b9114d1b0a` and `466c8a214916c1def47d91ec5da09d9783f9d836`, merged as `d474cbc45c2f6c6212df50ee1b9bf259f9c29539`, Apache-2.0.
12. `0012-ebnf-hex-escapes.patch` (`cpp/grammar_printer.cc`): prints `\u00HH` before hex digits to preserve cached literals such as `éclair`. Adapted from PR [`#1108`](https://github.com/mlc-ai/xgrammar/pull/1108), commit `fa88f9b02ec66998d5600ebe8dce1dd0f4f30109`, Apache-2.0.

Tests: `tests/constraint_backport_test.cpp` (`0007` to `0012`), `tests/nemochonk/test_tool_grammar.cc` (Tekken, `0012`).
Patch `0009` changes token masks: they allow legal tokens that v0.2.9 refuses.
Patches `0007`, `0008`, `0010`, and `0011` keep every compared token mask equal to the mask of v0.2.9 with patches `0001` and `0009`.
Patches `0010` and `0011` need patch `0009`: without it, the form of the grammar changes which legal tokens a mask refuses.

Logging: the wrapper sets `XGRAMMAR_LOG_CUSTOMIZE=1`, drops warnings so schema text never enters logs, and converts fatal checks into `std::runtime_error` mapped to fixed error codes.

To update a library, copy the same file subset from the new upstream tag.
Regenerate the leak-guard pin from a fresh tag clone and its `dlpack` submodule commit without running downloaded code.
Rebase patches, run `make test-fast`, and update the version here and in `engine/runtime/constraint_xgr.cc` (`ConstraintLibraryVersion`).
