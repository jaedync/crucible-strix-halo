#!/usr/bin/env python3
"""Deterministic, zero-dependency CI maintainability ratchet for Crucible.

Enforces four low-noise ratchets over tracked non-vendored source files:
1. Production file size ceiling (1,500 prod LOC; Rust inline #[cfg(test)] excluded).
2. Production function length ceiling (150 lines in Rust and C++/HIP).
3. Rust FamilyId / arch == / family-literal control-flow scatter outside cli/family.rs.
4. Cross-file token clones in engine/ffi/ (winnowed 45-token shingles, window 5).

Usage:
    python3 tools/maintainability_ratchet.py --report
    python3 tools/maintainability_ratchet.py --print-baselines
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import fnmatch
from pathlib import Path
import re
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]

# Thresholds and low-churn stale bands.
FILE_LOC_LIMIT = 1500
FILE_LOC_STALE_DROP = 100

FUNC_LOC_LIMIT = 150
FUNC_LOC_STALE_DROP = 50

FFI_CLONE_SHINGLE_TOKENS = 45
FFI_CLONE_WINNOW_WINDOW = 5
FFI_CLONE_MIN_BLOCKS = 20
FFI_CLONE_STALE_DROP = 25

# Scopes and suffixes.
FILE_LOC_PREFIXES = ("engine/", "rust/", "tools/crucible_cli/")
CPP_SUFFIXES = frozenset({".h", ".hpp", ".hh", ".hip", ".cc", ".cpp", ".cxx", ".c", ".cuh", ".inc"})
FILE_LOC_SUFFIXES = CPP_SUFFIXES | {".rs", ".py"}

RUST_PROD_PREFIXES = ("rust/crucible-server/src/", "rust/crucible-chat/src/")
RUST_FAMILY_TABLE_PATH = "rust/crucible-server/src/cli/family.rs"
CPP_FUNC_PREFIXES = ("engine/ffi/", "engine/serve/", "engine/runtime/")
CPP_FUNC_EXTRA_FILES = frozenset({"engine/engine.hip"})
FFI_PREFIX = "engine/ffi/"

EXCLUDED_TOP_DIRS = frozenset({"third_party", "vendor", "bench", "eval", "tests"})
EXCLUDED_RUST_SEGMENTS = frozenset({"tests", "prop_tests", "properties"})
EXCLUDED_RUST_FILENAMES = frozenset({"tests.rs", "testkit.rs", "properties.rs", "stream_properties.rs"})

# Grandfathered ceilings frozen from the current repository state.
# Never raise an existing ceiling or add a new entry; refactor code to shrink and delete entries.
FILE_LOC_CEILINGS: dict[str, int] = {
    'engine/engine.hip': 5073,
    'engine/ffi/deepseekv41_backend.h': 2568,
    'engine/ffi/deepseekv41_ffi.hip': 2091,
    'engine/ffi/deepseekv41_paged_kv.h': 1537,
    'engine/ffi/glm5next_backend.h': 1777,
    'engine/ffi/glm5next_ffi.hip': 2512,
    'engine/ffi/nemochonk_backend.h': 3038,
    'engine/layers/kernels/prefill_gdn.h': 2088,
    'engine/layers/kernels/prefill_qsa_union.h': 1642,
    'engine/layers/moe_sg.h': 1555,
    'engine/layers/ops.h': 1747,
    'engine/layers/prefill_moe_tile.h': 2212,
    'engine/layers/qwen4_kernels.h': 3771,
    'engine/model/deepseekv41/gpu_kernels.h': 4564,
    'engine/model/deepseekv41/gpu_model.h': 4014,
    'engine/model/glm5next/gpu_exl3_kernels.h': 4693,
    'engine/model/glm5next/gpu_kda_kernels.h': 2998,
    'engine/model/glm5next/gpu_mhc_kernels.h': 1700,
    'engine/model/glm5next/gpu_mla_dsa_kernels.h': 4635,
    'engine/model/glm5next/gpu_model.h': 4433,
    'engine/model/muse_glimmer/gpu_kernels.h': 2172,
    'engine/model/nemochonk/dflash2_kernels.hip': 2480,
    'engine/model/nemochonk/forward.h': 2436,
    'engine/model/nemochonk/kernels/dsa.h': 1503,
    'engine/runtime/kv_page_pool.h': 2503,
    'engine/runtime/qwen4_dflash2.h': 1748,
    'engine/runtime/state_disk.h': 2004,
    'engine/serve/batch_session.h': 3712,
    'engine/serve/batched_serve.h': 3095,
    'rust/crucible-chat/src/deepseekv41/dsml.rs': 2534,
    'rust/crucible-server/src/cli/formats.rs': 2174,
    'rust/crucible-server/src/cli/native_tokenizer.rs': 1776,
    'rust/crucible-server/src/cli/run.rs': 1800,
    'rust/crucible-server/src/cli/uma_fit.rs': 2315,
    'rust/crucible-server/src/cli/zero_config.rs': 2221,
    'rust/crucible-server/src/sched/backend.rs': 1750,
    'rust/crucible-server/src/sched/batch.rs': 3339,
    'tools/crucible_cli/doctor.py': 1750,
}

FUNC_LOC_CEILINGS: dict[tuple[str, str], int] = {
    ('engine/engine.hip', 'Engine::Engine'): 186,
    ('engine/ffi/deepseekv41_backend.h', 'crucible::ffi::deepseekv41::DeepseekV41HostServe::Command'): 266,
    ('engine/ffi/deepseekv41_backend.h', 'crucible::ffi::deepseekv41::DeepseekV41HostServe::DeepseekV41HostServe'): 182,
    ('engine/ffi/deepseekv41_backend.h', 'crucible::ffi::deepseekv41::DeepseekV41HostSession::OpenWithImages'): 191,
    ('engine/ffi/deepseekv41_backend.h', 'crucible::ffi::deepseekv41::DeepseekV41HostSession::VerifyStep'): 233,
    ('engine/ffi/deepseekv41_ffi.hip', 'crucible::ffi::deepseekv41::DeepseekV41GpuSession::OpenWithImages'): 161,
    ('engine/ffi/deepseekv41_ffi.hip', 'crucible::ffi::deepseekv41::DeepseekV41GpuSession::SpecStepLocked'): 157,
    ('engine/ffi/deepseekv41_ffi.hip', 'crucible::ffi::deepseekv41::DeepseekV41GpuSession::VerifyStep'): 337,
    ('engine/ffi/glm5next_backend.h', 'crucible::ffi::glm5next::Glm5NextHostServe::Glm5NextHostServe'): 153,
    ('engine/ffi/glm5next_ffi.hip', 'crucible::ffi::Glm5NextGpuSession::SpecStep'): 247,
    ('engine/ffi/glm5next_ffi.hip', 'crucible::ffi::Glm5NextGpuSession::Step'): 174,
    ('engine/ffi/glm5next_ffi.hip', 'crucible::ffi::Glm5NextGpuSession::VerifyStep'): 426,
    ('engine/ffi/inkling2_ffi.hip', 'crucible::ffi::Inkling2GpuSession::BatchedDFlashStep'): 202,
    ('engine/ffi/inkling2_ffi.hip', 'crucible::ffi::Inkling2GpuSession::SpecStep'): 168,
    ('engine/ffi/inkling2_ffi.hip', 'crucible::ffi::Inkling2GpuSession::Step'): 252,
    ('engine/ffi/nemochonk_backend.h', 'crucible::nemochonk::NemoSession::Open'): 162,
    ('engine/runtime/kv_page_pool.h', 'crucible::KvPagePool::CheckInvariants'): 227,
    ('engine/runtime/prefill_engine.inc', 'Engine::PrefillBlock'): 219,
    ('engine/runtime/prefill_engine.inc', 'Engine::PrefillMoeHalf'): 209,
    ('engine/runtime/qwen4_dflash2.h', 'crucible::qwen4::DFlash2Drafter::Load'): 305,
    ('engine/runtime/state_disk.h', 'crucible::StateDisk::Write'): 163,
    ('engine/serve/batch_session.h', 'crucible::BatchSession::Open'): 322,
    ('engine/serve/batch_session.h', 'crucible::BatchSession::Prefill'): 360,
    ('engine/serve/batch_session.h', 'crucible::BatchSession::PrefillBatch'): 165,
    ('engine/serve/batch_session.h', 'crucible::BatchSession::Step'): 159,
    ('engine/serve/batch_session.h', 'crucible::BatchSession::VerifyEventsBucket'): 155,
    ('engine/serve/batched_serve.h', 'BatchPrefixCache::Hooks'): 206,
    ('engine/serve/batched_serve.h', 'BatchSpecDecoder::ProposeAll'): 249,
    ('engine/serve/batched_serve.h', 'BatchedServeLoop::Setup'): 219,
    ('engine/serve/batched_serve_settings.h', 'crucible::ParseBatchedServeSettings'): 185,
    ('engine/serve/pd_wire.h', 'crucible::pd::wire::detail::Transfer'): 181,
    ('engine/serve/serve.h', 'Serve'): 223,
    ('engine/serve/serve_protocol.h', 'crucible::ParseServeRequest'): 157,
    ('rust/crucible-chat/src/deepseekv41/dsml.rs', 'parse_marked_block'): 206,
    ('rust/crucible-chat/src/deepseekv41/dsml.rs', 'step'): 165,
    ('rust/crucible-chat/src/template.rs', 'environment'): 195,
    ('rust/crucible-server/src/api.rs', 'validate_with_recipe'): 399,
    ('rust/crucible-server/src/cli/formats.rs', 'deepseekv41_config'): 336,
    ('rust/crucible-server/src/cli/formats.rs', 'glm5next_config'): 360,
    ('rust/crucible-server/src/cli/formats.rs', 'inkling2_config'): 151,
    ('rust/crucible-server/src/cli/formats.rs', 'qwen4_dense_config'): 233,
    ('rust/crucible-server/src/cli/memory_fit.rs', 'deepseekv41_live_workspace_bytes'): 208,
    ('rust/crucible-server/src/cli/native_tokenizer.rs', 'load'): 221,
    ('rust/crucible-server/src/cli/options.rs', 'actions'): 1173,
    ('rust/crucible-server/src/cli/run.rs', 'hy4_start'): 171,
    ('rust/crucible-server/src/cli/run.rs', 'serve'): 213,
    ('rust/crucible-server/src/cli/run.rs', 'start'): 903,
    ('rust/crucible-server/src/cli/self_update.rs', 'execute_update'): 157,
    ('rust/crucible-server/src/cli/self_update.rs', 'stage_and_swap'): 202,
    ('rust/crucible-server/src/cli/uma_fit.rs', 'check_serve_uma'): 251,
    ('rust/crucible-server/src/cli/uma_fit.rs', 'dsv41_expert_sidecar_layout'): 210,
    ('rust/crucible-server/src/cli/uma_fit.rs', 'measure_storage'): 237,
    ('rust/crucible-server/src/cli/uma_fit.rs', 'recommend_with_run'): 197,
    ('rust/crucible-server/src/cli/zero_config.rs', 'check_family_uma_fit'): 274,
    ('rust/crucible-server/src/cli/zero_config.rs', 'prepare_for_backend'): 397,
    ('rust/crucible-server/src/cli/zero_config.rs', 'run_setup'): 275,
    ('rust/crucible-server/src/handler.rs', 'complete'): 162,
    ('rust/crucible-server/src/response.rs', 'conclude'): 157,
    ('rust/crucible-server/src/rpc.rs', 'control_op'): 163,
    ('rust/crucible-server/src/sched/backend.rs', 'build_job'): 263,
    ('rust/crucible-server/src/sched/backend.rs', 'phase_fields'): 179,
    ('rust/crucible-server/src/sched/batch.rs', 'admit'): 160,
    ('rust/crucible-server/src/sched/batch.rs', 'publish'): 178,
    ('rust/crucible-server/src/sched/batch.rs', 'run_command'): 366,
    ('rust/crucible-server/src/sched/batch_backend.rs', 'start_inner'): 168,
    ('rust/crucible-server/src/vision/pil/png.rs', 'call'): 186,
}

RUST_FAMILY_REF_CEILINGS: dict[str, int] = {
    'rust/crucible-chat/src/template.rs': 9,
    'rust/crucible-server/src/api.rs': 1,
    'rust/crucible-server/src/canon.rs': 1,
    'rust/crucible-server/src/cli/catalog.rs': 10,
    'rust/crucible-server/src/cli/hf_hub.rs': 1,
    'rust/crucible-server/src/cli/native.rs': 7,
    'rust/crucible-server/src/cli/native_backend.rs': 2,
    'rust/crucible-server/src/cli/native_tokenizer.rs': 20,
    'rust/crucible-server/src/cli/nemochonk.rs': 2,
    'rust/crucible-server/src/cli/rpc_startup.rs': 7,
    'rust/crucible-server/src/cli/run.rs': 16,
    'rust/crucible-server/src/cli/self_update.rs': 2,
    'rust/crucible-server/src/cli/uma_fit.rs': 42,
    'rust/crucible-server/src/cli/zero_config.rs': 19,
    'rust/crucible-server/src/handler.rs': 1,
    'rust/crucible-server/src/handler/retry.rs': 1,
    'rust/crucible-server/src/response.rs': 7,
    'rust/crucible-server/src/response/retry.rs': 2,
    'rust/crucible-server/src/responses_strict.rs': 3,
    'rust/crucible-server/src/sched/backend.rs': 13,
    'rust/crucible-server/src/sched/batch.rs': 6,
    'rust/crucible-server/src/sched/batch_backend.rs': 12,
    'rust/crucible-server/src/sched/pd.rs': 2,
    'rust/crucible-server/src/sched/prefix_admission.rs': 7,
    'rust/crucible-server/src/service.rs': 15,
    'rust/crucible-server/src/structured.rs': 3,
    'rust/crucible-server/src/structured/retry.rs': 6,
    'rust/crucible-server/src/vision/mod.rs': 1,
}

FFI_CLONE_PAIR_CEILINGS: dict[tuple[str, str], int] = {
    ('engine/ffi/deepseekv41_backend.h', 'engine/ffi/deepseekv41_ffi.hip'): 1080,
    ('engine/ffi/deepseekv41_backend.h', 'engine/ffi/glm5next_backend.h'): 140,
    ('engine/ffi/deepseekv41_backend.h', 'engine/ffi/inkling2_backend.h'): 74,
    ('engine/ffi/deepseekv41_backend.h', 'engine/ffi/muse_glimmer_backend.h'): 70,
    ('engine/ffi/deepseekv41_paged_kv.h', 'engine/ffi/glm5next_paged_kv.h'): 1305,
    ('engine/ffi/deepseekv41_paged_kv.h', 'engine/ffi/nemochonk_backend.h'): 325,
    ('engine/ffi/glm5next_backend.h', 'engine/ffi/glm5next_ffi.hip'): 197,
    ('engine/ffi/glm5next_backend.h', 'engine/ffi/inkling2_backend.h'): 933,
    ('engine/ffi/glm5next_backend.h', 'engine/ffi/inkling2_ffi.hip'): 56,
    ('engine/ffi/glm5next_backend.h', 'engine/ffi/muse_glimmer_backend.h'): 741,
    ('engine/ffi/glm5next_backend.h', 'engine/ffi/muse_glimmer_ffi.hip'): 27,
    ('engine/ffi/glm5next_ffi.hip', 'engine/ffi/inkling2_backend.h'): 81,
    ('engine/ffi/glm5next_ffi.hip', 'engine/ffi/inkling2_ffi.hip'): 120,
    ('engine/ffi/glm5next_ffi.hip', 'engine/ffi/muse_glimmer_backend.h'): 54,
    ('engine/ffi/glm5next_ffi.hip', 'engine/ffi/muse_glimmer_ffi.hip'): 81,
    ('engine/ffi/glm5next_paged_kv.h', 'engine/ffi/nemochonk_backend.h'): 430,
    ('engine/ffi/inkling2_backend.h', 'engine/ffi/inkling2_ffi.hip'): 238,
    ('engine/ffi/inkling2_backend.h', 'engine/ffi/muse_glimmer_backend.h'): 1150,
    ('engine/ffi/inkling2_backend.h', 'engine/ffi/muse_glimmer_ffi.hip'): 119,
    ('engine/ffi/inkling2_ffi.hip', 'engine/ffi/muse_glimmer_backend.h'): 88,
    ('engine/ffi/inkling2_ffi.hip', 'engine/ffi/muse_glimmer_ffi.hip'): 326,
    ('engine/ffi/muse_glimmer_backend.h', 'engine/ffi/muse_glimmer_ffi.hip'): 104,
}


@dataclass(frozen=True)
class RepoMetrics:
    file_loc: dict[str, int]
    func_loc: dict[tuple[str, str], int]
    rust_family_refs: dict[str, int]
    ffi_clones: dict[tuple[str, str], int]


# ---------------------------------------------------------------------------
# File discovery and exclusions
# ---------------------------------------------------------------------------

def _walked_files(root: Path) -> tuple[str, ...]:
    ignore = root / ".gitignore"
    patterns = [
        line.strip().strip("/")
        for line in (ignore.read_text(encoding="utf-8", errors="replace").splitlines() if ignore.is_file() else [])
        if line.strip() and not line.startswith("#")
    ]

    def ignored(rel: str) -> bool:
        parts = rel.split("/")
        if ".git" in parts or "__pycache__" in parts:
            return True
        return any(fnmatch.fnmatch(part, p) for p in patterns if "/" not in p for part in parts) or any(
            rel == p or rel.startswith(p + "/") for p in patterns if "/" in p
        )

    found = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        if not ignored(rel):
            found.append(rel)
    return tuple(sorted(found))


def tracked_files(root: Path = ROOT) -> tuple[str, ...]:
    """Return sorted repo-relative paths of tracked regular files (or non-ignored files without .git)."""
    if not (root / ".git").exists():
        return _walked_files(root)
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=True,
        capture_output=True,
    )
    out = proc.stdout.decode("utf-8", "surrogateescape")
    found = []
    for rel in out.split("\0"):
        if not rel:
            continue
        fp = root / rel
        if fp.is_file() and not fp.is_symlink():
            found.append(rel)
    return tuple(sorted(found))


def is_excluded_path(rel: str) -> bool:
    """Return True for vendored, benchmark, eval, or test paths excluded from prod ratchets."""
    parts = rel.split("/")
    if not parts:
        return True
    if parts[0] in EXCLUDED_TOP_DIRS:
        return True
    if any(seg in ("third_party", "vendor", "tests") for seg in parts[:-1]):
        return True
    name = parts[-1]
    stem = Path(name).stem
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if stem.endswith("_test") or name.endswith("_tests.rs"):
        return True
    if parts[0] == "rust":
        if any(seg in EXCLUDED_RUST_SEGMENTS for seg in parts[:-1]):
            return True
        if name in EXCLUDED_RUST_FILENAMES:
            return True
    return False


# ---------------------------------------------------------------------------
# Fast comment, string, and #[cfg(test)] lexers (newline-preserving)
# ---------------------------------------------------------------------------

_NON_NL_RE = re.compile(r"[^\n]+")


def _blank_preserve_nl(text: str) -> str:
    if "\n" not in text:
        return " " * len(text)
    return _NON_NL_RE.sub(lambda m: " " * len(m.group(0)), text)


_RUST_LEX_RE = re.compile(
    r"(?P<lcom>//[^\n]*)"
    r"|(?P<bcom>/\*)"
    r"|(?P<rstr>(?<![A-Za-z0-9_])(?:[bc])?r(#*)\")"
    r'|(?P<str>"[^"\\]*(?:\\[\s\S][^"\\]*)*")'
    r"|(?P<chr>'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|[^\n])|[^\\'\n])')"
)
_RUST_LEX_SIMPLE_RE = re.compile(
    r"//[^\n]*"
    r'|"(?:[^"\\]*(?:\\[\s\S][^"\\]*)*)"'
    r"|'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|[^\n])|[^\\'\n])'"
)
_RUST_BCOM_RE = re.compile(r"/\*|\*/")
_CFG_ATTR_START_RE = re.compile(r"#\s*(!)?\s*\[\s*cfg\s*\(")
_RUST_IF_RE = re.compile(r"if\b")
_RUST_ELSE_RE = re.compile(r"else\b")
_RUST_WHERE_ITEM_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?"
    r'(?:extern\s+(?:"[^"]*"\s+)?)?(?:fn|struct|enum|trait|impl|type|union)\b'
)
_RUST_ALL_CFG_RE = re.compile(r"^all\s*\(([\s\S]*)\)$")


def _blank_rust_string_keep_quotes(span: str) -> str:
    """Blank a normal Rust string literal's interior while keeping outer quotes as literal markers."""
    if len(span) <= 2:
        return span
    return '"' + _blank_preserve_nl(span[1:-1]) + '"'


def lex_rust(text: str) -> tuple[str, str]:
    """Return (code_with_strings, bare_without_strings), both comment-stripped and newline-preserving."""
    if "/*" not in text and 'r"' not in text and "r#" not in text:
        code_parts: list[str] = []
        bare_parts: list[str] = []
        pos = 0
        for m in _RUST_LEX_SIMPLE_RE.finditer(text):
            start = m.start()
            between = text[pos:start]
            code_parts.append(between)
            bare_parts.append(between)
            span = m.group(0)
            if span[0] == "/":
                blank = " " * len(span)
                code_parts.append(blank)
                bare_parts.append(blank)
            elif span[0] == '"':
                code_parts.append(span)
                bare_parts.append(_blank_rust_string_keep_quotes(span))
            else:
                code_parts.append(span)
                bare_parts.append(_blank_preserve_nl(span))
            pos = m.end()
        tail = text[pos:]
        code_parts.append(tail)
        bare_parts.append(tail)
        return "".join(code_parts), "".join(bare_parts)

    n = len(text)
    code_parts = []
    bare_parts = []
    pos = 0
    while pos < n:
        m = _RUST_LEX_RE.search(text, pos)
        if not m:
            tail = text[pos:]
            code_parts.append(tail)
            bare_parts.append(tail)
            break
        between = text[pos : m.start()]
        code_parts.append(between)
        bare_parts.append(between)
        kind = m.lastgroup
        if kind == "lcom":
            blank = " " * (m.end() - m.start())
            code_parts.append(blank)
            bare_parts.append(blank)
            pos = m.end()
        elif kind == "bcom":
            depth = 1
            cur = m.end()
            while depth > 0:
                bm = _RUST_BCOM_RE.search(text, cur)
                if not bm:
                    cur = n
                    break
                depth += 1 if bm.group(0) == "/*" else -1
                cur = bm.end()
            blank = _blank_preserve_nl(text[m.start() : cur])
            code_parts.append(blank)
            bare_parts.append(blank)
            pos = cur
        elif kind == "rstr":
            end_seq = '"' + m.group(4)
            end_idx = text.find(end_seq, m.end())
            end_pos = n if end_idx == -1 else end_idx + len(end_seq)
            span = text[m.start() : end_pos]
            code_parts.append(span)
            bare_parts.append(_blank_preserve_nl(span))
            pos = end_pos
        elif kind == "str":
            span = m.group(0)
            code_parts.append(span)
            bare_parts.append(_blank_rust_string_keep_quotes(span))
            pos = m.end()
        else:
            span = m.group(0)
            code_parts.append(span)
            bare_parts.append(_blank_preserve_nl(span))
            pos = m.end()
    return "".join(code_parts), "".join(bare_parts)


_SKIP_PAIR_RE = {
    "(": re.compile(r"[()]"),
    "[": re.compile(r"[\[\]]"),
    "{": re.compile(r"[{}]"),
}


def _skip_rust_balanced(text: str, start: int, open_ch: str, close_ch: str) -> int:
    pat = _SKIP_PAIR_RE[open_ch]
    depth = 1
    for m in pat.finditer(text, start + 1):
        if m.group(0) == open_ch:
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return m.end()
    return len(text)


def _split_top_level_commas(expr: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(expr[start:i].strip())
            start = i + 1
    parts.append(expr[start:].strip())
    return parts


def _is_cfg_test_expr(expr: str) -> bool:
    """Return True iff a Rust cfg(...) predicate compiles only under #[cfg(test)] (never not(test) or any(...))."""
    s = expr.strip()
    if s == "test":
        return True
    m_all = _RUST_ALL_CFG_RE.match(s)
    if m_all:
        return any(_is_cfg_test_expr(part) for part in _split_top_level_commas(m_all.group(1)))
    return False


def _consume_rust_if_else_chain(bare: str, pos: int) -> int:
    """Consume any `else if ... { ... }` and `else { ... }` branches following an annotated `if` block."""
    n = len(bare)
    i = pos
    while True:
        j = i
        while j < n and bare[j].isspace():
            j += 1
        if not _RUST_ELSE_RE.match(bare, j):
            break
        j += 4
        while j < n and bare[j].isspace():
            j += 1
        if _RUST_IF_RE.match(bare, j):
            j += 2
            ep = eb = 0
            while j < n:
                ec = bare[j]
                if ec == "(":
                    ep += 1
                elif ec == ")":
                    ep = max(0, ep - 1)
                elif ec == "[":
                    eb += 1
                elif ec == "]":
                    eb = max(0, eb - 1)
                elif ec == "{" and ep == 0 and eb == 0:
                    j = _skip_rust_balanced(bare, j, "{", "}")
                    break
                j += 1
            i = j
        elif j < n and bare[j] == "{":
            i = _skip_rust_balanced(bare, j, "{", "}")
            break
        else:
            break
    return i


def find_rust_cfg_test_spans(bare: str) -> list[tuple[int, int]]:
    """Find character spans [start, end) of all test-only #[cfg(...)] / #![cfg(...)] items in bare Rust."""
    n = len(bare)
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        m = _CFG_ATTR_START_RE.search(bare, pos)
        if not m:
            break
        start = m.start()
        is_inner = bool(m.group(1))
        close_paren_end = _skip_rust_balanced(bare, m.end() - 1, "(", ")")
        arg = bare[m.end() : close_paren_end - 1]
        k = close_paren_end
        while k < n and bare[k].isspace():
            k += 1
        if k >= n or bare[k] != "]":
            pos = close_paren_end
            continue
        attr_end = k + 1
        if not _is_cfg_test_expr(arg):
            pos = attr_end
            continue

        # Inner attribute `#![cfg(test)]`: applies to the enclosing block (until unmatched `}`) or EOF.
        if is_inner:
            depth = 0
            i = attr_end
            for bm in _BRACE_RE.finditer(bare, attr_end):
                if bm.group(0) == "{":
                    depth += 1
                else:
                    if depth == 0:
                        i = bm.start()
                        break
                    depth -= 1
            else:
                i = n
            spans.append((start, i))
            pos = i
            continue

        # Outer attribute `#[cfg(test)]`: skip stacked attributes, then consume the annotated item.
        i = attr_end
        while True:
            while i < n and bare[i].isspace():
                i += 1
            if i + 1 < n and bare[i] == "#" and bare[i + 1] == "[":
                i = _skip_rust_balanced(bare, i + 1, "[", "]")
                continue
            break
        if i >= n:
            spans.append((start, n))
            break
        if bare[i] in ("(", "["):
            after_grp = _skip_rust_balanced(bare, i, bare[i], ")" if bare[i] == "(" else "]")
            j = after_grp
            while j < n and bare[j].isspace():
                j += 1
            if bare[j : j + 2] != "=>":
                i = after_grp
                while i < n and bare[i] in (" ", "\t"):
                    i += 1
                if i < n and bare[i] in (",", ";"):
                    i += 1
                spans.append((start, i))
                pos = i
                continue
            i = j + 2

        item_start = i
        is_if = bool(_RUST_IF_RE.match(bare, item_start))
        can_have_where = bool(_RUST_WHERE_ITEM_RE.match(bare, item_start))
        in_where = False
        p_depth = b_depth = a_depth = 0
        while i < n:
            c = bare[i]
            if c == "(":
                p_depth += 1
            elif c == ")":
                p_depth = max(0, p_depth - 1)
            elif c == "[":
                b_depth += 1
            elif c == "]":
                b_depth = max(0, b_depth - 1)
            elif p_depth == 0 and b_depth == 0:
                if c == "<" and not is_if:
                    a_depth += 1
                elif c == ">" and not is_if and (i == 0 or bare[i - 1] not in ("-", "=")):
                    a_depth = max(0, a_depth - 1)
                elif (
                    can_have_where
                    and not in_where
                    and a_depth == 0
                    and c == "w"
                    and bare[i : i + 5] == "where"
                    and (i == 0 or not (bare[i - 1].isalnum() or bare[i - 1] == "_"))
                    and (i + 5 == n or not (bare[i + 5].isalnum() or bare[i + 5] == "_"))
                ):
                    in_where = True
                    i += 5
                    continue
                elif c == ";":
                    i += 1
                    break
                elif c == "," and a_depth == 0 and not in_where:
                    i += 1
                    break
                elif c == "}":
                    # Unmatched closing brace of enclosing struct/enum/match/block: stop before `}`.
                    break
                elif c == "{":
                    i = _skip_rust_balanced(bare, i, "{", "}")
                    if is_if:
                        i = _consume_rust_if_else_chain(bare, i)
                    # Struct/enum pattern before `=>` in a match arm: continue to consume arm body.
                    k_arm = i
                    while k_arm < n and bare[k_arm].isspace():
                        k_arm += 1
                    if bare[k_arm : k_arm + 2] == "=>":
                        i = k_arm + 2
                        continue
                    j = i
                    while j < n and bare[j] in (" ", "\t"):
                        j += 1
                    if j < n and bare[j] in (";", ","):
                        i = j + 1
                    break
            i += 1
        spans.append((start, i))
        pos = i
    return spans


def _blank_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    out: list[str] = []
    prev = 0
    for s, e in spans:
        if s > prev:
            out.append(text[prev:s])
        out.append(_blank_preserve_nl(text[s:e]))
        prev = e
    out.append(text[prev:])
    return "".join(out)


def _rust_cfg_test_lines(text: str, spans: list[tuple[int, int]]) -> set[int]:
    """Return 1-based line numbers fully covered by #[cfg(test)] spans."""
    if not spans:
        return set()
    test_lines: set[int] = set()
    n = len(text)
    for s, e in spans:
        # Line containing s: check if anything non-whitespace precedes s on that line.
        line_start = text.rfind("\n", 0, s) + 1
        first_line_no = text.count("\n", 0, line_start) + 1
        # Line containing e - 1 (last char inside span):
        last_char = max(s, e - 1)
        last_line_start = text.rfind("\n", 0, last_char) + 1
        last_line_end = text.find("\n", last_char)
        if last_line_end == -1:
            last_line_end = n
        last_line_no = first_line_no + text.count("\n", line_start, last_line_start)

        if first_line_no == last_line_no:
            before_ok = not text[line_start:s].strip()
            after_ok = not text[e:last_line_end].strip()
            if before_ok and after_ok:
                test_lines.add(first_line_no)
            continue

        # First line: covered iff only whitespace precedes s on that line.
        if not text[line_start:s].strip():
            test_lines.add(first_line_no)
        # All strictly interior lines are completely inside [s, e).
        if last_line_no > first_line_no + 1:
            test_lines.update(range(first_line_no + 1, last_line_no))
        # Last line: covered iff only whitespace follows e on that line (and span reaches into it).
        if e > last_line_start and not text[e:last_line_end].strip():
            test_lines.add(last_line_no)
    return test_lines


_CPP_CS_RE = re.compile(
    r"(?P<lcom>//[^\n]*)"
    r"|(?P<bcom>/\*[^*]*(?:\*(?!/)[^*]*)*\*/)"
    r'|(?P<rstr>(?<![A-Za-z0-9_])(?:u8|[uUL])?R"([^\s()\\]{0,16})\()'
    r'|(?P<str>"[^"\\]*(?:\\[\s\S][^"\\]*)*")'
    r"|(?P<dsep>(?<![A-Za-z0-9_])[0-9][0-9A-Za-z_]*'[0-9A-Za-z_']*)"
    r"|(?P<chr>'(?:\\[\s\S]|[^'\\\n])*')"
)
_CPP_CS_FAST_UNROLLED_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[^*]*(?:\*(?!/)[^*]*)*\*/"
    r'|"(?:[^"\\]*(?:\\[\s\S][^"\\]*)*)"'
    r"|'(?:\\[\s\S]|[^'\\\n])*'"
)
_CPP_CS_FAST_DSEP_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[^*]*(?:\*(?!/)[^*]*)*\*/"
    r'|"(?:[^"\\]*(?:\\[\s\S][^"\\]*)*)"'
    r"|(?<![A-Za-z0-9_])[0-9][0-9A-Za-z_]*'[0-9A-Za-z_']*"
    r"|'(?:\\[\s\S]|[^'\\\n])*'"
)
_CPP_DSEP_HINT_RE = re.compile(r"[0-9A-Fa-f]'[0-9A-Fa-f]")
_CPP_PP_RE = re.compile(r"^[ \t]*#[^\n\\]*(?:\\(?:\r?\n|.)[^\n\\]*)*", re.M)


def _cpp_fast_repl(m: re.Match[str]) -> str:
    s = m.group(0)
    if s[0].isdigit():
        return s
    return _blank_preserve_nl(s)


def strip_cpp_comments_strings(text: str) -> str:
    """Strip C++/HIP comments and string/char literals (including R\"delim(...)delim\") keeping newlines."""
    if 'R"' not in text:
        if _CPP_DSEP_HINT_RE.search(text):
            return _CPP_CS_FAST_DSEP_RE.sub(_cpp_fast_repl, text)
        return _CPP_CS_FAST_UNROLLED_RE.sub(lambda m: _blank_preserve_nl(m.group(0)), text)
    n = len(text)
    out: list[str] = []
    pos = 0
    while pos < n:
        m = _CPP_CS_RE.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        kind = m.lastgroup
        if kind == "dsep":
            out.append(m.group(0))
            pos = m.end()
        elif kind == "rstr":
            end_seq = ")" + m.group(4) + '"'
            end_idx = text.find(end_seq, m.end())
            end_pos = n if end_idx == -1 else end_idx + len(end_seq)
            out.append(_blank_preserve_nl(text[m.start() : end_pos]))
            pos = end_pos
        else:
            out.append(_blank_preserve_nl(m.group(0)))
            pos = m.end()
    return "".join(out)


def blank_cpp_preprocessor(no_cs: str) -> str:
    """Blank preprocessor directives (including backslash-continued macros) preserving newlines."""
    return _CPP_PP_RE.sub(lambda m: _blank_preserve_nl(m.group(0)), no_cs)


# ---------------------------------------------------------------------------
# Shared bracket matcher + disambiguation helper
# ---------------------------------------------------------------------------

_DELIM_RE = re.compile(r"[;()\[\]{}]")
_BRACE_RE = re.compile(r"[{}]")


def _build_brace_map(code: str) -> dict[int, int]:
    """Map every opening { offset to its matching closing } offset in one fast O(n) pass."""
    stack: list[int] = []
    matches: dict[int, int] = {}
    for m in _BRACE_RE.finditer(code):
        if m.group(0) == "{":
            stack.append(m.start())
        elif stack:
            matches[stack.pop()] = m.start()
    return matches


def _find_matching_delim(code: str, start: int, open_ch: str) -> int:
    pat = _SKIP_PAIR_RE[open_ch]
    depth = 1
    for m in pat.finditer(code, start + 1):
        if m.group(0) == open_ch:
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return m.start()
    return len(code) - 1


def _disambiguate_names(raw_funcs: list[tuple[str, int]]) -> dict[str, int]:
    """Map function names in one file to lengths, suffixing #2, #3 for duplicate/overloaded names."""
    counts: dict[str, int] = {}
    out: dict[str, int] = {}
    for name, length in raw_funcs:
        idx = counts.get(name, 0) + 1
        counts[name] = idx
        key = name if idx == 1 else f"{name}#{idx}"
        out[key] = length
    return out


# ---------------------------------------------------------------------------
# Check 2: Rust and C++/HIP production function parsers
# ---------------------------------------------------------------------------

_RUST_FN_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RUST_SIG_DELIM_RE = re.compile(r"[()\[\]<>{};]")


def parse_rust_functions(
    bare_prod: str,
    cfg_test_lines: set[int],
    braces: dict[int, int] | None = None,
) -> dict[str, int]:
    """Parse top-level and impl/mod Rust production functions, returning {fn_name: prod_lines}."""
    n = len(bare_prod)
    braces = braces if braces is not None else _build_brace_map(bare_prod)
    raw: list[tuple[str, int]] = []
    pos = 0
    line_cur = 1
    off_cur = 0

    def line_at(target: int) -> int:
        nonlocal line_cur, off_cur
        if target >= off_cur:
            line_cur += bare_prod.count("\n", off_cur, target)
        else:
            line_cur -= bare_prod.count("\n", target, off_cur)
        off_cur = target
        return line_cur

    while True:
        m = _RUST_FN_RE.search(bare_prod, pos)
        if not m:
            break
        name = m.group(1)
        fn_start = m.start()
        i = m.end()
        while i < n and bare_prod[i].isspace():
            i += 1
        if i < n and bare_prod[i] == "<":
            depth = 1
            i += 1
            while i < n and depth > 0:
                if bare_prod[i] == "<":
                    depth += 1
                elif bare_prod[i] == ">" and bare_prod[i - 1] not in ("-", "="):
                    depth -= 1
                i += 1
            while i < n and bare_prod[i].isspace():
                i += 1
        if i >= n or bare_prod[i] != "(":
            pos = m.end()
            continue
        paren_close = _find_matching_delim(bare_prod, i, "(")
        i = paren_close + 1
        p_d = b_d = a_d = 0
        body_open = -1
        for sm in _RUST_SIG_DELIM_RE.finditer(bare_prod, i):
            ch = sm.group(0)
            sp = sm.start()
            if ch == "(":
                p_d += 1
            elif ch == ")":
                p_d = max(0, p_d - 1)
            elif ch == "[":
                b_d += 1
            elif ch == "]":
                b_d = max(0, b_d - 1)
            elif ch == "<":
                a_d += 1
            elif ch == ">":
                if sp > 0 and bare_prod[sp - 1] == "-":
                    continue
                a_d = max(0, a_d - 1)
            elif p_d == 0 and b_d == 0 and a_d == 0:
                if ch == ";":
                    i = sp + 1
                    break
                if ch == "{":
                    body_open = sp
                    break
        if body_open == -1:
            pos = max(pos + 1, i)
            continue
        body_close = braces.get(body_open)
        if body_close is None:
            pos = body_open + 1
            continue
        sl = line_at(fn_start)
        el = line_at(body_close)
        test_in_span = sum(1 for ln in cfg_test_lines if sl <= ln <= el) if cfg_test_lines else 0
        raw.append((name, el - sl + 1 - test_in_span))
        pos = body_close + 1
    return _disambiguate_names(raw)


_CPP_CONTROL = frozenset({
    "if", "else", "for", "while", "switch", "catch", "do", "try", "requires",
    "sizeof", "alignof", "decltype", "static_assert", "return", "co_await", "co_return", "co_yield",
})
_CPP_NON_FN_CALLEES = _CPP_CONTROL | frozenset({"__launch_bounds__", "__attribute__", "alignas", "noexcept"})
_CPP_ACCESS_RE = re.compile(r"(?:public|private|protected)\s*:\s*")
_CPP_TEMPLATE_RE = re.compile(r"template\s*<")
_CPP_PREFIX_ATTR_RE = re.compile(r"(?:alignas|__attribute__)\s*\(")
_CPP_TYPEDEF_RE = re.compile(r"typedef\b\s*")
_CPP_NS_RE = re.compile(r"(?:inline\s+)?namespace\b(?:\s+([A-Za-z_][A-Za-z0-9_:]*))?\s*$")
_CPP_EXTERN_RE = re.compile(r"extern\s*$")
_CPP_ENUM_RE = re.compile(r"enum\b")
_CPP_TYPE_ATTR_RE = re.compile(r"(?:alignas\s*\([^)]*\)|__attribute__\s*\(\([^)]*\)\))")
_CPP_TYPE_RE = re.compile(
    r"(?:struct|class|union)\b(?:\s+(?:alignas\s*\([^)]*\)|__attribute__\s*\(\([^)]*\)\)|\[\[[^\]]*\]\]))*"
    r"\s*(?:([A-Za-z_][A-Za-z0-9_:]*))?\s*(?:final\s*)?(?::[^{()]*)?$"
)
_CPP_OP_EQ_PREFIX_RE = re.compile(r"\boperator\s*(?:<<|>>|[+\-*/%&|^!<>]=?)?$")
_CPP_OP_RE = re.compile(
    r"((?:[A-Za-z_][A-Za-z0-9_]*::)*operator\s*"
    r"(?:\(\s*\)|\[\s*\]|<=>|<<=|>>=|<=|>=|==|!=|&&|\|\||->\*|->|<<|>>|\+\+|--|[+\-*/%&|^~!=<>]=?|[+\-*/%&|^~!=<>,]))\s*$"
)
_CPP_FNPTR_RE = re.compile(
    r"^\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*[*&]\s*(?:const\s+|volatile\s+)*"
    r"((?:[A-Za-z_][A-Za-z0-9_]*::)*[A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_CPP_ID_RE = re.compile(r"((?:[A-Za-z_][A-Za-z0-9_]*::)*~?[A-Za-z_][A-Za-z0-9_]*)\s*$")
_CPP_COLON_RE = re.compile(r"(?<!:):(?!:)")
_CPP_HDR_DELIM_RE = re.compile(r"[<>()\[\]=:-]")


def _strip_cpp_decl_prefix(header: str, base_offset: int) -> tuple[str, int]:
    stripped = header.lstrip()
    offset = base_offset + (len(header) - len(stripped))
    while True:
        ma = _CPP_ACCESS_RE.match(stripped)
        if ma:
            offset += ma.end()
            stripped = stripped[ma.end() :]
            continue
        if _CPP_TEMPLATE_RE.match(stripped):
            lt = stripped.find("<")
            depth = 1
            k = lt + 1
            while k < len(stripped) and depth > 0:
                if stripped[k] == "<":
                    depth += 1
                elif stripped[k] == ">":
                    depth -= 1
                k += 1
            rem = stripped[k:].lstrip()
            offset += len(stripped) - len(rem)
            stripped = rem
            continue
        if stripped.startswith("[["):
            end_sq = _find_matching_delim(stripped, 0, "[") + 1
            rem = stripped[end_sq:].lstrip()
            offset += len(stripped) - len(rem)
            stripped = rem
            continue
        mp = _CPP_PREFIX_ATTR_RE.match(stripped)
        if mp:
            end_p = _find_matching_delim(stripped, mp.end() - 1, "(") + 1
            rem = stripped[end_p:].lstrip()
            offset += len(stripped) - len(rem)
            stripped = rem
            continue
        mt = _CPP_TYPEDEF_RE.match(stripped)
        if mt:
            offset += mt.end()
            stripped = stripped[mt.end() :]
            continue
        break
    return stripped, offset


def _extract_cpp_fn_header(h_work: str) -> tuple[str, int, int] | None:
    """Return (fn_name, name_rel_offset, paren_end) or None if h_work is not a function header."""
    top_parens: list[tuple[int, int]] = []
    p_d = a_d = b_d = 0
    pos = 0
    n = len(h_work)
    stop_paren_collect = False
    while pos < n:
        m = _CPP_HDR_DELIM_RE.search(h_work, pos)
        if not m:
            break
        ch = m.group(0)
        k = m.start()
        if ch == "<":
            a_d += 1
            pos = k + 1
        elif ch == ">":
            if k > 0 and h_work[k - 1] == "-":
                pos = k + 1
                continue
            a_d = max(0, a_d - 1)
            pos = k + 1
        elif ch == "[":
            b_d += 1
            pos = k + 1
        elif ch == "]":
            b_d = max(0, b_d - 1)
            pos = k + 1
        elif ch == "(":
            if p_d == 0 and a_d == 0 and b_d == 0:
                depth = 1
                j = k + 1
                while j < n and depth > 0:
                    if h_work[j] == "(":
                        depth += 1
                    elif h_work[j] == ")":
                        depth -= 1
                    j += 1
                end_p = j - 1
                if not stop_paren_collect:
                    top_parens.append((k, end_p))
                pos = j
                continue
            p_d += 1
            pos = k + 1
        elif ch == ")":
            p_d = max(0, p_d - 1)
            pos = k + 1
        elif ch == "=" and p_d == 0 and a_d == 0 and b_d == 0:
            prev = h_work[:k].rstrip()
            if not _CPP_OP_EQ_PREFIX_RE.search(prev) and (k + 1 >= n or h_work[k + 1] != "="):
                return None
            pos = k + 1
        elif ch == ":" and p_d == 0 and a_d == 0 and b_d == 0:
            if (k == 0 or h_work[k - 1] != ":") and (k + 1 >= n or h_work[k + 1] != ":"):
                if top_parens:
                    stop_paren_collect = True
            pos = k + 1
        elif ch == "-" and p_d == 0 and a_d == 0 and b_d == 0:
            if k + 1 < n and h_work[k + 1] == ">" and top_parens:
                prev = h_work[:k].rstrip()
                if not prev.endswith("operator"):
                    stop_paren_collect = True
            pos = k + 1
        else:
            pos = k + 1

    if not top_parens:
        return None

    last_valid: tuple[str, int, int] | None = None
    for idx, (ps, pe) in enumerate(top_parens):
        # Stop before any `requires (...)` clause once we have already found the function header.
        before = h_work[:ps].rstrip()
        if last_valid is not None and re.search(r"\brequires\b", h_work[last_valid[2] + 1 : ps]):
            break
        # Function-pointer / reference-to-function return type: `int (*get_handler(int))(int)`.
        inner = h_work[ps + 1 : pe]
        m_fp = _CPP_FNPTR_RE.match(inner)
        if m_fp:
            cand = m_fp.group(1)
            leaf = cand.rsplit("::", 1)[-1]
            if leaf not in _CPP_NON_FN_CALLEES:
                eff_pe = pe
                if idx + 1 < len(top_parens) and not h_work[pe + 1 : top_parens[idx + 1][0]].strip():
                    eff_pe = top_parens[idx + 1][1]
                last_valid = (cand, ps + 1 + m_fp.start(1), eff_pe)
                continue
        if not before or before.endswith(("]", ")")):
            continue
        b_clean = before
        if b_clean.endswith(">"):
            depth = 1
            q = len(b_clean) - 2
            while q >= 0 and depth > 0:
                if b_clean[q] == ">":
                    depth += 1
                elif b_clean[q] == "<":
                    depth -= 1
                q -= 1
            b_clean = b_clean[: q + 1].rstrip()
        m_op = _CPP_OP_RE.search(b_clean)
        if m_op:
            cand = re.sub(r"\s+", "", m_op.group(1))
            cand_pos = m_op.start(1)
        else:
            m_id = _CPP_ID_RE.search(b_clean)
            if not m_id:
                continue
            cand = m_id.group(1)
            cand_pos = m_id.start(1)
        leaf = cand.rsplit("::", 1)[-1]
        if leaf in _CPP_NON_FN_CALLEES:
            continue
        last_valid = (cand, cand_pos, pe)
    return last_valid


def parse_cpp_functions(code: str) -> dict[str, int]:
    """Parse C++/HIP functions and methods from comment/string/preprocessor-stripped code."""
    braces = _build_brace_map(code)
    raw: list[tuple[str, int]] = []
    line_cur = 1
    off_cur = 0

    def line_at(target: int) -> int:
        nonlocal line_cur, off_cur
        if target >= off_cur:
            line_cur += code.count("\n", off_cur, target)
        else:
            line_cur -= code.count("\n", target, off_cur)
        off_cur = target
        return line_cur

    def walk(start: int, end: int, scope: list[str]) -> None:
        i = start
        stmt_start = start
        while i < end:
            m = _DELIM_RE.search(code, i, end)
            if not m:
                break
            ch = m.group(0)
            pos = m.start()
            if ch == ";":
                i = pos + 1
                stmt_start = i
                continue
            if ch in ("(", "["):
                i = _find_matching_delim(code, pos, ch) + 1
                continue
            if ch != "{":
                i = pos + 1
                stmt_start = i
                continue
            close = braces.get(pos)
            if close is None or close > end:
                break
            h_work, w_off = _strip_cpp_decl_prefix(code[stmt_start:pos], stmt_start)
            if _CPP_EXTERN_RE.fullmatch(h_work):
                walk(pos + 1, close, scope)
                i = close + 1
                stmt_start = i
                continue
            m_ns = _CPP_NS_RE.match(h_work)
            if m_ns:
                ns_name = m_ns.group(1)
                walk(pos + 1, close, scope + ([ns_name] if ns_name else []))
                i = close + 1
                stmt_start = i
                continue
            if _CPP_ENUM_RE.match(h_work) and "(" not in _CPP_TYPE_ATTR_RE.sub("", h_work):
                i = close + 1
                stmt_start = i
                continue
            m_cls = _CPP_TYPE_RE.match(h_work)
            if m_cls and "(" not in _CPP_TYPE_ATTR_RE.sub("", h_work):
                cls_name = m_cls.group(1)
                walk(pos + 1, close, scope + ([cls_name] if cls_name else []))
                i = close + 1
                stmt_start = i
                continue
            extracted = _extract_cpp_fn_header(h_work)
            if extracted is None:
                i = close + 1
                stmt_start = i
                continue
            fn_name, name_pos, paren_end = extracted
            # Constructor member brace-init (`Foo() : a{1}, b{2} { ... }`): skip init brace, stay in header.
            after_paren = h_work[paren_end + 1 :]
            colon_m = _CPP_COLON_RE.search(after_paren)
            if colon_m:
                tail = after_paren[colon_m.end() :].rstrip()
                if re.search(r"[A-Za-z0-9_>]\s*$", tail) and not re.search(
                    r"(?:\)|\}|\b(?:const|override|final|noexcept))\s*$", tail
                ):
                    i = close + 1
                    continue
            qual = fn_name if "::" in fn_name else ("::".join(scope + [fn_name]) if scope else fn_name)
            sl = line_at(w_off + name_pos)
            el = line_at(close)
            raw.append((qual, el - sl + 1))
            i = close + 1
            stmt_start = i

    walk(0, len(code), [])
    return _disambiguate_names(raw)


# ---------------------------------------------------------------------------
# Check 3: Rust FamilyId / arch == / control-flow literal scatter
# ---------------------------------------------------------------------------

_FAMILY_NAMES = (
    "flashnext", "qwen4", "nemochonk", "glm5next", "deepseekv41", "inkling2", "muse_glimmer", "hy4",
    "glm5_next", "deepseek_v41", "inkling2_loop", "qwen4_moe", "qwen4_exp", "qwen4_dense", "hy_v4_flash",
)
_FAM_LIT_ALT = "|".join(_FAMILY_NAMES)
_DIRECT_FAMILY_RE = re.compile(
    r"\b(?:arch|family)\s*[!=]=(?:\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*(?:FamilyId|ModelFamily)::)?"
    r"|\b(?:FamilyId|ModelFamily)::"
)
_LIT_STR_RE = re.compile(r'"(?:' + _FAM_LIT_ALT + r')"')
_CMP_RHS_RE = re.compile(r'[!=]=\s*(?:Some\s*\(\s*)?"(?:' + _FAM_LIT_ALT + r')"')
_CMP_LHS_RE = re.compile(r'"(?:' + _FAM_LIT_ALT + r')"\s*[!=]=')
_LHS_ARCH_FAM_RE = re.compile(r"\b(?:arch|family)$")
_FLAG_CALL_RE = re.compile(r'\.flag\s*\(\s*"(?:' + _FAM_LIT_ALT + r')"\s*\)')
_MATCHES_MACRO_RE = re.compile(r"\bmatches!\s*\(")
_ARROW_RE = re.compile(r"=>")
_RUST_BLOCK_KW = frozenset({
    "else", "loop", "unsafe", "async", "try", "do", "match", "if", "while", "for", "return", "break", "yield",
})
_RUST_TRAILING_IDENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)$")
_FAMILY_FAST_HINT_RE = re.compile(
    r"FamilyId::|ModelFamily::|\b(?:arch|family)\s*[!=]=|\"(?:" + _FAM_LIT_ALT + r")\""
)


def _is_exact_rust_str_lit(bare_prod: str, lit_m: re.Match[str]) -> bool:
    """Return True iff lit_m spans a standalone Rust string literal (not text inside a raw or larger string)."""
    return bare_prod[lit_m.start()] == '"' and bare_prod[lit_m.end() - 1] == '"'


def _find_top_level_comma(bare_prod: str, start: int, end: int) -> int:
    p_d = b_d = br_d = 0
    for i in range(start, end):
        ch = bare_prod[i]
        if ch == "(":
            p_d += 1
        elif ch == ")":
            p_d = max(0, p_d - 1)
        elif ch == "[":
            b_d += 1
        elif ch == "]":
            b_d = max(0, b_d - 1)
        elif ch == "{":
            br_d += 1
        elif ch == "}":
            br_d = max(0, br_d - 1)
        elif ch == "," and p_d == 0 and b_d == 0 and br_d == 0:
            return i
    return -1


def _is_struct_pattern_brace(bare_prod: str, open_br: int) -> bool:
    """Return True iff `{` at open_br begins a Rust struct/variant pattern (e.g. `Cfg { ... }`), not a block."""
    before = bare_prod[max(0, open_br - 48) : open_br].rstrip()
    if not before or before.endswith("=>"):
        return False
    m_id = _RUST_TRAILING_IDENT_RE.search(before)
    return bool(m_id and m_id.group(1) not in _RUST_BLOCK_KW)


def count_rust_family_refs(
    code_prod: str,
    bare_prod: str,
    braces: dict[int, int] | None = None,
) -> int:
    """Count production Rust family checks outside comments, strings, and #[cfg(test)]."""
    if not _FAMILY_FAST_HINT_RE.search(code_prod):
        return 0
    count = len(_DIRECT_FAMILY_RE.findall(bare_prod))
    if _LIT_STR_RE.search(code_prod) is None:
        return count
    counted_lits: set[int] = set()

    for m in _CMP_RHS_RE.finditer(code_prod):
        if bare_prod[m.start() : m.start() + 2] not in ("==", "!="):
            continue
        prefix = bare_prod[max(0, m.start() - 40) : m.start()].rstrip()
        if _LHS_ARCH_FAM_RE.search(prefix):
            continue
        lit_m = _LIT_STR_RE.search(code_prod, m.start(), m.end())
        if lit_m and _is_exact_rust_str_lit(bare_prod, lit_m) and lit_m.start() not in counted_lits:
            counted_lits.add(lit_m.start())
            count += 1

    for m in _CMP_LHS_RE.finditer(code_prod):
        if bare_prod[m.end() - 2 : m.end()] not in ("==", "!="):
            continue
        lit_m = _LIT_STR_RE.search(code_prod, m.start(), m.end())
        if lit_m and _is_exact_rust_str_lit(bare_prod, lit_m) and lit_m.start() not in counted_lits:
            counted_lits.add(lit_m.start())
            count += 1

    if "matches!" in bare_prod:
        for m in _MATCHES_MACRO_RE.finditer(bare_prod):
            open_p = m.end() - 1
            if bare_prod[open_p] != "(":
                continue
            close_p = _find_matching_delim(bare_prod, open_p, "(")
            if bare_prod[close_p] != ")":
                continue
            comma = _find_top_level_comma(bare_prod, open_p + 1, close_p)
            if comma == -1:
                continue
            for lit_m in _LIT_STR_RE.finditer(code_prod, comma + 1, close_p):
                if _is_exact_rust_str_lit(bare_prod, lit_m) and lit_m.start() not in counted_lits:
                    counted_lits.add(lit_m.start())
                    count += 1

    # Match arm patterns before `=>` (supports single-line, multi-line `|`, and struct patterns).
    if "=>" in bare_prod:
        brace_map = braces if braces is not None else _build_brace_map(bare_prod)
        close_to_open = {v: k for k, v in brace_map.items()}
        for m in _ARROW_RE.finditer(bare_prod):
            arrow = m.start()
            p_d = b_d = br_d = 0
            pat_start = arrow
            i = arrow - 1
            while i >= 0:
                ch = bare_prod[i]
                if ch == ")":
                    p_d += 1
                elif ch == "(":
                    if p_d == 0 and br_d == 0:
                        pat_start = i + 1
                        break
                    p_d = max(0, p_d - 1)
                elif ch == "]":
                    b_d += 1
                elif ch == "[":
                    if b_d == 0 and br_d == 0:
                        pat_start = i + 1
                        break
                    b_d = max(0, b_d - 1)
                elif ch == "}" and p_d == 0 and b_d == 0:
                    if br_d == 0:
                        open_br = close_to_open.get(i)
                        if open_br is not None and _is_struct_pattern_brace(bare_prod, open_br):
                            br_d += 1
                        else:
                            pat_start = i + 1
                            break
                    else:
                        br_d += 1
                elif ch == "{" and p_d == 0 and b_d == 0:
                    if br_d == 0:
                        pat_start = i + 1
                        break
                    br_d -= 1
                elif p_d == 0 and b_d == 0 and br_d == 0 and ch in (";", ","):
                    pat_start = i + 1
                    break
                pat_start = i
                i -= 1
            pat_bare = bare_prod[pat_start:arrow]
            guard_m = re.search(r"\bif\b", pat_bare)
            scan_end = pat_start + guard_m.start() if guard_m else arrow
            for lit_m in _LIT_STR_RE.finditer(code_prod, pat_start, scan_end):
                if _is_exact_rust_str_lit(bare_prod, lit_m) and lit_m.start() not in counted_lits:
                    counted_lits.add(lit_m.start())
                    count += 1

    for m in _FLAG_CALL_RE.finditer(code_prod):
        if bare_prod[m.start() : m.start() + 5] != ".flag" or bare_prod[m.end() - 1] != ")":
            continue
        lit_m = _LIT_STR_RE.search(code_prod, m.start(), m.end())
        if lit_m and _is_exact_rust_str_lit(bare_prod, lit_m) and lit_m.start() not in counted_lits:
            counted_lits.add(lit_m.start())
            count += 1

    return count


# ---------------------------------------------------------------------------
# Check 4: Cross-file engine/ffi/ token-clone winnowing
# ---------------------------------------------------------------------------

_CPP_TOK_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9][0-9A-Za-z_'.]*"
    r"|::|->|<<=|>>=|<=|>=|==|!=|&&|\|\||<<|>>|\+\+|--"
    r"|[+\-*/%&|^~!=<>?:;,.()\[\]{}]"
)
_ROLL_BASE = 1315423911
_ROLL_MASK = (1 << 64) - 1


def ffi_winnow_shingles(
    no_cs: str,
    k: int = FFI_CLONE_SHINGLE_TOKENS,
    w: int = FFI_CLONE_WINNOW_WINDOW,
    tok_cache: dict[str, int] | None = None,
) -> tuple[list[str], dict[int, int]]:
    """Return (tokens, {winnowed_64bit_hash: start_idx}) for deterministic, phase-invariant shingling."""
    toks = _CPP_TOK_RE.findall(no_cs)
    n = len(toks) - k + 1
    if n <= 0:
        return toks, {}
    cache = tok_cache if tok_cache is not None else {}
    crc = zlib.crc32
    th = [
        cache[t] if t in cache else cache.setdefault(t, crc(t.encode("utf-8")) & 0xFFFFFFFF)
        for t in toks
    ]
    base = _ROLL_BASE
    mask = _ROLL_MASK
    pow_k = pow(base, k, 1 << 64)
    h = 0
    for j in range(k):
        h = (h * base + th[j]) & mask

    # Monotonic deque O(n) winnowing combined directly with rolling hash computation.
    dq: deque[tuple[int, int]] = deque([(h, 0)])
    selected: dict[int, int] = {}
    win = min(w, n)
    if win == 1:
        selected[h] = 0
    dq_pop = dq.pop
    dq_popleft = dq.popleft
    dq_append = dq.append
    for i in range(1, n):
        h = (h * base - th[i - 1] * pow_k + th[i + k - 1]) & mask
        while dq and dq[-1][0] >= h:
            dq_pop()
        dq_append((h, i))
        if dq[0][1] <= i - win:
            dq_popleft()
        if i >= win - 1:
            hv, idx = dq[0]
            if hv not in selected:
                selected[hv] = idx
    return toks, selected


def _pairwise_clones(
    shingles_by_file: dict[str, tuple[list[str], dict[int, int]]],
    k: int = FFI_CLONE_SHINGLE_TOKENS,
) -> dict[tuple[str, str], int]:
    names = sorted(shingles_by_file)
    pairs: dict[tuple[str, str], int] = {}
    for i, a in enumerate(names):
        toks_a, map_a = shingles_by_file[a]
        if not map_a:
            continue
        keys_a = map_a.keys()
        for b in names[i + 1 :]:
            toks_b, map_b = shingles_by_file[b]
            if not map_b:
                continue
            common = keys_a & map_b.keys()
            if len(common) < FFI_CLONE_MIN_BLOCKS:
                continue
            # Verify exact k-token equality on intersecting hashes so 64-bit collisions never count.
            exact = sum(
                1
                for hv in common
                if toks_a[map_a[hv] : map_a[hv] + k] == toks_b[map_b[hv] : map_b[hv] + k]
            )
            if exact >= FFI_CLONE_MIN_BLOCKS:
                pairs[(a, b)] = exact
    return pairs


# ---------------------------------------------------------------------------
# Unified and per-check repository scanners
# ---------------------------------------------------------------------------

def scan_all(root: Path = ROOT, tracked: tuple[str, ...] | None = None) -> RepoMetrics:
    """Scan all four maintainability metrics in a single pass per file."""
    files = tracked if tracked is not None else tracked_files(root)
    file_loc: dict[str, int] = {}
    func_loc: dict[tuple[str, str], int] = {}
    rust_family_refs: dict[str, int] = {}
    ffi_shingles: dict[str, tuple[list[str], dict[int, int]]] = {}
    tok_cache: dict[str, int] = {}

    for rel in files:
        if is_excluded_path(rel):
            continue
        suffix = Path(rel).suffix
        need_loc = rel.startswith(FILE_LOC_PREFIXES) and suffix in FILE_LOC_SUFFIXES
        need_rust_fn = rel.startswith(RUST_PROD_PREFIXES) and suffix == ".rs"
        need_rust_fam = need_rust_fn and rel != RUST_FAMILY_TABLE_PATH
        need_cpp_fn = (rel.startswith(CPP_FUNC_PREFIXES) or rel in CPP_FUNC_EXTRA_FILES) and suffix in CPP_SUFFIXES
        need_ffi_clone = rel.startswith(FFI_PREFIX) and suffix in CPP_SUFFIXES
        if not (need_loc or need_rust_fn or need_rust_fam or need_cpp_fn or need_ffi_clone):
            continue

        text = (root / rel).read_text(encoding="utf-8", errors="replace")

        if suffix == ".rs":
            if not (need_rust_fn or need_rust_fam) and "cfg" not in text:
                if need_loc:
                    file_loc[rel] = len(text.splitlines())
                continue
            code, bare = lex_rust(text)
            spans = find_rust_cfg_test_spans(bare) if "cfg" in bare else []
            cfg_lines = _rust_cfg_test_lines(bare, spans)
            if need_loc:
                file_loc[rel] = len(text.splitlines()) - len(cfg_lines)
            if need_rust_fn or need_rust_fam:
                bare_prod = _blank_spans(bare, spans)
                rust_braces = _build_brace_map(bare_prod)
                if need_rust_fn:
                    for fn_name, length in parse_rust_functions(bare_prod, cfg_lines, rust_braces).items():
                        func_loc[(rel, fn_name)] = length
                if need_rust_fam:
                    code_prod = _blank_spans(code, spans)
                    refs = count_rust_family_refs(code_prod, bare_prod, rust_braces)
                    if refs > 0:
                        rust_family_refs[rel] = refs
        elif suffix in CPP_SUFFIXES:
            if need_loc:
                file_loc[rel] = len(text.splitlines())
            if need_cpp_fn or need_ffi_clone:
                no_cs = strip_cpp_comments_strings(text)
                if need_ffi_clone:
                    ffi_shingles[rel] = ffi_winnow_shingles(no_cs, tok_cache=tok_cache)
                if need_cpp_fn:
                    stripped = blank_cpp_preprocessor(no_cs)
                    for fn_name, length in parse_cpp_functions(stripped).items():
                        func_loc[(rel, fn_name)] = length
        elif need_loc:
            file_loc[rel] = len(text.splitlines())

    return RepoMetrics(
        file_loc=file_loc,
        func_loc=func_loc,
        rust_family_refs=rust_family_refs,
        ffi_clones=_pairwise_clones(ffi_shingles),
    )


def scan_file_loc(root: Path = ROOT, tracked: tuple[str, ...] | None = None) -> dict[str, int]:
    return scan_all(root, tracked).file_loc


def scan_func_loc(root: Path = ROOT, tracked: tuple[str, ...] | None = None) -> dict[tuple[str, str], int]:
    return scan_all(root, tracked).func_loc


def scan_rust_family_refs(root: Path = ROOT, tracked: tuple[str, ...] | None = None) -> dict[str, int]:
    return scan_all(root, tracked).rust_family_refs


def scan_ffi_clones(root: Path = ROOT, tracked: tuple[str, ...] | None = None) -> dict[tuple[str, str], int]:
    return scan_all(root, tracked).ffi_clones


# ---------------------------------------------------------------------------
# Ratchet evaluators (violations, stale entries)
# ---------------------------------------------------------------------------

def check_file_loc(
    measured: dict[str, int],
    ceilings: dict[str, int] = FILE_LOC_CEILINGS,
) -> tuple[list[str], list[str]]:
    violations: list[str] = []
    stale: list[str] = []
    for rel, loc in sorted(measured.items()):
        if rel in ceilings:
            if loc > ceilings[rel]:
                violations.append(f"{rel}: {loc} prod LOC exceeds ceiling {ceilings[rel]}")
        elif loc > FILE_LOC_LIMIT:
            violations.append(f"{rel}: {loc} prod LOC exceeds {FILE_LOC_LIMIT} limit (unlisted)")
    for rel, ceiling in sorted(ceilings.items()):
        loc = measured.get(rel)
        if loc is None:
            stale.append(f"{rel}: file gone (ceiling {ceiling}); remove entry from FILE_LOC_CEILINGS")
        elif loc <= FILE_LOC_LIMIT:
            stale.append(
                f"{rel}: {loc} prod LOC is <= {FILE_LOC_LIMIT} (ceiling {ceiling}); remove entry from FILE_LOC_CEILINGS"
            )
        elif ceiling - loc > FILE_LOC_STALE_DROP:
            stale.append(
                f"{rel}: {loc} prod LOC is {ceiling - loc} below ceiling {ceiling} (> {FILE_LOC_STALE_DROP}); "
                f"lower ceiling to {loc}"
            )
    return violations, stale


def check_func_loc(
    measured: dict[tuple[str, str], int],
    ceilings: dict[tuple[str, str], int] = FUNC_LOC_CEILINGS,
) -> tuple[list[str], list[str]]:
    violations: list[str] = []
    stale: list[str] = []
    for key, loc in sorted(measured.items()):
        rel, fn_name = key
        if key in ceilings:
            if loc > ceilings[key]:
                violations.append(f"{rel}::{fn_name}: {loc} lines exceeds ceiling {ceilings[key]}")
        elif loc > FUNC_LOC_LIMIT:
            violations.append(f"{rel}::{fn_name}: {loc} lines exceeds {FUNC_LOC_LIMIT} limit (unlisted)")
    for key, ceiling in sorted(ceilings.items()):
        rel, fn_name = key
        loc = measured.get(key)
        if loc is None:
            stale.append(f"{rel}::{fn_name}: function removed (ceiling {ceiling}); remove entry from FUNC_LOC_CEILINGS")
        elif loc <= FUNC_LOC_LIMIT:
            stale.append(
                f"{rel}::{fn_name}: {loc} lines is <= {FUNC_LOC_LIMIT} (ceiling {ceiling}); "
                f"remove entry from FUNC_LOC_CEILINGS"
            )
        elif ceiling - loc >= FUNC_LOC_STALE_DROP:
            stale.append(
                f"{rel}::{fn_name}: {loc} lines is {ceiling - loc} below ceiling {ceiling} (>= {FUNC_LOC_STALE_DROP}); "
                f"lower ceiling to {loc}"
            )
    return violations, stale


def check_rust_family_refs(
    measured: dict[str, int],
    ceilings: dict[str, int] = RUST_FAMILY_REF_CEILINGS,
) -> tuple[list[str], list[str]]:
    violations: list[str] = []
    stale: list[str] = []
    for rel, count in sorted(measured.items()):
        if count <= 0:
            continue
        if rel in ceilings:
            if count > ceilings[rel]:
                violations.append(f"{rel}: {count} family refs exceeds ceiling {ceilings[rel]}")
        else:
            violations.append(f"{rel}: {count} family refs outside {RUST_FAMILY_TABLE_PATH} (unlisted)")
    for rel, ceiling in sorted(ceilings.items()):
        count = measured.get(rel, 0)
        if count == 0:
            stale.append(f"{rel}: 0 family refs (ceiling {ceiling}); remove entry from RUST_FAMILY_REF_CEILINGS")
        elif count < ceiling:
            stale.append(
                f"{rel}: {count} family refs is below ceiling {ceiling}; lower ceiling to {count}"
            )
    return violations, stale


def check_ffi_clones(
    measured: dict[tuple[str, str], int],
    ceilings: dict[tuple[str, str], int] = FFI_CLONE_PAIR_CEILINGS,
) -> tuple[list[str], list[str]]:
    violations: list[str] = []
    stale: list[str] = []
    for pair, blocks in sorted(measured.items()):
        a, b = pair
        if pair in ceilings:
            if blocks > ceilings[pair]:
                violations.append(f"{a} <-> {b}: {blocks} shared blocks exceeds ceiling {ceilings[pair]}")
        elif blocks >= FFI_CLONE_MIN_BLOCKS:
            violations.append(
                f"{a} <-> {b}: {blocks} shared blocks reached >= {FFI_CLONE_MIN_BLOCKS} limit (unlisted)"
            )
    for pair, ceiling in sorted(ceilings.items()):
        a, b = pair
        blocks = measured.get(pair, 0)
        if blocks < FFI_CLONE_MIN_BLOCKS:
            stale.append(
                f"{a} <-> {b}: {blocks} shared blocks is < {FFI_CLONE_MIN_BLOCKS} (ceiling {ceiling}); "
                f"remove entry from FFI_CLONE_PAIR_CEILINGS"
            )
        elif ceiling - blocks >= FFI_CLONE_STALE_DROP:
            stale.append(
                f"{a} <-> {b}: {blocks} shared blocks is {ceiling - blocks} below ceiling {ceiling} "
                f"(>= {FFI_CLONE_STALE_DROP}); lower ceiling to {blocks}"
            )
    return violations, stale


# ---------------------------------------------------------------------------
# CLI reporting and baseline generator
# ---------------------------------------------------------------------------

def format_report(
    metrics: RepoMetrics,
    *,
    file_ceilings: dict[str, int] = FILE_LOC_CEILINGS,
    func_ceilings: dict[tuple[str, str], int] = FUNC_LOC_CEILINGS,
    family_ceilings: dict[str, int] = RUST_FAMILY_REF_CEILINGS,
    clone_ceilings: dict[tuple[str, str], int] = FFI_CLONE_PAIR_CEILINGS,
) -> str:
    sections = [
        (
            "File LOC (> 1,500 prod LOC)",
            len({k: v for k, v in metrics.file_loc.items() if v > FILE_LOC_LIMIT}),
            len(file_ceilings),
            *check_file_loc(metrics.file_loc, file_ceilings),
        ),
        (
            "Function LOC (> 150 lines)",
            len({k: v for k, v in metrics.func_loc.items() if v > FUNC_LOC_LIMIT}),
            len(func_ceilings),
            *check_func_loc(metrics.func_loc, func_ceilings),
        ),
        (
            "Rust family refs (outside cli/family.rs)",
            sum(metrics.rust_family_refs.values()),
            sum(family_ceilings.values()),
            *check_rust_family_refs(metrics.rust_family_refs, family_ceilings),
        ),
        (
            "FFI clone pairs (>= 20 shared blocks)",
            len(metrics.ffi_clones),
            len(clone_ceilings),
            *check_ffi_clones(metrics.ffi_clones, clone_ceilings),
        ),
    ]
    lines = ["Maintainability Ratchet Report", "=============================="]
    total_bad = 0
    for title, current_count, ceiling_count, violations, stale in sections:
        status = "PASS" if not violations and not stale else "FAIL"
        total_bad += len(violations) + len(stale)
        lines.append(
            f"[{status}] {title}: current={current_count}, baseline={ceiling_count}, "
            f"violations={len(violations)}, stale={len(stale)}"
        )
        for msg in violations:
            lines.append(f"  VIOLATION: {msg}")
        for msg in stale:
            lines.append(f"  STALE: {msg}")
    lines.append(f"Overall: {'PASS' if total_bad == 0 else f'FAIL ({total_bad} issues)'}")
    return "\n".join(lines)


def _format_dict(name: str, type_hint: str, items: list[tuple[object, int]]) -> str:
    if not items:
        return f"{name}: {type_hint} = {{}}"
    body = "\n".join(f"    {k!r}: {v}," for k, v in items)
    return f"{name}: {type_hint} = {{\n{body}\n}}"


def format_baselines(metrics: RepoMetrics) -> str:
    file_items = sorted((k, v) for k, v in metrics.file_loc.items() if v > FILE_LOC_LIMIT)
    func_items = sorted((k, v) for k, v in metrics.func_loc.items() if v > FUNC_LOC_LIMIT)
    fam_items = sorted((k, v) for k, v in metrics.rust_family_refs.items() if v > 0)
    clone_items = sorted((k, v) for k, v in metrics.ffi_clones.items() if v >= FFI_CLONE_MIN_BLOCKS)
    return "\n\n".join([
        _format_dict("FILE_LOC_CEILINGS", "dict[str, int]", file_items),
        _format_dict("FUNC_LOC_CEILINGS", "dict[tuple[str, str], int]", func_items),
        _format_dict("RUST_FAMILY_REF_CEILINGS", "dict[str, int]", fam_items),
        _format_dict("FFI_CLONE_PAIR_CEILINGS", "dict[tuple[str, str], int]", clone_items),
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root directory")
    parser.add_argument("--report", action="store_true", help="print status report and exit non-zero on failure")
    parser.add_argument("--print-baselines", action="store_true", help="print exact ceiling dicts for current tree")
    args = parser.parse_args(argv)

    metrics = scan_all(args.root.resolve())
    if args.print_baselines:
        print(format_baselines(metrics))
        return 0
    report = format_report(metrics)
    print(report)
    all_checks = [
        check_file_loc(metrics.file_loc),
        check_func_loc(metrics.func_loc),
        check_rust_family_refs(metrics.rust_family_refs),
        check_ffi_clones(metrics.ffi_clones),
    ]
    failed = any(v or s for v, s in all_checks)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
