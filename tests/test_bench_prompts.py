"""Unit tests for tools/bench_prompts.py reproducible public benchmark prompts."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))

import bench_prompts as bp  # noqa: E402


class FakeWordTokenizer:
    """Deterministic toy tokenizer mapping each whitespace-separated piece to an int ID."""

    def encode(self, text: str) -> list[int]:
        return [
            100 + (int.from_bytes(hashlib.sha256(tok.encode("utf-8")).digest()[:2], "little") % 50000)
            for tok in text.split()
        ]


@pytest.mark.parametrize("workload", ("prose", "code", "copy"))
def test_deterministic_prompt_and_non_repeating_sections(workload: str) -> None:
    p1 = bp.build_prompt_text(workload, target_tokens=2048)
    p2 = bp.build_prompt_text(workload, target_tokens=2048)
    assert p1 == p2
    assert hashlib.sha256(p1.encode("utf-8")).hexdigest() == hashlib.sha256(p2.encode("utf-8")).hexdigest()

    # Consecutive sections must not be identical copies.
    sections = bp.iter_sections(workload, count=12)
    assert len(sections) == 12
    assert len(set(sections)) == 12


def test_copy_target_block_is_unique_and_mid_context() -> None:
    text = bp.build_prompt_text("copy", target_tokens=4096)
    start_marker = "BEGIN TARGET SPEC: cluster-ledger-v2"
    end_marker = "END TARGET SPEC: cluster-ledger-v2"
    archive_end = text.index("\n\nTask:")
    archive = text[:archive_end]
    task = text[archive_end:]
    assert archive.count(start_marker) == 1
    assert archive.count(end_marker) == 1
    assert start_marker in task and end_marker in task
    pos_ratio = archive.index(start_marker) / len(archive)
    assert 0.35 <= pos_ratio <= 0.65, f"target block depth {pos_ratio:.3f} not near mid-context"
    assert "schema_version = 2" in archive
    assert "retention_days = 14" in archive


@pytest.mark.parametrize("workload", ("prose", "code", "copy"))
def test_exact_token_budget_builder(workload: str) -> None:
    tok = FakeWordTokenizer()
    target = 1500
    ids, meta = bp.build_prompt_ids(workload, target_tokens=target, encode_text=tok.encode, chat_format="none")
    assert len(ids) == target
    assert meta["workload"] == workload
    assert meta["prompt_tokens"] == target
    assert len(meta["ids_sha256"]) == 64

    # Determinism on token IDs too.
    ids2, meta2 = bp.build_prompt_ids(workload, target_tokens=target, encode_text=tok.encode, chat_format="none")
    assert ids == ids2
    assert meta["ids_sha256"] == meta2["ids_sha256"]


def test_chat_format_wrappers_and_tiers() -> None:
    assert bp.TIERS == {
        "4k": 4096,
        "32k": 32768,
        "128k": 131072,
        "256k": 262144,
        "512k": 524288,
        "1m": 1048576,
    }
    raw = bp.build_prompt_text("prose", target_tokens=512)
    q4 = bp.wrap_chat_text(raw, "qwen4")
    fn = bp.wrap_chat_text(raw, "flashnext")
    assert q4.startswith("<|im_start|>user\n")
    assert q4.endswith("<|im_end|>\n<|im_start|>assistant\n<think></think>")
    assert fn.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        bp.build_prompt_text("unknown", target_tokens=512)
    with pytest.raises(ValueError):
        bp.build_prompt_text("prose", target_tokens=16)
    with pytest.raises(ValueError):
        bp.wrap_chat_text("hi", "invalid")


def test_cli_writes_text_and_manifest(tmp_path: Path) -> None:
    out_txt = tmp_path / "code_4k.txt"
    out_manifest = tmp_path / "manifest.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools/bench_prompts.py"),
            "--workload",
            "code",
            "--tier",
            "4k",
            "--reserve",
            "512",
            "--out",
            str(out_txt),
            "--manifest",
            str(out_manifest),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_txt.exists()
    assert out_manifest.exists()
    data = json.loads(out_manifest.read_text())
    assert data["workload"] == "code"
    assert data["tier"] == "4k"
    assert data["target_tokens"] == 3584
    assert data["text_sha256"] == hashlib.sha256(out_txt.read_bytes()).hexdigest()
    assert "bounded_slab_cache.hpp" in out_txt.read_text()
    assert "code" in proc.stdout
