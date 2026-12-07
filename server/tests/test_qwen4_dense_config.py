"""TDD unit tests for Qwen4-27B dense (model_type qwen4 / qwen4_text) detection and config validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from server import __main__ as startup
from server import qwen4_format


def _write_config(tmp_path: Path, doc: dict) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(json.dumps(doc), encoding="utf-8")
    return tmp_path


def test_detects_nested_and_flat_qwen4_dense_checkpoints(tmp_path: Path):
    nested = _write_config(
        tmp_path / "nested",
        {
            "model_type": "qwen4",
            "architectures": ["Qwen4ForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen4_text",
                "hidden_size": 4096,
                "num_hidden_layers": 4,
                "intermediate_size": 12288,
                "indexer_n_heads": 16,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 256,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "max_position_embeddings": 1048576,
                "output_gate_type": "sigmoid",
                "layer_types": ["linear_attention", "linear_attention", "full_attention", "indexed_attention"],
            },
        },
    )
    assert qwen4_format.is_qwen4_dense(nested)
    assert not qwen4_format.is_qwen4_moe(nested)
    assert qwen4_format.is_qwen4(nested)
    info = qwen4_format.qwen4_dense_config(nested)
    assert info["hidden_size"] == 4096
    assert info["intermediate_size"] == 12288
    assert info["indexer_n_heads"] == 16
    assert info["indexer_head_dim"] == 256
    assert info["output_gate_type"] == "sigmoid"
    assert info["layer_types"] == ["linear_attention", "linear_attention", "indexed_attention", "indexed_attention"]
    assert info["has_ple"] is False

    flat_dir = tmp_path / "flat"
    flat_dir.mkdir()
    flat = _write_config(
        flat_dir,
        {
            "model_type": "qwen4_text",
            "hidden_size": 2048,
            "num_hidden_layers": 2,
            "intermediate_size": 12288,
            "hidden_act": "silu",
            "indexer_n_heads": 16,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "max_position_embeddings": 262144,
            "full_attention_interval": 2,
        },
    )
    assert qwen4_format.is_qwen4_dense(flat)
    assert qwen4_format.is_qwen4(flat)
    flat_info = qwen4_format.qwen4_dense_config(flat)
    assert flat_info["output_gate_type"] == "silu"
    assert flat_info["max_position_embeddings"] == 262144
    assert flat_info["layer_types"] == ["linear_attention", "indexed_attention"]


@pytest.mark.parametrize(
    "bad_text_cfg,needle",
    [
        ({"output_gate_type": "gelu"}, "output_gate_type"),
        ({"output_gate_type": ""}, "output_gate_type"),
        ({"output_gate_type": False}, "output_gate_type"),
        ({"output_gate_type": 0}, "output_gate_type"),
        ({"hidden_act": 123}, "hidden_act"),
        ({"num_hidden_layers": 2, "layer_types": ["linear_attention", "sliding_attention"]}, "layer_types"),
        ({"layer_types": "invalid"}, "layer_types"),
        ({"indexer_kv_heads": 2}, "indexer_kv_heads"),
        ({"indexer_budget": 2050, "indexer_compress_ratio": 4}, "divisible"),
        ({"ple_layer_ids": [2]}, "ple_layer_ids"),
        ({"ple_layer_ids": 2}, "ple_layer_ids"),
        ({"num_experts": 256}, "num_experts"),
        ({"num_experts": True}, "num_experts"),
        ({"intermediate_size": 0}, "intermediate_size"),
        ({"hc_count": 1}, "hc_count"),
        ({"hidden_size": None}, "hidden_size"),
        ({"hidden_size": True}, "hidden_size"),
        ({"hidden_size": 2048.9}, "hidden_size"),
        ({"max_position_embeddings": 0}, "max_position_embeddings"),
        ({"max_position_embeddings": -1}, "max_position_embeddings"),
        ({"num_hidden_layers": 1000000000}, "num_hidden_layers"),
        ({"head_dim": 256, "partial_rotary_factor": 0.25390625}, "rotary_dim"),
        ({"rope_parameters": {"rope_theta": -1.0}}, "rope_theta"),
        ({"rope_parameters": {"rope_theta": 1e40}}, "rope_theta"),
        ({"rope_parameters": {"rope_theta": 10**400}}, "rope_theta"),
        ({"rope_parameters": {"partial_rotary_factor": 10**400}}, "partial_rotary_factor"),
        ({"head_dim": 10**400}, "head_dim"),
        ({"hidden_size": 4294969344}, "hidden_size"),
    ],
)
def test_qwen4_dense_config_fails_closed_on_invalid_fields(tmp_path: Path, bad_text_cfg: dict, needle: str):
    base = {
        "model_type": "qwen4_text",
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "intermediate_size": 12288,
        "indexer_n_heads": 16,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 256,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "hc_count": 4,
    }
    base.update(bad_text_cfg)
    _write_config(tmp_path, base)
    with pytest.raises(ValueError, match=needle):
        qwen4_format.qwen4_dense_config(tmp_path)


def test_server_startup_selects_qwen4_27b_and_rejects_dflash_on_dense(tmp_path: Path):
    ckpt = _write_config(
        tmp_path,
        {
            "model_type": "qwen4",
            "text_config": {
                "model_type": "qwen4_text",
                "hidden_size": 4096,
                "num_hidden_layers": 4,
                "intermediate_size": 12288,
                "indexer_n_heads": 16,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 256,
                "max_position_embeddings": 524288,
            },
        },
    )
    parser = argparse.ArgumentParser()
    args = argparse.Namespace(checkpoint=ckpt, engine=None, model_name=None, dflash=None)
    startup.hy4_start(args, parser)
    assert args.qwen4 is True
    assert args.model_name == "qwen4-27b"
    assert args.native_positions == 524288
    assert args.engine.name == qwen4_format.ENGINE_NAME

    bad_args = argparse.Namespace(checkpoint=ckpt, engine=None, model_name=None, dflash=tmp_path)
    with pytest.raises(SystemExit):
        startup.hy4_start(bad_args, parser)

    # Regression (H3, R2 L1): null hidden_size, non-dict text_config, or huge head_dim must exit cleanly via parser.error.
    for bad_doc in (
        {"model_type": "qwen4_text", "hidden_size": None},
        {"model_type": "qwen4", "text_config": "bad"},
        {"model_type": "qwen4", "text_config": {"model_type": "qwen4_moe_text"}},
        {"model_type": "qwen4_text", "head_dim": 10**400, "partial_rotary_factor": 0.25},
        {"model_type": "qwen4", "num_experts": 256, "text_config": {"model_type": "qwen4_text"}},
        {"model_type": "qwen4", "ple_layer_ids": [2], "text_config": {"model_type": "qwen4_text"}},
    ):
        bad_dir = _write_config(tmp_path / f"bad_{abs(hash(json.dumps(bad_doc, sort_keys=True)))}", bad_doc)
        bad_start = argparse.Namespace(checkpoint=bad_dir, engine=None, model_name=None, dflash=None)
        with pytest.raises(SystemExit):
            startup.hy4_start(bad_start, parser)
