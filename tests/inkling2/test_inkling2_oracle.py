"""Phase 1 CPU oracle parity test for Inkling 2 Mini (inkling2_loop).

Compiles the host-only C++20 reference (`engine/model/inkling2/cpu_forward.h`) and
verifies against upstream `transformers` `Inkling2LoopForCausalLM` on `Inkling2Tiny`
synthetic weights:
  1. Every one of the 16 logical layer applications matches <= 1e-4 relative error.
  2. Final logits (sliced to unpadded_vocab=40, softcapped at 30.0) match <= 1e-4.
  3. Cached incremental 1-token-at-a-time decode matches full prefill <= 1e-5.
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORACLE_HARNESS = r"""
#include "engine/model/inkling2/cpu_forward.h"
#include "engine/model/inkling2/pack_reader.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static void WriteFloats(const std::string& path, const std::vector<float>& v) {
  std::ofstream out(path, std::ios::binary);
  if (!v.empty()) out.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
}

int main(int argc, char** argv) {
  if (argc < 5) return 2;
  const std::string ckpt_dir = argv[1];
  const std::string out_dir = argv[2];
  const int bf16_mode = std::atoi(argv[3]);
  std::vector<int> tokens;
  for (int i = 4; i < argc; ++i) tokens.push_back(std::atoi(argv[i]));

  const auto& g = crucible::inkling2::kInkling2Tiny;
  st::Checkpoint ck(ckpt_dir);
  const auto summary = crucible::inkling2::ValidatePack(ck, g);
  (void)summary;
  const auto weights = crucible::inkling2::LoadDenseWeights(ck, g);

  // 1. Full prefill with per-application hidden-state trace.
  std::vector<std::vector<float>> app_traces(size_t(g.LogicalApps()));
  crucible::inkling2::Inkling2State prefill_state(g, /*max_ctx=*/32);
  const auto prefill_logits = crucible::inkling2::ForwardTokens(
      weights, tokens, &prefill_state, /*bf16_act_rounding=*/bf16_mode != 0,
      [&](int app, const std::vector<float>& h) { app_traces[size_t(app)] = h; });
  WriteFloats(out_dir + "/prefill_logits.f32", prefill_logits);
  for (int a = 0; a < g.LogicalApps(); ++a) {
    WriteFloats(out_dir + "/app_" + std::to_string(a) + ".f32", app_traces[size_t(a)]);
  }

  // 2. Cached incremental 1-token-at-a-time decode across the same sequence.
  crucible::inkling2::Inkling2State dec_state(g, /*max_ctx=*/32);
  std::vector<float> inc_logits;
  inc_logits.reserve(prefill_logits.size());
  for (int tok : tokens) {
    const auto step_logits = crucible::inkling2::ForwardTokens(
        weights, std::vector<int>{tok}, &dec_state, /*bf16_act_rounding=*/bf16_mode != 0);
    inc_logits.insert(inc_logits.end(), step_logits.begin(), step_logits.end());
  }
  WriteFloats(out_dir + "/inc_logits.f32", inc_logits);
  return 0;
}
"""


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    offset = 0
    ordered = sorted(tensors.items())
    for name, (dtype, shape, raw) in ordered:
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, (_, _, raw) in ordered:
            f.write(raw)


def _tensor_to_f32_bytes(t) -> tuple[str, list[int], bytes]:
    arr = t.detach().cpu().float().contiguous()
    return ("F32", list(arr.shape), arr.numpy().tobytes())


def _export_hf_model_to_upstream_ckpt(model, cfg, out_dir: Path) -> None:
    """Export an Inkling2LoopForCausalLM into Thinking Machines checkpoint keys (including
    +1 attn_queries offset, interleaved w13_weight, split cross-pass queries, padded unembed)."""
    import torch

    sd = model.state_dict()
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    tensors["model.llm.embed.weight"] = _tensor_to_f32_bytes(sd["model.embed_tokens.weight"])
    tensors["model.llm.embed_norm.weight"] = _tensor_to_f32_bytes(sd["model.embed_tokens.embed_norm.weight"])
    tensors["model.llm.norm.weight"] = _tensor_to_f32_bytes(sd["model.norm.weight"])

    # Pad lm_head from unpadded_vocab_size to vocab_size with junk sentinel rows to verify slicing!
    lm_w = sd["lm_head.weight"].detach().cpu().float()
    pad_rows = torch.full((cfg.vocab_size - cfg.unpadded_vocab_size, cfg.hidden_size), 99.0, dtype=torch.float32)
    tensors["model.llm.unembed.weight"] = _tensor_to_f32_bytes(torch.cat([lm_w, pad_rows], dim=0))

    tensors["model.llm.attn_res.output_query"] = _tensor_to_f32_bytes(sd["model.final_input.query"])

    # Split message_input.query [n_loop, 4, D] back into upstream [2*n_loop, D] q_mlp and kv queries.
    mq = sd["model.message_input.query"].detach().cpu().float()  # [n_loop, 4, D]
    q_mlp = mq[:, [0, 3], :].reshape(-1, cfg.hidden_size)
    kv_q = mq[:, 1:3, :].reshape(-1, cfg.hidden_size)
    tensors["model.llm.middle_cycle_cross_pass_queries"] = _tensor_to_f32_bytes(q_mlp)
    tensors["model.llm.middle_cycle_cross_pass_kv_queries"] = _tensor_to_f32_bytes(kv_q)

    ls, le = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}."
        dst = f"model.llm.layers.{l}."
        tensors[f"model.llm.attn_res.mlp_queries.{l}"] = _tensor_to_f32_bytes(sd[p + "mlp_input.query"])
        if l > 0:
            tensors[f"model.llm.attn_res.attn_queries.{l - 1}"] = _tensor_to_f32_bytes(sd[p + "attention_input.query"])

        tensors[dst + "attn.wq_du.weight"] = _tensor_to_f32_bytes(sd[p + "self_attn.q_proj.linear.weight"])
        tensors[dst + "attn.wk_dv.weight"] = _tensor_to_f32_bytes(sd[p + "self_attn.k_proj.linear.weight"])
        tensors[dst + "attn.wv_dv.weight"] = _tensor_to_f32_bytes(sd[p + "self_attn.v_proj.linear.weight"])
        tensors[dst + "attn.wo_ud.weight"] = _tensor_to_f32_bytes(sd[p + "self_attn.o_proj.linear.weight"])
        tensors[dst + "attn.gate_attn.weight"] = _tensor_to_f32_bytes(sd[p + "self_attn.o_proj.gate_proj.weight"])
        tensors[dst + "attn.wr_du.weight"] = _tensor_to_f32_bytes(sd[p + "self_attn.relative_position_bias.linear.weight"])
        tensors[dst + "attn.attn_sink_proj.weight"] = _tensor_to_f32_bytes(sd[p + "self_attn.sink_proj.weight"])
        tensors[dst + "attn.q_l2_clip.scale"] = _tensor_to_f32_bytes(sd[p + "self_attn.q_proj.norm.scale"])
        tensors[dst + "attn.rel_l2_clip.scale"] = _tensor_to_f32_bytes(sd[p + "self_attn.relative_position_bias.norm.scale"])
        tensors[dst + "attn.rel_logits_proj.proj"] = _tensor_to_f32_bytes(sd[p + "self_attn.relative_position_bias.proj"])

        is_full = cfg.layer_types[l] != "hybrid_sliding"
        if is_full:
            tensors[dst + "attn.k_sconv.static_w"] = _tensor_to_f32_bytes(sd[p + "self_attn.k_proj.sconv.static_weight"])
            tensors[dst + "attn.k_sconv.weight_proj"] = _tensor_to_f32_bytes(sd[p + "self_attn.k_proj.sconv.weight_proj.weight"])
            tensors[dst + "attn.v_sconv.static_w"] = _tensor_to_f32_bytes(sd[p + "self_attn.v_proj.sconv.static_weight"])
            tensors[dst + "attn.v_sconv.weight_proj"] = _tensor_to_f32_bytes(sd[p + "self_attn.v_proj.sconv.weight_proj.weight"])
            tensors[dst + "q_input_norm.weight"] = _tensor_to_f32_bytes(sd[p + "q_input_layernorm.weight"])
            tensors[dst + "k_input_norm.weight"] = _tensor_to_f32_bytes(sd[p + "k_input_layernorm.weight"])
            tensors[dst + "v_input_norm.weight"] = _tensor_to_f32_bytes(sd[p + "v_input_layernorm.weight"])
        else:
            tensors[dst + "attn.k_sconv.weight"] = _tensor_to_f32_bytes(sd[p + "self_attn.k_proj.sconv.conv1d.weight"])
            tensors[dst + "attn.v_sconv.weight"] = _tensor_to_f32_bytes(sd[p + "self_attn.v_proj.sconv.conv1d.weight"])
            tensors[dst + "attn_norm.weight"] = _tensor_to_f32_bytes(sd[p + "input_layernorm.weight"])

        tensors[dst + "attn_sconv.weight"] = _tensor_to_f32_bytes(sd[p + "post_attention_convolution.conv1d.weight"])
        tensors[dst + "mlp_norm.weight"] = _tensor_to_f32_bytes(sd[p + "post_attention_layernorm.weight"])
        tensors[dst + "mlp_sconv.weight"] = _tensor_to_f32_bytes(sd[p + "post_mlp_convolution.conv1d.weight"])
        tensors[dst + "mlp.gate.weight"] = _tensor_to_f32_bytes(sd[p + "mlp.gate.weight"])
        tensors[dst + "mlp.gate.bias"] = _tensor_to_f32_bytes(sd[p + "mlp.gate.e_score_correction_bias"])

        # Re-interleave gate_up_proj [E, 2*I, D] -> upstream w13_weight [E, 2*I, D] (alternating gate/up rows).
        gu = sd[p + "mlp.experts.gate_up_proj"].detach().cpu().float()
        E, two_i, D = gu.shape
        w13 = gu.view(E, 2, two_i // 2, D).transpose(1, 2).reshape(E, two_i, D).contiguous()
        tensors[dst + "mlp.experts.w13_weight"] = _tensor_to_f32_bytes(w13)
        tensors[dst + "mlp.experts.w2_weight"] = _tensor_to_f32_bytes(sd[p + "mlp.experts.down_proj"])

        if ls <= l < le:
            for src_tag, dst_tag in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
                tensors[f"{dst}controllers.{dst_tag}.down_weight"] = _tensor_to_f32_bytes(
                    sd[f"{p}{src_tag}_message_gate.down_proj.weight"]
                )
                tensors[f"{dst}controllers.{dst_tag}.gain_weight"] = _tensor_to_f32_bytes(
                    sd[f"{p}{src_tag}_message_gate.message_gate_proj.weight"]
                )
                tensors[f"{dst}controllers.{dst_tag}.forget_weight"] = _tensor_to_f32_bytes(
                    sd[f"{p}{src_tag}_message_gate.forget_gate_proj.weight"]
                )

    shard = "model-00001-of-00001.safetensors"
    _write_safetensors(out_dir / shard, tensors)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard for k in sorted(tensors)}}, indent=2), encoding="utf-8"
    )


def _rel_err(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b)
    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    den = math.sqrt(sum(y * y for y in b)) + 1e-12
    return num / den


class Inkling2CpuOracleTest(unittest.TestCase):
    def test_cpu_forward_matches_transformers_layer_by_layer_and_cached_decode(self):
        try:
            import torch
            from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
            from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
        except ImportError as exc:
            self.skipTest(f"transformers inkling2_loop not available: {exc}")

        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ compiler not found")

        torch.manual_seed(2026)
        cfg = Inkling2LoopTextConfig(
            hidden_size=32,
            num_hidden_layers=8,
            vocab_size=48,
            unpadded_vocab_size=40,
            eos_token_id=2,
            pad_token_id=0,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=8,
            d_rel=4,
            rel_extent=8,
            sliding_window_size=6,
            layer_types=[
                "hybrid_sliding",
                "hybrid",
                "hybrid_sliding",
                "hybrid",
                "hybrid_sliding",
                "hybrid",
                "hybrid_sliding",
                "hybrid",
            ],
            conv_kernel_size=4,
            n_layers_per_attn_res_block=2,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
            route_scale=8.0,
            final_logit_softcapping=30.0,
            rms_norm_eps=1e-6,
            qk_l2_clip_threshold=22.627416997969522,
            rel_l2_clip_threshold=8.0,
            log_scaling_n_floor=4,
            log_scaling_alpha=0.1,
            loop_layer_index_start=2,
            loop_layer_index_end=6,
            loop_num_passes=3,
            loop_gate_rank=8,
        )
        cfg._attn_implementation = "eager"
        model = Inkling2LoopForCausalLM(cfg).eval().float()
        # Populate non-zero parameters (including zero-initialized queries/biases/static conv weights)
        # so AttnRes, MessageGate, DynamicShortConv, and router biases are actively exercised!
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "scale" in name or "norm" in name:
                    p.uniform_(0.8, 1.2)
                else:
                    p.normal_(0.0, 0.15)
            for name, b in model.named_buffers():
                if "e_score_correction_bias" in name:
                    b.normal_(0.0, 0.1)

        tokens = [1, 7, 13, 3, 29, 19, 5, 37, 11, 23]  # length 10 > log_scale_n_floor(4), swa(6), rel_extent(8)
        input_ids = torch.tensor([tokens], dtype=torch.long)

        # Capture all 16 logical application outputs via forward hooks in execution order.
        hf_apps: list[list[float]] = []
        hooks = []
        for layer in model.model.layers:
            hooks.append(layer.register_forward_hook(lambda _m, _i, out: hf_apps.append(out.detach().cpu().float().reshape(-1).tolist())))
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        for h in hooks:
            h.remove()

        self.assertEqual(len(hf_apps), 16)
        hf_logits = out.logits.detach().cpu().float().reshape(-1).tolist()

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            ckpt_dir = tmp / "ckpt"
            out_dir = tmp / "out"
            ckpt_dir.mkdir()
            out_dir.mkdir()
            _export_hf_model_to_upstream_ckpt(model, cfg, ckpt_dir)

            harness_cc = tmp / "oracle_cli.cc"
            harness_bin = tmp / "oracle_cli"
            harness_cc.write_text(ORACLE_HARNESS, encoding="utf-8")
            subprocess.run(
                [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT), str(harness_cc), "-o", str(harness_bin)],
                check=True,
            )
            subprocess.run([str(harness_bin), str(ckpt_dir), str(out_dir), "0"] + [str(t) for t in tokens], check=True)

            def read_f32(p: Path) -> list[float]:
                raw = p.read_bytes()
                return list(struct.unpack(f"<{len(raw) // 4}f", raw))

            # 1. Layer-by-layer parity across all 16 logical applications (<= 1e-4).
            for app in range(16):
                cpp_h = read_f32(out_dir / f"app_{app}.f32")
                rel = _rel_err(cpp_h, hf_apps[app])
                self.assertLessEqual(rel, 1e-4, f"app {app} relative error {rel:.3e} > 1e-4")

            # 2. Final logits parity (<= 1e-4).
            cpp_prefill = read_f32(out_dir / "prefill_logits.f32")
            rel_logits = _rel_err(cpp_prefill, hf_logits)
            self.assertLessEqual(rel_logits, 1e-4, f"logits relative error {rel_logits:.3e} > 1e-4")

            # 3. Cached incremental decode == full prefill (<= 1e-5).
            cpp_inc = read_f32(out_dir / "inc_logits.f32")
            rel_inc = _rel_err(cpp_inc, cpp_prefill)
            self.assertLessEqual(rel_inc, 1e-5, f"incremental vs prefill error {rel_inc:.3e} > 1e-5")


if __name__ == "__main__":
    unittest.main()
