# Third-party software and models

The engine license is Apache-2.0 ([LICENSE](../LICENSE), [NOTICE](../NOTICE)).
Dependency licenses and model licenses remain separate.
This inventory is not legal advice or a complete source-origin audit.
See [docs/README.md](README.md) for the full documentation index and [BUILD.md](BUILD.md) for build details.

## Vendored libraries

This repository vendors one third-party C++ library under `third_party/` (see [third_party/README.md](../third_party/README.md) and [NOTICE](../NOTICE)):

| Component | Version and location | Use | Principal license |
|---|---|---|---|
| XGrammar | v0.2.9 (commit `8f9a1279`), `third_party/xgrammar/` | Structured output grammars and token masks | Apache-2.0 (`third_party/xgrammar/LICENSE`, `third_party/xgrammar/NOTICE`) |
| PicoJSON (bundled in XGrammar) | `third_party/xgrammar/3rdparty/picojson/picojson.h` | JSON parsing inside XGrammar | BSD-2-Clause |
| DLPack (bundled in XGrammar) | `third_party/xgrammar/3rdparty/dlpack/` | Tensor header definitions for XGrammar | Apache-2.0 (`third_party/xgrammar/3rdparty/dlpack/LICENSE`) |

All files under `third_party/xgrammar/` match upstream commit `8f9a1279fdbed47739bd75b4099d1d059a1ce3e0` byte for byte.
The build applies [local patches](../third_party/README.md#local-patches-logging-and-updates) to copies of `cpp/json_schema_converter.cc`, `cpp/grammar_matcher.cc`, `cpp/grammar_functor.cc`, `cpp/compiled_grammar.cc`, `cpp/grammar_parser.cc`, `cpp/grammar_compiler.cc`, `cpp/tokenizer_info.cc`, `cpp/structural_tag.cc`, and `cpp/grammar_printer.cc`.
Patches `0003` through `0006` backport and adapt upstream `mlc-ai/xgrammar` PRs `#1084`, `#1196`, `#1199`, and `#1231` (Apache-2.0).
Patches `0007` through `0012` backport and adapt these upstream `mlc-ai/xgrammar` changes (Apache-2.0):

| Patch | Upstream PR | Commits |
|---|---|---|
| `0007` | [`#1091`](https://github.com/mlc-ai/xgrammar/pull/1091) | `57aff571a1a0fc32a9374d89062630e153ffd0cb` |
| `0008` | [`#1136`](https://github.com/mlc-ai/xgrammar/pull/1136); `SerializeConfiguration` is also in [`#1084`](https://github.com/mlc-ai/xgrammar/pull/1084) | `0d77f8293ae6506939f81df4e06bdd683a01f025`, `3162db38f23b3d3b463f6ea7a6372895b8423723` (`SerializeConfiguration`) |
| `0009` | [`#1006`](https://github.com/mlc-ai/xgrammar/pull/1006) | `44bd13795e6209f5ef364034be4b487d5355451d`, merged as `1adf8ea699469f624be2a23887de11e5b919178e` |
| `0010` | [`#1052`](https://github.com/mlc-ai/xgrammar/pull/1052) | `4cc82fa5de9df47c664bc2d58f260aadff85db20`, `3c80206a78edc9c88b42ca5b80e140f8d099f4fc` |
| `0011` | [`#1069`](https://github.com/mlc-ai/xgrammar/pull/1069) | `1b1a44a63922c685881a8e2caf8775b9114d1b0a`, `466c8a214916c1def47d91ec5da09d9783f9d836`, merged as `d474cbc45c2f6c6212df50ee1b9bf259f9c29539` |
| `0012` | [`#1108`](https://github.com/mlc-ai/xgrammar/pull/1108) | `fa88f9b02ec66998d5600ebe8dce1dd0f4f30109` |

## Reference implementation

Crucible's EXL3 specification ([EXL3_FORMAT.md](EXL3_FORMAT.md)) and CPU reference checks use ExLlamaV3 as a format reference.
The verified upstream sources are commit `d3739fd393337b1ff4d6c2a342b12f0c87a9592f` and tag `v1.7.6` (half-integer EXL3 and Hy4.1-flash / DFly2 architecture references).
Its [license is MIT](https://github.com/turboderp-org/exllamav3/blob/d3739fd393337b1ff4d6c2a342b12f0c87a9592f/LICENSE).
The optional tests extract selected upstream Python functions from a separate local clone.
They do not download that clone during CPU CI.

Review source origins before distributing binaries.
Preserve this upstream notice for any copied or substantially adapted ExLlamaV3 material. [NOTICE](../NOTICE) keeps it:

```text
MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Clean-room ports, algorithmic references, and acknowledgements

Crucible implements its C++/HIP kernels and Rust server under Apache-2.0.
The following permissive open-source projects informed clean-room ports, kernel optimization techniques, mathematical references, or compatibility checks:

| Upstream project | License | Areas informed in Crucible |
|---|---|---|
| [`gufo-org/gufo`](https://github.com/gufo-org/gufo) | MIT | `gfx1151` last-layer prefill pruning, HIP graph null-stream query, `permlanex16` bound-control fixes, 5 KiB stride padding, sampled/grammar head-support screening (`#2366`), persistent and sampled-threshold sparse indexers, and RDNA 3.5 WMMA/MALL optimization techniques (`#2426`, `#2429`, `optimize-kernel/tricks`) |
| [`python-pillow/Pillow`](https://github.com/python-pillow/Pillow) and [`uploadcare/pillow-simd`](https://github.com/uploadcare/pillow-simd) | HPND / MIT-CMU | Clean-room Rust image decode, compositing, and fixed-point resampling parity in `rust/crucible-server/src/vision/pil/` and AVX2 resampling (`pillow-simd` PR `#163`) |
| [`pnggroup/libpng`](https://github.com/pnggroup/libpng), [`image-rs/image-png`](https://github.com/image-rs/image-png), and [`connorskees/simd-png`](https://github.com/connorskees/simd-png) | PNG Reference Library License v2 / Apache-2.0 / MIT | SIMD PNG row-unfilter techniques in `rust/crucible-server/src/vision/pil/unfilter.rs` (`image-png` PR `#539`) |
| [`z-lab/dflash`](https://github.com/z-lab/dflash) and [`sgl-project/sglang`](https://github.com/sgl-project/sglang) | MIT / Apache-2.0 | DFlash2 architecture references (`sglang/srt/models/dflash.py`), single-render cache-prefix computation (`#11688`), batched tokenization (`#28744`), and fused vision/norm kernel patterns (`#46159`) |
| [`vllm-project/vllm`](https://github.com/vllm-project/vllm) | Apache-2.0 | Prefix-caching design, persistent/fused MoE and norm kernel patterns, and candidate-only sparse indexer scheduling (`#25999`, `#45428`, `#51925`, `#62518`, `#70485`) |
| [`flashinfer-ai/flashinfer`](https://github.com/flashinfer-ai/flashinfer) | Apache-2.0 | Packed BF16 WMMA producer-to-consumer layout (`#5529`) |
| [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) | Apache-2.0 | Pipelined batched SSD KV page reload design (`engine/runtime/kv_read_ahead.h`) |
| [`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention) | BSD-3-Clause | Cooperative attention tiling patterns (`#1236`) |
| [`triton-lang/triton`](https://github.com/triton-lang/triton) and [`modular/modular`](https://github.com/modular/modular) | MIT / Apache-2.0 with LLVM Exceptions | Persistent matmul scheduling and RDNA matmul supertiling patterns (`amd_rdna/matmul.mojo`) |
| [`ROCm/rocm-systems`](https://github.com/ROCm/rocm-systems) and [`ROCm/rocm-libraries`](https://github.com/ROCm/rocm-libraries) | MIT / Apache-2.0 | `hipHostRegister` MMU-notifier `mlock` behavior, `HSA_SVM_FOR_PAGED_MEM=0` guard (`#18127`, `#16457`), and gfx1151 kernel scheduling observations (`#10891`) |
| [`ARM-software/optimized-routines`](https://github.com/ARM-software/optimized-routines) | MIT OR Apache-2.0 with LLVM Exceptions | Precomputed table-lookup `exp` design in `engine/runtime/shortlist_draw.h` |
| [`llvm/llvm-project`](https://github.com/llvm/llvm-project) | Apache-2.0 WITH LLVM-exception | The `gfx1151` register allocation granule in `engine/layers/persistent_gdn.h` ([`getVGPRAllocGranule`](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.0/llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp#L1295-L1320), [`FeatureISAVersion11_5_1`](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.0/llvm/lib/Target/AMDGPU/AMDGPU.td#L1889-L1892)) |
| [`openai/tiktoken`](https://github.com/openai/tiktoken), [`huggingface/tokenizers`](https://github.com/huggingface/tokenizers), and [`huggingface/transformers`](https://github.com/huggingface/transformers) | MIT / Apache-2.0 | BPE vocabulary and parallel-segment encoding (`tiktoken` `#551`, `tokenizers` `#2022`), and `qwen2_vl` `smart_resize` rules |
| [`huggingface/peft`](https://github.com/huggingface/peft) | Apache-2.0 | Clean-room PEFT LoRA and rsLoRA ([`config.py`](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/config.py), [`layer.py`](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py): `adapter_config.json`, `adapter_model.safetensors`, `use_rslora` `alpha / sqrt(r)` scaling, `rank_pattern`, `alpha_pattern`) format compatibility in `engine/layers/peft_lora_core.h`, `engine/layers/peft_lora.h`, and `engine/model/nemochonk/nemochonk_lora.h` |
| [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) | MIT | Compatible `timings` draft-counter JSON fields and MIT reference DRY repetition penalty formula |
| [`unslothai/unsloth`](https://github.com/unslothai/unsloth), [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), [`scientist42-lab/strix-halo-silicon-atlas`](https://github.com/scientist42-lab/strix-halo-silicon-atlas), [`jhinpan/ROCmKernelWiki`](https://github.com/jhinpan/ROCmKernelWiki), and [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization) | Apache-2.0 / MIT / CC0-1.0 | RDNA 3.5 cache/MALL measurements, kernel microarchitecture notes, and packed MoE/indexer scheduling references |

Crucible also credits these earlier public ideas:

- [powderluv/plasm](https://github.com/powderluv/plasm) (MIT) published a 2-bit `lm_head` screen on December 8, 2026 ([commit](https://github.com/powderluv/plasm/commit/350891b)). It informed the head screen for the main model (`engine/exl3/head_screen.h`), which Crucible released in v0.44.28. The 2-bit head for MTP drafts is earlier Crucible work from v0.32.0 (November 3, 2026).
- [@TheBeaninator](https://github.com/TheBeaninator) (`outsider` on Discord) shared the Panel16 weight layout, from their engine `strixflerp`, on December 4, 2026 ([message](https://discord.com/channels/1384139280020148365/1384591615343198228/1578506871042482349)). They also contributed the register spill fix in [#13](https://github.com/jaedync/crucible-strix-halo/pull/13), which shipped in v0.38.0.
- [@Cheblan](https://github.com/Cheblan) (`sh1roi_` on Discord), the author of [`faf`](https://github.com/Cheblan/faf), suggested on December 6, 2026 that an engine pack weights in the Panel16 layout while it loads them ([message](https://discord.com/channels/1384139280020148365/1384591615343198228/1579009489435107329)).

Both messages are in the `#llms` channel of the [Strix Halo Homelab](https://strixhalo.wiki) Discord server, and the links open for its members.
They came before the load-time weight packing and the panel prefill kernels for NemoChonk in v0.46.0 (`engine/model/nemochonk/kernels/panel.h`).

The offline MXFP4 converter uses two Apache-2.0 format references:

- [vLLM: packed weights and block scales](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/model_executor/layers/quantization/mxfp4.py#L232-L301) ([license](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/LICENSE)).
- [SGLang: compressed tensor names](https://github.com/sgl-project/sglang/blob/5f7ea8fef5ffa742cdc1cf4dbe923c8c4ec6a769/python/sglang/srt/models/kimi_k3.py#L4402-L4415) ([license](https://github.com/sgl-project/sglang/blob/5f7ea8fef5ffa742cdc1cf4dbe923c8c4ec6a769/LICENSE)).

The K3 chat module uses these Apache-2.0 compatibility references:

- [vLLM: added token flags](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/rust/src/tokenizer/src/tiktoken.rs#L502-L535), [XTML segments](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/rust/src/chat/src/renderer/kimi_k3/encoding.rs#L32-L79), [channels](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/rust/src/parser/src/unified/kimi_k3.rs#L10-L48), [streaming replay](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/rust/src/parser/src/unified/kimi_k3.rs#L331-L353) and [tool choices](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/rust/src/parser/src/unified/kimi_k3/grammar.rs#L6-L22) ([license](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/LICENSE)).
- [SGLang: channel markers and partial tags](https://github.com/sgl-project/sglang/blob/5f7ea8fef5ffa742cdc1cf4dbe923c8c4ec6a769/python/sglang/srt/function_call/kimik3_format.py#L3-L23) ([license](https://github.com/sgl-project/sglang/blob/5f7ea8fef5ffa742cdc1cf4dbe923c8c4ec6a769/LICENSE)).
- [crusoecloud/fastokens: Kimi word boundaries](https://github.com/crusoecloud/fastokens/blob/95c1706424909e6ea95e886577611b44be46d2ef/src/tiktoken.rs#L106-L114) ([license](https://github.com/crusoecloud/fastokens/blob/95c1706424909e6ea95e886577611b44be46d2ef/LICENSE)).

The Kimi K3 host reference (`engine/model/kimi_k3/`) is new C++ code. It takes its configuration fields, tensor names and order of operations from these permissive sources:

- vLLM (Apache-2.0, [license](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/LICENSE)): [configuration and layer lists](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/transformers_utils/configs/kimi_linear.py#L16-L235), [latent norm before the expansion](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/models/kimi_k3/nvidia/model.py#L335-L368), [per-token sparse indexer](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/models/kimi_k3/nvidia/dsa.py#L85-L424), [delta attention layer](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/models/kimi_k3/amd/kda.py#L73-L175), [MLA with extra key channels](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/models/kimi_k3/amd/mla.py#L247-L266) and [SiTU-GLU](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/model_executor/layers/activation.py#L162-L190).
- SGLang (Apache-2.0, [license](https://github.com/sgl-project/sglang/blob/5f7ea8fef5ffa742cdc1cf4dbe923c8c4ec6a769/LICENSE)): [Attention Residual bank and mix](https://github.com/sgl-project/sglang/blob/5f7ea8fef5ffa742cdc1cf4dbe923c8c4ec6a769/python/sglang/srt/layers/attn_residual.py#L453-L571), [gated MLA](https://github.com/sgl-project/sglang/blob/5f7ea8fef5ffa742cdc1cf4dbe923c8c4ec6a769/python/sglang/srt/models/kimi_k3.py#L3045-L3326), [latent MoE](https://github.com/sgl-project/sglang/blob/5f7ea8fef5ffa742cdc1cf4dbe923c8c4ec6a769/python/sglang/srt/models/kimi_k3.py#L655-L800) and [MoE layer rule](https://github.com/sgl-project/sglang/blob/5f7ea8fef5ffa742cdc1cf4dbe923c8c4ec6a769/python/sglang/srt/models/kimi_k3.py#L3327-L3335).
- [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) (MIT, Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li, [license](https://github.com/fla-org/flash-linear-attention/blob/47c12393fcef0dc9d7c9e43f2d73f3ee90f6d375/LICENSE)), read through the copy in vLLM: [delta attention recurrence and gate](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/third_party/flash_linear_attention/ops/kda.py#L32-L107) and [query and key L2 norm](https://github.com/vllm-project/vllm/blob/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/third_party/flash_linear_attention/ops/l2norm.py#L37-L91).

## External build and Python dependencies

These packages are installed separately, not copied into this repository.
Package distributions can contain additional third-party notices.
Preserve their full notices when distributing an environment or a linked binary.

| Component | Use | Principal license |
|---|---|---|
| ROCm HIP | GPU headers and runtime | MIT; inspect the selected ROCm distribution |
| LLVM/Clang | HIP compilation | Apache-2.0 with LLVM exceptions |
| GNU compiler runtime | Host C++ build | GPL with applicable runtime exceptions |
| Rust and Cargo | Zero-Python HTTP server (`build/crucible`) and `pd-prefill` binaries | MIT or Apache-2.0 (see `rust/Cargo.lock` for crate licenses) |
| Python | CLI tools, offline references, and test suites | Python Software Foundation License |
| NumPy | CPU numerical references | BSD-3-Clause, plus bundled notices |
| PyTorch CPU | Optional synthetic codec checks and oracle | BSD-3-Clause, plus bundled notices |
| safetensors | Python oracle weight access | Apache-2.0 |
| tokenizers | Checkpoint tokenization | Apache-2.0 |
| huggingface_hub | Optional model download | Apache-2.0 |
| Jinja2 | Sandboxed chat template | BSD-3-Clause |
| MarkupSafe | Jinja2 dependency | BSD-3-Clause |
| pytest | CPU test runner | MIT |
| GitHub checkout/setup-python actions | CPU CI setup | MIT |

Direct Python package metadata was checked in the release test environment on 2026-10-03.
NumPy's wheel also declares 0BSD, MIT, Zlib, and CC0-1.0 terms.
PyTorch's CPU wheel also declares Apache-2.0, LLVM exceptions, BSD-2-Clause, BSL-1.0, and MIT terms.
Linux x86_64 Python 3.12 CI dependencies are hash-pinned in `.ci/requirements-cpu.txt` and `.ci/requirements-ref.txt`.
CI installs those wheels with `--no-deps --only-binary=:all: --require-hashes`.
Recheck the installed distributions in any custom environment before shipping it.
This source release does not include model weights or a bundled Python environment.

## Model weights

Model weight licenses are separate from Crucible's Apache-2.0 engine license.
Each supported model family carries its own upstream license.
Download the complete model repository, including its `LICENSE` file, and read the full terms before commercial use or redistribution.
Do not redistribute checkpoint shards under the engine's license.

| Model family | Upstream / EXL3 checkpoints | License |
|---|---|---|
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B-FP8`, `ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw`, `heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq`, `turboderp/Qwen4-35B-A3B-exl3` | **Apache-2.0** |
| GLM-5.3-Flash | `turboderp/GLM-5.3-Flash-exl3` (`sc_2.60bpw`), `tekosML/GLM-5.3-Flash-EXL3-91GB` (upstream `zai-org/GLM-5.3-Flash`) | **MIT License** |
| Qwen3.8-Flash-Next | `turboderp/Qwen3.8-Flash-Next-exl3` (`3.05bpw_h5_ng5`, `4.05bpw_h6_ng6`, `4.18bpw_h6_ng8`) | **Qwen Community License 1.0** |
| DeepSeek-V4.1-Flash | `turboderp/DeepSeek-V4.1-Flash-1017-exl3` (`1.68bpw`), `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`, `vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw`, `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` | **MIT License** |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini` | **Apache-2.0** |
| NemoChonk-Nano-95B-A7B-Preview | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | **Mistral 5 Ecosystem Open-Weight License** |
| Muse-Glimmer-1.5-30B | `Honkware/Muse-Glimmer-1.5-30B-exl3-SC-4.0bpw`, `Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw` (upstream `meta-models/Muse-Glimmer-1.5-30B-assistant`) | **Apache-2.0** |
| Hy4.1-flash | `Honkware/Hy4.1-flash-exl3-4.0bpw`, `Xylolabs/Hy4.1-flash-EXL3-4.0bpw` (upstream `tencent/Hy4.1-flash`) | **Tencent HY License** |

### Qwen4-35B-A3B

Official `Qwen/Qwen4-35B-A3B-FP8` and the verified Qwen4-35B-A3B EXL3 packs carry **Apache-2.0** (inherited from `Qwen/Qwen4-35B-A3B`).

| Checkpoint | Checked immutable revision |
|---|---|
| `Qwen/Qwen4-35B-A3B-FP8` | `96ea0a8503cae69ab63ba4710bce595e50d2998e` |
| `ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw` | `713a5ea2d242bcf4aa33e612f6c4de72129c4ab2` |
| `heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq` | `dcb026fade48763e2fa70eb56e6fb477589dee81` |

Sources checked on 2026-12-10:

- [Qwen/Qwen4-35B-A3B-FP8 license](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/LICENSE).
- [ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw license](https://huggingface.co/ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw/blob/713a5ea2d242bcf4aa33e612f6c4de72129c4ab2/LICENSE).
- [heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq license](https://huggingface.co/heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq/blob/dcb026fade48763e2fa70eb56e6fb477589dee81/LICENSE).

All checked Qwen4 `LICENSE` files (including `turboderp/Qwen4-35B-A3B-exl3`) have SHA-256 `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a` (Apache License Version 2.0, January 2004).
The optional DFlash2 drafter repository (`RadixArk/Qwen4-35B-A3B-Dflash2`) does not ship a separate `LICENSE` file; check its upstream repository terms before commercial use.

### GLM-5.3-Flash

Verified GLM-5.3-Flash EXL3 packs carry the **MIT License** (`Copyright (c) 2026 Z.AI Co., Ltd`, inherited from upstream `zai-org/GLM-5.3-Flash`).

| Checkpoint | Checked immutable revision |
|---|---|
| `turboderp/GLM-5.3-Flash-exl3` (`sc_2.60bpw`) | `24781209f2862a939cc21e01d256c943bd1a58a3` |
| `tekosML/GLM-5.3-Flash-EXL3-91GB` | `fccd22498300804272b6eb7df8e3d4b0b4d4ee67` (`fccd22498300`) |

Sources checked on 2026-12-10 and 2026-12-14:

- [GLM-5.3-Flash `sc_2.60bpw` license](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/blob/24781209f2862a939cc21e01d256c943bd1a58a3/LICENSE) (SHA-256 `30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1`).
- [GLM-5.3-Flash-EXL3-91GB repository](https://huggingface.co/tekosML/GLM-5.3-Flash-EXL3-91GB/tree/fccd22498300804272b6eb7df8e3d4b0b4d4ee67) (MIT License, pinned commit `fccd22498300`).

### Qwen3.8-Flash-Next

All Qwen3.8-Flash-Next EXL3 packs use **Qwen Community License 1.0**.
It is not Apache-2.0 or MIT.

| EXL3 pack | Checked immutable revision |
|---|---|
| `3.05bpw_h5_ng5` | `69e33439ae950f17bcbe95c98f117d80f759ab6d` |
| `4.05bpw_h6_ng6` | `55a732e0c4c3d4614bc42b68493bb930d9b02c0a` |
| `4.18bpw_h6_ng8` | `9796a106f998afbeb1cfd9adca0cdf057c7eae00` |

Sources checked on 2026-10-03:

- [3.05 pack license](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/blob/69e33439ae950f17bcbe95c98f117d80f759ab6d/LICENSE).
- [4.05 pack license](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/blob/55a732e0c4c3d4614bc42b68493bb930d9b02c0a/LICENSE).
- [4.18 pack license](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/blob/9796a106f998afbeb1cfd9adca0cdf057c7eae00/LICENSE) (checked on 2026-11-14).

The three LICENSE files have SHA-256 `a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08`.

The license requires preservation of its copyright and permission notice.
Large commercial products have model-name display requirements at the stated user or revenue thresholds.
Commercial Model-as-a-Service or AI Work Assistant businesses need a separate Qwen license, subject to the stated internal-use exception.
Read the full license for definitions, thresholds, exceptions, and applicable conditions.
Do not infer commercial permission from this short summary.

### DeepSeek-V4.1-Flash

Verified DeepSeek-V4.1-Flash EXL3 packs carry the **MIT License** (`Copyright (c) 2023 DeepSeek`, inherited from upstream DeepSeek-V4.1-Flash).

| Checkpoint | Checked immutable revision |
|---|---|
| `turboderp/DeepSeek-V4.1-Flash-1017-exl3` (`1.68bpw`) | `4a72d55980fd56672eec4f9aabdff239fc961a29` |
| `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw` | `4c50e518102133f3b071141087be2ba2f303ed09` (`4c50e518`) |
| `vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw` | `943a30c66b391db14b70bf01efdeffde23d45a90` |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` | `32e2342f` |

Sources checked on 2026-12-14 and 2026-12-15:

- [DeepSeek-V4.1-Flash 1017 `1.68bpw` license](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/blob/4a72d55980fd56672eec4f9aabdff239fc961a29/LICENSE) (SHA-256 `f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040`).
- [DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw repository](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw/tree/4c50e518102133f3b071141087be2ba2f303ed09) (MIT License, pinned commit `4c50e518`).

### Inkling 2 Mini

Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`,
Thinking Machines Lab, Inc.) is released under **Apache-2.0**. The chat template test fixture at
[inkling2_chat_template.jinja](../rust/crucible-chat/tests/fixtures/inkling2_chat_template.jinja) is copied from
that upstream revision for parity testing.

### NemoChonk-Nano-95B-A7B-Preview

NemoChonk-Nano-95B-A7B-Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, checked revision `9cd610c3f4de49ebdaed5ca745acee74757713d6` on 2026-12-17) is released under the **Mistral 5 Ecosystem Open-Weight License**.
Download the upstream repository and read its `LICENSE` terms before commercial use or redistribution.

### Hy4.1-flash

Hy4.1-flash (`tencent/Hy4.1-flash`, checked revision `e08355106a4203e212bc512c809912a28d2509ff`) uses the **Tencent HY License**.
The EXL3 packs (`Honkware/Hy4.1-flash-exl3-4.0bpw` revision `6525742a91e7f4dbb92d7736f004e955168ff588` and `Xylolabs/Hy4.1-flash-EXL3-4.0bpw` revision `2f9d4a70184917b98347e1ec5758c58960aad60b`, checked on 2026-12-26) inherit the same license.
Download the upstream repository and read its license terms before commercial use or redistribution.
