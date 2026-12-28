# Qwen3.8-Flash-Next forward specification

Related guides: [Qwen 3.8 Flash Next](models/flash-next.md), [Architecture](ARCHITECTURE.md), [engine/model/flashnext/README.md](../engine/model/flashnext/README.md), [16-bit n-gram table](NGRAM16.md), [Benchmarks](BENCHMARKS.md), and [Documentation index](README.md).

## Scope and source identities

This specification defines the text trunk and MTP predictor for Crucible on AMD `gfx1151`.
It covers neither the vision encoder nor token sampling.
Architecture names are HF `qwen4_exp` and GGUF `qwen4exp`.
Trunk semantics follow the pinned HF/PyTorch implementation, and MTP semantics follow the agreeing TensorFold and Gufo implementations.
Floating-point compatibility is a separate choice: the three reference engines do not produce identical floating-point outputs.

Citation prefixes below denote paths relative to these source identities:

| Prefix | Root and identity |
| --- | --- |
| `E/` | `exllamav3/` in the ExLlamaV3 repository, ExLlamaV3 `d3739fd393337b1ff4d6c2a342b12f0c87a9592f` |
| `T/` | `src/tensorfold/` in the TensorFold repository, TensorFold `17c73e189f5e6a5304cda7ea37f086f9c49b4788` |
| `G/` | `gufo/src/models/qwen38_flash_next/`, Gufo `373f79d64c29cb0e06c22390cf1c9d1f70fd7e2f` |
| `HF` | Transformers `3713bd839e580d07e4b70f2c89e986cb3c0e8ddf`, `src/transformers/models/qwen4_exp/modeling_qwen4_exp.py` |
| `HFC` | same Transformers revision, `configuration_qwen4_exp.py` |
| `C` | `config.json` of the checkpoint below |
| `Q` | `quantization_config.json` of the checkpoint below |
| `I` | normalized safetensors header inventory of the checkpoint below |

Checkpoint: [`turboderp/Qwen3.8-Flash-Next-exl3`, branch `3.05bpw_h5_ng5`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/3.05bpw_h5_ng5), resolved to **`69e33439ae950f17bcbe95c98f117d80f759ab6d`** (EXL3 version 1.4.4).
The audit verified config and quantization manifests against safetensors headers at this immutable revision using read-only clones.
`I` records file name, shape, dtype, header length, and byte offsets directly from headers.

## 1. Geometry, conventions and numerical contract

For one unpadded text sequence, `t` is the absolute token position, `D=2560`, `S=4`, `W=S*D=10240`, low rank `L=320`, and vocabulary `V=248320`.
Linear layers compute `linear(A,x)=A x` with weight shape `[out,in]` and no bias unless noted.
`sigmoid(x)=1/(1+exp(-x))` and `SiLU(x)=x*sigmoid(x)`.
Every norm epsilon is **1e-6**, and inference applies no dropout.
All 48 trunk blocks contain MoE.
Zero-based layers `3,7,...,47` use QSA (12 blocks); the other 36 blocks use Gated DeltaNet.
PLE runs before zero-based layer **1** (`ple_layer_ids=[2]` is one-based). [C:16-155; E/architecture/qwen4_exp.py:85-215,254-284; G/config.cpp:96-177; HF:1258-1271]

Define centered RMSNorm over a group of `n` features:

```text
CN(x,w,n) = cast_input_dtype(x_fp32 * rsqrt(sum(x_fp32^2)/n + 1e-6)
                             * (1 + w_fp32))
```

The `+1` executes in fp32.
The checkpoint stores **gamma minus one** for hyper-connection, attention q/k, indexer q/k, PLE, and MTP input norms, and direct gamma for GDN gated RMSNorm.
Grouped norms normalize each 2560-feature stream independently with distinct gamma entries across all 10240 channels. [HF:152-195; T/families/qwen4_exp/model_layers.py:121-157; T/families/qwen4_exp/cuda/exl3.py:140-173]

**HF-compatible dtype contract:** the original model uses bf16 at operation boundaries. Norm statistics, QSA scores, softmax, and DeltaNet state, decay, and recurrence run in fp32.
GDN q/k normalization executes in fp32, not bf16 RMSNorm.
Do not infer activation dtype from EXL3 fp16 storage.
ExLlamaV3 uses fp32 residual streams with fp16 intermediates, and Gufo uses its own fp32/fp16 GGUF schedule.
Section 4 specifies TensorFold's row-invariant bf16 schedule; it is distinct from bitwise HF backend equivalence. [HF:167-195,403-459,576-610,811; E/architecture/qwen4_exp.py:119-198; E/modules/hyperconnections.py:26-39,219-244; G/reference.cpp:26-67; T/families/qwen4_exp/cuda/glue.py:1-21]

### State per sequence

- Each DeltaNet block stores raw pre-conv projection history `[3,10240]` and fp32 state `[48,128,128]`, both zero initially. ExLlamaV3 retains four conv slots for its API, though only three past projections are needed mathematically.
- PLE stores the last two literal token IDs (EOS-padded initially) and normalized gated-value history `[9,10240]` (zero initially).
- Each QSA block stores K and V `[t+1,2,256]`, raw indexer K `[t+1,128]`, and completed pooled indexer K `[floor((t+1)/4),128]`. Plain bf16 is the baseline; KV quantization is an optional engine approximation.
- MTP maintains its **own** QSA KV/indexer caches and predictor position separate from trunk QSA caches.

[HF:432-443,485-493,536-566,1133-1160,1218-1233; G/reference.cpp:70-103; T/families/qwen4_exp/model_layers.py:211-286; T/families/qwen4_exp/cuda/forward.py:209-215]

## 2. One decode token, in execution order

### 2.1 Embedding and stream expansion

Gather `e=embed_tokens[token]`, shape `[2560]`, stored bf16, with no embedding scale.
Tile **whole vectors** stream-major: `H[s,d]=e[d]`, flattened as `[e,e,e,e]`.
Preserve the final pre-collapse `H` for MTP. [Q:15-27; HF:1423-1424,1478-1495; E/modules/hyperconnections.py:26-39; G/reference.cpp:559-575]

For each trunk block `i=0..47`, run optional PLE, attention HC read, attention branch, HC write-back, MoE HC read, MoE branch, and HC write-back. [HF:1273-1310; G/reference.cpp:578-597; T/families/qwen4_exp/model.py:229-250]

### 2.2 PLE, only before layer 1's attention mixer

#### Exact hash and gather

Hash literal token IDs, including multimodal placeholder IDs when embeddings are substituted.
Let `u0=token[t]`, `u1=token[t-1]`, and `u2=token[t-2]`.
Missing history uses `EOS=248044`.
For shifts 1 and 2, substitute EOS if the source lies before sequence start or before the segment following the most recent **previous** EOS.
A current EOS token keeps its older context, whereas an earlier EOS cuts all context to its left.
Only hash history resets at EOS; PLE convolution and DeltaNet state do not reset. [HF:1117-1160; G/ngram.cpp:26-66; E/modules/ple.py:435-455]

Checkpoint multipliers read from `ngram_embedding.safetensors` auxiliary tensors:

```text
m = [23703573157769, 20109073645365, 8052911324071]
hash2 = (u0*m0) XOR (u1*m1)
hash3 = hash2 XOR (u2*m2)
row[h] = (hash2 if h < 8 else hash3) % vocab[h] + offset[h]
```

Compute products and XOR in 64-bit integer arithmetic; never use 32-bit multiplication.
These multipliers keep all valid vocabulary products nonnegative and below signed `2^63`, so signed PyTorch remainder and unsigned C++ modulo agree. [HF:1048-1058,1160-1176; G/ngram.cpp:31-55; T/families/qwen4_exp/model.py:41-82,115-142; checkpoint auxiliary bytes `26456..26735`, 35 little-endian int64 values]

| Head | Order | Modulus | Offset |
| ---: | ---: | ---: | ---: |
| 0 | 2 | 20000003 | 0 |
| 1 | 2 | 20000023 | 20000003 |
| 2 | 2 | 20000033 | 40000026 |
| 3 | 2 | 20000047 | 60000059 |
| 4 | 2 | 20000059 | 80000106 |
| 5 | 2 | 20000063 | 100000165 |
| 6 | 2 | 20000069 | 120000228 |
| 7 | 2 | 20000077 | 140000297 |
| 8 | 3 | 20000081 | 160000374 |
| 9 | 3 | 20000093 | 180000455 |
| 10 | 3 | 20000107 | 200000548 |
| 11 | 3 | 20000147 | 220000655 |
| 12 | 3 | 20000153 | 240000802 |
| 13 | 3 | 20000159 | 260000955 |
| 14 | 3 | 20000161 | 280001114 |
| 15 | 3 | 20000171 | 300001275 |

The 16 heads occupy disjoint table regions: 320001446 unpadded rows, padded to **320001536**, in 128 shards of 2500012 rows.
Each row has 160 features; concatenate the 16 gathered rows in head order to `[2560]`.
Moduli are the first 16 primes above 19999999.
Multiplier derivation uses seed 1234, PLE index 0, `base_seed=1234+10007*ple_index`, and SplitMix64 constants `0x9E3779B97F4A7C15`, `0xBF58476D1CE4E5B9`, and `0x94D049BB133111EB`.
Always validate derived constants against stored auxiliaries. [HFC:156; HF:1034-1058,1080-1116; T/families/qwen4_exp/cuda/exl3.py:175-183; Q:54129-55185]

The 5-bit PLE `.trellis` uses a **row codec**, not an EXL3 linear matrix.
Each row stores 51 int16 words: one fp16 scale plus 800 packed bits.
Dequantization returns fp16 `codebook_value*row_scale + head_bias[h,d]` with `[16,160]` fp16 head bias.
TensorFold converts looked-up values to bf16.
Keep this table out of the linear-weight streamer. [E/modules/ngram_embedding.py:16-23,188-206; T/families/qwen4_exp/cuda/exl3_pack.py:110-156; upstream TensorFold repo `17c73e18`: `test_qwen4_exp_exl3.py:60-79`; Q:54129-55185]

#### PLE forward

With gathered vector `Eple[2560]` and input streams `H[4,2560]`:

```text
K = CN(reshape(linear(key_proj,Eple), [4,2560]), norm_key, 2560)
V = linear(value_proj,Eple)                                  # [2560]
Q = CN(H, norm_query, 2560)                                  # each stream
score[s] = sum_d K[s,d]*Q[s,d] / sqrt(2560)
a[s] = sign(score[s])*sqrt(max(abs(score[s]), 1e-6))
U[s,d] = sigmoid(a[s])*V[d]                                  # [4,2560]
N = CN(U, norm_conv, 2560)
conv[t,c] = sum_{j=0..3} conv_weight[c,j]*N[t-9+3*j,c]
PLE[t] = U[t] + SiLU(conv[t])
H[t] = H[t] + PLE[t]
```

`key_proj=[10240,2560]` and `value_proj=[2560,2560]` are plain fp16.
PLE conv is depthwise `[10240,1,4]` fp16, no bias, dilation **3**, causal zero padding, retaining the last **9 normalized input rows** rather than conv output.
Norm weights are bf16.
`sign(0)=0`, yielding sigmoid gate `0.5`.
HF uses bf16 operation boundaries; ExLlamaV3 computes PLE key, query, and gated values in fp32 and conv input in fp16. [HF:1183-1255; E/modules/ple.py:155-214,344-358,418-433; G/reference.cpp:151-222; Q:55186-55242; I:80459-80473]

### 2.3 Hyper-connection read and write around each sublayer

This mechanism is a **gated residual**, not DeepSeek manifold HC (no Sinkhorn and no 4x4 stream-combine matrix).
Given raw streams `H`:

```text
N[s,d] = CN(H[s,d], hc_norm[s,d], 2560)
f = flatten_stream_major(N)                                 # [10240]
a = SiLU(linear(input_mix_weight_down,f)/4)                  # [320]
b = sigmoid(linear(input_mix_weight_up,a))                  # [10240]
x[d] = (1/4)*sum_s reshape(b,[4,2560])[s,d]*N[s,d]           # [2560]
inject[s] = 2*sigmoid(linear(block_inject_weight,f)[s]/4)     # [4]
y = sublayer(x)                                             # [2560]
Hnew[s,d] = H[s,d] + inject[s]*y[d]
```

Down, up, and injection weights are plain fp16 with shapes `[320,10240]`, `[10240,320]`, and `[4,10240]`.
The mixer reads **normalized** streams, and write-back adds to **raw** input streams.
Injection uses one scalar per stream; input mixing is per channel, with distinct norm gamma per stream.
Attention and MoE use independent mixer weights.
Divide by 4 after down projection, injection projection, and stream sum, never after up projection. [HF:1003-1031,1299-1310; E/modules/hyperconnections.py:219-244,403-415,468-494; T/families/qwen4_exp/model_layers.py:160-200; G/reference.cpp:106-146; Q:30-64]

### 2.4 Gated DeltaNet branch, layers other than `3 mod 4`

Projection geometry and order:

| Projection | Weight shape | Output / layout |
| --- | --- | --- |
| `in_proj_qkv` | `[10240,2560]` | contiguous `[q:2048 | k:2048 | v:6144]` |
| `in_proj_z` | `[6144,2560]` | `[48,128]` output gate logits |
| `in_proj_b` | `[48,2560]` | beta logits |
| `in_proj_a` | `[48,2560]` | decay/time-step logits |
| `out_proj` | `[2560,6144]` | branch output `[2560]` |

A fused runtime projection may concatenate `[qkv | z | b | a]` (width **16480**).
Checkpoint qkv splitting stays unchanged, and `z`, `a`, and `b` bypass conv. [HF:465-509,527-532,565-585; T/families/qwen4_exp/cuda/gdn.cu:57-64; T/families/qwen4_exp/cuda/exl3.py:166-173; Q:65-193]

1. Project `x` to `qkv`, `z`, `b`, and `a`.
2. Run depthwise causal conv over raw `qkv` (kernel 4, no bias): `c[t,ch]=SiLU(sum_{j=0..3} wconv[ch,j]*qkv[t-3+j,ch])`. Store raw `qkv` in conv history, not SiLU output. Split `c` into `q[16,128]`, `k[16,128]`, and `v[48,128]`.
3. Normalize in fp32: `qhat=q/sqrt(sum(q*q)+1e-6)/sqrt(128)` and `khat=k/sqrt(sum(k*k)+1e-6)`.
4. Map value head `h` to key/query head **floor(h/3)**. Native HF repeats each key head across three adjacent value heads (not `h % 16` unless tensors are permuted to GGUF tiled layout).
5. Compute fp32 `glog[h]=-exp(A_log[h])*softplus(a[h]+dt_bias[h])` (softplus threshold 20) and `decay[h]=exp(glog[h])`. Compute `beta[h]=sigmoid(b[h])` rounded to activation dtype before recurrence. `A_log` and `dt_bias` are `[48]` bf16 widened to fp32; `A_log` is a log value, not GGUF's pre-negated `A`.
6. Update fp32 state and read output `y` from the **updated** state.

For state orientation `[key,value]`, per value head:

```text
Sd = decay*Sprevious                                       # [128,128], fp32
memory[j] = sum_i Sd[i,j]*khat[i]
delta[j] = beta*(v[j]-memory[j])
Snew[i,j] = Sd[i,j] + khat[i]*delta[j]
y[j] = sum_i Snew[i,j]*qhat[i]
```

State starts at zero.
Transposing state to `[value,key]` (as TensorFold and Gufo do) requires transposing the contractions.
Keep state and contractions in fp32. [HF:403-459,534-621; E/modules/gated_delta_net.py:1138-1209; G/reference.cpp:242-322; T/families/qwen4_exp/cuda/gdn.cu:31-45,57-140]

7. Apply per-head gated RMSNorm over 128 values with shared direct gamma `[128]`, **sigmoid `z`** (not SiLU), and norm **before** gate. HF boundary order:

```text
yb = bf16(y)
r = rsqrt(mean(fp32(yb)^2)+1e-6)
yn = bf16(bf16(fp32(yb)*r)*gamma)
yg = bf16(fp32(yn)*sigmoid(fp32(z)))
```

Concatenate `[48,128]` to `[6144]`, apply `out_proj`, and run attention-site HC write-back.
Gamma multiplication executes in input dtype before the fp32 gate, unlike centered RMSNorm's single final cast. [HF:180-195,616-624; T/families/qwen4_exp/cuda/gdn.cu:115-140; E/architecture/qwen4_exp.py:130-136]

### 2.5 QSA sparse attention branch, layers `3 mod 4`

Project `x` with native checkpoint layout:

| Projection | Weight shape | Output |
| --- | --- | --- |
| `q_proj` | `[12288,2560]` | reshape `[24,512]`, each head `[q:256 | gate:256]` |
| `k_proj` | `[512,2560]` | `[2,256]` |
| `v_proj` | `[512,2560]` | `[2,256]` |
| `indexer.index_qk_proj` | `[640,2560]` | `[4*128 query | 1*128 raw key]` |
| `o_proj` | `[2560,6144]` | `[2560]` |

Query gates interleave **per head**, not as one global `[6144 q | 6144 gate]`.
Apply shared-gamma CN independently per 256-feature `q` and `k` head.
`V` has neither norm nor RoPE.
Indexer queries use dedicated 128-feature CN; cache raw indexer keys **before** norm or RoPE. [HF:673-718,819-900; E/architecture/qwen4_exp.py:144-196; G/reference.cpp:336-393; T/families/qwen4_exp/model_layers.py:337-364,420-454]

#### Partial, interleaved-section RoPE

Rotary dimension is **64** on both main and 128-wide indexer heads; channels `64..` stay unchanged.
Pairing is split-half `(j, j+32)` for `j=0..31`, with `inv_freq[j]=10000000^(-2*j/64)`.
Text tokens set temporal, height, and width positions to `t`.
Multimodal coordinates `p=(pT,pH,pW)` use interleaved mRoPE sections **[11,11,10]**:

```text
axis(j) = H if j % 3 == 1 and j < 33
          W if j % 3 == 2 and j < 30
          T otherwise
angle[j] = p[axis(j)]*inv_freq[j]
rot[j]    = x[j]*cos(angle[j]) - x[j+32]*sin(angle[j])
rot[j+32] = x[j+32]*cos(angle[j]) + x[j]*sin(angle[j])
```

HF computes fp32 `cos/sin` then casts them to input dtype; TensorFold CUDA rotates in fp32 then rounds to bf16.
Rotate Q, K, and normalized indexer Q at query position; rotate pooled indexer K at **block-start** position. [HF:79-149,629-669,713-745; G/reference.cpp:365-393; T/families/qwen4_exp/cuda/glue.py:276-338; T/families/qwen4_exp/cuda/attention.py:192-225; C:137-146]

#### Pool, score, select

At query `t`, set `n=t+1` and `b=floor(n/4)`.
Cache main K/V and raw indexer K.
When four-token block `j` completes:

```text
raw_pool[j] = fp32_mean(raw_indexer_K[4*j : 4*j+4])
pooled_K[j] = RoPE(CN(cast_activation_dtype(raw_pool[j]), indexer_k_norm,128),
                  position_of_token(4*j), rotary_dim=64)
score[j] = sum_{h=0..3} max(dot_fp32(indexer_Q[h],pooled_K[j]),0)/sqrt(128)
```

Only complete causal blocks `j<b` are selectable.
If `b<=512`, attend to all `n` tokens.
Otherwise select the top **512 blocks** (**2048 tokens**) and append the incomplete tail `4*b..t` (0 to 3 tokens), giving up to **2051** attended tokens.
There is **no fixed recent sliding window**.
Once a block completes, it competes with all other blocks; at `n % 4 == 0`, even the newest complete block is not guaranteed selection. [HF:728-765; E/modules/qsa_indexer.py:147-162,199-239; G/reference.cpp:404-484; T/families/qwen4_exp/cuda/attention.py:228-291]

**Crucible deterministic selection rule:** rank by fp32 score descending, then block ID ascending on ties. Emit selected blocks in ascending block-ID order, tokens ascending inside blocks, and tail last.
TensorFold CUDA, Gufo's scalar stable sort, and optimized ExLlamaV3 DSA top-k use this tie rule.
**HF `torch.topk`**, ExLlamaV3's torch fallback, and unfused MLX `argpartition` inherit backend tie order; stable ties are a deterministic refinement, not a PyTorch guarantee. [T/families/qwen4_exp/cuda/attention.py:250-291,303-353; E/modules/qsa_indexer.py:226-239,283-288; G/reference.cpp:455-473; HF:757]

On padded or packed inputs, HF builds blocks from the ordered **visible token list**, not physical indices `4*j`.
The absolute-index formula requires contiguous unpadded sequence caches; never mix requests inside one block. [HF:727-746]

#### Main GQA and output gate

Query head `h` uses KV head **floor(h/12)** over selected positions `P`:

```text
logit[p] = dot(q[h],K[p,floor(h/12)]) / sqrt(256)             # scale 1/16
prob = softmax_fp32(logit), then cast to activation dtype
context[h] = sum_p prob[p]*V[p,floor(h/12)]
gated[h,d] = context[h,d]*sigmoid(query_gate[h,d])
y = linear(o_proj, flatten_heads(gated))                     # [2560]
```

Run attention-site HC write-back next.
This layer uses no softcap, sink token, sliding-window bias, or extra indexer gate; sparse selection masks standard causal attention over raw K/V. [HF:782-817,847-900; G/reference.cpp:486-526; T/families/qwen4_exp/model_layers.py:453-478]

### 2.6 MoE branch, every layer

Read `x` (`[2560]`) from the MoE HC mixer and compute 512 logits with router `[512,2560]`.
Reference activation is **softmax** (not sigmoid); pick **top 10** and renormalize selected probabilities to sum to 1 (`norm_topk_prob=True` by HF default).
There is no router bias, correction bias, group selection, or routed scaling factor (scale **1**). [HF:960-979; HFC:163; E/architecture/qwen4_exp.py:200-229; T/families/qwen4_exp/model_layers.py:494-527; G/reference.cpp:530-548]

For each selected expert `e` (intermediate width 640, 512 experts per layer):

```text
a_e = SiLU(linear(gate_proj[e],x))*linear(up_proj[e],x)       # [640]
y_e = linear(down_proj[e],a_e)                               # [2560]
y_routed = sum_{selected e} weight[e]*y_e
```

Gate and up shapes are `[640,2560]`; down is `[2560,640]`.
The shared expert is a separate 640-wide SwiGLU evaluated on every token with scalar gate `sigmoid(linear(shared_expert_gate,x))` (weight `[1,2560]`).
Output is `y_routed + shared_gate*y_shared`, followed by MoE HC write-back.
The shared expert sits outside the top-10 softmax; TensorFold's pseudo-expert ID 512 is a runtime convention only. [HF:904-958,981-1000; G/reference.cpp:550-590; T/families/qwen4_exp/cuda/exl3.py:154-157; T/cuda/moe.py:57-89]

For Crucible's deterministic schedule, rank by descending **fp32 logits** and lower expert ID on ties.
Compute normalized weights directly as `exp(l_e-max_selected)/sum_selected exp(...)`.
Accumulate top-10 slots in selection order plus shared expert as slot 10 in fp32, then round once.
HF eager accumulates by expert ID in bf16 with `index_add_`, so rounding differs (section 4). [T/cuda/moe.py:57-89,156-179; HF:940-958; G/kernels/rocm/kernels.hip.cpp:2420-2494]

### 2.7 Final mixer, LM head and logits

After layer 47 MoE write-back, keep the raw `[4,2560]` stack for MTP.
Collapse it with a dedicated final HC mixer using section 2.3's grouped norm and down/up read formulas, with **no injection projection and no residual write-back**.
There is **no separate final RMSNorm**.
Apply untied `lm_head[248320,2560]` to produce logits `[248320]`, with no softcap or output rescaling. [HF:1390-1395,1493-1495,1664,2515; E/architecture/qwen4_exp.py:277-301; G/reference.cpp:599-607; Q:2598844-2598905]

## 3. Prefill, verification windows and MTP

### 3.1 Prefill differences

The same equations run on `[B,R,D]` rows (stream tiling `[B,R,4,D]`).
HC and routing act per row; only conv, recurrence, and causal caches couple rows:

- GDN conv runs batched over `[old_tail; projections]`. HF prefill uses chunked gated-delta scan instead of serial recurrence; a chunked WY/scan kernel must start from carried fp32 state and save final state.
- PLE hashes use prior history plus current rows; conv carries the last nine normalized rows across chunks. EOS masking resets hashes only.
- QSA query `r` selects only blocks complete by position `past+r`; never read future keys from the chunk. Incomplete trailing blocks continue across chunks.
- All rows update states and caches, while generation needs final mixer and LM head only on the last prompt row (scoring requests all rows).

[HF:536-566,587-610,727-765,1133-1160,1218-1233; T/families/qwen4_exp/cuda/forward.py:170-192,239-255,400-424; G/reference.cpp:248-273; TensorFold recipe `recipes/qwen3.8-flash-next.md:30-58`]

TensorFold dequantizes dense EXL3 weights once per prompt chunk for fixed-tile GEMM and groups routed experts in windows up to 1024 rows.
ExLlamaV3 varies HC kernels by row count (including int8 HC on Ampere+ NVIDIA), and Gufo's scalar and bulk prefills differ bitwise.
Matching token counts across engines do not guarantee identical cache states. [T/families/qwen4_exp/cuda/exl3_pack.py:16; E/modules/hyperconnections.py:244-253,332-350,415-465; Gufo `gufo/docs/models/qwen3.8-flash-next/QUALITY.md:12-23`; TensorFold recipe:158-195]

### 3.2 Multi-row verification

An `R`-token verification window equals `R` serial causal steps, not independent requests.
Each row needs its own HC gates, routes, QSA selection (`end=past+r+1`), and logits.
DeltaNet and causal conv run serially across window rows.
Independent requests keep separate recurrent, conv, hash, and KV state even when sharing launches. [T/families/qwen4_exp/cuda/gdn.cu:57-153; T/families/qwen4_exp/cuda/attention.py:228-265; T/families/qwen4_exp/cuda/forward.py:135-168,442-490]

Row-exact speculation requires:

1. Shape-only tiling, split-K, and identical reduction order for 1-row and `R`-row projections, routers, and experts.
2. Identical recurrent update code for forward and replay (TensorFold disables FMA contraction).
3. Prefix-only commit for `k<R` accepted rows: replay GDN state and advance hash history by accepted tokens. Keep the last three raw qkv rows and nine normalized PLE rows after `k`. Truncate KV lengths, discard un-completed pooled blocks, and keep incomplete-block raw keys.
4. Realignment of speculative MTP cache and hidden carry to the accepted trunk prefix.

[T/families/qwen4_exp/cuda/gdn.cu:3-8,31-45,155-180; T/families/qwen4_exp/cuda/forward.py:563-596; T/families/qwen4_exp/model_layers.py:239-246; E/modules/gated_delta_net.py:244-316; T/families/qwen4_exp/runtime.py:28-43; TensorFold recipe:30-36]

### 3.3 MTP predictor specification

Let trunk input at `t` be `x_t`, its **pre-final-mixer** residual stack be `H_t[4,2560]`, and its sampled next token be `x_(t+1)`.
MTP takes **`H_t` plus `embed_tokens[x_(t+1)]`** to predict `x_(t+2)`.
Never pass the collapsed `[2560]` hidden state or `x_t`.
`mtp_use_hidden_state_from_layer=null` selects the last trunk stack. [E/architecture/qwen4_exp_mtp.py:18-36,133-167; T/families/qwen4_exp/mtp.py:1-47; C:94-109]

Input fusion:

```text
E = CN(embed_tokens[x_(t+1)], pre_fc_norm_embedding, 2560)
N = CN(flatten(H_t), pre_fc_norm_hidden, 10240)               # ONE full-width norm
Ep = linear(fc_embedding,E)                                 # [2560]
Hp[s] = linear(fc_hidden,reshape(N,[4,2560])[s])             # shared [2560,2560]
F[s,d] = Hp[s,d] + Ep[d]                                    # no averaging/broadcast of Hp
```

Both FC weights are shared across four streams.
Unlike every HC norm, `pre_fc_norm_hidden` is **not grouped**: it normalizes all 10240 elements together with `[10240]` gamma. [T/families/qwen4_exp/mtp.py:20-47; G/reference.cpp:634-671; G/kernels/rocm/executor.cpp:2556-2574]

Next run one dedicated decoder block: attention HC read, full **QSA**, HC write-back, MoE HC read, 512-expert/top-10 MoE with shared expert, and HC write-back. MTP QSA uses the same dimensions, ratio, budget, and RoPE as trunk QSA, with its own cache.
This checkpoint's MTP block has no PLE or GDN.
Keep raw output stack `Hdraft`, collapse it with MTP's own combine-less HC mixer, and apply the shared trunk LM head.
Trunk and MTP share **only `embed_tokens` and `lm_head`**; FCs, norms, block weights, final mixer, and caches are dedicated. [E/architecture/qwen4_exp_mtp.py:79-115,143-162; T/families/qwen4_exp/mtp.py:20-47; T/families/qwen4_exp/cuda/exl3.py:211-217; G/reference.cpp:673-698]

To chain drafts, pair `Hdraft` with the proposed token's embedding and rerun the same block while advancing MTP position.
Prompt catch-up feeds aligned pairs `(trunk_stack[t], next_token[t+1])`.
ExLlamaV3 and TensorFold export raw stack, not final mixer output, for chaining. [T/families/qwen4_exp/cuda/mtp.py:1,37-74; G/reference.cpp:629-630,686-698; E/architecture/qwen4_exp_mtp.py:29-58,184-192]

Load MTP's final mixer explicitly from **`mtp_hyper_connection_mixer_patch.safetensors` outside the main index**.
TensorFold's optional restricted-vocabulary 4-bit draft head is a proposal optimization only; trunk verification still uses the full EXL3 LM head. [T/families/qwen4_exp/cuda/exl3_pack.py:15,38-47; T/families/qwen4_exp/cuda/exl3.py:225-231; T/families/qwen4_exp/cuda/mtp.py:55-68; TensorFold recipe:178-184]

## 4. Cross-check verdicts and exactness rules

### Semantic agreements and disagreements

| Topic | Verdict and implementation consequence |
| --- | --- |
| Trunk op order, HC equations, PLE layer, sigmoid GDN gate, QSA budget, MoE | All three agree mathematically with HF. The engine-specific storage layouts and round points are not interchangeable. See section 2's independent citations. |
| MTP hidden normalization | **ExLlamaV3 differs semantically.** It normalizes each stream over 2560, while TensorFold and Gufo normalize the complete 10240 vector. Two independent implementations confirm full-width normalization. HF ignores MTP weights, so there is no HF MTP-forward oracle. ExLlamaV3 marks its handling of this step as unverified in `qwen4_exp_mtp.py`. Choose full-width norm. [E/modules/arch_specific/qwen4_exp_mtp.py:12-24,145-150; T/families/qwen4_exp/mtp.py:24,44; G/reference.cpp:641-645; HF:1322-1324] |
| GDN head mapping and A parameter | Native HF/EXL3 use h//3 and A_log. Gufo uses h%16 with converted value-side tensors, and uses `exp(ssm_a*softplus(...))` where ssm_a represents negative exp(A_log). These are storage transformations, not permission to apply GGUF mapping to EXL3. [HF:580-584; G/reference.cpp:278-291; T/families/qwen4_exp/cuda/gdn.cu:59-60,102-105] |
| QSA score scale | Gufo's scalar reference (`373f79d`) does not divide by sqrt(128). This positive constant does not change exact top-k, but can alter rounding/ties if scores are rounded. Use HF's scaled fp32 score. [HF:755; G/reference.cpp:450-459; T/families/qwen4_exp/cuda/attention.py:241-245] |
| Top-k ties | TensorFold CUDA and optimized ExLlamaV3 impose lower-ID tie-breaking; Gufo scalar QSA stable-sort does too. HF topk and unfused MLX argpartition do not promise it. Use an explicit total order for row invariance. [HF:757,973; T/cuda/moe.py:57-81; T/families/qwen4_exp/model_layers.py:395,511; E/modules/qsa_indexer.py:283-288; G/reference.cpp:462-467] |
| Residual/norm activation dtypes | ExLlamaV3 carries fp32 streams, fp16 HC mixed inputs and expert intermediates; TensorFold (`17c73e1`) carries bf16 streams with op-boundary rounding. Gufo (`373f79d`) uses converted GGUF, fp32 residuals and fp16/quantized projection paths. HF bf16 streams are closer in dtype schedule to TensorFold, not ExLlamaV3. [E/modules/hyperconnections.py:26-39,415-465; E/architecture/qwen4_exp.py:135-140,222-243; T/families/qwen4_exp/cuda/glue.py:56-81; G/reference.cpp:26-67] |
| Router logits | TensorFold CUDA (`17c73e1`) keeps router dots fp32 before selection, a deliberate discrete-decision safeguard. HF's literal F.linear output is input dtype (normally bf16), then softmax is fp32. ExLlamaV3 uses fp16 router-logit buffers. Gufo's reference (`373f79d`) computes float with narrowed router weights. Mathematical softmax routing agrees, exact picks near ties may not. A true HF eager bitwise mode must reproduce its router cast, not silently substitute TensorFold's fp32 logits. [HF:969-977; T/cuda/moe.py:24-54,57-89; E/modules/block_sparse_mlp.py:751-762; G/reference.cpp:530-533] |
| MoE renormalization and combine | HF has no explicit denominator clamp here; Gufo (`373f79d`) clamps selected mass to fp16 min normal, 6.103515625e-5. For finite 512-way softmax, top-10 mass is at least 10/512, so the clamp does not affect normal valid inputs. HF eager uses expert-ID-order bf16 index_add; TensorFold uses selected-slot-order fp32 combine, round once. ExLlamaV3 also uses fp32 branch accumulation. Do not promise HF bit equality for the TF schedule. [HF:940-979; G/reference.cpp:541-548; T/cuda/moe.py:156-179; E/modules/block_sparse_mlp.py:1064-1073] |
| RoPE trig | HF casts fp32 cos/sin to input dtype before rotation; TF CUDA computes angle and trig in fp32 then rounds final rotated values. This is another arithmetic, not architecture, difference. [HF:124-140; T/families/qwen4_exp/cuda/glue.py:312-338] |

### TensorFold CUDA operation-boundary rounding

Let `B(x)` denote round-to-nearest-even bf16 widened back to fp32.
These rules summarize TensorFold's deterministic EXL3 schedule (not universal HF bit-exact guarantees):

- Centered norm: `B(x*rsqrt(mean(x*x)+eps)*gamma_fp32)`, one final round without rounding `1+w` early.
- HC down/inject: round projections to bf16; `B(SiLU(B(down/4)))`; `B(2*B(sigmoid(B(inject_logit/4))))`; round up to bf16; read `B(sum_s B(B(sigmoid(up[s]))*N[s])/4)` in ascending stream order.
- HC write-back: combine routed slots in fixed order in fp32, round branch once, then compute `B(H+B(branch*inject))` per stream without fusing across bf16 boundaries.
- Router: bf16 inputs/weights, **fp32 logits**, top-10 by fp32 logit then lower ID, fp32 selected softmax rounded to bf16. Shared gate rounds logit and sigmoid to bf16. Avoid row-count-dependent atomics.
- GDN: bf16 projections; fused decode conv sums and runs SiLU in fp32 with **one final bf16 cast**. Keep q/k L2 norms, decay, and state in fp32, with `beta=B(sigmoid(b))`, readout `B(y)`, and gated norm `B(B(B(y)*r)*gamma)` then `B(yn*sigmoid(z_fp32))`. Replay shares the no-FMA update.
- Attention: bf16 q/k/indexer RMSNorm and RoPE, with fp32 raw pooled-key mean cast to bf16 before norm. Indexer scores and softmax accumulators stay fp32; attention probabilities, value output, and output gate round to bf16.
- PLE: bf16 normed key/query; `B(key*query)` before fp32 sum; bf16 scaled dot, signed root, sigmoid, and gated value. Conv normalizes to bf16, sums in fp32, rounds before SiLU, then `B(gated+SiLU(conv))` and `B(H+PLE)` (distinct from GDN conv rounding).
- MTP: bf16 full-width hidden norm, embedding norm, FC outputs, and stream sum.

[T/families/qwen4_exp/cuda/glue.py:12-21,56-100,154-200,221-231,245-255,280-338,390-400,477-557,560-572; T/cuda/moe.py:24-89,156-179; T/families/qwen4_exp/cuda/gdn.cu:3-8,76-105,115-140; T/families/qwen4_exp/cuda/attention.py:18-27,201-225]

Fix GEMM K slices, reduction trees, expert order, and FMA policy by tensor shape, never by verification row count.
TensorFold runs load-time window checks and disables drafting if multi-row logits differ from serial steps.
Single-engine exactness does not imply cross-engine agreement: the recipe reports about 95.9% teacher-forced top-1 agreement with ExLlamaV3. [T/families/qwen4_exp/runtime.py:28-43; TensorFold recipe:30-36,196-231]

## 5. Per-token checkpoint-weight byte accounting

### Accounting definition and manifest limitation

Tables below report **exact serialized payload bytes in the selected weight working set**, not measured HBM traffic.
Each always-used weight counts once, plus 10 routed experts per layer, including scale vectors and 4-byte `mul1` constants.
Headers, alignment, cached copies, activations, KV/state traffic, codebooks, and speculative bookkeeping are excluded.

The EXL3 manifest `Q` omits **all MTP entries**, all 36 DeltaNet `A_log`/`dt_bias`/`conv` tensors, and the PLE conv weight.
The audit range-fetched safetensors headers, small PLE auxiliaries, and the 13 MB MTP mixer patch.
All **296941 tensors listed in Q** matched header shapes and byte counts exactly.
Per-family widths are uniform across layers and experts, so expert choice does not change one-row bytes.
Omitted weights are marked `header` below.
The manifest-only trunk subtotal is **4612299620 bytes**, short by **3037952 bytes**. [Q:15-2598905; I:80311-80351,80459-80473,3860471-3860599,3955787-3955832; T/families/qwen4_exp/cuda/exl3_pack.py:15,38-47]

For a tile-aligned EXL3 linear `[out,in]=[N,K]` at `b` bits:

```text
payload_bytes = K*N*b/8 + 2*K (suh) + 2*N (svh) + 4 (mul1)
```

This formula excludes the n-gram row codec.
Routed experts and QSA indexers are 3-bit; shared experts, GDN `qkv`/`z`/`out`, main QSA `q`/`k`/`v`/`o`, and LM head are 5-bit.
MTP `fc_hidden` and `fc_embedding` are **4-bit** despite `mtp_bits=3` in config; always read headers for per-tensor widths. [Q:65-134,159-193,264-298,54024-54128,163476-163710,2598871-2598905; I:3860534-3860599]

### 5.1 Trunk: every streamed tensor family, one decode row

`Instances` counts active expert multiplicity; linear shapes are logical `[out,in]`.
HC rows combine all 96 attention and MoE sites.

| Tensor family | Shape | Stored format | Instances | Bytes each | Bytes/token | Evidence |
| --- | --- | --- | ---: | ---: | ---: | --- |
| HC down | `[320,10240]` | fp16 plain | 96 | 6553600 | 629145600 | Q:30-41 |
| HC up | `[10240,320]` | fp16 plain | 96 | 6553600 | 629145600 | Q:40-48 |
| HC inject | `[4,10240]` | fp16 plain | 96 | 81920 | 7864320 | Q:49-56 |
| HC norm | `[10240]` | fp16 plain | 96 | 20480 | 1966080 | Q:57-64 |
| GDN qkv | `[10240,2560]` | EXL3 5-bit | 36 | 16409604 | 590745744 | Q:65-99 |
| GDN z | `[6144,2560]` | EXL3 5-bit | 36 | 9847812 | 354521232 | Q:100-134 |
| GDN b | `[48,2560]` | fp16 plain | 36 | 245760 | 8847360 | Q:135-146 |
| GDN a | `[48,2560]` | fp16 plain | 36 | 245760 | 8847360 | Q:147-158 |
| GDN out | `[2560,6144]` | EXL3 5-bit | 36 | 9847812 | 354521232 | Q:159-193 |
| GDN conv | `[10240,1,4]` | bf16 plain, header | 36 | 81920 | 2949120 | I:80324-80338 |
| GDN A_log | `[48]` | bf16 plain, header | 36 | 96 | 3456 | I:80311-80323 |
| GDN dt_bias | `[48]` | bf16 plain, header | 36 | 96 | 3456 | I:80339-80351 |
| GDN direct-gamma norm | `[128]` | bf16 plain | 36 | 256 | 9216 | Q:194-204 |
| QSA q+gate | `[12288,2560]` | EXL3 5-bit | 12 | 19690500 | 236286000 | Q:163533-163567 |
| QSA k | `[512,2560]` | EXL3 5-bit | 12 | 825348 | 9904176 | Q:163568-163602 |
| QSA v | `[512,2560]` | EXL3 5-bit | 12 | 825348 | 9904176 | Q:163603-163637 |
| QSA o | `[2560,6144]` | EXL3 5-bit | 12 | 9847812 | 118173744 | Q:163638-163672 |
| QSA q/k norms | `[256]` each | bf16 plain | 24 | 512 | 12288 | Q:163673-163705 |
| QSA indexer q+k | `[640,2560]` | EXL3 3-bit | 12 | 620804 | 7449648 | Q:163476-163510 |
| QSA indexer q/k norms | `[128]` each | bf16 plain | 24 | 256 | 6144 | Q:163511-163532 |
| Router | `[512,2560]` | fp16 plain | 48 | 2621440 | 125829120 | Q:240-251 |
| Shared scalar gate | `[1,2560]` | fp16 plain | 48 | 5120 | 245760 | Q:252-263 |
| Routed expert up | `[640,2560]` | EXL3 3-bit | 480 | 620804 | 297985920 | Q:264-298 |
| Routed expert gate | `[640,2560]` | EXL3 3-bit | 480 | 620804 | 297985920 | Q:299-333 |
| Routed expert down | `[2560,640]` | EXL3 3-bit | 480 | 620804 | 297985920 | Q:334-368 |
| Shared expert up | `[640,2560]` | EXL3 5-bit | 48 | 1030404 | 49459392 | Q:54024-54058 |
| Shared expert gate | `[640,2560]` | EXL3 5-bit | 48 | 1030404 | 49459392 | Q:54059-54093 |
| Shared expert down | `[2560,640]` | EXL3 5-bit | 48 | 1030404 | 49459392 | Q:54094-54128 |
| PLE key | `[10240,2560]` | fp16 plain | 1 | 52428800 | 52428800 | Q:55186-55197 |
| PLE value | `[2560,2560]` | fp16 plain | 1 | 13107200 | 13107200 | Q:55198-55209 |
| PLE three norms | `[10240]` each | bf16 plain | 3 | 20480 | 61440 | Q:55210-55242 |
| PLE conv | `[10240,1,4]` | fp16 plain, header | 1 | 81920 | 81920 | I:80459-80473 |
| Final HC down/up | same as site | fp16 plain | 2 | 6553600 | 13107200 | Q:2598844-2598860 |
| Final HC norm | `[10240]` | fp16 plain | 1 | 20480 | 20480 | Q:2598861-2598870 |
| LM head | `[248320,2560]` | EXL3 5-bit | 1 | 397813764 | 397813764 | Q:2598871-2598905 |
| **Total streamed weights** | | | | | **4615337572** | sum above |

Category totals:

| Category | Bytes/token |
| --- | ---: |
| HC, including final mixer | 1281249280 |
| GDN, including plain state parameters | 1320448176 |
| QSA, including indexer/norms | 381736176 |
| Routers | 125829120 |
| Selected routed experts | 893957760 |
| Shared experts plus scalar gates | 148623936 |
| PLE projections/norms/conv, excluding gathers | 65679360 |
| Full LM head | 397813764 |
| **Total** | **4615337572 (4.298368 GiB)** |

Format totals: **3121655652 EXL3 bytes**, **1490636800 fp16-plain bytes**, and **3045120 bf16-plain bytes**.
HC down/up weights alone total 1.2714 GB across 97 mixers.

### 5.2 Gathered, not streamed

| Gather | Bytes per token | Resident storage / notes |
| --- | ---: | --- |
| Main token embedding row | **5120** | `[2560]` bf16; full table 1271398400 bytes, do not stream it per token. Q:15-27 |
| PLE packed rows | **1632** | 16 disjoint heads times 102 bytes/row; table payload 32640156672 bytes. Q:54129-55185 |
| PLE head bias | **5120** if counted as an uncached read | `[16,160]` fp16; normally resident/cached, not sixteen row scales. Q:55155-55162 |
| PLE hash constants | **280** if counted as an uncached read | 16 int64 offsets, 16 int64 moduli, 3 int64 multipliers, CPU-resident constants. Q:55163-55184 |

The 1632-byte PLE gather includes all sixteen fp16 row scales.
OS page reads exceed logical row bytes.
Excluding tiny constant rereads, streamed trunk weights plus gathers total **4615344324 bytes**. [T/families/qwen4_exp/cuda/exl3_pack.py:137-171; E/modules/ngram_embedding.py:142-162; G/ngram.cpp:153-192]

### 5.3 Incremental rows and expert overlap

One routed expert's three matrices total **1862412 bytes**.
For an `R`-row launch that reads dense weights and each distinct expert once, let `U_i(R)` be the union of selected experts in layer `i`:

```text
Bwindow(R) = 3721379812 + 1862412 * sum_{i=0..47} |U_i(R)|
```

The constant covers all non-routed weights and one full LM-head read (`U_i=10` at `R=1`).
Zero overlap adds **893957760 bytes** per row until 512 experts saturate; complete overlap adds zero routed bytes.
Independent uniform top-10 draws give expected union `512*(1-(502/512)^R)` per layer and incremental bytes `893957760*(502/512)^R` for row `R+1` (analytical assumption only).
Each extra row adds 6752 bytes of embedding and PLE gathers plus activation and cache traffic.

Kernels that reread dense weights per row pay the full one-row table per row.
Prefill can restrict LM head to the final row, whereas verification scores all rows. [Q:264-368; C:111-114; T/families/qwen4_exp/cuda/forward.py:335-352,400-424]

### 5.4 One MTP draft step

MTP entries are **header-derived** (absent from `Q`).
Its attention, shared, and routed matrices match one trunk QSA block; `fc_hidden` counts once across all four streams.

| Family | Bytes/draft | Evidence |
| --- | ---: | --- |
| Embedding input norm `[2560]` bf16 | 5120 | I:3860484-3860496 |
| Hidden input norm `[10240]` fp16 | 20480 | I:3860471-3860483 |
| fc_embedding `[2560,2560]`, EXL3 **4-bit** | 3287044 | I:3860549-3860600 |
| fc_hidden `[2560,2560]`, EXL3 **4-bit** | 3287044 | I:3860497-3860548 |
| Two HC sites, down/up/inject/norm | 26419200 | I:3940657-3940711,3941024-3941078; same shapes as Q:30-64 |
| QSA q+gate / k / v / o | 19690500 / 825348 / 825348 / 9847812 | I:3940790-3941023; same widths as Q:163533-163672 |
| QSA main q/k norms | 1024 | I:3940842-3940854,3940907-3940919 |
| QSA indexer / indexer norms | 620804 / 512 | I:3940712-3940789 |
| Router / shared scalar gate | 2621440 / 5120 | I:3940629-3940656 |
| Ten routed experts, up/gate/down | 18624120 | I:3940317-3940472; 3-bit expert table |
| Shared expert up/gate/down | 3091212 | I:3940473-3940628 |
| MTP final HC down/up/norm, patch | 13127680 | I:3955787-3955832 |
| **MTP body streamed subtotal** | **102299808** | sum above |
| Shared full EXL3 LM head | **397813764** | Q:2598871-2598905 |
| **Full-vocabulary MTP streamed total** | **500113572** | **0.465767 GiB** |
| Shared embedding-row gather | **5120** | Q:15-27 |

MTP body format totals: **60099232** EXL3, **42193920** fp16 plain, and **6656** bf16 plain (**457912996** EXL3 with shared LM head).
Full-head weights plus embedding gather total **500118692 bytes**, with no PLE gathers.
A shared LM head adds no storage but remains a logical read per draft step.
Do not substitute an unmeasured restricted-vocabulary draft head for this full-head total.

### 5.5 State and context traffic, separate from weights

In bf16 baseline caches, 36 fp32 DeltaNet states total **113246208 bytes**, raw qkv history totals **2211840 bytes**, and PLE's nine-row conv history totals **184320 bytes**.
Each QSA layer reads `selected_tokens*2048` bytes of K+V (at most **50405376 bytes** across 12 layers at 2051 tokens).
Indexer pooled-K scoring reads `12*floor((t+1)/4)*256` bytes and grows linearly with context.
MTP adds one QSA layer of state traffic. [HF:432-437,473-489,681-692,831-838; T/families/qwen4_exp/cuda/gdn.cu:70-75,146-151; T/families/qwen4_exp/cuda/attention.py:228-245]

## 6. Audit reproducibility and acceptance tests

This specification records the static audit of range-fetched headers (`7` main shards, `ngram_embedding.safetensors`, and `mtp_hyper_connection_mixer_patch.safetensors`) and pinned source trees.
The original n-gram header spans 21336 bytes (including its 8-byte length), placing the 280-byte hash constants at bytes `26456..26735`.
Immutable artifact URLs follow:

```text
https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/resolve/
69e33439ae950f17bcbe95c98f117d80f759ab6d/<filename>
```

To reproduce header inspection, fetch bytes `0..7` as little-endian uint64 `n` and fetch bytes `8..(7+n)` as JSON. Compute payload size `data_offsets[1]-data_offsets[0]`, and add `8+n` for absolute offsets.
Sum all four EXL3 component tensors (`trellis`, `suh`, `svh`, `mul1`), and include `ngram_embedding.safetensors` and `mtp_hyper_connection_mixer_patch.safetensors`. [T/families/qwen4_exp/cuda/exl3_pack.py:38-71]

Minimum acceptance tests for a `gfx1151` kernel implementation:

- PLE hash vectors around BOS/EOS (current EOS and history crossing one or two prior EOS tokens). Compare all 16 head row IDs computed with the 35 stored constants.
- HC read/write on four unequal streams, centered gamma near zero, and grouped norm versus full-width MTP norm.
- GDN heads 0, 1, 2, 3, and 47, first four causal-conv tokens, fp32 recurrence against scalar math, and every accepted multi-row prefix.
- QSA positions 2047..2055 and block boundaries, zero/tied scores, incomplete tails, a low-score newest **completed** block, and rollback that un-completes a pooled block.
- Top-10 router tie ordering, small margins, shared expert placement, bf16 boundaries, and 1-row versus 2/4/8/16-row logits for identical prefixes.
- MTP input alignment `(stack[t],token[t+1])`, recursive draft stack, dedicated QSA state, and out-of-index mixer patch loading.

The pinned HF source SHA-256 is `797a18fd6dd76c574d237a5643759acdeb1c4d0f1c2508693f8fdabce0a19057`, matching Gufo's pin.
Standalone execution of HF's multiplier and prime functions reproduced all 35 stored PLE hash constants.
This static audit verified architecture equations and serialized byte totals; cross-engine bitwise equivalence is outside its contract.

## Top five implementation traps

1. **MTP hidden norm is one 10240-wide norm**, unlike per-stream HC norms; TensorFold and Gufo agree on full-width normalization, while ExLlamaV3 marks its grouped variant unverified.
2. **Native GDN mapping uses `h//3` and `A_log`**, not Gufo's converted `h%16` and negative `A`. Keep decay, state, and L2 norms in fp32, and use sigmoid output gating.
3. **QSA top-k selects 512 completed blocks plus up to three tail tokens** (up to 2051 tokens), with no fixed recent window. Enforce stable tie ordering and incomplete-block rollback.
4. **Centered gamma, bf16 boundaries, and accumulation order are semantic numerics**; fp32 router selection is TensorFold's policy, not literal HF eager rounding.
5. **The manifest `Q` is incomplete, and `.trellis` uses two codecs.** Load omitted conv/`A_log`/`dt_bias`/MTP weights and the MTP patch, and gather 5-bit PLE rows. Account for 1.281 GB of HC weights plus the 397.8 MB LM head.
