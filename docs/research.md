# Gemma 4 26B A4B GGUF and ROCm engine research

Research snapshot: 2026-11-17. Scope is the local `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`, text-only native ROCm/HIP runtime. The project index was present but empty. No engine sources were available to inspect. Hardware and the GGUF facts below were supplied by the implementation worker and should be retained in its environment/model manifest.

## Verified local artifact and device facts

The GGUF header parsed locally has magic `GGUF`, version 3, 658 tensors, 54 metadata entries, 14,249,045,568 file bytes, and 14,233,222,264 tensor-payload bytes. Its name metadata identifies “Gemma 4 26B A4B It Qat Q4_0 Unquantized Heretic”. The tensor type histogram is exactly 392 F32 and 266 GGML Q4_0 (type 2): **the `UD-Q4_K_XL` filename is not an arithmetic format contract**. This specific QAT file has no Q4_K blocks; loader dispatch must use each tensor's GGUF type. The attached `reports/gguf-header.json` is the worker's parsed evidence; do not infer actual tensor byte counts from name or label.

Worker reports ROCm nightly `10.2.0a20261022`, Radeon RX 7900 XTX, `gfx1100`, 25,753,026,560 bytes of VRAM. These are local reports, not independently probed in this research session. If the ROCm path is accurate, the project should record exact component versions and device-reported free memory at startup.

GGUF metadata and config facts: 30 layers, hidden width 2816, 16 query heads, head dimension 256 on sliding layers, 25 sliding layers with window 1024, five global layers every sixth layer (indices 5, 11, 17, 23, 29), 8 KV heads for sliding layers and 2 for global layers (global head dimension 512), vocab 262144, context metadata 262144, RMS epsilon 1e-6, 128 experts / top-8, expert width 704, shared dense width 2112, `num_kv_shared_layers=0`, per-layer input width 0, tied token embedding/output, final logit softcap 30. Every layer has `ffn_down_exps.scale` with shape `[128]` and `layer_output_scale.weight` with shape `[1]`. The local GGUF additionally reports RoPE full dimension 512 and sliding dimension 256; config expresses global partial RoPE factor .25 and theta 1,000,000, local full RoPE and theta 10,000.

### KV minimum calculation

For a cache storing independent K and V tensors in element size `b` bytes, per token:

```text
KV/token = sum_l 2 * kv_heads[l] * head_dim[l] * b
          = 25 * 2 * 8 * 256 * b + 5 * 2 * 2 * 512 * b
          = 112,640 * b bytes
```

At FP16/BF16 (`b=2`), the per-token amount **applies only when every layer stores the whole history**. That is not the correct baseline for this model's native local attention. Its exact sliding-window semantics permit a ring cache of at most 1024 K/V positions in each of 25 local layers, while five global layers retain all positions. This reduces cache allocation without changing attention results, provided absolute positions and the local mask are preserved.

```text
local bytes/session = 25 * min(context,1024) * 2 * 8 * 256 * 2
global bytes/session = 5 * context * 2 * 2 * 512 * 2
                   = 4,096,000,000 bytes at context=200,000
total bytes/session = local + global = 4,305,715,200 bytes
                   ≈ 4.01 GiB
four sessions = 17,222,860,800 bytes ≈ 16.04 GiB
tensor payload = 14,233,222,264 bytes ≈ 13.25 GiB
one session payload+KV = 18,538,937,464 bytes ≈ 17.27 GiB
four sessions payload+KV = 31,456,083,064 bytes ≈ 29.29 GiB
```

Therefore one 200k session fits the reported 25,753,026,560-byte device in the raw payload-plus-native-window-FP16-KV arithmetic, leaving about 7.214 GB before runtime allocations, graph pools, workspaces and safety reserve. Four simultaneous 200k sessions do not fit on this single GPU at this representation: the raw sum exceeds device capacity by about 5.703 GB even before overhead. This is a memory calculation, not a measured allocation result. The initial context limit and admission policy must use the native hybrid cache calculation; do not charge sliding layers as retaining full history. Conversely, do not count reserved ring slots as 200k positions per sliding layer.

For comparison only, an implementation that needlessly retains all local KV history would cost `112,640*b` bytes per token: at 2 bytes/value, 45.056 GB for one 200k session and 180.224 GB for four. Those are avoidable over-allocation figures, not the model's minimum cache requirement and not the primary capacity result. Whether a four-session capacity requirement can be met requires a separately authorized memory representation or device arrangement, plus real peak-allocation measurements; no lossy compression is assumed here.

## Forward equations and semantics

Notation below follows the checkpoint's text path. Shapes are per token unless indicated. All reductions / routing should use sufficiently precise accumulation (at least FP32 where the reference does) and preserve residual ordering.

**Input and block residuals.** Token embedding is scaled by `sqrt(2816)`. For layer `l`, with residual `x_l`:

```text
a = RMSNorm(x_l; eps=1e-6, learned scale)
q = reshape(Wq_l a, 16, head_dim_l); q = RMSNorm(q, learned scale); q = RoPE_l(q, position)
k0 = reshape(Wk_l a, kv_heads_l, head_dim_l)
v0 = k0 for full layers with attention_k_eq_v; otherwise reshape(Wv_l a, kv_heads_l, head_dim_l)
k = RoPE_l(RMSNorm(k0, learned scale), position)
v = RMSNorm(v0, eps=1e-6, no learned scale)   # no RoPE on V
o = Wo_l Attention(q, cache(k,v), mask; scale=1.0)
r = x_l + RMSNorm(o; learned scale)
```

The standard attention softmax internally scales as specified by Gemma's attention implementation; the GGUF model-specific attention scale is explicitly 1.0 (no extra pre-attention scale). GQA maps 16 query heads over 8 local KV heads, or 16 over 2 global KV heads. Causal mask applies to global layers. Sliding layers use model-native 1024 window for text decode. In NeoX RoPE layout, each pair joins coordinate `j` with coordinate `j+256` in the 512-wide global head. The GGUF-compatible angle for pair `j` is `theta_j = position / (1,000,000^(2j/512) * rope_freqs[j])`. Here `rope_freqs[j]=1` for `j=0..63`, and `1e30` for `j=64..255`. The converter emits these 256 factors to encode proportional RoPE in the GGML layout: the first 64 NeoX pairs rotate with exponent denominator **512**, while the remaining 192 pairs (coordinates 64..255 and 320..511) are effectively identity rotations. Do not describe this as the first 128 contiguous coordinates rotating, and do not use denominator 128. Local RoPE uses base 10,000, full 256-dimensional head rotation and exponent denominator 256. Do not silently apply ordinary full-dimension global RoPE or extrapolate beyond native context. The source implementation's exact factor-table route is the compatibility target for a GGUF engine.

The GGUF tensor names to map include `token_embd.weight`, `output_norm.weight`, per-layer `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_q_norm`, `attn_k_norm`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down`, `ffn_post_norm`, and MoE `ffn_gate_inp`, `ffn_gate_inp.scale`, `ffn_pre_norm_2`, `ffn_post_norm_1`, `ffn_post_norm_2`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` (with corresponding expert scales). The actual file's 658-tensor listing in `reports/gguf-header.json` is authoritative. Tied embedding means logits use the token embedding matrix transpose; apply final RMS norm then `30*tanh(logit/30)` softcap.

**Dense FFN and MoE.** The A4B checkpoint enables the MoE branch in every decoder layer and also has a dense shared MLP branch. Both consume the post-attention residual `r`, but have distinct pre-norms and post-norms:

```text
d = RMSNorm(r; eps, ffn_norm)
z = Wdown( GELU_tanh(Wgate d) elementwise * (Wup d) )
dense = RMSNorm(z; eps, ffn_post_norm_1)

m = RMSNorm(r; eps, ffn_pre_norm_2)
router_input = RMSNorm(r; eps) / sqrt(2816) * ffn_gate_inp.scale
logits[e] = Wrouter[e] dot router_input
S = indices of largest 8 logits among 128 experts
p[e] = exp(logits[e]) / sum_all exp(logits)
w[e in S] = p[e] / sum_{j in S} p[j]
expert = RMSNorm(sum_{e in S} w[e] * s[l,e] * expert_e(m); eps, ffn_post_norm_2)
expert_e(m) = Wdown_e( GELU_tanh(Wgate_e m) * (Wup_e m) )
y = RMSNorm(dense + expert; eps, ffn_post_norm)
x_(l+1) = layer_output_scale[l] * (r + y)
```

The route is top-k of logits, softmax across all experts followed by renormalization over selected experts. It is not sigmoid, unnormalized top-k softmax, or top-1. The router has its own RMS-normalize, `1/sqrt(hidden)` scale and learned per-hidden channel scale before projection. Exact GGUF names include `blk.l.ffn_down_exps.scale` with shape `[128]`: `s[l,e]` is the per-expert output scalar applied **after that expert's down projection and before multiplying by the selected routing weight / reducing expert contributions**. It does not scale the router logits or the gate/up activations. llama.cpp maps it to `ffn_down_exps_s` and passes that scale to the MoE operation; the GGUF converter describes it as equivalent to a scalar on each expert down-projection output. The dense shared branch and selected, scaled expert outputs are combined before final FFN norm and residual.

Each layer also has `blk.l.layer_output_scale.weight`, scalar shape `[1]`. It multiplies the complete post-FFN residual result after `r + y`, and becomes the next layer's input. It is neither a norm weight nor an attention/FFN branch scale. ggml loads it as `layer.out_scale` and multiplies the completed layer state after the optional PLE injection; because this checkpoint has PLE width zero, the scalar is directly after the residual sum. The scalar is mandatory for numerical equivalence; do not drop it because its tensor is only one float.

**K/V ties and cross-layer sharing.** These are two distinct concepts. `attention_k_eq_v=true` on this model family means the full-attention projection has one K projection whose same projected vector supplies both K and V before their respective norms; it does not mean K and V caches may alias, because K is RoPE transformed and V is not. Official Google Gemma config reports this field true for the 26B A4B variant. The GGUF metadata exposes global `attn_k` and no separate `attn_v` for full layers; llama.cpp's Gemma4 graph uses `Vcur = Kcur` when `wv` is absent, then applies separate K learned RMSNorm + RoPE and V unscaled RMSNorm. Inspect names per layer and never fabricate a V matrix for those layers.

Cross-layer KV sharing is separate: `num_kv_shared_layers=0` in the actual checkpoint, so **no layers reuse another layer's cache**. Reference support logic says if this value is positive, later shared layers reuse KV from the latest earlier layer with the same attention type (local vs global); the shared layers still have their own Q/output projection. Do not build this into the active fast path for this file; reject incompatible metadata or implement as a separate explicitly tested mode.

Per-layer input embeddings (PLE) are also separate; GGUF value is zero, so no PLE tables/gates/projections occur in this active checkpoint. The generic Gemma4 family code describes PLE as token-indexed per-layer vectors combined with a projection of token embedding, normalized and scaled before being injected via a layer gate after the FFN residual; do not load or add this path for this file.

## GGUF quantized storage and code reuse

`UD-Q4_K_XL` is a publishing preset/name; this actual GGUF uses GGML Q4_0 and F32 tensor entries. Dispatch by each tensor `ggml_type`, block size, row stride and alignment from GGUF, not filename or `general.file_type` alone. Q4_0 stores 32 values in 18 bytes: FP16 scale `d`, followed by 16 packed bytes. For each packed byte `q[j]`, decode `qlo=(q&15)-8`, `qhi=(q>>4)-8`; reconstructed values are `d*qlo` at lane `j`, and `d*qhi` at lane `j+16`. GGML's canonical code is the reference for block layout and rounding/half conversion.

Low-level reuse is allowed by project requirements, but importing all of ggml or llama.cpp execution/graph/runtime would violate the engine boundary. Recommended: vendor or adapt only Q4_0 CPU decoder as a correctness oracle and write a HIP fused Q4_0 dequantize-matvec/matmul kernel (decode packed values in registers into MFMA-friendly tiles; avoid materializing a full dequantized matrix). Keep GGUF parsing and tensor routing project-owned, and record exact upstream file/revision, license notices, modifications, and any extracted constants. The upstream CPU and CUDA dequant snippets are reference evidence; CUDA kernels are not HIP kernels and must be ported/revalidated for gfx1100. Implement F32 weight paths for the 392 tensors and robust unsupported-type errors. Q4_0's 32-element block dimension must divide the quantized dimension; handle row padding/strides and expert tensor layouts explicitly.

## Native ROCm kernel candidates and constraints

These are building blocks only, not permission to delegate model forward or generation. Build the model graph, prefill/decode loops, scheduler, KV/state manager, token selection, cancellation, stop/EOS and context accounting in project C++. Use HIP runtime for allocations/streams/graphs and kernels, hipBLASLt or rocBLAS for supported dense operations, and investigate ROCm Composable Kernel (CK) or ROCm Triton attention. AITER provides potentially reusable native operations (including GEMM, norm, MoE and attention) but support is release/GPU/shape/dtype-specific; its ROCm documentation often describes integration through vLLM, which is not an admissible production wrapper. Call supported kernels directly only after checking their API, license, build against the exact nightly, and correctness on gfx1100. Do not infer MI300/MI350 support carries to gfx1100.

Initial implementation order: (1) GGUF metadata/tensor loader and type inventory; (2) CPU reference for exact forward semantics plus tokenizer/template compatibility; (3) HIP correctness kernels for RMSNorm, tanh-GELU, RoPE, residual/softcap and Q4_0/F32 linear; (4) dense prefill GEMM and decode GEMV/small-batch paths; (5) per-layer KV cache with native sliding-window ring buffers for SWA plus full K/V for five global layers; (6) causal/global and sliding attention, including split-KV decode if profiling justifies; (7) MoE route, expert gather/grouped GEMM and shared FFN; (8) autoregressive loop and a single session; then scheduler/multi-session. Start with transparent kernels and a batch-one baseline; use fused kernels only when they preserve reference order/semantics and improve measured end-to-end behavior. This ordering is a risk-reduction path, not a performance forecast.

Correctness gates must include layerwise outputs/logits vs official reference or llama.cpp for this precise GGUF; Q4_0 decoder parity; local/global RoPE positions including long positions; Q/K/V norm and pre-RoPE V cache behavior; router selected IDs/weights and ties; chunked prefill and ring wrap; page/sequence isolation; EOS and cancelled request state reuse. MoE top-8 output has data-dependent expert loads, so grouped GEMM and dispatch overhead may dominate small batches. The five global layers have large 512 head dimension and unbounded history; they are the main KV growth and long-context bandwidth risk.

## Reference sources and revisions

## Exact cache representation for global K=V

For the five global layers, the model has `attention_k_eq_v=true`: one projection produces the common pre-normalization vector `u=W_k a`. The reference then makes two different branches:

```text
K = RoPE(RMSNorm(u; learned key scale, eps), position)
V = RMSNorm(u; no learned scale, eps)  # V stays unrotated
```

So sharing the *projection* is exact; aliasing the final K and V cache is incorrect. Before cache rounding, the exact algebra is `K = RoPE(V_pre-round * key_norm_scale)`: the V branch is `RMSNorm(u; no learned scale, eps)` and K is that same normalized vector multiplied by its learned key scale before RoPE. Do not apply another RMSNorm to V. The cache stores rounded FP16/BF16 V; multiplying that rounded value by the learned key scale cannot recover the unrounded K input. Thus V-only cache plus reconstructed K is lossy and generally not bit-identical. The local reference defines no compressed-cache encoding that avoids this loss. Treat V-only K reconstruction from cache-dtype V as unapproved lossy compression.

This is not a projection-saving opportunity either: the common projection is already computed once. Under native local-window rings, the five full layers at 200k need `5 * 200000 * 2(K,V) * 2 heads * 512 dims * 2 bytes = 4.096 GB` per session, or 16.384 GB for four. Local rings add 0.2097152 GB per session (0.8388608 GB for four), making total four-session KV `17.2228608 GB`. Saving the full-layer K side removes 2.048 GB per session / 8.192 GB for four, leaving full-layer V storage 2.048 GB per session / 8.192 GB for four. This V-only scheme is not reference-equivalent from rounded V. Its arithmetic payload-plus-KV total would be `14.233222264 + 8.192 + 0.8388608 = 23.264083064 GB`, leaving 2.488943496 GB before runtime allocations; this is **not an exact-capacity claim** because reconstruction is lossy. K is position-dependent (RoPE) while V is not, so attention kernels would also need per-key positions and an on-read key transform.

An exact candidate would retain common projection `u` before its two transforms, then reproduce each branch in the same operation precision/order and cache-rounding points. The production matvec accumulates `u` in FP32. Storing it in FP16/BF16 adds an unapproved rounding step; storing FP32 `u` costs 4 bytes per element, equal to two 2-byte K and V arrays, so it provides **no cache-memory saving**. No exact cache-compression saving is established here. Any alternative encoding needs independent numerical proof and a peak-memory budget before it can count toward capacity.

The strongest supported conclusion: **K/V projection tying is exact before the separate transforms; final K/V cache sharing is not reference-equivalent.** The native-window dual-FP16-KV baseline fits one 200k session in raw arithmetic but does not fit four sessions on this one GPU. The evaluated V-only and FP32-`u` representations provide no approved exact memory saving. Four-session fit remains unresolved under exact FP16/BF16 K and V storage.

Cache references: Google's [Gemma4 attention code](https://github.com/google-deepmind/gemma/blob/main/gemma/gm/nn/gemma4/_modules.py) assigns the same projection tensor to key and value before applying separate `key_norm` and `value_norm`, and rotates only K. The [llama.cpp graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/gemma4.cpp) similarly routes `Kcur` as `Vcur` when V projection is absent, then normalizes K and V independently and applies RoPE only to K. These sources are already listed above; their revisions are pinned in the source table.

Primary sources checked (code URLs below are commit-pinned; use these revisions when reproducing source observations or code reuse):

- Google official model config, pinned HF snapshot visible as `47b6801`: [config.json](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/47b6801/config.json). Local GGUF header is the stronger evidence for the exact heretic/QAT artifact.
- Google DeepMind Gemma reference, pinned to `9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3`: [26B A4B config/model](https://github.com/google-deepmind/gemma/blob/9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3/gemma/gm/nn/gemma4/_gemma4.py), [attention and block](https://github.com/google-deepmind/gemma/blob/9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3/gemma/gm/nn/gemma4/_modules.py), [MoE expert scale and routing](https://github.com/google-deepmind/gemma/blob/9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3/gemma/gm/nn/gemma4/_moe.py), [RMSNorm](https://github.com/google-deepmind/gemma/blob/9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3/gemma/gm/nn/gemma4/_layers.py), [RoPE](https://github.com/google-deepmind/gemma/blob/9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3/gemma/gm/math/_positional_embeddings.py).
- Hugging Face Transformers cross-check, pinned to `42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55`: [modeling_gemma4.py](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/gemma4/modeling_gemma4.py), [configuration_gemma4.py](https://github.com/huggingface/transformers/blob/42cd3d9b5c7be7adc3e0578a9a7cb1c4b40b0e55/src/transformers/models/gemma4/configuration_gemma4.py).
- ggml reference architecture and quant tensors, pinned to `9214bdb554544c35e4a9e2c2e8b75d8cfee330ab`: [Gemma4 graph and layer-output scale](https://github.com/ggml-org/llama.cpp/blob/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab/src/models/gemma4.cpp), [MoE scale/router wiring](https://github.com/ggml-org/llama.cpp/blob/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab/src/models/gemma4.cpp), [GGUF tensor names/shapes](https://github.com/ggml-org/llama.cpp/blob/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab/src/models/gemma4.cpp), [GGUF RoPE factor generation](https://github.com/ggml-org/llama.cpp/blob/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab/conversion/gemma.py), [GGML block and quant definitions](https://github.com/ggml-org/llama.cpp/blob/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab/ggml/src/ggml-common.h), [CPU quant decoders](https://github.com/ggml-org/llama.cpp/blob/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab/ggml/src/ggml-quants.c), [CUDA device decoder patterns](https://github.com/ggml-org/llama.cpp/blob/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab/ggml/src/ggml-cuda/dequantize.cuh).
- AMD primary kernel/runtime documentation: [ROCm Triton install/support prerequisite](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-triton.html), [Composable Kernel documentation](https://rocm.docs.amd.com/projects/composable_kernel/en/latest/), [AITER repository](https://github.com/ROCm/aiter), [HIP programming model](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html). Exact ROCm 10.2 nightly API compatibility remains to be tested in the reported environment.

No Git revision was fixed for AMD AITER/CK/Triton dependencies because this is an initial source survey, and branch tip support does not prove compatibility with ROCm `10.2.0a20261022` or `gfx1100`. Pin exact revisions and record tested operators/shape support before production use. No performance claim is made.

## Expert scale ordering correction

The native implementation now multiplies each expert down-projection output by its per-expert scale in a separate FP32 operation before applying the routing probability. Folding the scale into the routing weight was algebraically equivalent but changed the floating-point rounding order. The correction follows [Google Gemma MoE at the pinned revision](https://github.com/google-deepmind/gemma/blob/9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3/gemma/gm/nn/gemma4/_moe.py#L173). Diagnostic scaled routing weights are still emitted only for comparison. The correction does not by itself resolve the independent FP16 KV discrepancy.
