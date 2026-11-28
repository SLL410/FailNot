# FP16 KV prefill precision handoff · 2026-11-29

**Open task.** Repair WMMA and three-pass GGML prefill on the pinned Gemma4 checkpoint. Both backends store the expected binary16 conversion of their own pre-store K/V. The discrepancy arises in the FP32 values that reach the store and in the arithmetic that feeds subsequent layers. The sequential reference and standard-attention rocBLAS prefill already matched all 901,120 stored K/V values and the final raw logits on the eight-token fixture. These are the controls. The decode agent owns persistent attention/FFN integration and the B=4 decode failure. Coordinate any shared `src/model.cpp` dispatch edit with that owner. [Prior repair and checkpoint provenance](fp16-kv.md)

## Baseline with layer dumps enabled

The isolation executable ran each selected backend with layer dumps enabled, packed4 decode selected, fast and tiled prefill attention enabled, a 512-token chunk limit and FP16 KV. This configuration disables the GGML fused expert reduction, the GGML final-row optimization and WMMA chunk overlap. The dump-disabled checks are listed under [Acceptance and regression](#acceptance-and-regression). Counts are per backend and prompt. Each final vocabulary vector has 262,144 entries. The two-token fixture has 225,280 stored K/V values, and the eight-token fixture has 901,120. Post-repair verification for WMMA and GGML is `NOT_RUN`.

| Backend | Tokens | Tensors passed | Stored K/V values differing | Final raw logits outside tolerance |
|---|---:|---:|---:|---:|
| WMMA | 2 | 45/63 | 57,832 | 72,958 |
| GGML, 3 passes | 2 | 43/63 | 59,754 | 110,045 |
| WMMA | 8 | 224/243 | 97,127 | 34,009 |
| GGML, 3 passes | 8 | 225/243 | 107,786 | 39,750 |

Local evidence is under `build-kv-audit/prefill-isolation/`. The four `{wmma,ggml}-production-{2,8}-all-p3.json` files contain the per-layer counts. The recipe below also works with fresh dumps.

## WMMA and GGML repair candidates

Start with layer 0's attention output projection (`o_proj`). The two-token isolation run changes only this projection in layer 0 and already exposes a cache difference at layer 1. Both proposed repairs can therefore be tested before changing a second operator. GPU validation, 30-layer acceptance and timing for the candidates below are `NOT_RUN`. [Isolation results](../../build-kv-audit/prefill-isolation/run.log)

### What the layer-0 replay establishes

On token 0, all `o_proj` weights round-tripped through FP16 and WMMA's high and low activation components reconstructed the FP32 input exactly. The recorded WMMA projection still differed on 2,803 of 2,816 outputs (max absolute error `8.96e-5`). Token 1 also had input reconstruction error (max `9.54e-7`). GGML's one-, two- and three-pass reconstruction errors on token 0 fell from `5.88e-2` to `2.28e-4` to `8.93e-7`. Its recorded three-pass projection still differed on 2,736 outputs (max `3.15e-5`). [Projection measurements](../../build-kv-audit/prefill-isolation/projection-details.json) · [Reconstruction method](../../build-kv-audit/prefill-isolation/projection.py)

A CPU replay used the dequantized checkpoint matrix (2,816 × 4,096), one binary32 `std::fma` per column and the recorded FP32 projection as the bitwise comparison target. The ordered loop starts at column `16 * ((row / 64) % 32)`, accumulates through column 4095 and wraps to column zero. The last row below reconstructs all three GGML activation components as in `projection.py` and rounds their sum once to FP32 before the loop. It isolates input representation from MMQ arithmetic. Inputs are under `build-kv-audit/pinned-ref/token_{0,1}/attention_layer_0.f32` and targets under `build-kv-audit/cause/two/token_{0,1}/linear_blk.0.attn_output.weight.f32`. [Reference projection](../../src/reference_fp16.hip#L13)

| CPU replay | Differing FP32 outputs, token 0 | Differing FP32 outputs, token 1 |
|---|---:|---:|
| Original input, every row starts at column zero | 2,538 / 2,816 | 2,517 / 2,816 |
| Original input, reference panel order | 0 / 2,816 | 0 / 2,816 |
| Three-pass reconstructed input, reference panel order | 2,668 / 2,816 | 2,549 / 2,816 |

### WMMA draft — keep chunking, change the sensitive dot product

1. At the `lw.attn_output_weight` call in `run_model_plan`, select the FP16-KV precision path before `try_enqueue_half_1024` or `enqueue_half`. Their split-K path accumulates sliced high-component GEMMs and adds a separate low-component GEMM scaled by 1/256. For local `o_proj`, try `Q4Blas::enqueue_ordered` on blocks of up to 128 even-count tokens. Use `reference_fp16::project` for the odd token and initially for global width 8192. Keep each overlapping chunk on its own bound stream and scratch. Expanding to QKV or gate/up later also requires checking `try_enqueue_half_pair`. [BLAS paths](../../src/blas.cpp#L240) · [Ordered packing](../../src/dequant.hip#L222)
2. Replay the captured tokens on GPU. Match all 2,816 projection outputs per token and reduce the 48 differing layer-1 cache entries to zero in the layer-0-only experiment. Check local and global shapes separately. If FP32 packing is expensive, tile the original Q4_0 weights and FP32 inputs in HIP shared memory, reuse each panel across tokens and give each output one accumulator in the reference order. This trades WMMA throughput on that projection for panel reuse and a bounded workspace. Measure after correctness passes. [Ordered kernel](../../src/reference_fp16.hip#L17)

### GGML draft — bypass Q8 on sensitive products and test the expert sum independently

1. For FP16-KV `o_proj`, dispatch the original FP32 activation and Q4_0 weights to `reference_fp16::project` on the GGML-bound stream before `GgmlPrefill::project_impl` quantizes the activation. Repeat the isolated replay and reduce the 21 differing layer-1 cache entries to zero. For other sensitive dense operators, also cover `project_shared`, whose `SharedDenseMmq` explicitly quantizes once for several projections. Preserve shared quantization for projections that pass. For sensitive routed products, retain the token/expert assignments, use the original per-token or per-slot FP32 input as appropriate, and restore slot order before reduction. A tiled ordered implementation can replace the diagnostic kernel after replay. GGML owns a 128 MiB pool and 128 MiB scratch. Budget any additional BLAS workspace explicitly. [GGML adapter](../../src/ggml_prefill.hip#L126) · [Ordered expert projection](../../src/reference_fp16.hip#L239)
2. Test the dump-disabled three-pass path separately. In `correct_reduce_down`, preserve the 1/256 and 1/65536 corrections, expert scale and slot order. Replace the explicit `fmaf(route, scaled, sum)` with a rounded FP32 product and a separate add, with contraction disabled as in `reference_fp16::combine`. Replay identical corrected per-expert values, IDs, scales and routes through both reducers and compare the MoE output bitwise before testing `Model::logits()`. This candidate can retain a single kernel launch. Layer dumps disable this fused path. [Fused reducer](../../src/ggml_prefill.hip#L81) · [Reference reducer](../../src/reference_fp16.hip#L112)

**Upstream precision support.** At the pinned MIT llama.cpp revision, the dense BLAS fallback honors FP32 accumulator precision. The graph dispatcher can choose MMQ earlier, and the Q4_0 MMQ implementation selects Q8 activation arithmetic. The graph support check also rejects explicit FP32 source-1 precision for these Q4_0 dense and routed ops on gfx1100. This adapter calls private MMQ directly and its shared dense path instantiates `mul_mat_q_case<GGML_TYPE_Q4_0,GGML_PREC_Q8>`. A BLAS precision flag therefore leaves those paths on Q8. The earlier two-token pass used **FP32 KV**. [BLAS selection](https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/ggml-cuda.cu#L2044-L2119) · [Graph support](https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/ggml-cuda.cu#L6262-L6282) · [MMQ dispatch](https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmq.cu#L8-L20) · [Local provenance](../../THIRD_PARTY.md)

**Combined WMMA/GGML draft.** Use the ordered projection as the control. On identical inputs, test WMMA dense operations and GGML grouped expert operations one at a time. Select accelerated paths per operator and shape only after the cache and logit checks below pass together. Compare their combined time and peak workspace, including both backend contexts and stream synchronization, against the passing rocBLAS control. The smaller layer-1 count for GGML still represents a failed `o_proj` on this fixture.

## Repair map

| Priority and location | Evidence and suggested change | First check |
|---|---|---|
| 1. Global tiled attention — `src/blas_attention.hip`, `BlasAttention::Impl::run`, `softmax`, `history_softmax`, `unpack` | The current path accumulates an exponential-weighted V numerator and divides the result at unpack. At layer 5, captured visible scores matched the oracle and masked weights were zero. Forming the normalized FP32 probabilities **before** multiplying by V removed all 3,488 differing output elements on the captured inputs. For multiple tiles, the denominator must cover the entire visible prefix. A bounded-workspace candidate can obtain global row statistics in a first pass and recompute normalized tiles for PV in a second pass. | Replay the captured layer-5 inputs and compare attention output before `o_proj`. Then test across a global tile boundary with causal masking. Evidence: `global-details.json`. |
| 2. Attention output projection — `lw.attn_output_weight` in `run_model_plan`, `src/blas.cpp` and `src/ggml_prefill.hip` | Accelerating only layer 0's output projection, with identical inputs and ordered surrounding operations, changed 48 stored layer-1 K/V values on WMMA and 21 on GGML. WMMA dense dispatch uses `Q4Blas::enqueue_half` and its 1024-row variant. GGML uses `GgmlPrefill::project`. Compare each against `reference_fp16::project` on the original packed weights, including the order of FP32 FMAs. | Compare raw projection outputs for local input width 4096 and global width 8192, both with 2816 output rows. Repeat the layer-0-only experiment and count layer-1 cache differences. Evidence: `projection-details.json` and `run.log`. |
| 3. K/V production — `src/model.cpp`, `run_model_plan` normalization, shared/paired QKV projections and RoPE | Isolated RMSNorm and QKV projection changes each propagated errors. Compare fixed-token RMS, raw Q/K/V, per-head RMS and RoPE with `src/reference_fp16.hip`. Global V derives from the raw shared K projection before learned K normalization and rotation. | For every token, compare both pre-store floats and actual cache slots at layers 0 and 5, then across all 30 layers. |
| 4. Residual, FFN, router and output head — `run_model_plan`, `src/prefill_wmma.hip` and `src/ggml_prefill.hip` | Dense FFN, routed experts and router each generated errors in isolation. Follow post-attention norms, GELU, router logits and top-eight probabilities, expert scale and reduction order, residual add, final norm and vocabulary projection. Use the ordered operations in `src/reference_fp16.hip` as controls. | Re-enable one accelerated operation at a time on identical inputs. Record the first differing layer and tensor, then rerun both full fixtures. Include the GGML final-row optimization with layer dumps disabled. |

**Local tiled attention regression.** At 512 queries and start position 100,000, the synthetic test found intermittent output errors against scalar attention. An FP64 recomputation at a failing row agreed with the scalar result. In the isolated kernel, the maximum and sum reductions reused the same shared-memory slot before every wave had read the maximum. Across both cache formats and all four QK/PV dispatch combinations, 5 of 40 runs failed. Adding a barrier after reading the maximum yielded 0 failures in 40 runs. The current source stores the reduction result in a separate slot, `wtmp[8]`. Repeat the all-row comparison on that implementation with FP16 and FP32 caches, and check any failing row against FP64. [Local regression fixture](../../tests/blas_local_attention_test.hip#L249) · [Reduction helper](../../src/blas_local_attention.hip#L179) · [Original runs](../../build-kv-audit/prefill-isolation/race-before.log) · [Barrier runs](../../build-kv-audit/prefill-isolation/race-barrier.log)

**Dispatch constraints.** `Q4Blas::enqueue_ordered` accepts even token counts from 2 through 128, output rows divisible by 64 and input widths 2112, 2816 or 4096. Global `o_proj` has width 8192. WMMA/GGML accept chunks up to 1024 and can end on one odd row. If reusing the ordered implementation, split supported shapes and handle tails and width 8192 explicitly. WMMA can overlap chunks on separate streams. Each lane already budgets a `Q4Blas` object whose `scratch_` buffer serves `enqueue_ordered`. GGML constructs its own `GgmlPrefill` object. If the GGML candidate adds a `Q4Blas` object, include its workspace once per allocated lane in the backend portion of `prefill_lane_bytes()` for model admission. `prefill_attention_bytes()` sizes the attention buffer. Check object ownership, stream binding, paired/shared projections and routed reductions before broadening any dispatch condition. Identify which operations actually used each backend when reporting a fallback.

## Reproduce on the production executable

From the repository root, run the block for each combination of `backend` and `tokens` in the table. Use `2,100` and `2,105,2364,107,9259,236888,106,107`. The independent oracle uses fixed-token RMS, FP32 activations and FP16 cache storage. The layer dump exposes the actual device cache. Keep each case in its own output directory.

```bash
source /opt/gemma4-rocm10.2/env.sh
model=gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf
backend=wmma
tokens=2,100
audit=$(mktemp -d)
gpu=(flock /tmp/g4-gpu-sprint.lock /opt/gemma4-rocm10.2/run-7900xtx)
unset PREFILL_TRACE_STAGES PREFILL_TRACE_LAYER G4_REPLAY_DIR G4_REPLAY_KINDS G4_REPLAY_FIRST
cmake --build build-candidate --target g4_infer g4_inspect
"${gpu[@]}" build-candidate/g4_infer --model "$model" --sessions 1 --context 64 \
  --diagnostic prefill-precision --kv-format f16 --tokens "$tokens" --backend packed4 \
  --prefill-backend "$backend" --prefill-passes 3 --prefill-chunk 512 \
  --fast-attention --tiled-prefill-attention --dump-dir "$audit/native"
"${gpu[@]}" python3 tools/reference_check.py --checkpoint "$model" --inspector build-candidate/g4_inspect \
  --tokens "$tokens" --kv-dtype float16 --rms-schedule fixed-token --native-layout last-token-heads \
  --native "$audit/native" --output "$audit/reference" --atol 0.001 --rtol 0.001
```

The oracle command checks layer outputs and final logits. Check stored K/V independently in the same shell, including when that command reports a numerical failure.

```bash
python3 - "$audit" "$tokens" <<'PY'
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
total = different = 0
for layer in range(30):
    width = 1024 if layer % 6 == 5 else 2048
    count = [0, 0]
    for pos, _ in enumerate(sys.argv[2].split(',')):
        row = Path(f'token_{pos}')
        for i, kind in enumerate(('key', 'value')):
            name = f'{kind}_layer_{layer}'
            gold = np.fromfile(root/'reference'/row/(name+'.f32'), '<f4')
            cache = np.fromfile(root/'native'/row/('cache_'+name+'.f16'), '<u2')
            assert gold.size == cache.size == width and np.isfinite(gold).all()
            count[i] += int(np.count_nonzero(cache != gold.astype('<f2').view('<u2')))
            total += width
    different += sum(count)
    print(layer, 'K', count[0], 'V', count[1])
print(f'{different}/{total} stored K/V values differ')
sys.exit(int(different != 0))
PY
```

## Acceptance and regression

- Require zero stored K/V bit differences across every layer and token for both fixtures and backends. Require 63/63 and 243/243 tensor checks respectively, including all final raw logits finite and within `abs(native - reference) <= 0.001 + 0.001 * abs(reference)`. Record the maximum error and failed-element count. Use the production executable with independently computed K/V on both sides.
- Exercise `Model::prefill` with dumping disabled, read `Model::logits()` and compare the same short fixtures against the oracle. Use `tests/prefill_chunk_model_test.cpp` as the pattern for split-prefill and first-decode comparisons. Exercise odd tails, 512/513 and 1024/1025 boundaries, ring wrap, and WMMA overlap. Use sequential or single-chunk controls for longer prompts. The independent Python oracle accepts up to eight tokens.
- Extend the checkpoint regression to cover both accelerated backends. The current `local_fp16_cache` checks sequential and standard rocBLAS. After correctness passes, compare five same-build prefill trials with the same prompt, backend, chunk size and device. Record any precision-path performance cost and mark unexecuted gates `NOT_RUN`. The project limit is two failed correctness repairs per candidate.
