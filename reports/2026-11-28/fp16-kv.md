# FP16 KV accuracy on the RX 7900 XTX

The standard-attention FP16 rocBLAS prefill and sequential reference paths now match the independent fixed-token RMS reference across all 30 layers on the pinned pair and the eight-token prefix. The WMMA and GGML profiles still fail the output gate.

## Implemented repair

New FP16 reference runs use `--rms-schedule fixed-token`. The schedule batches two identical copies of each token at RMSNorm, retaining the original two-token FP32 reduction order for any prefix. FP32 runs default to `whole-prompt`. The manifest records the schedule. Compare-only runs infer the original schedule for older manifests and reject an explicitly mismatched schedule. Use separate output directories to retain both comparisons.

For rocBLAS with standard attention, the model applies the same RMS, RoPE, attention and expert arithmetic as ordered decode. The packed checkpoint remains on device. For projections with 2,112, 2,816 or 4,096 input features, the kernel rotates weight and input panels together for each 64-output group, then calls FP32 rocBLAS strided batched SGEMM on up to 32 token rows. Other widths and odd tails use the native ordered projection. Prefill stores FP16 KV in the original cache. The model accounts for one FP32 probability row per head over the resident global context. Explicit fast-attention profiles use their own arithmetic.

Two repair experiments retained WMMA and GGML. Correcting only the attention input, cache projection and K/V transforms made layer 0 exact on both, but layer 1 already differed. An isolated second experiment retained the selected backend's attention output projection and attention implementation and ordered the surrounding residual and feed-forward math. It passed 41/63 tensors on WMMA and 42/63 on GGML. Both candidates were excluded from the runtime.

### Verification on the repaired build

| Backend | Two-token tensors passed | Eight-token tensors passed | Eight-token K/V bit differences |
|---|---:|---:|---:|
| Standard-attention rocBLAS | 63/63 | 243/243 | 0 / 901,120 |
| Sequential reference | 66/66 (pinned regression) | 264/264 | 0 / 901,120 |

Chunked prefill computes the vocabulary head only for the final token. Its eight-token result includes all 240 layer outputs, the last hidden state and both final logit tensors. The final logits were bit-identical. Against serial execution, real-checkpoint prefill, append and decode returned zero maximum logit error for prompt lengths 2, 32, 129 and 1,153 with 128-row chunks, including sliding-window wraparound.

The shipped wmma profile on the pinned pair passed 45/63 tensors and differed on 57,832 stored values.
The shipped ggml profile on the pinned pair passed 43/63 tensors and differed on 59,754 stored values.

On the RX 7900 XTX, the same A/B executable ran one warmup and five measured trials per configuration, with one session, context 256, and four timed decode steps. The figures are median tokens/s.

| Prompt tokens | Previous prefill | Corrected prefill | Previous decode | Corrected decode |
|---:|---:|---:|---:|---:|
| 8 | 69.36 | 113.06 | 53.83 | 54.03 |
| 128 | 140.37 | 170.22 | 50.75 | 50.84 |

The initial paired SGEMM prototype spent 55.92% of measured kernel time in SGEMM at 128 tokens (11,520 calls). Grouping up to 32 token rows per call preserved the measured FP32 order and improved prefill throughput. Four simultaneous 200k sessions and translation quality remain unmeasured.

Python passed 28 tests. CTest recorded 23 passed, 1 skipped and 2 failed. The FP16 cache and model prefill tests passed. The two failures were a local tiled-attention mismatch against production scalar attention and a bitwise mismatch in the fast-linear fused DAG test.

## Change and cause

The first token had identical embeddings and normalized inputs on the two implementations. The original native Q4 projection used a parallel FP32 sum. Its K/V outputs landed on different sides of some binary16 midpoints from the independent GEMM. On the pinned pair, rounding the old pre-store dumps produced 60,650 different binary16 values across 30 layers. Matching the first layer alone left 76,569 second-token logits outside tolerance. Supplying the same pre-store K/V in all 30 layers as a diagnostic reduced that count to zero. All acceptance runs below compute K/V independently.

The corrected native path reads the original Q4 weights, follows the measured FP32 FMA order, preserves the RMS, RoPE, GELU and expert-weight rounding boundaries, and normalizes attention probabilities before reducing values. The small reference GEMMs use hipBLASLt solutions 2076 and 2068 on this device. The native implementation reproduces the observed arithmetic with project-owned HIP kernels. FP16 cache layout, ring addressing, attention windows, expert count and greedy termination follow the existing model plan. Intermediate dumps now include actual little-endian binary16 cache slots.

The initial change ran during ordinary sequential prefill and token decode with the reference linear backend, FP16 KV and standard attention. Subsequent reference decode consumes the KV produced by its selected prefill backend. Layer dumps are optional. A CTest regression checks the stored cache and separately checks raw logits under graph replay with layer dumps disabled.

## Historical whole-prompt checkpoint results

The original gate requires every compared element to satisfy `abs(native - reference) <= 0.001 + 0.001 * abs(reference)`, with finite tensors. The oracle uses FP32 activations, explicit FP16 KV storage, and no native tensor injection. The table counts differences in the stored K/V bits separately from failures in output tensors.

| Input token IDs | Output tensors passed | Different stored K/V values | Last raw-logit max absolute error |
|---|---:|---:|---:|
| 2, 100 | 66/66 | 0 | 0 |
| 61659, 236761 | 66/66 | 0 | 0 |
| 9259, 236888 | 66/66 | 0 | 0 |
| 2 | 33/33 | 2,433 | 0.00048542 |
| 2, 100, 101 | 99/99 | 0 | 0 |
| 2, 105, 2364, 107, 9259, 236888, 106, 107 | 234/264 | 100,652 | 0.01140666 |

For the original pair, the previous sequential result passed 46/66 tensors and missed tolerance on 100,788 second-token logits. The new result passes 66/66 and misses zero. C2 and C4 FP16 generation also matched serial decode with zero maximum logit difference in the mixed-position batch contract. These short tests do not establish translation accuracy or long-context equivalence.

### Remaining prefix-length discrepancy

The independent whole-prompt oracle can change earlier logits when the same prefix is evaluated in a different matrix shape. In separate seven- and eight-token reference runs on the last sequence above, zero-based position 5 had 3,983 logits with disjoint acceptance intervals. For vocabulary index 122901, the oracle produced −0.0355145261 and −0.0401269644. Even after applying both prescribed error allowances, the intervals remain 0.0025367969 apart. A causal incremental decoder returning one result for this prefix cannot satisfy both comparisons. The output gate and both outcomes remain recorded. Longer acceptance needs a specified reference evaluation schedule.

The first RMSNorm output difference that survived to the end of layer 0 was the normalization of the summed expert output, `blk.0.post_ffw_norm_2.weight`. Its input, router IDs, and router weights matched across the seven shared positions. PyTorch profiled the mean-of-squares reduction over 2,816 features with thread blocks of (128, 4) for seven tokens and (64, 8) for eight. The reduction changed by one FP32 ULP at positions 2 and 5. For position 5 the two mean squares were 0.0204814914614 and 0.0204814933240. Repeating the seven-token run reproduced layer 0 exactly. Replacing only the eighth token while keeping the eight-row shape left every recorded layer-0 stage of the first seven positions identical.

For a full-model control, the offline reference applied the original RMS function to two identical copies of each token row and kept one result. All other operations used their original whole-prompt shapes. No native data entered the reference. All saved reference tensors of the seven shared positions then matched across lengths. The eight-token native run passed 264/264 comparisons against this control, with exact device cache and raw logits. The control can be reproduced in a separate process before calling `reference_check.forward`:

```python
original_rms = reference_check.rms

def fixed_shape_rms(x, weight=None, eps=1e-6):
    rows = (original_rms(torch.cat((row, row)), weight, eps)[:1] for row in x.split(1))
    return torch.cat(list(rows))

reference_check.rms = fixed_shape_rms
```

### Accelerated prefill before the repair

| Selected backend on [2, 100] | Output tensors passed | Different stored K/V values | Last raw-logit max absolute error |
|---|---:|---:|---:|
| rocBLAS FP32 | 43/63 | 56,906 | 0.01151824 |
| Native WMMA | 43/63 | 61,130 | 0.01160240 |
| GGML, three passes | 42/63 | 60,991 | 0.01270914 |

All three independently selected backends store their own computed K/V with the expected binary16 conversion. Their arithmetic upstream of that store still diverges. Replacing only K/V projections reduced early mismatches but left WMMA and GGML with 103,262 and 92,160 out-of-tolerance last-token logits. Retaining accelerated matmuls and aligning the surrounding pointwise operations also failed. Two rocBLAS repair trials failed the same independent gate. These experiments were excluded from the runtime. WMMA and GGML used packed4 decode, fast attention, tiled prefill attention and a 512-row chunk limit.

An instrumented build on the pinned pair found identical embeddings and 2,302 different FP32 values among the 5,632 inputs after layer-0 attention RMSNorm on each backend. The control recomputed only that input normalization and verified all 5,632 values were then bit-identical. With the same checkpoint weights and the same input, raw projections still differed before per-head RMSNorm, RoPE, or FP16 storage.

| Backend with identical layer-0 projection input | Raw K differences / 4,096 | Raw V differences / 4,096 | Stored K + V differences / 8,192 |
|---|---:|---:|---:|
| rocBLAS FP32 | 1,776 | 1,839 | 6 |
| Native WMMA | 4,082 | 4,077 | 60 |
| GGML, three passes | 3,928 | 3,931 | 24 |

Every stored value matched the FP16 conversion of its own pre-store projection after normalization and rotation. The control isolates two upstream discrepancies, the initial RMSNorm and the projection arithmetic itself. In this follow-up build, unmodified layer-0 K/V reproduced the earlier rocBLAS and GGML dumps exactly. WMMA produced different layer-0 values from the earlier build, so its counts above apply specifically to the recorded probe executable.

### Causal masking in tiled attention

The earlier 512-query test changed only masked future V entries. A standalone reproduction held the first query's probabilities at exactly `[1, 0, …, 0]` and called just the FP16-input hipBLASLt probability–value multiply. Changing future V changed 85 of its 512 output components. All ten returned plans reproduced this at each of five reduction lengths (16, 32, 64, 128, 256). The first multiply alone reproduced the discrepancy before the low-part correction.

One gfx1100 wave32 WMMA instruction reproduced the same output at index 1. With one visible value of −0.48828125 and all 15 masked probabilities equal to +0, changing only the masked V operands from +0 to −0 changed the FP32 result from `0xbefa0000` to `0xbefa0001`. This isolates a sign-dependent one-ULP arithmetic effect with an exact zero mask. The hardware's internal rounding sequence was not measured. The current global tiled implementation uses FP32 rocBLAS for the probability–value multiply. The original causal test passed three consecutive runs on that path. The earlier failing executable was replaced in the shared build before this investigation could trace its exact dispatch.

## Code review decisions

| Approach | Decision and evidence |
|---|---|
| Align upstream FP32 arithmetic and directly read the GPU cache | Retained. All 30 layers matched on the pinned input, including graph replay logits with diagnostics disabled. |
| Change only the first layer or the accelerated K/V projections | Rejected. Later layers still exceeded tolerance, including 76,569 second-token logits in the first-layer experiment. |
| Use matching top-1 tokens as the acceptance test | Insufficient. The eight-token run chose the same last token while 74,008 last-token logits exceeded tolerance. |

## Timing and verification

A single A/B binary toggled the original and corrected reference operations in an isolated build. Each configuration ran one warmup and five trials with C1, eight prompt tokens, four timed decode steps, and EOS suppression. Median prefill was 39.62 then 61.01 tokens/s. Median decode was 34.90 then 53.87 tokens/s. The machine-readable results include each trial. This is a short diagnostic. Official speed, four simultaneous 200k sessions and translation quality are `NOT_RUN` in this investigation.

The toolchain was isolated ROCm 10.2 targeting gfx1100. The offline oracle used PyTorch 2.16.0a0 revision `ea870f7f79349999e7a6707aa23385fa80ebabeb`. The BLAS library revision was `d8756483`. The checkpoint SHA-256 was `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`. The results file records the native executable hashes, independent reference manifest hashes and per-layer mismatch counts.

At the original measurement, CTest recorded 24 passed, 1 failed and 1 skipped. The new `local_fp16_cache` regression passed, and the tiled `blas_attention` failure reproduced in isolation. The follow-up full CTest on the current build recorded 25 passed, zero failed and one skipped. The checkpoint-backed `local_memory` passed while `memory` without a checkpoint skipped. All 27 Python unit tests passed in the original verification.

From the repository root, with the local checkpoint configured as `G4_MODEL`:

```bash
source /opt/gemma4-rocm10.2/env.sh
cmake --build build-candidate
/opt/gemma4-rocm10.2/run-7900xtx ctest --test-dir build-candidate -R '^local_fp16_cache$' --output-on-failure
```

For a fresh independent comparison, use a new output directory:

```bash
model=gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf
audit_dir=$(mktemp -d)
/opt/gemma4-rocm10.2/run-7900xtx build-candidate/g4_infer --model "$model" \
  --backend reference --prefill-backend sequential --kv-format f16 --tokens 2,100 \
  --sessions 1 --context 64 --diagnostic fp16-cache --dump-dir "$audit_dir/native"
/opt/gemma4-rocm10.2/run-7900xtx python3 tools/reference_check.py --checkpoint "$model" \
  --inspector build-candidate/g4_inspect --kv-dtype float16 --tokens 2,100 \
  --native "$audit_dir/native" --output "$audit_dir/reference"
```

[Per-layer results and five-trial timing samples](fp16-kv-results.json)
