# Implementation and validation results

Status: **INCOMPLETE PROTOTYPE**. The current speed acceptance workload is P10,000/G10,000 per session, C1 decode 200 tokens/s, C2 aggregate decode 350 tokens/s, prefill 4000 tokens/s. Shorter runs remain diagnostics. The original two-hour goal-time deadline is preserved in `performance-sprint.json`.

## Current measurements

All native rows use the same checkpoint, original packed Q4_0/F32 weights, FP16 KV, explicit EOS suppression, no drafting, real autoregressive target-model token selection, one full warmup and five trials. Rates are medians. C2 rates are aggregate over independent sessions.

| Workload | Native decode tokens/s | Native prefill tokens/s | Acceptance scope |
| --- | ---: | ---: | --- |
| C1 P512/G512 | 204.96 | 1320.35 | Historical short-context result only |
| C2 P512/G512 before C2 fusions | 223.78 | 1297.30 | Historical short-context baseline |
| C1 P10,000/G10,000 | 163.24 (minimum 160.10) | 959.89 | FAIL against 200/4000 |
| C2 P10,000/G10,000 after C2 fusions | 223.32 (minimum 222.78) | 957.70 | FAIL against 350/4000 |

Evidence: `sprint-decode14-g512.jsonl`, `sprint-c2-baseline.jsonl`, `sprint-c1-p10k-g10k.jsonl`, and `sprint-c2-fused-p10k-g10k.jsonl`. Configured long-run capacity is 32,768 and full attention is retained throughout generation. Per-session ITL and actual token counts are present in raw records.

The C2 changes extend fused QKV normalization/RoPE/cache writes, router sorting, expert gate/up/GELU and expert-down/scale/reduction to independent sessions. Dense pair projection reuses the weight load for two FP32 inputs. The native dispatch explicitly selects that paired operator. QKV and shared gate/up also reuse weights across the two vectors; expert gate/up reuses selected weights when both users route to the same expert, preserving distinct activations, order and per-session outputs. The full vocabulary projection microbenchmark improves from 1.02763 to 0.561611 ms for two inputs; this is not a whole-engine speed claim. C2 FP16/FP32 and C4 FP16 model comparisons against per-session native execution have identical logits and tokens. B2/B4 expert kernel parity and invalid-ID/guard tests pass. See `sprint-c2-pair-projection.txt`, `sprint-c2-expert-fusion.txt`, `sprint-c2-model-f16.txt`, `sprint-c2-model-f32.txt`, `sprint-c4-model-f16.txt`.

## Upstream prefill comparison and reuse

Pinned llama.cpp `054a1babf3f57074b0f63f415fc34bdf13435a64`, native ROCm10.2/gfx1100, five upstream llama-bench repetitions, FP16 KV and flash attention: P512 average 4222.82 input tokens/s; P4096 average 3775.47. The upstream input fixture differs from the native fixture, and these are prefill-only results. They are not native-engine or P10,000/G10,000 passes. Evidence: `sprint-llama-prefill.jsonl`.

The optional C++/HIP adapter calls upstream `ggml_cuda_mul_mat_q` for dense and routed prefill operators while retaining native model orchestration and KV. No libllama runtime or Python execution is used by the adapter. Single-pass MMQ internally quantizes activations to Q8: at P512/G128 it reaches 3448.84 median prefill tokens/s, but fails the fixed numerical comparison. Three residual-compensated passes reach 1351.55 and pass all 63 available comparisons on the two-token FP32-KV diagnostic. Two passes fail. Neither result is a default FP16 or long-context quality pass. Precision was not silently relaxed; single-pass results remain explicitly experimental. Provenance/license: `ggml-prefill-provenance.json`, `../THIRD_PARTY.md`.

## Clock and power observations

Read-only sysfs samples during the current C2 long workload observe a transient maximum around 3.07 GHz, and sustained decode samples around 2.48 GHz, 100% reported busy, memory clock 1249 MHz, and approximately 301–303 W against the existing 303 W cap. GPU busy is not compute-unit occupancy. The cap and differing kernel instruction mix are hypotheses requiring a matched upstream comparison; no power/clock settings were changed. Evidence: `sprint-c2-p10k-g10k-telemetry.jsonl`.

## Numerical and capacity gates

The default independent FP16-KV comparison remains **FAIL** under the original `0.001 + 0.001*abs(reference)` elementwise tolerance. Short FP32-KV independent comparisons pass; short bitwise native comparisons do not override this failure. No tolerance was increased. Translation smoke generation is not a translation-quality evaluation.

Four native-window FP16 KV caches at 200,000 tokens require 17,222,860,800 bytes; packed tensor payload adds 14,233,222,264 bytes. Their subtotal exceeds the 25,753,026,560-byte device before workspace. Admission correctly rejects this configuration; actual four-session 800k execution remains NOT_RUN. No additional weight/KV quantization, offload, context truncation, model substitution or drafting was used in the measured native WMMA runs.

The project now owns actual batched GPU decode, native tokenizer, model execution, independent KV/state and scheduling. GPU paged-KV integration, mixed-load service, cancellation/streaming, long-context independent quality and full capacity remain incomplete. `status.json` tracks each gate separately. Historical pre-sprint measurements and reports remain available; they are not the current implementation status.

## Thirty-minute C2 extension

The user authorized a separate 1800-second decode extension starting at goal elapsed 14110 and ending at 15910, with P10,000/G10,000 and C2 aggregate 350 tokens/s unchanged. The initial complete long trial was 197.8655 tokens/s. A later single profiled probe was 225.86; it is not acceptance evidence. The selected build completed five trials before the extension deadline in `sprint-c2-final-p10k-g10k.jsonl`; source and executable digests, plus an archive matching the start digest, are in `sprint-c2-final-provenance.json`.

The exact packed-half weight-unpack helper passed an exhaustive 65536-scale ×16-nibble GPU comparison, including signed zero, but regressed expert performance. It remains an isolated experiment and is not used by the selected decode path. Shared-K/V GQA passed bitwise scratch/output comparisons but was slower than the baseline in all four measured long-context cases. It remains a separate test candidate and is not linked into model execution. No clock, power or fan settings were changed.

Final C2 extension outcome: **FAIL**, median 223.3183 aggregate tokens/s, minimum 222.7819, five P10,000/G10,000 trials. Prefill median 957.7013 tokens/s. Goal elapsed at confirmed completion: 15880, deadline15910. The requested350 was not reached. Final summary: `sprint-p10k-g10k-final-summary.json`.
