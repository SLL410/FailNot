# Engine specification

The deliverable remains a custom text-only ROCm 10.2 engine for the local checkpoint. Implementation of a prototype does not satisfy the full delivery contract. `model_manifest.json`, `environment_lock.json`, and `memory_budget.json` contain collected evidence.

## Fixed requirements

- Keep the supplied model and its actual quantized tensor representation.
- Own model execution, generation, memory/state lifetime, scheduling, and token selection in this project.
- No drafting, speculation, layer/expert omission, artificial attention windows, model substitution, or offload.
- Preserve four simultaneous sessions, each supporting 200k logical context, as the capacity target.
- Retain the requested 250/350/3500 performance goals. Units, aggregate interpretation, and target context lengths await confirmation in `BENCHMARK_SPEC.md`.
- Reject non-text input and unsupported features explicitly.

## Measured checkpoint and environment

The supplied GGUF has SHA256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`. It contains 658 tensors: 266 Q4_0 and 392 F32. Its filename is not used for type dispatch. Tensor payload is 14,233,222,264 bytes; the packed device arena adds alignment. The file contains text weights, a tokenizer, and the chat template; there is no separate image encoder loaded by the engine.

The native model has 30 layers, hidden size 2816, 16 query heads, 128 experts and top-8 routing, a dense shared branch, and tied input/output embedding. The 25 local layers retain the original 1024-token window, 8 KV heads and 256-dimensional heads. Five global layers retain complete history, with 2 KV heads and 512-dimensional heads. Their shared projection produces distinct normalized K and V; it does not authorize aliasing the final cache. All per-expert and per-layer output scales are applied. Global RoPE uses the checkpoint factor table with the full 512-dimensional frequency denominator.

The selected device is one Radeon RX 7900 XTX (`gfx1100`), with 25,753,026,560 device-reported bytes. Its integrated GPU is excluded. The isolated AMD TheRock distribution is `10.2.0a20261022`; HIP reports `7.17.26422`. These identify different components, not a substituted ROCm release. No system driver/clock/power settings are changed.

## Implemented numerical profile

Packed Q4_0 weights are dequantized during native HIP matrix operations; F32 weights remain F32. Intermediate activations/reductions are FP32 and K/V storage defaults to FP16. A named FP32-KV diagnostic is also available. Decode uses project kernels; the explicit rocBLAS prefill candidate decodes exact Q4 values into bounded FP32 tiles and calls native FP32 SGEMM. This is a declared diagnostic profile, not user approval of a KV quality budget. No new weight quantization is performed. The independent reference reconstructs the same checkpoint values and explicitly models the FP16 KV boundary for like-for-like comparisons; a separate FP32 KV comparison must retain its own outcome.

The numerical diagnostic threshold was fixed before comparison: `abs(native-reference) <= 0.001 + 0.001*abs(reference)` for every compared element, with no NaN/Inf. Top-k agreement alone is insufficient. Passing a two-token comparison does not establish long-context or translation quality. The FP32-KV two-token independent gate passes; the default FP16 gate still fails. An injected-native-KV diagnostic localizes the short-prefix discrepancy but cannot count as an independent pass.

The CLI supports token IDs, literal raw text, and a pinned single-user no-thinking chat template subset. Unsupported system/tool/media template forms are not silently approximated. Greedy is the current diagnostic generation mode. Production sampling, stop strings, network streaming, timeout and service APIs remain separate work.

## Capacity and admission

The provisional interpretation is 200,000 total prompt, template, history and output tokens per session, with no shared prefixes or offload. Admission checks the full aggregate device plan before any model/KV allocation. A smaller context requires an explicit named diagnostic and does not change the delivery target.

Independent FP16 K/V at the native windows requires 4,305,715,200 bytes per 200k session, or 17,222,860,800 bytes for four. Packed tensor payload plus that cache is 31,456,083,064 bytes, exceeding physical VRAM by 5,703,056,504 bytes before workspace/reserve. The actual device arena plan is reported by `g4_infer --inspect`. The four-session plan is rejected. Random allocations and logical page reservations do not count as capacity evidence.

Storing the common global K/V projection as FP32 uses as many bytes as two FP16 arrays. Storing it as FP16 introduces another rounding boundary and requires an explicitly evaluated precision decision. No exact compression that closes the deficit has been established.

## Implementation ownership and verification limits

Production links C++ and HIP; Python/PyTorch are used only by offline verification/report tools. No complete model engine is invoked by production. `g4::Scheduler` owns versioned handles, bounded admission and fence retirement; its page pool is metadata and must be backed by an actual validated device layout. The current model cache is an independent per-session linear/global plus ring/local arena. Do not confuse scheduler metadata with paged GPU attention integration.

Every kernel backend must be explicitly selected and logged. Unsupported shapes throw; there is no automatic engine fallback. Performance candidates are adopted only after correctness and same-workload measurements. Compiler fast-math, approximate attention, new quantization and speculative generation are excluded from this profile.

## Batched decode and rocBLAS prefill candidates

`Model::step_batch` owns a shared layerwise execution plan across one to four distinct session rows, commits positions after one GPU completion, and rejects duplicate/stale/overflow inputs before execution. The tested batched logits match serial execution bitwise. Scheduler-driven benchmarks explicitly distinguish `batched_decode` from the preserved unbatched baseline.

The experimental `rocblas` prefill backend processes chunks of at most 128 tokens layer by layer. It uses a 64 MiB explicit BLAS scratch arena plus separately budgeted activations and attention partials. Local cache capacity grows to `min(context, 1024 + chunk - 1)` to prevent the whole chunk from overwriting history required by its earliest queries. Attention still uses the original 1024-token mask. Only the last prompt token computes vocabulary logits.

FP32 comparisons at 2 and 32 tokens pass the existing diagnostic checks. After correcting the expert output-scale operation order, the 129-token chunk test fails with maximum logit error 0.0214977. A historical 1153-token test before that correction also failed on an incremental split (0.00219631 maximum and four elements beyond the original combined tolerance). That failure remains recorded; neither this candidate nor FP16 storage has a full quality pass.
