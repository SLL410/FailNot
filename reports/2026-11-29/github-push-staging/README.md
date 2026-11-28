# Gemma 4 26B-A4B Native ROCm 10.2 Engine — Release Handoff (2026-11-29)

This folder summarizes the verified precision repairs, prefill/decode optimizations, and external comparisons (`llama.cpp`, `vLLM`) on standalone AMD Radeon RX 7900 XTX (`gfx1100`, ROCm 10.2) to support a clean GitHub commit/push when ready.

## 1. Environment & Invariants

- **Hardware**: AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, 24 GB VRAM)
- **Toolchain**: Isolated ROCm 10.2 (`source /opt/gemma4-rocm10.2/env.sh`, launcher `/opt/gemma4-rocm10.2/run-7900xtx`)
- **Checkpoint**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`
  - SHA-256: `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`
  - Composition: 266 `Q4_0` + 392 `F32` tensors (`0` MTP tensors)
- **Preserved Contract**:
  - Text-only input, **no drafting / speculative decoding** (`draft_enabled: false`)
  - Native 30 layers (25 local 1024-token sliding-window ring layers + 5 global full-attention layers)
  - All 128 routed experts (top-8), original `Q4_0` quantization, FP16 KV storage, FP32 residual/norm/RoPE/attention/router arithmetic
  - No CPU offload, no context truncation, no extra weight quantization

## 2. Key Engineering Changes

### A. FP16-KV 0-Bit-Exact Prefill Repair (Default `G4_FP16_PREFILL_FAST_WMMA=0`)
- **Global Tiled Attention** (`src/blas_attention.hip`): Single-tile 1-pass and multi-tile 2-pass bounded-workspace normalized FP32 `P * V` (`__fdiv_rn` before PV GEMM), resolving causal invariance and alignment with the independent FP16-KV oracle.
- **Local Tiled Attention** (`src/blas_local_attention.hip`): Fixed `wave_reduce_fast` `wtmp[9]` broadcast slot race (40/40 repeat pass).
- **Ordered Q4_0 FP32 Dense & Grouped MoE** (`src/dequant.hip`, `src/blas.cpp`, `src/reference_fp16.{hpp,hip}`, `src/ggml_prefill.hip`, `src/model.cpp`): XOR-swizzled `bk32` + `hipBLASLt` FP32 `idx=2073` (`tokens > 512`), VOPD transposed-LDS grouped experts (68 VGPRs, 0 spills), fused `reference_fp16::scale_mul_rows`, and contracted-free `correct_reduce_down`.
- **Verification**: `0 / 225,280` (2-tok) and `0 / 901,120` (8-tok) stored FP16 KV bit diffs on both `wmma` and `ggml` 3-pass; `ctest --test-dir build-candidate`: **25/25 PASS** (`#3 memory` skipped without model argument; `#5 local_memory` and `#24 local_fp16_cache` PASS).

### B. Fast WMMA Prefill Optimization (Opt-In `G4_FP16_PREFILL_FAST_WMMA=1`)
- **1-Pass FlashAttention Online-Softmax Global Attention** (`include/g4/blas_attention.hpp`, `src/blas_attention.hip`): Eliminates Pass-2 `pack_cache` + `QK SGEMM` on multi-tile global prefill by fusing `acc *= alpha` rescaling into `softmax_online_rescale` and dividing in `unpack_div`.
- **Single-Call `N=1024` hipBLASLt & `K_SLICE=8192`** (`include/g4/blas.hpp`, `src/blas.cpp`): Executes `try_enqueue_half_1024` and `try_enqueue_half_pair` as single `N=1024` GEMMs with eager init-time plan prebuilding, removing cold-start autotuning stalls (`Cold ≈ Warm`).
- **Layer-29 Last-Row `N=1` Shortcut** (`src/model.cpp`): Dispatches `n=1` on the final chunk's layer 29 directly through `gpu::q4_matvec`.
- **Optional 1-Pass `hi`-Only Modes** (`G4_FAST_WMMA_SKIP_LO=0..3`, `src/dequant.hip`, `src/blas.cpp`, `include/g4/prefill_wmma.hpp`, `src/prefill_wmma.hip`): Independently toggles skipping the `1/256` low-residual activation pass on Dense (bit 0) and MoE (bit 1, 4 KB swizzled LDS `routed_fragments_gemm_hi`).

### C. Batched Decode Optimization & Test Suite Cleanup
- **Decode** (`src/decode_gqa.hip`, `src/fast_linear.hip`, `src/fast_attention.hip`, `src/decode_wmma.hip`, `src/model.cpp`): `gqa_wave_partial<8>` (`splits=96`), `merge_local256_fast`, `gate_up_quad` dedup, `Row22Weights` / `load_row22_burst<4>`, `down_router_top8`, `G4_FUSED_QKV_GLOBAL=1`, `G4_PARALLEL_DENSE` (`B>=4`), plus opt-in `G4_PERSISTENT_ATTN` / `G4_PERSISTENT_FFN` (default `0`).
- **Realistic EN→KO Benchmark Harness**: `tools/engine_bench.cpp`, `tools/summarize_bench.py`, and 4 authentic 10,000-token fixtures in `tools/fixtures/translation_en_ko_p10k/`.
- **Test Hygiene**: Pruned `tests/` from 35 to 25 files (-43.1% lines) while expanding `local_fp16_cache` and graph/decode/attention coverage.

## 3. Verified Benchmark & Accuracy Results

### A. Real EN→KO P=10,000 Five-Trial Benchmark (`skip0_2pass_both`, Full 2-Pass Dense + MoE)
Configuration: `G4_FP16_PREFILL_FAST_WMMA=1 G4_FAST_WMMA_SKIP_LO=0`, `--prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --kv-format f16 --backend packed4 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --context 16384 --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5`.

| Concurrency | Cold Prefill (tok/s) | Warm Prefill Median (min–max, tok/s) | Warm Decode Median (tok/s) |
|---|---:|---:|---:|
| B=1 | 3,616.9 | 3,605.5 (3,602.2–3,612.8) | 216.1 |
| B=2 | 3,598.8 | 3,589.9 (3,582.2–3,597.4) | 320.9 |
| B=4 | 3,582.0 | 3,561.1 (3,552.3–3,571.7) | 440.1 |

Single-trial B=1 P=10,000 diagnostics for additional opt-in modes:
- `G4_FAST_WMMA_SKIP_LO=2` (Dense 2-pass, MoE 1-pass `hi`): Cold `4,142.6` / Warm `4,139.0 tok/s`
- `G4_FAST_WMMA_SKIP_LO=3` (Dense + MoE 1-pass `hi`): Cold `5,095.0` / Warm `5,104.1 tok/s`

### B. 5,000-Token Authentic EN→KO Comparison vs `llama.cpp` and `vLLM` (B=1, F16 KV, Same 5,000 Token IDs)
Reference: Native `MODE=0` (0-bit exact to independent PyTorch FP16-KV oracle on 2/8-tok; `0.0000` chunk-512 vs chunk-1024 diff on 5k-tok).

| Engine / Mode | 5k Prefill Cold (tok/s) | 5k Prefill Warm (tok/s) | B=1 Decode (tok/s) | 5k Softcap `max_abs` | 5k Softcap `RMSE` | Top-1 | Top-10 | 65-tok Greedy Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`054a1ba`, FA=on, `n_batch=1024`) | 3,939.4 | 4,543.8 | 83.4 | 3.289 | 0.930 | Match | 9/10 | 65/65 |
| `vLLM 0.34` + Triton (`FP16`, `TRITON_ATTN`, eager)* | — | 1,396.5 | 12.2 | 1.651 | 0.287 | Match | 9/10 | 28/65 |
| Native `MODE=0` (0-bit exact default) | 1,966.5 | 1,953.8 | 222.7 | 0.000 | 0.000 | Match | 10/10 | 65/65 |
| Native `skip0_2pass_both` (Full 2-pass) | 3,781.4 | 3,784.6 | 222.7 | 1.269 | 0.236 | Match | 10/10 | 65/65 |
| Native `skip2_moe_hi` (MoE 1-pass `hi`) | 4,353.0 | 4,359.4 | 222.4 | 1.004 | 0.198 | Match | 10/10 | 65/65 |
| Native `skip3_both_hi` (Both 1-pass `hi`) | 5,493.4 | 5,493.0 | 223.1 | 1.337 | 0.273 | Match | 10/10 | 65/65 |

\* Note: `vLLM 0.34` ran with `VLLM_GGUF_USE_CUDA=0` (Triton fallback) and `enforce_eager=True` because its compiled `ggml_moe_a8_vec` kernel failed with `hipErrorIllegalAddress` on ROCm 10.2, and its GGUF loader skipped `rope_freqs.weight`. See `../external-prefill-comparison.json` for full 2-tok and 8-tok provenance.

### C. Short-Prefix Independent PyTorch FP16-KV Oracle Comparison (8-Token Fixture)
| Engine / Mode | Stored FP16 KV Bit Match | KV `max_abs` | Final Softcap Logits `max_abs` | Final Softcap Logits `RMSE` | Top-1 / Top-10 |
|---|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm | 1.37% | 3.175 | 5.256 | 1.219 | Mismatch / 6/10 |
| `vLLM 0.34` + Triton | 19.40% | 0.102 | 0.181 | 0.0377 | Match / 10/10 |
| Native `skip3_both_hi` (Dense `hi`, `n<257`) | 48.02% | 0.0156 | 0.0259 | 0.00573 | Match / 10/10 |
| Native `skip0_2pass_both` | 85.92% | 0.0127 | 0.0156 | 0.00352 | Match / 10/10 |
| Native `MODE=0` (default) | 100.00% | 0.0000 | 0.0000 | ~0 | Match / 10/10 |

## 4. Unexecuted Gates (`NOT_RUN`)

- Five-trial P=10,000 / G=5,000 long-generation acceptance benchmark: `NOT_RUN`
- Four simultaneous 200,000-context resident sessions capacity & speed run: `NOT_RUN`
- Five-trial B=2/B=4 benchmarks for `skip2_moe_hi` and `skip3_both_hi`: `NOT_RUN`
- Multi-document 10k-token greedy output agreement across all 4 EN→KO fixtures for `skip3_both_hi`: `NOT_RUN`

## 5. Reproduction Commands

```bash
source /opt/gemma4-rocm10.2/env.sh

# Build & run full CTest regression suite (default MODE=0, 0-bit exact)
cmake --build build-candidate -j8
flock /tmp/g4-gpu-sprint.lock /opt/gemma4-rocm10.2/run-7900xtx \
  ctest --test-dir build-candidate --output-on-failure

# Run 5-trial P=10,000 real EN->KO benchmark with skip0_2pass_both (>3,500 tok/s)
G4_FP16_PREFILL_FAST_WMMA=1 G4_FAST_WMMA_SKIP_LO=0 \
flock /tmp/g4-gpu-sprint.lock /opt/gemma4-rocm10.2/run-7900xtx \
  build-candidate/g4_engine_bench \
  --model gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5 \
  --diagnostic fast_wmma_p10k
```
