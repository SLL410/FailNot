# Gemma 4 26B-A4B Native ROCm 10.2 Engine — Release Handoff (2026-11-29)

This folder summarizes the verified precision repairs, TTFT/prefill & decode optimizations, and external comparisons (`llama.cpp`, `vLLM`) on standalone AMD Radeon RX 7900 XTX (`gfx1100`, ROCm 10.2).

## 1. Environment & Invariants

- **Hardware**: AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, 24 GB VRAM)
- **Toolchain**: Isolated ROCm 10.2 (`source /opt/gemma4-rocm10.2/env.sh`, launcher `/opt/gemma4-rocm10.2/run-7900xtx`)
- **Checkpoint**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`
  - SHA-256: `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`
  - Composition: 266 `Q4_0` + 392 `F32` tensors (`0` MTP tensors)
- **Preserved Contract**:
  - Text-only input, **no drafting / speculative decoding** (`draft_enabled: false`)
  - Native 30 layers (25 local 1024-token sliding-window ring layers + 5 global full-attention layers)
  - All 128 routed experts (top-8), original `Q4_0` quantization, FP16 KV storage, FP32 residual/norm/RoPE/softmax/accumulation/router arithmetic
  - No CPU offload, no context truncation, no extra weight quantization

## 2. Prefill Execution Modes

| Mode | Environment Variables | Description |
|---|---|---|
| **Default (`skip0`)** | *(none required)* | Full 2-pass (`hi + lo/256`) Dense + MoE + FP16 WMMA Global & Local Attention (`hipBLASLt` `1982`/`1969` with FP32 online softmax & accumulation). |
| **Ultra-Fast (`skip3`)** | `G4_ULTRA_FAST=1` (or `G4_FAST_WMMA_SKIP_LO=3`) | 1-pass `hi` Dense + MoE (`BN=64` 8 KB LDS) + FP16 WMMA Global & Local Attention. |
| **0-Bit-Exact Oracle (`MODE=0`)** | `G4_FP16_PREFILL_FAST_WMMA=0` | Exact FP32 ordered Dense/MoE + exact FP32 attention matching independent PyTorch FP16-KV oracle bit-for-bit (`local_fp16_cache` regression gate). |

## 3. Key Engineering Changes

### A. FP16-KV 0-Bit-Exact Prefill Foundation (`G4_FP16_PREFILL_FAST_WMMA=0`)
- **Global Tiled Attention** (`src/blas_attention.hip`): Single-tile 1-pass and multi-tile 2-pass bounded-workspace normalized FP32 `P * V` (`__fdiv_rn` before PV GEMM).
- **Local Tiled Attention** (`src/blas_local_attention.hip`): Fixed `wave_reduce_fast` `wtmp[9]` broadcast slot race (40/40 repeat pass).
- **Ordered Q4_0 FP32 Dense & Grouped MoE** (`src/dequant.hip`, `src/blas.cpp`, `src/reference_fp16.{hpp,hip}`, `src/ggml_prefill.hip`, `src/model.cpp`): XOR-swizzled `bk32` + `hipBLASLt` FP32 `idx=2073` (`tokens > 512`), VOPD transposed-LDS grouped experts (68 VGPRs, 0 spills), fused `reference_fp16::scale_mul_rows`, and contracted-free `correct_reduce_down`.
- **Verification**: `0 / 225,280` (2-tok) and `0 / 901,120` (8-tok) stored FP16 KV bit diffs on both `wmma` and `ggml` 3-pass; `ctest --test-dir build-candidate`: **25/25 PASS** (`#3 memory` skipped without model argument; `#5 local_memory`, `#8 blas_local_attention`, `#10 blas_attention`, `#24 local_fp16_cache`, `#25 blas` all PASS).

### B. TTFT & Fast WMMA Prefill Optimizations (Default `skip0` & Ultra-Fast `skip3`)
- **FP16 WMMA Global Attention** (`src/blas_attention.hip`): 1-pass FlashAttention online-softmax + `hipBLASLt` F16×F16→F32 (`idx=1982` QK, `idx=1969` PV, 0 workspace) with in-place FP16 `P` write (`ldb = 2 * ld`), init-time algo caching and `beta=0`/`beta=1` warmup (`Cold ≈ Warm`).
- **FP16 WMMA Local Attention** (`include/g4/blas_local_attention.hpp`, `src/blas_local_attention.hip`): Direct `__half` KV ring gather (no FP32 expansion/transpose), in-place FP16 `P` saturated `softmax_local_half_sat1536`, and `hipBLASLt` `batch=8` `1982`/`1969` (1.88× faster at `N=512`, `629.6 µs → 334.6 µs`; covers all `N=1..512` to eliminate cold Tensile FP32 stalls).
- **MoE `BN=64`, Short-Prompt Fragments & Fused GELU→FP16 Split** (`include/g4/prefill_wmma.hpp`, `src/prefill_wmma.hip`, `src/model.cpp`): Doubles Q4_0 weight reuse across 4 token panels (`routed_fragments_gemm_bn64` for `skip0`, `routed_fragments_gemm_hi` `BN=64` for `skip3`), fuses `gelu_expert` into `split_routed_fragments_gelu` (removing 22 MiB FP32 round-trip per layer), and lowers grouped fragment dispatch to `n >= 16` (cutting `P=128` TTFT by 41–53%).
- **Single-Call `N=1024` hipBLASLt & Layer-29 `N=1` Shortcut** (`include/g4/blas.hpp`, `src/blas.cpp`, `src/model.cpp`): Single-shot `N=1024` Dense GEMMs (`K_SLICE=8192`) with init-time `N=128/512/1024` prebuilding and warmup; last-row `q4_matvec` on layer 29.

### C. Batched Decode Optimization & Test Suite Hygiene
- **Decode** (`src/decode_gqa.hip`, `src/fast_linear.hip`, `src/fast_attention.hip`, `src/decode_wmma.hip`, `src/model.cpp`): `gqa_wave_partial<8>` (`splits=96`), `merge_local256_fast`, `gate_up_quad` dedup, `Row22Weights` / `load_row22_burst<4>`, `down_router_top8`, `G4_FUSED_QKV_GLOBAL=1`, `G4_PARALLEL_DENSE` (`B>=4`).
- **Authentic EN→KO Benchmark Harness**: `tools/engine_bench.cpp`, `tools/summarize_bench.py`, and 4 authentic 10,000-token fixtures in `tools/fixtures/translation_en_ko_p10k/`.

## 4. Verified Benchmark & Accuracy Results

### A. Real EN→KO P=10,000 Five-Trial Benchmark (`B=1, 2, 4`, `G=64`)
Configuration: `--prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --kv-format f16 --backend packed4 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32 --context 16384 --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5`.

#### Default Mode (`skip0`, Full 2-Pass Dense + MoE, zero env vars)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) |
|---|---:|---:|---:|
| B=1 | 4,176.8 (2,394.2 ms) | 4,168.7 (4,161.3–4,173.7 / 2,398.8 ms) | 216.9 |
| B=2 | 4,166.2 (4,800.5 ms) | 4,147.7 (4,140.3–4,160.1 / 4,822.0 ms) | 320.8 |
| B=4 | 4,141.7 (9,657.8 ms) | 4,116.7 (4,108.0–4,134.7 / 9,716.6 ms) | 440.3 |

#### Ultra-Fast Mode (`G4_ULTRA_FAST=1` / `skip3`, 1-Pass `hi` Dense + MoE)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) |
|---|---:|---:|---:|
| B=1 | 6,352.3 (1,574.2 ms) | 6,342.6 (6,338.9–6,355.0 / 1,576.6 ms) | 216.2 |
| B=2 | 6,359.3 (3,145.0 ms) | 6,345.0 (6,332.7–6,351.1 / 3,152.1 ms) | 320.1 |
| B=4 | 6,343.5 (6,305.7 ms) | 6,319.7 (6,315.8–6,335.4 / 6,329.4 ms) | 439.8 |

### B. TTFT Scaling Curve (`B=1`, `G=1`, Cold + Warm Median-of-5)
| Prompt Tokens | Default (`skip0`) Cold / Warm | Ultra-Fast (`skip3`) Cold / Warm |
|---:|---:|---:|
| 128 | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### C. 5,000-Token Authentic EN→KO Comparison vs `llama.cpp` and `vLLM` (B=1, F16 KV, Same 5,000 Token IDs)
Reference: Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`, 0-bit exact to independent PyTorch FP16-KV oracle on 2/8-tok).

| Engine / Mode | 5k Prefill Cold (tok/s) | 5k Prefill Warm (tok/s) | B=1 Decode (tok/s) | 5k Softcap `max_abs` | 5k Softcap `RMSE` | Top-1 | Top-10 | 65-tok Greedy Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`054a1ba`, FA=on, `n_batch=1024`) | 3,939.4 | 4,543.8 | 83.4 | 3.289 | 0.930 | Match | 9/10 | 65/65 |
| `vLLM 0.34` + Triton (`FP16`, `TRITON_ATTN`, eager)* | — | 1,396.5 | 12.2 | 1.651 | 0.287 | Match | 9/10 | 28/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 | 1,953.8 | 222.7 | 0.000 | 0.000 | Match | 10/10 | 65/65 |
| **Native Default (`skip0`)** | **4,352.3** | **4,349.8** | **222.7** | **0.702** | **0.139** | **Match** | **10/10** | **65/65** |
| **Native Ultra-Fast (`skip3`, `G4_ULTRA_FAST=1`)** | **6,907.0** | **6,888.6** | **223.1** | **1.795** | **0.332** | **Match** | **10/10** | **65/65** |

\* Note: `vLLM 0.34` ran with `VLLM_GGUF_USE_CUDA=0` (Triton fallback) and `enforce_eager=True` because its compiled `ggml_moe_a8_vec` kernel failed with `hipErrorIllegalAddress` on ROCm 10.2, and its GGUF loader skipped `rope_freqs.weight`.

## 5. Unexecuted Gates (`NOT_RUN`)

- Five-trial P=10,000 / G=5,000 long-generation acceptance benchmark: `NOT_RUN`
- Four simultaneous 200,000-context resident sessions capacity & speed run: `NOT_RUN`
- Multi-document 10k-token greedy output agreement across all 4 EN→KO fixtures for `skip3`: `NOT_RUN`

## 6. Reproduction Commands

```bash
source /opt/gemma4-rocm10.2/env.sh

# Build & run full CTest regression suite (25/25 PASS)
cmake --build build-candidate -j8
flock /tmp/g4-gpu-sprint.lock /opt/gemma4-rocm10.2/run-7900xtx \
  ctest --test-dir build-candidate --output-on-failure

# Run 5-trial P=10,000 real EN->KO benchmark — Default mode (skip0, ~4,170 tok/s)
flock /tmp/g4-gpu-sprint.lock /opt/gemma4-rocm10.2/run-7900xtx \
  build-candidate/g4_engine_bench \
  --model gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5 \
  --diagnostic default_p10k

# Ultra-Fast mode (skip3, ~6,350 tok/s): prefix with G4_ULTRA_FAST=1
# 0-Bit-Exact oracle mode (MODE=0): prefix with G4_FP16_PREFILL_FAST_WMMA=0
```
