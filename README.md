# Gemma 4 26B-A4B Native HIP/ROCm Engine (Linux)

**Languages**: **English** | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

Native C++20/HIP inference engine for **Gemma 4 26B-A4B** (`Q4_0` GGUF) optimized for **AMD RDNA3 (`gfx1100`, wave32)** GPUs with standard ROCm/HIP (`rocBLAS` + `hipBLASLt`).

- **Zero Drafting / No Speculative Decoding**: All throughput figures are achieved with pure autoregressive decoding (`draft_enabled: false`, `0` MTP tensors).
- **Native Model Contract Preserved**: Full 30 layers (25 local 1024-token sliding-window ring layers + 5 global full-attention layers), all 128 routed experts (`top-8`), original `Q4_0` weights, FP16 KV cache by default (plus optional independent K/V KV-cache quantization: `f16`, `q8_0`, `q4_0`), FP32 residual/norm/RoPE/softmax/accumulation/router arithmetic. No CPU offload, no extra weight quantization, no context truncation.
- **Portable Build & Broad Gemma 4 Checkpoint Support**: Auto-detects standard `ROCM_PATH` / `/opt/rocm` toolchains with no fixed ROCm version or hardcoded checkpoint name; supports any compatible Gemma 4 26B-A4B `Q4_0` GGUF and standard Gemma 4 turn/channel chat templates.
- **Zero-Overhead GPU Sampling (Non-Greedy Default)**: 100% GPU-side 2-pass top-K / min-P / top-P / temperature sampler (`--decode-graph` capture-safe, `0 B` extra VRAM, `0.4%` step overhead) enabled by default, with deterministic `--greedy` opt-in.
- **Device Paged Global KV Cache & Independent K/V Quantization (Up to 256K Context)**: Optional shared 64-token paged global KV pool (`--paged-kv`, `--kv-pool-tokens <N|auto>`) dynamically shares global KV capacity across concurrent sessions with instant reclamation on `reset()`, alongside independent `--kv-k-format` / `--kv-v-format` (`f16`, `q8_0`, `q4_0`). On a single 24 GB GPU, 4 sessions can flexibly share a **256K–474K FP16** (`524.0–524.6 tok/s`) or **512K Q8_0** (`505.0 tok/s`) pool, or run up to `B=4 × 256K` (`q8_0/q4_0` or `q4_0/q4_0`).

---

## Execution & Sampling Modes

### Prefill Modes
| Mode | Environment Variables | Description |
|---|---|---|
| **Default (`skip0`)** | *(none)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`, fused GELU→FP16 split) + FP16 WMMA Global & Local Attention (`hipBLASLt` `1982`/`1969`, FP32 softmax & accumulation). |
| **Ultra-Fast (`skip3`)** | `G4_ULTRA_FAST=1` *(or `G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`, 8 KB LDS) + FP16 WMMA Global & Local Attention. |
| **0-Bit-Exact (`MODE=0`)** | `G4_FP16_PREFILL_FAST_WMMA=0` | Exact FP32 ordered Dense/MoE + exact FP32 attention matching the independent FP16-KV oracle bit-for-bit (`local_fp16_cache` regression gate). |

### Decoding / Sampling Modes (`g4_infer` & `g4_engine_bench`)
| Mode | CLI Flags | Description |
|---|---|---|
| **Default (Non-Greedy)** | *(default: `--temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 42`)* | GPU-side top-K / min-P / top-P / temperature sampler with SplitMix64 RNG indexed by `(seed, session, position)`. Recommended for translation and natural text generation. |
| **Greedy (Opt-In)** | `--greedy` *(or `--temp 0`)* | Deterministic exact argmax decoding on softcapped logits (`30.0 * tanh(x / 30.0)`). Recommended for exact regression checks and deterministic benchmarking. |

### Independent K/V KV-Cache Quantization, Paged Global KV Pool & Single-Card (24 GB) Presets
- **KV Format Flags**: `--kv-format <f16|q8_0|q4_0|f32>` sets both K and V (default: `f16`); `--kv-k-format <fmt>` and `--kv-v-format <fmt>` override Key and Value independently (e.g., `--kv-k-format f16 --kv-v-format q8_0`).
- **Device Paged Global KV Pool**: `--paged-kv` and `--kv-pool-tokens <N|auto>` allocate a shared 64-token physical page pool across all 5 global layers (local 1,024-token sliding-window layers stay per-session rings). Short sessions consume only the pages they need, leaving remaining capacity immediately available to long-context sessions and reclaiming pages on `reset()`.
- **Context Range**: Up to `262,144` (256K) tokens per session. Keep at least `3–4 GiB` free VRAM if sharing the GPU with a desktop compositor/browser.

| Batch | Context / Session | Recommended KV (`K / V` & Pool) | Measured VRAM Used / Free | Notes |
|---:|---:|---|---:|---|
| **B=1** | Up to **256K** (`262,144`) | **`f16 / f16`** *(default)* | `19,462 / 5,098 MiB` | Full FP16 precision + fastest native decode (`227.8 tok/s`). |
| **B=2** | Up to **256K** (`262,144`) | **`q8_0 / q8_0`** *(desktop safe)* / **`f16 / q8_0`** *(max quality)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0` preserves `65/65` greedy match on 10k EN→KO; `q8_0/q8_0` keeps `4.7 GiB` free. |
| **B=4** | Mixed up to **256K** *(shared pool)* | **`f16 / f16` + `--paged-kv --kv-pool-tokens 262144`** *(desktop)* / **`auto`** *(474K)* | `20,384 / 4,176 MiB` / `24,398 / 162 MiB` | Lossless FP16 dynamically shared across 4 sessions (`524.0` / `524.6 tok/s`, e.g. `200K + 3×16K`). |
| **B=4** | Mixed up to **256K** *(shared pool)* | **`q8_0 / q8_0` + `--paged-kv --kv-pool-tokens 524288`** *(desktop safe)* | `20,134 / 4,426 MiB` | 512K shared Q8_0 pool across 4 sessions (`505.0 tok/s`, e.g. `256K + 128K + 64K + 64K`). |
| **B=4** | Full **200K** (`4 × 200K`) | **`q8_0 / q4_0`** *(desktop safe)* / **`q8_0 / q8_0`** *(dedicated GPU)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | All 4 sessions simultaneously at 200K; `q8_0/q8_0` hits `508.5 tok/s`. |
| **B=4** | Full **256K** (`4 × 256K`) | **`q4_0 / q4_0`** *(desktop safe)* / **`q8_0 / q4_0`** *(dedicated GPU)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | `1,048,576` total context tokens on a single 24 GB GPU (`491.1` / `475.8 tok/s`). |

---

## Benchmarks & Test Conditions

### Hardware & Environment
- **GPU**: Standalone AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, `24,560 MiB` VRAM)
- **Toolchain**: Isolated ROCm `10.2.0a20261022` (`source /opt/gemma4-rocm10.2/env.sh`, launcher `/opt/gemma4-rocm10.2/run-7900xtx`)
- **Checkpoint**: Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (SHA-256 `a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891`, 266 `Q4_0` + 392 `F32` tensors, `0` MTP tensors)
- **Common Flags**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. Real EN→KO P=10,000 / G=64 Five-Trial Benchmark (`B=1, 2, 4`)
- **Workload**: 4 authentic 10,000-token EN→KO prompts (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`), `--context 16384`, `--warmup 1 --repetitions 5`, `--greedy`, thermal-equilibrium consecutive runs.

#### Default Mode (`skip0`, no env vars)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) | VRAM Used / Free |
|---:|---:|---:|---:|---:|
| B=1 | 4,151.0 (2,409.0 ms) | 4,131.7 (4,130.2–4,137.1 / 2,420.3 ms) | **214.4** | 14,662 / 9,898 MiB |
| B=2 | 4,135.2 (4,836.5 ms) | 4,111.2 (4,104.6–4,127.4 / 4,864.8 ms) | **324.9** | 15,288 / 9,272 MiB |
| B=4 | 4,114.0 (9,723.0 ms) | 4,084.7 (4,073.8–4,100.1 / 9,792.7 ms) | **434.9** | 16,542 / 8,018 MiB |

#### Ultra-Fast Mode (`G4_ULTRA_FAST=1` / `skip3`)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) | VRAM Used / Free |
|---:|---:|---:|---:|---:|
| B=1 | 6,332.4 (1,579.2 ms) | 6,298.0 (6,291.6–6,313.3 / 1,587.8 ms) | **214.8** | 14,662 / 9,898 MiB |
| B=2 | 6,329.7 (3,159.7 ms) | 6,298.6 (6,289.2–6,313.2 / 3,175.3 ms) | **325.1** | 15,288 / 9,272 MiB |
| B=4 | 6,315.5 (6,333.6 ms) | 6,280.5 (6,268.4–6,294.3 / 6,368.9 ms) | **435.1** | 16,542 / 8,018 MiB |

### 2. 128K Long-Context Prefill & Decode (`P=131,072`, `G=64`, `B=1`)
- **Conditions**: `--concurrency 1 --context 131200 --prompt-tokens 131072 --generated-tokens 64 --ignore-eos --warmup 1 --repetitions 1 --greedy`, synthetic natural-language token fixture.

| Mode | Cold Prefill (tok/s / s) | Warm Prefill (tok/s / s) | Decode at 128K Depth (tok/s) | VRAM Used / Free |
|---|---:|---:|---:|---:|
| **Default (`skip0`)** | **2,400.6** (54.60 s) | **2,389.4** (54.86 s) | **130.0** | 16,906 / 7,654 MiB |
| **Ultra-Fast (`G4_ULTRA_FAST=1`)** | **2,997.0** (43.73 s) | **2,987.9** (43.87 s) | **130.4** | 16,906 / 7,654 MiB |

### 3. 20K Long-Generation Decode (`Default skip0`)
- **Conditions**: `--ignore-eos --warmup 0 --repetitions 1 --greedy`, `P=1,024`, synthetic natural-language token fixture.

| Configuration | Total Generated | Prefill (tok/s / s) | Aggregate Decode (tok/s / total time) | VRAM Used / Free |
|---|---:|---:|---:|---:|
| `B=1`, `G=20,000`, `--context 24576` | 20,000 tok | 4,502.0 (0.23 s) | **211.5 tok/s** (94.54 s) | 14,830 / 9,730 MiB |
| `B=4`, `G=5,000 × 4`, `--context 8192` | 20,000 tok | 4,526.1 (0.90 s) | **503.4 tok/s** (39.73 s) | 15,918 / 8,642 MiB |

### 4. Non-Greedy Default vs Greedy Decode Overhead (`B=1`, `P=1,024`, `G=128`)
- **Conditions**: `--context 4096 --ignore-eos --warmup 1 --repetitions 5`, `--decode-graph`, Default `skip0`.

| Sampling Mode | Warm Decode Median (tok/s) | VRAM Used (`hipMemGetInfo`) | Extra VRAM |
|---|---:|---:|---:|
| **Default Non-Greedy** (`temp=0.3, top_k=64, top_p=0.95, min_p=0.05`) | **223.0** | 14,422 MiB | **0 MiB** |
| **Greedy (`--greedy`)** | **223.9** | 14,422 MiB | — |

### 5. VRAM Footprint & Context Capacity (`24,560 MiB` RX 7900 XTX)
- Measured via `hipMemGetInfo` endpoint samples (`device_used_max_endpoint_sample_bytes`). Native sliding-window ring cache stores only 1,024 tokens/session on all 25 local layers and full context on the 5 global layers.

| Configuration | VRAM Used | VRAM Free | Reduction vs Pre-Optimization |
|---|---:|---:|---:|
| `B=1`, `C=16,384` | **14,662 MiB** | 9,898 MiB | -1,024 MiB |
| `B=2`, `C=16,384` | **15,288 MiB** | 9,272 MiB | -1,034 MiB |
| `B=4`, `C=16,384` | **16,542 MiB** | 8,018 MiB | -1,050 MiB |
| `B=1`, `C=131,200` (128K) | **16,906 MiB** | 7,654 MiB | — |
| `B=4`, `C=65,536` | **20,384 MiB** | 4,176 MiB | -1,048 MiB |
| `B=4`, `C=118,528` (max single-GPU fit) | **24,384 MiB** | 176 MiB | +7,680 ctx/sess |

### 6. TTFT Scaling Curve (`B=1`, `G=1`, `--context 12000`, 5-Trial Median)

| Prompt Length | Default (`skip0`) Cold / Warm | Ultra-Fast (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 63.5 ms / **56.1 ms** (2,280 tok/s) | 45.8 ms / **38.1 ms** (3,358 tok/s) |
| 512 tok | 130.4 ms / **126.0 ms** (4,065 tok/s) | 84.6 ms / **79.7 ms** (6,426 tok/s) |
| 1,024 tok | 223.7 ms / **223.7 ms** (4,578 tok/s) | 139.0 ms / **136.9 ms** (7,479 tok/s) |
| 5,000 tok | 1,162.8 ms / **1,165.7 ms** (4,289 tok/s) | 727.9 ms / **732.4 ms** (6,827 tok/s) |
| 10,000 tok | 2,361.2 ms / **2,373.0 ms** (4,214 tok/s) | 1,516.8 ms / **1,525.5 ms** (6,555 tok/s) |

### 7. 10,000-Token EN→KO Mode Comparison (`B=1`, `--greedy`, `01_tls_networking.txt`)
- **Conditions**: `--context 16384 --chat-user --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 1 --greedy`.
- **Precision Reference**: Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`, exact 2-half FP16-KV path).

| Mode | 10k Cold (tok/s / ms) | 10k Warm (tok/s / ms) | B=1 Decode (tok/s) | 65-tok Greedy Match vs `MODE=0` |
|---|---:|---:|---:|---:|
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,884.9 (5,305 ms) | 1,882.3 (5,313 ms) | 213.3 | Reference (65/65) |
| **Native Default (`skip0`)** | **4,153.4 (2,408 ms)** | **4,146.7 (2,412 ms)** | **215.2** | **65/65 (Exact)** |
| **Native Ultra-Fast (`G4_ULTRA_FAST=1`)** | **6,424.5 (1,557 ms)** | **6,399.7 (1,563 ms)** | **216.7** | **54/65** |

### 8. Independent K/V KV-Cache Quantization Benchmarks (`Default skip0`, `--greedy`)
- **10k EN→KO Precision & Speed (`B=1`, `P=10,000`, `G=64`, `C=16,384`, `01_tls_networking.txt`)**:

| KV Format (`K / V`) | Warm Prefill (tok/s) | Warm Decode (tok/s) | VRAM Used / Free | 65-tok Greedy Match vs `f16/f16` |
|---|---:|---:|---:|---:|
| **`f16 / f16`** *(default)* | 4,144.4 | **216.9** | 14,662 / 9,898 MiB | Reference (65/65) |
| **`f16 / q8_0`** | 4,131.8 | **175.3** | 14,512 / 10,048 MiB | **65/65 (Exact)** |
| **`q8_0 / q8_0`** | 4,150.2 | **174.8** | 14,366 / 10,194 MiB | 54/65 |
| **`q8_0 / q4_0`** | 4,136.6 | **169.8** | 14,288 / 10,272 MiB | 53/65 |
| **`q4_0 / q4_0`** | 4,138.5 | **170.9** | 14,212 / 10,348 MiB | 53/65 |

- **Single-Card 24 GB High-Context Capacity & 128K Depth (`--ignore-eos`, `--warmup 1 --repetitions 1`, `--greedy`)**:

| Configuration | Prompt / Gen | Warm Prefill (tok/s) | Warm Decode (tok/s) | VRAM Used / Free |
|---|---|---:|---:|---:|
| `B=1`, `C=262,144` (256K), `f16 / f16` | `P=1,024 / G=64` | 4,648.8 | **227.8** | **19,462 / 5,098 MiB** |
| `B=2`, `C=262,144` (256K), `f16 / q8_0` | `P=1,024 / G=64` | 4,634.2 | **313.1** | **22,342 / 2,218 MiB** |
| `B=2`, `C=262,144` (256K), `q8_0 / q8_0` | `P=1,024 / G=64` | 4,631.4 | **331.7** | **19,802 / 4,758 MiB** |
| `B=4`, `C=200,000` (200K), `q8_0 / q8_0` | `P=1,024 / G=64` | 4,626.2 | **508.5** | **22,994 / 1,566 MiB** |
| `B=4`, `C=200,000` (200K), `q8_0 / q4_0` | `P=1,024 / G=64` | 4,622.9 | **476.4** | **20,892 / 3,668 MiB** |
| `B=4`, `C=262,144` (256K), `q8_0 / q4_0` | `P=1,024 / G=64` | 4,625.6 | **475.8** | **22,864 / 1,696 MiB** |
| `B=4`, `C=262,144` (256K), `q4_0 / q4_0` | `P=1,024 / G=64` | 4,613.9 | **491.1** | **20,154 / 4,406 MiB** |
| `B=1`, `C=131,200` (128K), `f16 / q8_0` | `P=131,072 / G=64` | 2,408.2 | **82.1** | **16,228 / 8,332 MiB** |
| `B=1`, `C=131,200` (128K), `q8_0 / q8_0` | `P=131,072 / G=64` | 2,402.2 | **79.9** | **15,558 / 9,002 MiB** |

- **Device Paged Global KV Cache (`--paged-kv`, 64-token pages, `--decode-graph`, `--greedy`)**:

| Configuration | Shared Pool (Pages) | Warm Prefill (tok/s) | Warm Decode (tok/s) | VRAM Used / Free | Parity |
|---|---|---:|---:|---:|---|
| `B=1`, `C=16,384`, `f16/f16`, `P=10,000` (contiguous) | — | 4,179.3 | **217.4** | 14,662 / 9,898 MiB | Reference (`65/65`) |
| `B=1`, `C=16,384`, `f16/f16`, `P=10,000` (`--paged-kv`) | 16,384 tok (256p) | 4,171.9 | **211.8** | 14,664 / 9,896 MiB | **65/65 (Exact)** |
| `B=4`, `C=262,144`, `f16/f16`, `--kv-pool-tokens 262144` | 262,144 tok (4,096p) | 4,661.6 | **524.0** | **20,384 / 4,176 MiB** | `P=1,024 / G=64` |
| `B=4`, `C=262,144`, `f16/f16`, `--kv-pool-tokens auto` | 474,816 tok (7,419p) | 4,650.2 | **524.6** | **24,398 / 162 MiB** | `P=1,024 / G=64` |
| `B=4`, `C=262,144`, `q8_0/q8_0`, `--kv-pool-tokens 524288` | 524,288 tok (8,192p) | 4,631.4 | **505.0** | **20,134 / 4,426 MiB** | `P=1,024 / G=64` |

### Test Suite Verification
- `ctest --test-dir build --output-on-failure`: **28/28 PASS** (`#3 memory` skipped without checkpoint arg; `#17 kv_quant`, `#18 paged_kv` scrambled multi-session page tables + HIP-Graph + WMMA prefill, `#19 local_paged_kv_model` asymmetric `1500+150+150+100` sharing in a `2048`-token pool + instant `reset()` reclamation + exact greedy parity, `local_gguf`, `local_tokenizer`, `local_fp16_cache`, and all kernel/model contract suites PASS).

---

## Build & Run

### Requirements
- **GPU**: AMD RDNA3 `gfx1100` (wave32)
- **Toolchain**: Any Linux ROCm/HIP SDK with `clang++` (or `hipcc`), `ld.lld`, `rocBLAS`, `hipBLASLt`, CMake >= 3.25, Ninja, Python 3

### Build
```bash
# Auto-detects ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm (defaults to HIP_ARCH=gfx1100)
./tools/build.sh

# Optional: pass a GGUF checkpoint to enable local model integration tests in ctest
G4_MODEL=/path/to/model.gguf ./tools/build.sh

# Run full test suite
ctest --test-dir build --output-on-failure
```

### Inference (`g4_infer`)
```bash
# Default mode (skip0 + non-greedy GPU sampling: temp=0.3, top_k=64, top_p=0.95, min_p=0.05)
./build/g4_infer \
  --model /path/to/model.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'

# Shared paged global KV pool across 4 sessions (flexibly share 256K FP16 or auto-size to free VRAM):
#   --sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144   (or --kv-pool-tokens auto)
# Independent K/V KV-cache quantization (default: --kv-format f16):
#   --kv-k-format f16 --kv-v-format q8_0    (lossless 10k match, B=2 256K)
#   --kv-k-format q8_0 --kv-v-format q8_0   (B=2 256K desktop-safe / B=4 512K shared pool)
#   --kv-k-format q8_0 --kv-v-format q4_0   (B=4 200K desktop-safe / B=4 256K dedicated)
#   --kv-k-format q4_0 --kv-v-format q4_0   (B=4 256K desktop-safe)
# Custom non-greedy sampling parameters:
#   --temp 0.6 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 123
# Deterministic greedy mode:
#   --greedy   (or --temp 0)
# Ultra-Fast prefill mode (skip3): prefix with G4_ULTRA_FAST=1
# 0-Bit-Exact prefill mode (MODE=0): prefix with G4_FP16_PREFILL_FAST_WMMA=0
```

### Benchmark (`g4_engine_bench`)
```bash
./build/g4_engine_bench \
  --model /path/to/model.gguf \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5 \
  --greedy --diagnostic bench_p10k
```

> **Windows Users**: See the [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) branch for native Windows x64 HIP support and the portable ZIP packager.
