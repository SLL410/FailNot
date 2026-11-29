# Gemma 4 26B-A4B Native HIP/ROCm Engine (Linux)

**Languages**: **English** | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

Native C++20/HIP inference engine for **Gemma 4 26B-A4B** (`Q4_0` GGUF) optimized for **AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** on ROCm 10.2.

- **Zero Drafting / No Speculative Decoding**: All throughput figures are achieved with pure autoregressive decoding (`draft_enabled: false`, `0` MTP tensors).
- **Native Model Contract Preserved**: Full 30 layers (25 local 1024-token sliding-window ring layers + 5 global full-attention layers), all 128 routed experts (`top-8`), original `Q4_0` weights, FP16 KV cache, FP32 residual/norm/RoPE/softmax/accumulation/router arithmetic. No CPU offload, no extra weight quantization, no context truncation.
- **Zero-Overhead GPU Sampling (Non-Greedy Default)**: 100% GPU-side 2-pass top-K / min-P / top-P / temperature sampler (`--decode-graph` capture-safe, `0 B` extra VRAM, `<0.8%` step overhead) enabled by default, with deterministic `--greedy` opt-in.
- **Memory-Optimized Workspace (`-1.0 GiB` VRAM)**: Shared `hipBLASLt` handle, lazy `rocBLAS` initialization, intra-lane prefill phase aliasing, compact FP16 attention scratch, and lazy dual-lane allocation fit 128K single-session context in `16.5 GiB` (`7.5 GiB` free) and 4 concurrent sessions up to `118,528` context each on a single 24 GB GPU.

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

---

## Benchmarks & Test Conditions

### Hardware & Environment
- **GPU**: Standalone AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, `24,560 MiB` VRAM)
- **Toolchain**: Isolated ROCm `10.2.0a20261022` (`source /opt/gemma4-rocm10.2/env.sh`, launcher `/opt/gemma4-rocm10.2/run-7900xtx`)
- **Checkpoint**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`, 266 `Q4_0` + 392 `F32` tensors, `0` MTP tensors)
- **Common Flags**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. Real EN→KO P=10,000 / G=64 Five-Trial Benchmark (`B=1, 2, 4`)
- **Workload**: 4 authentic 10,000-token EN→KO prompts (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`), `--context 16384`, `--warmup 1 --repetitions 5`, `--greedy`, thermal-equilibrium consecutive runs.

#### Default Mode (`skip0`, no env vars)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) | VRAM Used / Free |
|---:|---:|---:|---:|---:|
| B=1 | 4,100.2 (2,438.9 ms) | 4,087.5 (4,084.1–4,090.0 / 2,446.5 ms) | **214.9** | 14,662 / 9,898 MiB |
| B=2 | 4,081.5 (4,900.2 ms) | 4,073.0 (4,066.3–4,083.3 / 4,910.4 ms) | **324.6** | 15,288 / 9,272 MiB |
| B=4 | 4,080.7 (9,802.3 ms) | 4,056.2 (4,050.3–4,063.9 / 9,861.5 ms) | **437.5** | 16,542 / 8,018 MiB |

#### Ultra-Fast Mode (`G4_ULTRA_FAST=1` / `skip3`)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) | VRAM Used / Free |
|---:|---:|---:|---:|---:|
| B=1 | 6,303.8 (1,586.3 ms) | 6,284.1 (6,272.9–6,298.0 / 1,591.3 ms) | **214.4** | 14,662 / 9,898 MiB |
| B=2 | 6,306.1 (3,171.6 ms) | 6,271.2 (6,269.3–6,282.0 / 3,189.2 ms) | **325.3** | 15,288 / 9,272 MiB |
| B=4 | 6,288.7 (6,360.6 ms) | 6,256.4 (6,245.2–6,263.2 / 6,393.4 ms) | **436.7** | 16,542 / 8,018 MiB |

### 2. 128K Long-Context Prefill & Decode (`P=131,072`, `G=64`, `B=1`)
- **Conditions**: `--concurrency 1 --context 131200 --prompt-tokens 131072 --generated-tokens 64 --ignore-eos --warmup 1 --repetitions 1`, synthetic natural-language token fixture.

| Mode | Cold Prefill (tok/s / s) | Warm Prefill (tok/s / s) | Decode at 128K Depth (tok/s) | VRAM Used / Free |
|---|---:|---:|---:|---:|
| **Default (`skip0`)** | **2,442.5** (53.66 s) | **2,413.2** (54.31 s) | **131.5** | 16,906 / 7,654 MiB |
| **Ultra-Fast (`G4_ULTRA_FAST=1`)** | **3,015.9** (43.46 s) | **3,000.0** (43.69 s) | **132.2** | 16,906 / 7,654 MiB |

### 3. 20K Long-Generation Decode (`Default skip0`)
- **Conditions**: `--ignore-eos --warmup 0 --repetitions 1`, `P=1,024`, synthetic natural-language token fixture.

| Configuration | Total Generated | Prefill (tok/s / s) | Aggregate Decode (tok/s / total time) | VRAM Used / Free |
|---|---:|---:|---:|---:|
| `B=1`, `G=20,000`, `--context 24576` | 20,000 tok | 4,534.5 (0.23 s) | **213.5 tok/s** (93.70 s) | 14,830 / 9,730 MiB |
| `B=4`, `G=5,000 × 4`, `--context 8192` | 20,000 tok | 4,523.9 (0.91 s) | **473.4 tok/s** (42.25 s) | 15,918 / 8,642 MiB |

### 4. Non-Greedy Default vs Greedy Decode Overhead (`B=1`, `P=1,024`, `G=128`)
- **Conditions**: `--context 4096 --ignore-eos --warmup 1 --repetitions 5`, `--decode-graph`, Default `skip0`.

| Sampling Mode | Warm Decode Median (tok/s) | VRAM Used (`hipMemGetInfo`) | Extra VRAM |
|---|---:|---:|---:|
| **Default Non-Greedy** (`temp=0.3, top_k=64, top_p=0.95, min_p=0.05`) | **226.9** | 14,422 MiB | **0 MiB** |
| **Greedy (`--greedy`)** | **228.6** | 14,422 MiB | — |

### 5. VRAM Footprint & Context Capacity (`24,560 MiB` RX 7900 XTX)
- Measured via `hipMemGetInfo` endpoint samples (`device_used_max_endpoint_sample_bytes`). Native sliding-window ring cache stores only 1,024 tokens/session on all 25 local layers and full context on the 5 global layers.

| Configuration | VRAM Used | VRAM Free | Reduction vs Pre-Optimization |
|---|---:|---:|---:|
| `B=1`, `C=16,384` | **14,662 MiB** | 9,898 MiB | -1,024 MiB |
| `B=2`, `C=16,384` | **15,288 MiB** | 9,272 MiB | -1,034 MiB |
| `B=4`, `C=16,384` | **16,542 MiB** | 8,018 MiB | -1,050 MiB |
| `B=1`, `C=131,200` (128K) | **16,906 MiB** | 7,654 MiB | — |
| `B=4`, `C=65,536` | **20,410 MiB** | 4,150 MiB | -1,022 MiB |
| `B=4`, `C=118,528` (max single-GPU fit) | **24,350 MiB** | 210 MiB | +7,680 ctx/sess |

### 6. TTFT Scaling Curve (`B=1`, `G=1`, `--context 12000`, 5-Trial Median)

| Prompt Length | Default (`skip0`) Cold / Warm | Ultra-Fast (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 7. 5,000-Token EN→KO Precision & Speed vs `llama.cpp` (`B=1`, `--greedy`, Same 5,000 Token IDs)
- **Prompt**: First 5,000 `chat_user` tokens of `01_tls_networking.txt` (`--context 8192`).
- **Precision Reference**: Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`, verified 0-bit exact against independent FP16-KV oracle on 2/8-token fixtures).

| Engine / Mode | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 Decode (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65-tok Greedy Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | Match | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | Match | 10/10 | 65/65 |
| **Native Default (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **Match** | **10/10** | **65/65** |
| **Native Ultra-Fast (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **Match** | **10/10** | **65/65** |

### Test Suite Verification
- `ctest --test-dir build --output-on-failure`: **25/25 PASS** (`#3 memory` skipped without checkpoint arg; `local_memory`, `blas_local_attention`, `blas_attention`, `fast_misc` GPU sampling tests, `local_fp16_cache`, and `blas` all PASS).

---

## Build & Run

### Build
```bash
source /opt/gemma4-rocm10.2/env.sh
./tools/build.sh

# Run full test suite
/opt/gemma4-rocm10.2/run-7900xtx ctest --test-dir build --output-on-failure
```

### Inference (`g4_infer`)
```bash
# Default mode (skip0 + non-greedy GPU sampling: temp=0.3, top_k=64, top_p=0.95, min_p=0.05)
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model /path/to/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'

# Custom non-greedy sampling parameters:
#   --temp 0.6 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 123
# Deterministic greedy mode:
#   --greedy   (or --temp 0)
# Ultra-Fast prefill mode (skip3): prefix with G4_ULTRA_FAST=1
# 0-Bit-Exact prefill mode (MODE=0): prefix with G4_FP16_PREFILL_FAST_WMMA=0
```

### Benchmark (`g4_engine_bench`)
```bash
/opt/gemma4-rocm10.2/run-7900xtx build/g4_engine_bench \
  --model /path/to/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5 \
  --greedy --diagnostic bench_p10k
```

> **Windows Users**: See the [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) branch for native Windows x64 HIP support and the portable ZIP packager.
