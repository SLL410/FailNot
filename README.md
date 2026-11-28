# Gemma 4 26B-A4B Native HIP/ROCm Engine (Linux)

**Languages**: **English** | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

Native C++20/HIP inference engine for **Gemma 4 26B-A4B** (`Q4_0` GGUF) optimized for **AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** on ROCm 10.2.

- **Zero Drafting / No Speculative Decoding**: All throughput figures are achieved with standard greedy autoregressive decoding (`draft_enabled: false`, `0` MTP tensors).
- **Native Model Contract Preserved**: Full 30 layers (25 local 1024-token sliding-window ring layers + 5 global full-attention layers), all 128 routed experts (`top-8`), original `Q4_0` weights, FP16 KV cache, FP32 residual/norm/RoPE/softmax/accumulation/router arithmetic. No CPU offload, no extra weight quantization, no context truncation.
- **Minimal Runtime Surface**: Native read-only `mmap` GGUF loader, native C++ tokenizer and scheduler, custom RDNA3 HIP/WMMA kernels, and `rocBLAS` / `hipBLASLt`.

---

## Prefill Execution Modes

| Mode | Environment Variables | Description |
|---|---|---|
| **Default (`skip0`)** | *(none)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`, fused GELU→FP16 split) + FP16 WMMA Global & Local Attention (`hipBLASLt` `1982`/`1969`, FP32 softmax & accumulation). |
| **Ultra-Fast (`skip3`)** | `G4_ULTRA_FAST=1` *(or `G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`, 8 KB LDS) + FP16 WMMA Global & Local Attention. |
| **0-Bit-Exact (`MODE=0`)** | `G4_FP16_PREFILL_FAST_WMMA=0` | Exact FP32 ordered Dense/MoE + exact FP32 attention matching the independent FP16-KV oracle bit-for-bit (`local_fp16_cache` regression gate). |

---

## Benchmarks & Test Conditions

### Hardware & Environment
- **GPU**: Standalone AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, 24 GB VRAM)
- **Toolchain**: Isolated ROCm `10.2.0a20261022` (`source /opt/gemma4-rocm10.2/env.sh`, launcher `/opt/gemma4-rocm10.2/run-7900xtx`)
- **Checkpoint**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`, 266 `Q4_0` + 392 `F32` tensors, `0` MTP tensors)
- **Common Flags**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. Real EN→KO P=10,000 / G=64 Five-Trial Benchmark (`B=1, 2, 4`)
- **Workload**: 4 authentic 10,000-token EN→KO prompts (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`), `--context 16384`, `--warmup 1 --repetitions 5`.

#### Default Mode (`skip0`, no env vars)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) |
|---:|---:|---:|---:|
| B=1 | 4,176.8 (2,394.2 ms) | 4,168.7 (4,161.3–4,173.7 / 2,398.8 ms) | **216.9** |
| B=2 | 4,166.2 (4,800.5 ms) | 4,147.7 (4,140.3–4,160.1 / 4,822.0 ms) | **320.8** |
| B=4 | 4,141.7 (9,657.8 ms) | 4,116.7 (4,108.0–4,134.7 / 9,716.6 ms) | **440.3** |

#### Ultra-Fast Mode (`G4_ULTRA_FAST=1` / `skip3`)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) |
|---:|---:|---:|---:|
| B=1 | 6,352.3 (1,574.2 ms) | 6,342.6 (6,338.9–6,355.0 / 1,576.6 ms) | **216.2** |
| B=2 | 6,359.3 (3,145.0 ms) | 6,345.0 (6,332.7–6,351.1 / 3,152.1 ms) | **320.1** |
| B=4 | 6,343.5 (6,305.7 ms) | 6,319.7 (6,315.8–6,335.4 / 6,329.4 ms) | **439.8** |

### 2. TTFT Scaling Curve (`B=1`, `G=1`, `--context 12000`, 5-Trial Median)

| Prompt Length | Default (`skip0`) Cold / Warm | Ultra-Fast (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 3. 5,000-Token EN→KO Precision & Speed vs `llama.cpp` (`B=1`, Same 5,000 Token IDs)
- **Prompt**: First 5,000 `chat_user` tokens of `01_tls_networking.txt` (`--context 8192`).
- **Precision Reference**: Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`, verified 0-bit exact against independent FP16-KV oracle on 2/8-token fixtures).

| Engine / Mode | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 Decode (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65-tok Greedy Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | Match | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | Match | 10/10 | 65/65 |
| **Native Default (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **Match** | **10/10** | **65/65** |
| **Native Ultra-Fast (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **Match** | **10/10** | **65/65** |

### Verification & Unexecuted Gates
- `ctest --test-dir build --output-on-failure`: **25/25 PASS** (`#3 memory` skipped without checkpoint arg; `local_memory`, `blas_local_attention`, `blas_attention`, `local_fp16_cache`, `blas` all PASS).
- Unexecuted gates (`NOT_RUN`): P=10,000/G=5,000 long-generation gate, 4 simultaneous 200k-context resident sessions gate, and 4-document 10k greedy agreement for `skip3`.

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
# Default mode (skip0, high precision)
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model /path/to/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'

# Ultra-Fast mode (skip3): prefix with G4_ULTRA_FAST=1
# 0-Bit-Exact mode (MODE=0): prefix with G4_FP16_PREFILL_FAST_WMMA=0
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
  --diagnostic bench_p10k
```

> **Windows Users**: See the [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) branch for native Windows x64 HIP support and the portable ZIP packager.
