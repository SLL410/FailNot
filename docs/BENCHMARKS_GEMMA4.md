# FailNot Benchmarks — Gemma 4 (26B-A4B & 31B)

[← Back to README](../README.md) · [Qwen4 Benchmarks →](./BENCHMARKS_QWEN4.md) · [CLI Options & Env Vars →](./CLI_OPTIONS.md)

**Contents:** [At a Glance](#at-a-glance-rx-7900-xtx) · [Test Environment](#test-environment) · [1. Precision (KLD / PPL)](#1-precision-kld--ppl--logit-error) · [2. Gemma 4 26B-A4B MoE](#2-gemma-4-26b-a4b-moe-throughput) · [3. Gemma 4 31B Dense](#3-gemma-4-31b-dense-qat-throughput) · [4. Elastic VMM & Hybrid Offload](#4-memory-scaling--offload-26b-a4b) · [5. Native Vision](#5-native-vision--parallel-multi-image---mmproj) · [6. Dual-FP32 Microbenchmarks](#6-lossless-dual-fp32-kernel-microbenchmarks) · [7. `NOT_RUN` Gates](#7-explicit-not_run-gates)

All measurements below were collected on live AMD Radeon RX 7900 XTX (`gfx1100`) hardware using official Unsloth Gemma 4 `Q4_0` GGUF checkpoints with zero weight re-quantization, full layer/expert execution, and explicit `NOT_RUN` disclosures for unexecuted gates.

---

## At a Glance (RX 7900 XTX)

### Prefill Precision Highlights (`f16/f16` KV vs FP32 Sequential Oracle, 1,024 Positions)

| Model | Engine / Mode | Mean KLD ↓ | p99 KLD ↓ | Top-1 Match ↑ | Logit Cosine ↑ | ΔPPL (%) |
|---|---|---:|---:|---:|---:|---:|
| **31B Dense** | **FailNot Default (`two_pass`)** | **`0.000194`** | **`0.002855`** | **`99.51%`** | **`0.999976`** | `+1.01%` |
| **31B Dense** | **FailNot Ultra-Fast (`fast_fp16`)** | **`0.000446`** | **`0.006049`** | **`99.22%`** | **`0.999952`** | `+1.49%` |
| **31B Dense** | `llama.cpp` ROCm/HIP (FA enabled) | `0.013810` | `0.214168` | `96.58%` | `0.998653` | `+1.83%` |
| **26B-A4B MoE** | **FailNot Default (`skip0`)** | **`0.012265`** | **`0.193502`** | **`97.36%`** | **`0.996699`** | `+0.95%` |
| **26B-A4B MoE** | **FailNot Ultra-Fast (`skip3`)** | **`0.017591`** | **`0.287749`** | **`97.17%`** | **`0.995396`** | `+0.43%` |
| **26B-A4B MoE** | `llama.cpp` ROCm/HIP (FA enabled) | `0.090825` | `1.265137` | `90.33%` | `0.977715` | `+0.54%` |

> Even in opt-in Ultra-Fast mode (`G4_ULTRA_FAST=1`), FailNot feeds FP16 activations directly into FP32-accumulating WMMA kernels (no blockwise `Q8_1` activation quantization), yielding **5.2× lower KLD on 26B-A4B** and **31× lower KLD on 31B Dense** than `llama.cpp` ROCm/HIP (`7.4×` and `71×` lower in Default `two_pass`/`skip0` mode). On 31B Dense, even FailNot `q8_0/q8_0` KV (`0.003765`) has **3.7× lower KLD** than `llama.cpp` `f16/f16` KV (`0.013810`).

### Throughput Highlights (`f16/f16` KV, 5-Trial Median)

| Model | Workload | Default Prefill (tok/s) | Ultra-Fast Prefill (tok/s) | Target `B=1` Decode | Lossless MTP Decode (`VERIFY_FAST=0`) | `--fast` MTP Decode (`fast_fp16`) | Greedy Parity |
|---|---|---:|---:|---:|---:|---:|---|
| **26B-A4B MoE** | Short C++20 (`G=128`) | — | — | `238.5–239.9` | **`354.1`** (`K=4` Dual-FP32) | **`355.6`** (`K=5`) | **EXACT** |
| **26B-A4B MoE** | `15K` Context (`G=64`) | `4,305–4,317` | **`6,672.9`** | `208.5–208.6` | **`301.9`** (`K=4` Dual-FP32) | **`317.5`** (`K=4`) | **EXACT** |
| **26B-A4B MoE** | `B=4` Paged (`C=256K`) | `4,661.6` | — | `524.0` agg (`B=4`) | — | — | **EXACT** |
| **31B Dense** | Short C++20 (`G=128`) | — | — | `41.24–41.26` | **`106.5`** (`K=5` Dual-FP32) | **`152.9`** (`SpineTree16`) | **EXACT** |
| **31B Dense** | `15K` Context (`G=64`) | `505.6` | **`881.7`** | `37.48` | `56.7` (`K=7 two_pass`) | **`93.5`** (`SpineTree16`) | **EXACT** |

---

## Test Environment

| Component | Specification |
|---|---|
| **GPU** | AMD Radeon RX 7900 XTX (`gfx1100`, 24,560 MiB VRAM, standalone compute); live Radeon AI PRO R9700 (`gfx1201`, 32 GiB): **`NOT_RUN`** (offline `gfx1201` compile, 0-spill audit, and RDNA4 WMMA/VOPD ISA verified) |
| **CPU / Host RAM** | AMD Ryzen 5 9600X (6C / 12T, Zen 5, AVX-512 VNNI + AVX2), 30 GiB DDR5 |
| **Toolchain** | ROCm 10.2.0 (`clang++`, `rocBLAS`, `hipBLASLt`) |
| **LLM Checkpoints** | Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`Q4_0`, `0` MTP tensors); `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` (`225.2 MiB`, `0 B` KV); Unsloth `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (60L Dense `Q4_0`, `16.09 GiB`); `mtp-gemma-4-31B-it-Q4_0.gguf` (`251.9 MiB`, `0 B` KV) |
| **Vision Projector** | `gemma-4-26B-it-mmproj.gguf` (27-layer Gemma 4 ViT) |
| **Methodology** | Speed uses warmup and a 5-trial median unless noted. Greedy parity is checked token-for-token against a GPU-resident reference. Precision uses teacher-forced passes and FP64 metrics over all 262,144 softcapped logits. |

---

## 1. Precision (KLD / PPL / Logit Error)

Measured on 2026-12-04 on RX 7900 XTX (`gfx1100`, ROCm 10.2.0) using two 512-token raw-text prompts (`1` explicit BOS + first `511` tokens from `01_tls_networking.txt` and `02_libpng_graphics.txt`; corpus SHA-256 `1347f30f238fdc68459d0b48adf4c4d1055c2fb94c1a577bb275bca3055ca55f`, [fixture provenance](../tools/fixtures/translation_en_ko_p10k/README.md)). Both engines consumed identical token IDs in a single teacher-forced pass (`C=1024`, KV reset between prompts, no drafting, no chat template).

- **Oracle**: FailNot sequential FP32 reference kernels with `f16/f16` KV (`G4_FP16_PREFILL_FAST_WMMA=0`, `G4_ULTRA_FAST=0`).
- **Metrics**: Computed in FP64 across all `262,144` logits after the checkpoint's `30 × tanh(logit / 30)` softcap. `KLD = D_KL(P_oracle || P_candidate)` in nats (linear p99); `PPL` spans `1,022` next-token targets; divergence, agreement, and logit error span all `1,024` positions. Rank ties favor lower token IDs.

### 1A. Gemma 4 26B-A4B MoE

FailNot candidates ran native WMMA prefill (`chunk=1024`, fast/tiled attention, 128/128 GPU experts); `llama.cpp` ROCm/HIP (`054a1ba`) ran `31/31` GPU layers, `f16` KV, Flash Attention enabled, `n_batch=n_ubatch=1024`.

| Mode | K/V | Mean KLD ↓ | p99 KLD ↓ | Top-1 (%) ↑ | Logit Cosine ↑ | Logit RMS ↓ | PPL (ΔPPL %) |
|---|---|---:|---:|---:|---:|---:|---:|
| FailNot Oracle (sequential FP32) | `f16/f16` | `0.000000` | `0.000000` | `100.000` | `1.000000` | `0.000000` | `116.44267` (`0.00%`) |
| **FailNot Default (`skip0`)** | `f16/f16` | **`0.012265`** | **`0.193502`** | **`97.363`** | **`0.996699`** | **`0.334586`** | `117.55250` (`+0.95%`) |
| **FailNot Ultra-Fast (`skip3`)** | `f16/f16` | **`0.017591`** | **`0.287749`** | **`97.168`** | **`0.995396`** | **`0.385804`** | `116.94554` (`+0.43%`) |
| `llama.cpp` ROCm/HIP (FA enabled) | `f16/f16` | `0.090825` | `1.265137` | `90.332` | `0.977715` | `0.831038` | `117.07311` (`+0.54%`) |
| FailNot Default (`skip0`) | `q8_0/q8_0` | `0.050538` | `0.678599` | `92.480` | `0.987706` | `0.631818` | `118.70997` (`+1.95%`) |
| FailNot Default (`skip0`) | `q8_0/q4_0` | `0.203366` | `2.295366` | `83.301` | `0.954186` | `1.245743` | `114.54122` (`−1.63%`) |

> On 26B-A4B MoE, FailNot Default (`skip0`) differed from the sequential FP32 Oracle's top-1 token at 27/1,024 all-token positions (primarily router-boundary flips between sequential and batched WMMA prefill) while achieving the lowest mean KLD (`7.4×` lower than `llama.cpp` ROCm/HIP).

### 1B. Gemma 4 31B Dense QAT

FailNot used native `two_pass` (Default) and `fast_fp16` (`G4_ULTRA_FAST=1`) WMMA prefill with the checkpoint's shared `k_eq_v` global KV (for mixed `q8_0/q4_0`, global shared KV uses `q8_0` and local layers use `q8_0` K / `q4_0` V). `llama.cpp` ROCm/HIP ran `61/61` GPU layers, `f16` KV, Flash Attention enabled.

| Mode | K/V | Mean KLD ↓ | p99 KLD ↓ | Top-1 (%) ↑ | Logit Cosine ↑ | Logit RMS ↓ | PPL (ΔPPL %) |
|---|---|---:|---:|---:|---:|---:|---:|
| FailNot Oracle (sequential FP32) | `f16/f16` | `0.000000` | `0.000000` | `100.000` | `1.000000` | `0.000000` | `163.18960` (`0.00%`) |
| **FailNot Default (`two_pass`)** | `f16/f16` | **`0.000194`** | **`0.002855`** | **`99.512`** | **`0.999976`** | **`0.052488`** | `164.83512` (`+1.01%`) |
| **FailNot Ultra-Fast (`fast_fp16`)** | `f16/f16` | **`0.000446`** | **`0.006049`** | **`99.219`** | **`0.999952`** | **`0.075902`** | `165.62538` (`+1.49%`) |
| `llama.cpp` ROCm/HIP (FA enabled) | `f16/f16` | `0.013810` | `0.214168` | `96.582` | `0.998653` | `0.428051` | `166.17400` (`+1.83%`) |
| FailNot Default (`two_pass`) | `q8_0/q8_0` | `0.003765` | `0.042424` | `97.461` | `0.999701` | `0.207882` | `165.77277` (`+1.58%`) |
| FailNot Default (`two_pass`) | `q8_0/q4_0` | `0.062289` | `0.650260` | `91.895` | `0.993958` | `0.865730` | `183.79081` (`+12.62%`) |

<details>
<summary>Full secondary precision metrics (Max KLD, Top-5 overlap, Mean |Δp|, Max abs error), checkpoint checksums & reproduction commands</summary>

#### Full Tail & Secondary Metrics (26B-A4B & 31B Dense)

| Model | Mode | K/V | ΔPPL (%) | Max KLD | Top-5 overlap (%) | Mean \|Δp\| (ref top-1) | Max abs logit error |
|---|---|---|---:|---:|---:|---:|---:|
| **26B-A4B** | FailNot Oracle (sequential FP32) | `f16/f16` | `0.00000` | `0.000000` | `100.000` | `0.000000` | `0.000000` |
| **26B-A4B** | FailNot Default (`skip0`) | `f16/f16` | `+0.95311` | `2.626003` | `96.523` | `0.010378` | `14.060509` |
| **26B-A4B** | FailNot Ultra-Fast (`skip3`) | `f16/f16` | `+0.43186` | `2.590597` | `96.113` | `0.012430` | `13.698148` |
| **26B-A4B** | `llama.cpp` ROCm/HIP (FA) | `f16/f16` | `+0.54142` | `4.769347` | `87.754` | `0.045262` | `21.391694` |
| **26B-A4B** | FailNot Default (`skip0`) | `q8_0/q8_0` | `+1.94714` | `1.611188` | `90.605` | `0.032415` | `12.717982` |
| **26B-A4B** | FailNot Default (`skip0`) | `q8_0/q4_0` | `−1.63295` | `3.175645` | `80.215` | `0.079682` | `19.731121` |
| **31B Dense** | FailNot Oracle (sequential FP32) | `f16/f16` | `0.00000` | `0.000000` | `100.000` | `0.000000` | `0.000000` |
| **31B Dense** | FailNot Default (`two_pass`) | `f16/f16` | `+1.00835` | `0.012077` | `99.473` | `0.002208` | `1.940770` |
| **31B Dense** | FailNot Ultra-Fast (`fast_fp16`) | `f16/f16` | `+1.49261` | `0.038298` | `99.297` | `0.003211` | `2.985853` |
| **31B Dense** | `llama.cpp` ROCm/HIP (FA) | `f16/f16` | `+1.82880` | `0.662597` | `95.605` | `0.020909` | `13.736479` |
| **31B Dense** | FailNot Default (`two_pass`) | `q8_0/q8_0` | `+1.58293` | `0.437264` | `97.402` | `0.011046` | `6.331390` |
| **31B Dense** | FailNot Default (`two_pass`) | `q8_0/q4_0` | `+12.62410` | `1.344935` | `88.711` | `0.053307` | `15.771741` |

#### Provenance & Reproduction Commands

- **26B-A4B checkpoint**: Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`, revision [`7b92b5b28818151e8669af2e45e88d6086f490dd`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/7b92b5b28818151e8669af2e45e88d6086f490dd/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf), SHA-256 `a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891`.
- **31B Dense checkpoint**: Unsloth `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf`, revision [`43cc1aeb31adf47ec06a854507ce552cd9862e6f`](https://huggingface.co/unsloth/gemma-4-31B-it-qat-GGUF/blob/43cc1aeb31adf47ec06a854507ce552cd9862e6f/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf), SHA-256 `00b5a7c497f0c8934033088c10a7fa9a4c015e46ee6d89e9c6890650ba5d0e71`.
- **Revisions**: FailNot base `9ed7368d6b6783b0d6b3120bfe02449431489014` + all-token diagnostic/probe sources (`tools/precision_bench.py`, `tools/precision_failnot_probe.cpp`, `tools/precision_llama_probe.cpp`); `vendor/llama.cpp` `054a1babf3f57074b0f63f415fc34bdf13435a64` (`GGML_HIP=ON`, `GGML_CUDA_FA=ON`, `GGML_VULKAN=OFF`, `CMAKE_HIP_ARCHITECTURES=gfx1100`).
- **Host stack**: Python 3.12.3, NumPy 2.5.5, GNU C++ 13.3.0. The harness pins `G4_FP16_PREFILL_FAST_WMMA` / `G4_ULTRA_FAST` to `0/0` (Oracle), `1/0` (Default & quantized KV), and `1/1` (Ultra-Fast). Oracle logits use 1 GiB host RAM; candidate rows stream via pipe.

```bash
source /opt/gemma4-rocm10.2/env.sh
cmake --build build --target g4_precision_probe g4_infer -j 8
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
  -Ivendor/llama.cpp/include -Ivendor/llama.cpp/ggml/include \
  tools/precision_llama_probe.cpp -Lbuild-ggml/bin \
  -Wl,-rpath,"$PWD/build-ggml/bin" -lllama -lggml -lggml-base \
  -o build/precision_llama_probe

# 26B-A4B MoE (omit --kv-quant for the four f16 KV rows only)
/opt/gemma4-rocm10.2/run-7900xtx python tools/precision_bench.py \
  --model "$HOME/다운로드/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf" \
  --tokens-per-prompt 512 --kv-quant \
  > build/precision-results-unsloth.json 2> build/precision-results-unsloth.log

# 31B Dense QAT
/opt/gemma4-rocm10.2/run-7900xtx python tools/precision_bench.py \
  --model /media/user/Storage/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  --tokens-per-prompt 512 --kv-quant \
  > build/precision-results-unsloth-31b.json 2> build/precision-results-unsloth-31b.log
```

</details>

### 1C. Single-Token Decode Precision

This run used the same Unsloth checkpoints, RX 7900 XTX, ROCm 10.2.0, and two fixtures as the prefill measurements. Each sequence contains the original 512-token prefix, 128 continuation tokens, and one held-out next-token target. Both models produced the same 641-ID sequences with corpus SHA-256 `a3a2532a8696568a5ca0089c642dd38e0d606e408465f58a6f00aa8983565cf9`.

Each mode first populated KV using its own prefill path. Each continuation token then went through a separate `B=1` decode call. PPL, KLD, token agreement, and logit error cover the resulting 256 decode positions and their 256 next-token targets. The measurements include any differences carried over from prefill. The run used a 1,024-token context and no drafting. All logits were scored after the model's softcap.

The Oracle used sequential reference prefill, eager reference decode, and f16 KV. FailNot Default and Ultra-Fast used their respective WMMA prefill settings followed by the same HIP graph decode configuration. Both quantized KV modes used Default prefill and HIP graph decode. llama.cpp used batched prefill followed by one-token calls with f16 KV and Flash Attention. The eager control rebuilt the prefix with the same Default settings and used the Default graph run as its reference. Bytewise comparison of the starting KV is `NOT_RUN`.

| Model | Mode | K/V | PPL | ΔPPL (%) | Mean KLD | p99 KLD | Max KLD | Top-1 (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 26B-A4B | FailNot Oracle | `f16/f16` | 21.43751 | 0.00000 | 0.000000 | 0.000000 | 0.000000 | 100.000 |
| 26B-A4B | FailNot Default (graph) | `f16/f16` | 21.48127 | +0.20414 | 0.007601 | 0.106670 | 0.186606 | 97.656 |
| 26B-A4B | FailNot Ultra-Fast (graph) | `f16/f16` | 21.46234 | +0.11586 | 0.010306 | 0.169234 | 0.267187 | 97.266 |
| 26B-A4B | llama.cpp ROCm/HIP (FA) | `f16/f16` | 21.45642 | +0.08822 | 0.078167 | 1.132553 | 2.532208 | 90.625 |
| 26B-A4B | FailNot Default (graph) | `q8_0/q8_0` | 21.73480 | +1.38678 | 0.053395 | 0.910065 | 1.316872 | 95.703 |
| 26B-A4B | FailNot Default (graph) | `q8_0/q4_0` | 22.15526 | +3.34809 | 0.161051 | 1.427786 | 3.435163 | 85.156 |
| 26B-A4B | FailNot Default (eager) | `f16/f16` | 21.48127 | +0.20414 | 0.007601 | 0.106670 | 0.186606 | 97.656 |
| 31B Dense | FailNot Oracle | `f16/f16` | 46.92823 | 0.00000 | 0.000000 | 0.000000 | 0.000000 | 100.000 |
| 31B Dense | FailNot Default (graph) | `f16/f16` | 47.13517 | +0.44097 | 0.000098 | 0.001220 | 0.001770 | 99.609 |
| 31B Dense | FailNot Ultra-Fast (graph) | `f16/f16` | 47.30789 | +0.80902 | 0.000258 | 0.003566 | 0.007397 | 99.609 |
| 31B Dense | llama.cpp ROCm/HIP (FA) | `f16/f16` | 45.60634 | -2.81684 | 0.009372 | 0.177005 | 0.422536 | 96.484 |
| 31B Dense | FailNot Default (graph) | `q8_0/q8_0` | 46.85928 | -0.14692 | 0.002233 | 0.025207 | 0.052168 | 98.047 |
| 31B Dense | FailNot Default (graph) | `q8_0/q4_0` | 52.08830 | +10.99567 | 0.072607 | 0.906894 | 1.915647 | 88.281 |
| 31B Dense | FailNot Default (eager) | `f16/f16` | 47.13613 | +0.44303 | 0.000097 | 0.001205 | 0.001690 | 99.609 |

#### Matched-prefill control

| Model | Mean KLD | p99 KLD | Top-1 agreement (%) | Logit RMS | Max abs logit error |
|---|---:|---:|---:|---:|---:|
| 26B-A4B | 0 | 0 | 100.000 | 0 | 0 |
| 31B Dense | 3.61345e-07 | 4.38432e-06 | 100.000 | 0.00218435 | 0.0841494 |

<details>
<summary>Decode logit and secondary metrics</summary>

| Model | Mode | K/V | Top-5 overlap (%) | Mean \|Δp\| | Mean cosine | Logit RMS | Max abs logit error |
|---|---|---|---:|---:|---:|---:|---:|
| 26B-A4B | FailNot Oracle | `f16/f16` | 100.000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 |
| 26B-A4B | FailNot Default (graph) | `f16/f16` | 97.188 | 0.009957 | 0.998062 | 0.256934 | 5.571522 |
| 26B-A4B | FailNot Ultra-Fast (graph) | `f16/f16` | 96.797 | 0.011312 | 0.997209 | 0.290246 | 5.725163 |
| 26B-A4B | llama.cpp ROCm/HIP (FA) | `f16/f16` | 87.656 | 0.045611 | 0.977278 | 0.800418 | 24.760158 |
| 26B-A4B | FailNot Default (graph) | `q8_0/q8_0` | 89.141 | 0.032517 | 0.984816 | 0.657831 | 24.325606 |
| 26B-A4B | FailNot Default (graph) | `q8_0/q4_0` | 81.719 | 0.072641 | 0.958081 | 1.170020 | 21.451774 |
| 26B-A4B | FailNot Default (eager) | `f16/f16` | 97.188 | 0.009957 | 0.998062 | 0.256934 | 5.571522 |
| 31B Dense | FailNot Oracle | `f16/f16` | 100.000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 |
| 31B Dense | FailNot Default (graph) | `f16/f16` | 99.609 | 0.002022 | 0.999976 | 0.047108 | 0.516515 |
| 31B Dense | FailNot Ultra-Fast (graph) | `f16/f16` | 99.453 | 0.003216 | 0.999945 | 0.072474 | 1.063540 |
| 31B Dense | llama.cpp ROCm/HIP (FA) | `f16/f16` | 96.719 | 0.017248 | 0.998990 | 0.313410 | 8.615329 |
| 31B Dense | FailNot Default (graph) | `q8_0/q8_0` | 97.969 | 0.009915 | 0.999649 | 0.178184 | 4.532959 |
| 31B Dense | FailNot Default (graph) | `q8_0/q4_0` | 89.219 | 0.050688 | 0.993435 | 0.907610 | 15.634798 |
| 31B Dense | FailNot Default (eager) | `f16/f16` | 99.609 | 0.002019 | 0.999976 | 0.046861 | 0.512181 |

</details>

The engine revision for this run was `b0fd54f9e473e59991ad26ced513c77187ad8cae` with the decode probe changes. Use the probe build commands above and run both checkpoints as follows.

```bash
source /opt/gemma4-rocm10.2/env.sh
/opt/gemma4-rocm10.2/run-7900xtx python tools/precision_bench.py \
  --model "$HOME/다운로드/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf" \
  --tokens-per-prompt 512 --decode-tokens 128 --kv-quant --compare-eager \
  > build/decode-precision-unsloth-26b.json 2> build/decode-precision-unsloth-26b.log
/opt/gemma4-rocm10.2/run-7900xtx python tools/precision_bench.py \
  --model /media/user/Storage/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf \
  --tokens-per-prompt 512 --decode-tokens 128 --kv-quant --compare-eager \
  > build/decode-precision-unsloth-31b.json 2> build/decode-precision-unsloth-31b.log
```

---

## 2. Gemma 4 26B-A4B MoE Throughput

All 26B-A4B rows run 100% GPU-resident (`128/128` experts, `offload=0`) on `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`13.57 GiB` `Q4_0`, 30 layers). When MTP is omitted, overhead is strictly `+0 B` VRAM; when attached (`mtp-gemma-4-26B-A4B-it-Q4_0.gguf`, `225.2 MiB`), it uses `0 B` extra KV (sharing layers 28 & 29 KV) and a lazy `~14 MiB` verify workspace.

### 2A. Target-Only (`B=1` / `B=4`, Long Context & Paged KV)

Measured with `--decode-graph`, `--greedy` (except the non-greedy row), zero drafting (`0` MTP tensors).

| Scenario | Mode / KV Config | Warm Prefill (tok/s) | Warm Decode (tok/s) | VRAM (Used / Free) | Parity / Notes |
|---|---|---:|---:|---:|---|
| `10K EN→KO` (`B=1`, `C=16K`) | Default (`skip0`), `f16/f16` | `4,131.7` | **`214.4`** | `14,662 / 9,898 MiB` | **65/65** vs `MODE=0` |
| `10K EN→KO` (`B=4`, `C=16K`) | Default (`skip0`), `f16/f16` | `4,084.7` | **`434.9`** | `16,542 / 8,018 MiB` | 5-trial median |
| `10K EN→KO` (`B=1`, `C=16K`) | Ultra-Fast (`skip3`), `f16/f16` | **`6,298.0`** | **`214.8`** | `14,662 / 9,898 MiB` | `54/65` vs `MODE=0` |
| `10K EN→KO` (`B=4`, `C=16K`) | Ultra-Fast (`skip3`), `f16/f16` | **`6,280.5`** | **`435.1`** | `16,542 / 8,018 MiB` | 5-trial median |
| `10K EN→KO` (`B=1`, `C=16K`) | Default, `f16/f16` + `--paged-kv` | `4,171.9` | **`211.8`** | `14,664 / 9,896 MiB` | **65/65** exact vs contiguous |
| `10K EN→KO` (`B=1`, `C=16K`) | Default, `f16/q8_0` | `4,131.8` | **`175.3`** | `14,512 / 10,048 MiB` | **65/65** exact vs `f16/f16` |
| `128K Context` (`B=1`, `P=131K`) | Default / Ultra-Fast, `f16/f16` | `2,389.4` / **`2,987.9`** | **`130.0`** / **`130.4`** | `16,906 / 7,654 MiB` | 128K-depth decode |
| `20K Generation` (`B=1` / `B=4`) | Default, `f16/f16` (`P=1K`) | `4,502.0` / `4,526.1` | **`211.5`** / **`503.4`** | `14,830` / `15,918 MiB` | `G=20,000` / `G=5,000×4` |
| `Paged Pool` (`B=4`, `C=256K`) | `f16/f16`, `--kv-pool-tokens 262144` | `4,661.6` | **`524.0`** | `20,384 / 4,176 MiB` | 4,096 pages shared (`P=1K / G=64`) |
| `Paged Pool` (`B=4`, `C=256K`) | `q8_0/q8_0`, `--kv-pool-tokens 524288` | `4,631.4` | **`505.0`** | `20,134 / 4,426 MiB` | 8,192 pages shared (`P=1K / G=64`) |
| `4 × 200K` (`B=4`, `C=200K`) | Default, `q8_0/q8_0` | `4,626.2` | **`508.5`** | `22,994 / 1,566 MiB` | Full `4 × 200K` on 1 GPU (`P=1K / G=64`) |
| `Non-Greedy` (`B=1`, `P=1K`) | Default sampler vs `--greedy` | — | **`223.0`** vs `223.9` | `14,422 MiB` (`+0 MiB`) | `0.4%` step overhead (`G=128`) |

### 2B. Dedicated MTP Assistant (`failnot-server`, 5-Trial Median)

Measured with `--sessions 1 --decode-graph --fast-attention --tiled-prefill-attention --no-prefix-cache --greedy`. Every verify mode — **Lossless Dual-FP32** (`VERIFY_FAST=0`, default), `two_pass` WMMA, and `fast_fp16` (`G4_26B_VERIFY_FAST=1`, keeping MoE 100% FP32-exact) — achieved **100% exact token-for-token greedy parity** vs Target `B=1`.

#### Lossless 24-Bit Dual-FP32 (`VERIFY_FAST=0`, Default) vs Same-Prompt `fast_fp16`

| Prompt & KV (`f16/f16`) | Config | Precision | Warm Prefill (tok/s) | Warm Decode (tok/s) | Peak | Speedup vs `B=1` | `α` / Avg tok | Parity |
|---|---|---|---:|---:|---:|---:|---|---|
| C++20 (`P=87, G=128`) | Target `B=1` (no MTP) | FP32 | — | `238.54` | `238.68` | `1.00×` | — / `1.00` | Reference |
| C++20 (`P=87, G=128`) | Linear `K=3` (`B=4`) | **Lossless 24-bit Dual-FP32** | — | `338.66` | `340.34` | `1.42×` | `0.708` / `3.07` | **EXACT** |
| C++20 (`P=87, G=128`) | **Linear `K=4` (`B=5`, default)** | **Lossless 24-bit Dual-FP32** | — | **`354.08`** | **`356.25`** | **`1.48×`** | `0.702` / `3.71` | **EXACT** |
| C++20 (`P=87, G=128`) | Linear `K=5` (`B=6`) | **Lossless 24-bit Dual-FP32** | — | **`330.69`** | `332.42` | `1.39×` | `0.629` / `4.06` | **EXACT** |
| C++20 (`P=87, G=128`) | Linear `K=5` (`B=6`) | `fast_fp16` *(same-prompt)* | — | `326.90` | `328.70` | `1.37×` | `0.629` / `4.06` | **EXACT** |
| `15K` (`P=15,295, G=64`) | Target `B=1` (no MTP) | FP32 | `4,317.0` | `208.60` | `209.13` | `1.00×` | — / `1.00` | Reference |
| `15K` (`P=15,295, G=64`) | **Linear `K=4` (`B=5`, default)** | **Lossless 24-bit Dual-FP32** | `4,304.8` | **`301.88`** | **`303.69`** | **`1.45×`** | `0.652` / `3.50` | **EXACT** |
| `15K` (`P=15,295, G=64`) | Linear `K=4` (`B=5`) | `fast_fp16` *(same-prompt)* | `4,292.8` | `294.43` | `295.29` | `1.41×` | `0.652` / `3.50` | **EXACT** |

> On 26B-A4B, default lossless 24-bit Dual-FP32 `Linear K=4` (`354.08 tok/s` C++20, `301.88 tok/s` 15K) **outperforms same-prompt `fast_fp16`** with full IEEE-754 FP32 precision and 100% exact greedy parity.

<details>
<summary>Full 26B-A4B MTP sweep (Short C++20 & EN→KO, 10K & 15K f16/q8_0, K=3..7 & SpineTree8)</summary>

#### Short-Context Sweep (`C=4096`, `f16/f16`, `G=128`, `14,504 MiB` target / `14,744 MiB` with MTP)

| Workload | Config | `two_pass` Decode | `G4_26B_VERIFY_FAST=1` | Peak (`fast_fp16`) | Speedup (`fast_fp16`) | `α` / Avg tok | Parity |
|---|---|---:|---:|---:|---:|---|---|
| C++20 (`P=101, G=128`) | Target `B=1` (no MTP) | `239.93` | `239.93` | `240.02` | `1.00×` | — / `1.00` | Reference |
| C++20 (`P=101, G=128`) | Linear `K=3` (GPU Graph) | `330.70` | `340.37` | `340.99` | `1.42×` | `0.752` / `3.26` | **EXACT** |
| C++20 (`P=101, G=128`) | Linear `K=4` (Default) | `315.96` | `326.39` | `328.99` | `1.36×` | `0.645` / `3.53` | **EXACT** |
| C++20 (`P=101, G=128`) | **Linear `K=5` (GPU Graph)** | **`343.31`** | **`355.55`** | **`355.70`** | **`1.48×`** | `0.647` / **`4.23`** | **EXACT** |
| C++20 (`P=101, G=128`) | Linear `K=7` (GPU Graph) | `334.70` | `345.00` | `345.46` | `1.44×` | `0.541` / `4.70` | **EXACT** |
| C++20 (`P=101, G=128`) | `SpineTree8` (`--mtp-tree`, `B=8`) | `325.70` | `337.06` | `337.72` | `1.40×` | `0.596` / `4.54` | **EXACT** |
| C++20 (`P=101, G=128`) | Linear `K=5`, `--mtp-min-prob 0.35` | — | `351.01` | `351.84` | `1.46×` | `0.647` / `4.23` | **EXACT** |
| EN→KO (`P=104, G=128`) | Target `B=1` (no MTP) | `239.52` | `239.52` | `239.84` | `1.00×` | — / `1.00` | Reference |
| EN→KO (`P=104, G=128`) | **Linear `K=3` (GPU Graph)** | **`243.08`** | **`250.50`** | **`250.93`** | **`1.05×`** | `0.583` / `2.75` | **EXACT** |
| EN→KO (`P=104, G=128`) | Linear `K=4` (Default) | `216.82` | `224.99` | `225.87` | `0.94×` | `0.476` / `2.88` | **EXACT** |
| EN→KO (`P=104, G=128`) | Linear `K=5` (GPU Graph) | `216.80` | `224.70` | `225.39` | `0.94×` | `0.453` / `3.24` | **EXACT** |
| EN→KO (`P=104, G=128`) | Linear `K=5`, `--mtp-min-prob 0.35` | — | `240.72` | `240.81` | `1.01×` | `0.504` / `3.24` | **EXACT** |
| EN→KO (`P=104, G=128`) | `SpineTree8` (`--mtp-tree`, `B=8`) | `229.20` | `237.21` | `237.77` | `0.99×` | `0.445` / `3.72` | **EXACT** |

#### Long-Context `10K` & `15K` Sweep (`C=16K`, `G=64`, `--prefill-chunk 1024`)

| Depth & Mode / KV Config | Warm Prefill (tok/s) | Warm Decode (tok/s) | Peak | Speedup (vs same-KV `B=1`) | `α` / Avg tok | VRAM | Parity |
|---|---:|---:|---:|---:|---|---:|---|
| `10K` (`P=10,000`) `f16/f16`, `skip0`, Target `B=1` | `4,423.4` | `215.44` | `216.24` | `1.00×` | — / `1.00` | `14,744 MiB` | Reference |
| `10K` (`P=10,000`) `f16/f16`, `skip0`, Linear `K=4` (`two_pass`) | `4,415.4` | `335.16` | `336.90` | `1.56×` | `0.828` / `4.20` | `14,988 MiB` | **EXACT** |
| `10K` (`P=10,000`) `f16/f16`, `skip0`, **Linear `K=4` (`fast_fp16`)** | `4,407.5` | **`347.51`** | **`348.63`** | **`1.61×`** | `0.828` / `4.20` | `14,988 MiB` | **EXACT** |
| `10K` (`P=10,000`) `q8_0/q8_0`, `skip0`, Target `B=1` | `4,393.0` | `172.08` | `172.49` | `1.00×` | — / `1.00` | `14,453 MiB` | Reference |
| `10K` (`P=10,000`) `q8_0/q8_0`, `G4_ULTRA_FAST=1`, **Linear `K=4` (`fast_fp16`)** | **`6,932.6`** | **`345.42`** | **`346.45`** | **`2.01×`** | `0.828` / `4.20` | `14,697 MiB` | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, Target `B=1` | `4,305.1` | `208.47` | `208.89` | `1.00×` | — / `1.00` | `14,744 MiB` | Reference |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, Linear `K=4` (`two_pass`) | `4,296.0` | `305.66` | `306.40` | `1.47×` | `0.758` / `3.94` | `14,988 MiB` | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, **Linear `K=4` (`fast_fp16`)** | `4,277.3` | **`317.48`** | **`318.12`** | **`1.52×`** | `0.758` / `3.94` | `14,988 MiB` | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, Linear `K=5` (`fast_fp16`) | `4,275.9` | `311.14` | `311.76` | `1.49×` | `0.667` / `4.20` | `14,988 MiB` | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, `SpineTree8` (`fast_fp16`) | `4,275.1` | `274.07` | `274.41` | `1.31×` | `0.571` / `4.20` | `14,988 MiB` | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `G4_ULTRA_FAST=1`, Target `B=1` | **`6,672.9`** | `207.98` | `208.14` | `1.00×` | — / `1.00` | `14,744 MiB` | Reference |
| `15K` (`P=15,089`) `f16/f16`, `G4_ULTRA_FAST=1`, **Linear `K=4` (`fast_fp16`)** | **`6,659.2`** | **`314.44`** | **`315.82`** | **`1.51×`** | `0.758` / `3.94` | `14,988 MiB` | **EXACT** |
| `15K` (`P=15,089`) `q8_0/q8_0`, `skip0`, Target `B=1` | `4,275.1` | `164.58` | `164.77` | `1.00×` | — / `1.00` | `14,453 MiB` | Reference |
| `15K` (`P=15,089`) `q8_0/q8_0`, `skip0`, **Linear `K=4` (`fast_fp16`)** | `4,273.2` | **`315.62`** | **`316.30`** | **`1.92×`** | `0.758` / `3.94` | `14,697 MiB` | **EXACT** |
| `15K` (`P=15,089`) `q8_0/q8_0`, `G4_ULTRA_FAST=1`, **Linear `K=4` (`fast_fp16`)** | **`6,650.3`** | **`316.12`** | **`316.33`** | **`1.92×`** | `0.758` / `3.94` | `14,697 MiB` | **EXACT** |

- **Takeaways**: Because unique active routed experts `E[U(B)]` grow with verify batch `B`, Linear `K=4` (default) and `K=5` beat `SpineTree8` (`B=8`) across every tested 26B workload; on lower-acceptance Korean translation (`α ≈ 0.48–0.58`), `K=3` or `--mtp-min-prob 0.35` avoids wasted unique-expert reads.
- **Parity suite (`gemma4_26b_mtp_test`)**: 100% exact greedy parity across Linear `K=1..7`, `SpineTree8`, `two_pass` & `fast_fp16`, `>1024` SWA ring wrap, paged `q8_0` KV, tight `kv_pool=64`, penalties, `step_burst`, `reset()` graph reuse, `truncate()`, `sample_prefill_logits()`, and Elastic VMM `0/128`.

</details>

---

## 3. Gemma 4 31B Dense QAT Throughput

Measured on RX 7900 XTX (`gfx1100`, multi-arch `gfx1100;gfx1201` binary) using `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (`16.09 GiB` `Q4_0`, 60 layers, native single-tensor `k_eq_v` global KV) and optional `mtp-gemma-4-31B-it-Q4_0.gguf` (`251.9 MiB`, `0 B` extra KV sharing layers 58 & 59). All verify modes (`VERIFY_FAST=0` lossless Dual-FP32 / `two_pass` and `G4_31B_VERIFY_FAST=1` `fast_fp16`) achieved **100% exact token-for-token greedy parity** vs Target `B=1`.

### 3A. Short-Context Decode & MTP (`failnot-server`, `f16/f16` `k_eq_v`, `G=128`, 5-Trial Median)

#### Lossless 24-Bit Dual-FP32 (`VERIFY_FAST=0`, Default) vs Same-Prompt `fast_fp16`

| Prompt | Config | Precision | Warm Decode (tok/s) | Peak | Speedup vs `B=1` | `α` / Avg tok | Parity |
|---|---|---|---:|---:|---:|---|---|
| C++20 (`P=87, G=128`) | Target `B=1` (no MTP) | FP32 | `41.26` | `41.26` | `1.00×` | — / `1.00` | Reference |
| C++20 (`P=87, G=128`) | **Linear `K=5` (`B=6`)** | **Lossless 24-bit Dual-FP32** | **`106.50`** | **`106.58`** | **`2.58×`** | `0.655` / `4.23` | **EXACT** |
| C++20 (`P=87, G=128`) | Linear `K=7` (`B=8`) | Lossless Dual-FP32 + WMMA | `93.44` | `93.50` | `2.26×` | `0.546` / `4.70` | **EXACT** |
| C++20 (`P=87, G=128`) | `SpineTree16` (`B=16`) | Lossless WMMA + Dual-FP32 LM | `78.22` | `78.32` | `1.90×` | `0.283` / `5.08` | **EXACT** |
| C++20 (`P=87, G=128`) | **`SpineTree16` (`B=16`)** | `fast_fp16` *(same-prompt)* | **`133.59`** | **`133.80`** | **`3.24×`** | `0.283` / `5.08` | **EXACT** |
| EN→KO (`P=99, G=128`) | Target `B=1` (no MTP) | FP32 | `41.20` | `41.21` | `1.00×` | — / `1.00` | Reference |
| EN→KO (`P=99, G=128`) | **Linear `K=5` (`B=6`)** | **Lossless 24-bit Dual-FP32** | **`93.86`** | **`93.88`** | **`2.28×`** | `0.605` / `3.97` | **EXACT** |
| EN→KO (`P=99, G=128`) | Linear `K=7` (`B=8`) | Lossless Dual-FP32 + WMMA | `82.74` | `82.75` | `2.01×` | `0.501` / `4.46` | **EXACT** |
| EN→KO (`P=99, G=128`) | `SpineTree16` (`B=16`) | Lossless WMMA + Dual-FP32 LM | `70.78` | `70.86` | `1.72×` | `0.264` / `4.88` | **EXACT** |
| EN→KO (`P=99, G=128`) | **`SpineTree16` (`B=16`)** | `fast_fp16` *(same-prompt)* | **`122.68`** | **`122.72`** | **`2.98×`** | `0.264` / `4.88` | **EXACT** |

> Under default lossless verify (`VERIFY_FAST=0`), Dual-FP32 `Linear K=5` (`B=6`) leads (`106.50 tok/s` C++20, `93.86 tok/s` EN→KO). Under opt-in `--fast` (`G4_31B_VERIFY_FAST=1`), `SpineTree16` (`--mtp-tree`) wins across every tested 31B suite with 100% exact greedy parity.

<details>
<summary>Full 31B short-context Linear K=7..15 vs SpineTree16 sweep (P=71 C++20 / P=107 EN→KO, 18,111 / 18,370 MiB)</summary>

| Workload | Config | `two_pass` Decode | `G4_31B_VERIFY_FAST=1` | Peak (`fast_fp16`) | Speedup (`fast_fp16`) | `α` / Avg tok | Parity |
|---|---|---:|---:|---:|---:|---|---|
| C++20 (`P=71, G=128`) | Target `B=1` (no MTP) | `41.24` | `41.24` | `41.26` | `1.00×` | — / `1.00` | Reference |
| C++20 (`P=71, G=128`) | Linear `K=7` (GPU Graph) | **`93.81`** | `141.50` | `141.69` | `3.43×` | `0.577` / `5.08` | **EXACT** |
| C++20 (`P=71, G=128`) | Linear `K=11` (GPU Graph) | — | `139.01` | `139.11` | `3.37×` | `0.398` / `5.29` | **EXACT** |
| C++20 (`P=71, G=128`) | Linear `K=15` (GPU Graph) | — | `130.29` | `130.43` | `3.16×` | `0.300` / `5.29` | **EXACT** |
| C++20 (`P=71, G=128`) | **`SpineTree16` (`--mtp-tree`, `B=16`)** | `91.70` | **`152.93`** | **`153.12`** | **`3.71×`** | `0.333` / **`6.05`** | **EXACT** |
| EN→KO (`P=107, G=128`) | Target `B=1` (no MTP) | `41.08` | `41.08` | `41.09` | `1.00×` | — / `1.00` | Reference |
| EN→KO (`P=107, G=128`) | Linear `K=7` (GPU Graph) | `76.85` | `117.12` | `117.18` | `2.85×` | `0.505` / `4.10` | **EXACT** |
| EN→KO (`P=107, G=128`) | Linear `K=11` (GPU Graph) | — | `127.75` | `127.84` | `3.11×` | `0.378` / `4.88` | **EXACT** |
| EN→KO (`P=107, G=128`) | Linear `K=15` (GPU Graph) | — | `119.27` | `119.37` | `2.90×` | `0.284` / `4.88` | **EXACT** |
| EN→KO (`P=107, G=128`) | **`SpineTree16` (`--mtp-tree`, `B=16`)** | **`78.39`** | **`131.96`** | **`132.04`** | **`3.21×`** | `0.300` / **`5.08`** | **EXACT** |

</details>

### 3B. Long-Context `15K` (`P=15,117`, `G=64`, `k_eq_v` FP16 & Q8_0, 5-Trial Median)

Measured on `failnot-server` (`B=1`, `C=16K`, `--prefill-chunk 1024`, `--decode-graph --fast-attention --no-prefix-cache --greedy`).

| Mode / KV Config | Warm Prefill (tok/s) | Warm Decode (tok/s) | Peak | Speedup (vs `f16 B=1`) | `α` / Avg tok | VRAM | Parity |
|---|---:|---:|---:|---:|---|---:|---|
| `f16/f16` (`k_eq_v`), `skip0`, Target `B=1` | **`505.6`** | `37.48` | `37.50` | `1.00×` | — / `1.00` | `18,591 MiB` | Reference |
| `f16/f16` (`k_eq_v`), `skip0`, Linear `K=7` (`two_pass`) | `504.4` | `56.68` | `56.71` | `1.51×` | `0.336` / `3.32` | `18,850 MiB` | **EXACT** |
| `f16/f16` (`k_eq_v`), `skip0`, Linear `K=7` (`fast_fp16`) | `504.1` | `82.85` | `82.90` | `2.21×` | `0.336` / `3.32` | `18,850 MiB` | **EXACT** |
| `f16/f16` (`k_eq_v`), `skip0`, **`SpineTree16` (`fast_fp16`)** | `503.7` | **`93.51`** | **`93.53`** | **`2.49×`** | `0.218` / **`4.20`** | `18,850 MiB` | **EXACT** |
| `f16/f16` (`k_eq_v`), `G4_ULTRA_FAST=1`, Linear `K=7` (`fast_fp16`) | **`881.7`** | `78.66` | `78.70` | `2.10×` | `0.312` / `3.15` | `18,850 MiB` | Exact vs `SpineTree16` |
| `f16/f16` (`k_eq_v`), `G4_ULTRA_FAST=1`, **`SpineTree16` (`fast_fp16`)** | **`881.7`** | **`93.46`** | **`93.51`** | **`2.49×`** | `0.218` / **`4.20`** | `18,850 MiB` | **EXACT** *(vs `K=7`)* |
| `q8_0/q8_0` (`k_eq_v`), `G4_ULTRA_FAST=1`, Linear `K=7` (`fast_fp16`) | **`879.4`** | `82.21` | `82.28` | `2.19×` | `0.336` / `3.32` | `18,155 MiB` | Exact vs `SpineTree16` |
| `q8_0/q8_0` (`k_eq_v`), `G4_ULTRA_FAST=1`, **`SpineTree16` (`fast_fp16`)** | **`879.3`** | **`92.91`** | **`93.01`** | **`2.48×`** | `0.218` / **`4.20`** | `18,155 MiB` | **EXACT** *(vs `K=7`)* |

- **Prefill roofline**: Gemma 4 31B Dense performs `61.39 GFLOPs/token` (`8.05×` 26B-A4B's `7.62 GFLOPs/token`; zero-overhead RX 7900 XTX FP16 WMMA ceiling = `2,000 tok/s` at `122.8 TFLOPS`). Fused register-dequant WMMA raised `15K` prefill from the original `Q4Blas31B` baseline `309.6 → 505.6 tok/s` (`skip0`, `+63.3%`) and `447.1 → 881.7 tok/s` (`G4_ULTRA_FAST=1`, `+97.2%`).
- **Inspected long-context admission (`gemma4_31b_mtp_test`, with `k_eq_v` + `252 MiB` MTP)**: `1×128K FP16` = **`22.69 GiB`** (fits 24 GiB RX 7900 XTX), `1×200K Q8_0` = **`21.37 GiB`** (fits 24 GiB RX 7900 XTX), `4×200K Q4_0` = **`26.37 GiB`** (fits 32 GiB R9700).
- **Regression spot-checks**: 26B-A4B (`P=15,089` FP16, `G=64`, `14,744 MiB`): `4,305.1` (`skip0`) / `6,672.9` (`G4_ULTRA_FAST=1`) prefill, `208.47` / `207.98 tok/s` decode; 31B+MTP spot-check: `41.10 tok/s` (`B=1`), `144.32 tok/s` (`SpineTree16 fast_fp16`, exact).

---

## 4. Memory Scaling & Offload (26B-A4B)

### 4A. Dynamic Elastic VMM Pool (`--elastic-offload`, Default on Auto-Offload)

Shares `32 MiB` ROCm hardware VMM slabs (`10` physical handles/slab = `26` global KV pages or `10` MoE experts), keeping `0/128` experts offloaded until KV demand crosses mapped capacity and reclaiming idle slabs after a 2-second cooldown.

#### `4 × 200K f16/f16` on Single 24 GiB GPU (`elastic_vmm_test`)

Worst-case static VRAM `30,826 MiB` → Elastic VMM shares `481` slabs (`1,770` pinned + `2,070` elastic experts; `455,936` initial KV tokens before first eviction, `800,384` max KV tokens; `6,615 MiB` host mirror RAM).

| Workload | Offload State | Warm Decode (5-trial median) | Parity vs 100% GPU Ref (`241.87 tok/s`) |
|---|---|---:|---|
| Short tail-chunk prefill (`n=7 < 16`) | `0/128` resident | — | **16/16 EXACT** |
| `B=1` short decode (`P=19, G=32`) | `0/128` resident | **`233.49 tok/s`** | **32/32 EXACT** |
| `B=4` simultaneous decode (`P=19, G=32`) | `0/128` resident | **`647.34 agg tok/s`** (`161.83`/session) | **4 × 32/32 EXACT** |

#### Dynamic Eviction → Rebalance → Cooldown Reclamation (`2 × 32K f16/f16`, `--vram-budget-mib 14800`)

`40` shared slabs (`36` elastic expert slabs, `104` initial KV pages) → grows session 1 to `10,240` tokens (`3` slab evictions = `30` experts → `23` W-TinyLFU swaps) → session reset + 2s cooldown → non-forced reclamation of all `3` slabs.

| Mirror Mode (Startup Host RAM) | Stage A: `0/128` Resident | Stage B: `3` Slabs Evicted (`30/3840` cold) | Post-Rebalance (`23` swaps) | Stage C: Reclaimed `0/128` |
|---|---:|---:|---|---:|
| **`pre-mirrored`** (`1,160 MiB`, 0-copy evict) | **`234.51 tok/s`** (`32/32`) | **`216.45 tok/s`** (`32/32`, grow `2.60s`) | **32/32 EXACT** | **`233.95 tok/s`** (`32/32`) |
| **`lazy-d2h`** (`11 MiB`, on-demand D2H) | **`233.68 tok/s`** (`32/32`) | **`215.23 tok/s`** (`32/32`, grow `2.62s`) | **32/32 EXACT** | **`233.52 tok/s`** (`32/32`) |

### 4B. Static Hybrid CPU-GPU MoE Offload (`--offload-experts-per-layer` / `--no-elastic-offload`)

Measured via `failnot-server` (`--decode-graph` via coherent mailbox, W-TinyLFU rebalancing, Ryzen 5 9600X `6` threads, 5-trial median). Default CPU MoE is **lossless FP32** (`32/32` exact greedy parity); `G4_CPU_Q8_ACT=1` is opt-in approximate integer dot.

| Offload (VRAM Saved) | CPU ISA | Lossless FP32 (Default, Exact) | Opt-in `Q8_0` (`G4_CPU_Q8_ACT=1`) |
|---|---|---:|---:|
| `k=0/128` (100% GPU) | — | **`240.7 tok/s`** | `240.2 tok/s` |
| `k=16/128` (`-1.50 GiB`, focused) | `AVX-512` | **`219.6 tok/s`** (cold `175.1`) | `220.2 tok/s` (cold `179.1`) |
| `k=32/128` (`-2.99 GiB`, focused) | `AVX-512` | **`216.5 tok/s`** (cold `136.4`) | `216.9 tok/s` (cold `146.6`) |
| `k=32/128` (`-2.99 GiB`, focused) | `AVX2` | **`215.0 tok/s`** (cold `119.1`) | `215.7 tok/s` |
| `k=32/128` (`-2.99 GiB`, mixed 512-tok) | `AVX-512` | **`185.5 tok/s`** (cold `140.1`) | `189.3 tok/s` (cold `141.4`) |
| `k=64/128` (`-5.98 GiB`, focused) | `AVX-512` | **`198.1 tok/s`** (cold `97.1`) | `201.0 tok/s` (cold `99.0`) |
| `k=64/128` (`-5.98 GiB`, focused) | `AVX2` | **`180.5 tok/s`** (cold `94.6`) | `194.9 tok/s` |
| `k=64/128` (`-5.98 GiB`, mixed 512-tok) | `AVX-512` / `AVX2` | **`124.0`** / **`114.5 tok/s`** | `131.2` / `130.9 tok/s` |
| `k=128/128` (100% CPU MoE) | `AVX-512` / `AVX2` | **`38.3`** / **`32.9 tok/s`** | `40.5` / `40.2 tok/s` |
| `4 × 200K f16/f16` `B=4` static (`67/128`) | `AVX-512` / `AVX2` | **`222.8`** / **`201.8 agg tok/s`** | `243.4 agg tok/s` *(AVX-512)* |

---

## 5. Native Vision & Parallel Multi-Image (`--mmproj`)

Measured on live `failnot-server --mmproj` (`1024×1024` PNGs, `--no-prefix-cache --greedy`, `64` output tokens, 5-trial median). Real 27-layer `mmproj` WMMA vs FP32 scalar oracle: `cosine = 0.99996422`, repeated-encode VRAM growth `0 B`.

| Workload | Prompt Tokens | Default (`skip0`) TTFT (Decode) | `G4_ULTRA_FAST=1` (`skip3`) TTFT (Decode) | Notes |
|---|---:|---:|---:|---|
| Single `1024×1024` (`280` tier) | `283` | **`134.86 ms`** (`235.8 tok/s`) | **`106.97 ms`** (`235.4 tok/s`) | Zero-copy device handoff |
| Single `1024×1024` (`560` tier) | `556` | **`277.93 ms`** (`228.6 tok/s`) | **`229.07 ms`** (`228.5 tok/s`) | Zero-copy device handoff |
| Single `1024×1024` (`1120` tier) | `1,116` | **`659.98 ms`** (`227.4 tok/s`) | **`568.22 ms`** (`227.1 tok/s`) | Zero-copy device handoff |
| **10-image packed** (`70` tier, `--vision-batch-tokens auto`) | `684` | **`277.07 ms`** (`230.6 tok/s`) | **`215.38 ms`** (`230.3 tok/s`) | Parallel CPU decode + Varlen Packed ViT |

- **Multimodal Prefix Cache (`1120` tier, `ptok=1291`, `cached=1248`)**: Cold `866.58 ms` → Warm **`46.10 ms`** (**18.8×** speedup, bit-exact greedy parity).
- **Host Memory & Stress (`tests/track_a_stress_test.py`)**: 5 consecutive distinct `1120` PNG requests held `VmRSS` at `733.9 → 734.0 MiB` (`+0.1 MiB`, zero leak); 4 × 64 MP (`8000×8000` PNG) peaked at `+400.3 MiB` `VmRSS` delta (256 MiB in-flight RGB semaphore, 609 samples @ 2 ms); raw TCP SSE abort cancelled and released slot in **`51 ms`**.

---

## 6. Lossless Dual-FP32 Kernel Microbenchmarks

Default lossless verify (`VERIFY_FAST=0`) dispatches pipelined RDNA3/RDNA4 dual-issue `v_dual_fmac_f32` pure 24-bit IEEE-754 FP32 Q4_0 kernels (`rel_l2 <= 5e-7` vs FP64 oracle) strictly on `(model, B, shape)` slices proven faster than `two_pass` WMMA on 5-trial cold-VRAM RX 7900 XTX microbenchmarks, plus scalar-K$ VOPD LM head argmax kernels (`31B B=5..16`, `26B B=2..8`).

| Model & Suite (`VERIFY_FAST=0`) | Batch `B` | Baseline `two_pass` WMMA | Promoted Dual-FP32 | Speedup / Delta | LM Head Argmax (Before → After) |
|---|---:|---:|---:|---:|---|
| **31B 60L Verify Linear** | `B=4` | `40.74 ms` | **`25.78 ms`** | **`1.58×` (`-36.7%`)** | — *(B≤4 path)* |
| **31B 60L Verify Linear** | `B=8` | `38.52 ms` | **`37.42 ms`** | **`-1.10 ms` (`-2.9%`)** | `2.8126 → 2.4112 ms` (**`-14.3%`**) |
| **31B 60L Verify Linear** | `B=16` | `48.28 ms` | `47.93 ms` *(WMMA kept)* | — | `5.0535 → 3.7369 ms` (**`-26.0%`**) |
| **26B 30L Shared Verify** | `B=4` | `4.980 ms` | **`3.903 ms`** | **`1.28×` (`-21.6%`)** | `0.9016 → 0.7982 ms` (**`-11.5%`**) |
| **26B 30L Shared Verify** | `B=5` | `4.243 ms` | **`3.480 ms`** | **`1.22×` (`-18.0%`)** | `1.0204 → 0.8240 ms` (**`-19.2%`**) |
| **26B 30L Shared Verify** | `B=6` | `3.706 ms` | **`3.229 ms`** | **`1.15×` (`-12.9%`)** | `1.3447 → 1.1523 ms` (**`-14.3%`**) |
| **26B 30L Shared Verify** | `B=8` | `3.523 ms` | **`3.486 ms`** | **`-1.1%`** | `1.5859 → 1.0741 ms` (**`-32.3%`**) |

- **Zero-regression `fast_fp16` spot-check (cold-VRAM 5-trial median)**: 31B `B=8: 24.33 ms` (was `24.53 ms`), `B=16: 25.57 ms` (was `25.67 ms`); 26B `B=4..8: 3.084 / 2.889 / 2.902 / 2.930 ms` (was `3.102 / 2.925 / 2.936 / 2.978 ms`).
- **Offline `gfx1201` audit**: `0` VGPR/SGPR spills and `0` private scratch across all `492` 31B + `278` 26B = `770` kernels (`llvm-readobj --notes`); `1,864/1,864` 31B WMMA + `714/714` attention verified 4-VGPR RDNA4 `v_wmma_f32_16x16x16_f16` and up to `100.0%` `v_dual_fmac_f32` VOPD emission (`llvm-objdump`).

---

## 7. Explicit `NOT_RUN` Gates

- **Radeon AI PRO R9700 (`gfx1201`)**: Live runtime throughput and precision execution are **`NOT_RUN`** (offline compilation, 0-spill audit, and ISA disassembly verified).
- **Precision comparison external baselines**: `llama.cpp` Vulkan (local `glslc` / `libvulkan-dev` unavailable) and `llama.cpp` CPU are **`NOT_RUN`**.
- **Full end-to-end max-depth fill**: Filling all `800,000` live tokens across `4 × 200K` Elastic VMM sessions on 26B-A4B and full live `128K` / `200K` / `4 × 200K` fill on 31B Dense are **`NOT_RUN`** (admission and short-prompt `B=4` execution are verified above).
