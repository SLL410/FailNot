# FailNot Benchmarks — Qwen4-35B-A3B

[← Back to README](../README.md) · [Gemma 4 Benchmarks →](./BENCHMARKS_GEMMA4.md) · [CLI Options & Env Vars →](./CLI_OPTIONS.md)

**Contents:** [At a Glance](#at-a-glance-rx-7900-xtx) · [Test Environment](#test-environment) · [1. Precision (KLD / PPL)](#1-precision-kld--ppl--logit-error) · [2. Short & Long-Context Throughput](#2-short--long-context-prefill--decode-throughput) · [3. Elastic VMM & CPU Offload](#3-elastic-vmm-cpu-offload--windows-fallback-graphs) · [4. Native Vision](#4-native-vision--dynamic-offload---mmproj) · [5. Kernel Microbenchmarks](#5-standalone-kernel-microbenchmarks--dual-arch-audit) · [6. Known Issues & `NOT_RUN` Gates](#6-known-issues--explicit-not_run-gates)

All measurements below were collected on live AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB VRAM) hardware running ROCm 10.2.0 with full 40-layer (`30` GDN recurrent + `10` QSA sparse attention) and `8/256`-expert execution, zero weight re-quantization, and explicit `NOT_RUN` disclosures for unexecuted gates. End-to-end precision (`§1`), end-to-end throughput (`§2`), offload parity (`§3`), vision encoder timings (`§4`), and standalone kernel microbenchmarks (`§5`) are kept strictly separated by evidence class.

---

## At a Glance (RX 7900 XTX)

### Precision Highlights (Default `f16_fdot2` Decode & `P1b` WMMA Prefill)

| Checkpoint & Platform | Evaluation Scope & Oracle | K/V Config | Mean KLD ↓ | Med KLD ↓ | p99 KLD ↓ | Top-1 Match ↑ | Logit Cosine ↑ | ΔPPL (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`UD-IQ4_XS` (Windows)** | Prefill (`1,024` pos vs FP32 + `f32` KV Oracle) | **`f16/f16`** (default) | **`0.020615`** | **`0.003294`** | **`0.257876`** | **`95.70%`** | **`0.992134`** | `+0.18%` |
| **`UD-IQ4_XS` (Windows)** | Prefill (`1,024` pos vs FP32 + `f32` KV Oracle) | `q8_0/q8_0` | `0.029631` | `0.004640` | `0.405750` | `93.85%` | `0.990475` | `-0.52%` |
| **`UD-IQ4_XS` (Windows)** | Prefill (`1,024` pos vs FP32 + `f32` KV Oracle) | `q8_0/q4_0` + `hadamard_bms` | **`0.042951`** | `0.009190` | **`0.522015`** | `93.65%` | `0.984585` | `-2.58%` |
| **`UD-IQ4_XS` (Windows)** | Single-Token Decode (`256` pos, `P=512`, graph) | **`f16/f16`** (default) | **`0.028994`** | **`0.002715`** | **`0.417067`** | `94.14%` | **`0.990752`** | `-3.18%` |
| **`UD-IQ3_XXS` (Linux)** | Sequential Decode (`3,072` pos vs CPU FP64) | **`f16/f16`** (`f16_fdot2`) | **`0.00519`** | **`0.00004`** | — | **`98.50%`** (`3026/3072`) | — | `+0.18%` |
| **`UD-IQ3_XXS` (Linux)** | Chunked Prefill (`3,072` pos vs CPU FP64, `det=1`) | **`f16/f16`** (`P1b`) | **`0.008869`** | **`0.000121`** | **`0.12767`** | **`97.82%`** (`3005/3072`) | — | `+0.20%` |

> On `UD-IQ4_XS` (same `01_tls_networking.txt` + `02_libpng_graphics.txt` fixtures as [Gemma 4 §1](./BENCHMARKS_GEMMA4.md#1-precision-kld--ppl--logit-error)), enabling Hadamard + BMS on mixed `K8V4` (`q8_0/q4_0`) lowers prefill Mean KLD by **19.0%** (`0.053034 → 0.042951`) and p99 KLD by **27.6%** (`0.720840 → 0.522015`). On `UD-IQ3_XXS`, native `f16_fdot2` decode reduces Mean KLD by **6.6×** (`0.03429 → 0.00519`) and Median KLD by **22×** (`0.00088 → 0.00004`) relative to legacy `q8_1_dp4a`.

### Throughput Highlights (100% GPU-Resident, `--ple-cache-mib 64`, `G=128`)

| Checkpoint & Platform | Harness / Mode | Prompt Length (`P`) | Prefill (tok/s) | Decode `B=1` (tok/s) | Decode `B=2` (tok/s) | Decode `B=4` (tok/s) | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **`UD-IQ4_XS` (Windows)** | `g4_engine_bench` (`f16/f16`, 5-trial med) | **`4,096`** | **`5,898.2–5,933.4`** | **`189.13`** *(peak `189.72`)* | **`295.69`** (`147.8/s`) | **`479.06`** (`119.8/s`) | `19.5–20.2 GiB` VRAM, `chunk=1024` |
| **`UD-IQ4_XS` (Windows)** | `g4_engine_bench` (`f16/f16`, 5-trial med) | **`16,384`** | **`5,667.4`** *(peak `5,682.2`)* | **`187.57`** *(peak `188.00`)* | — | — | `19.8 GiB` VRAM, QSA sparse active |
| **`UD-IQ4_XS` (Windows)** | `g4_engine_bench` (`f16/f16`, 5-trial med) | `256` *(short)* | `3,606.1` | **`196.33`** *(peak `197.55`)* | **`307.14`** (`153.6/s`) | **`501.11`** (`125.3/s`, peak `502.82`) | Peak short-context decode |
| **`UD-IQ4_XS` (Windows)** | `failnot-server` HTTP/SSE (`f16/f16`, `C=64K`) | `11,192` | **`5,521.1`** | **`176.00`** | — | — | TTFT `2.03 s` (QSA sparse active) |
| **`UD-IQ4_XS` (Windows)** | `failnot-server` HTTP/SSE (`f16/f16`, `C=64K`) | **`46,476`** | **`5,318.1`** | **`171.84`** | — | — | TTFT `8.74 s` (`-6.1%` TG vs `P=285`) |
| **`UD-IQ4_XS` (Windows)** | `failnot-server` HTTP/SSE (`K8V4+had`, `C=128K`) | **`92,906`** | **`5,124.9`** | **`165.61`** | — | — | TTFT `18.13 s` (`-9.5%` TG vs `P=285`) |
| **`UD-IQ3_XXS` (Linux)** | Native CLI/server (`f16/f16`, 5-trial med) | `256` / `1,024` | `3,729.1` / **`6,337.1`** | **`193.91`** | — | **`491.96`** | GPU-resident, `graph=1` |
| **`mmproj-BF16` (Linux)** | Vision ViT WMMA (`512²` / `768²` / `1024²`) | `256` / `576` / `1,024` | **`19.33` / `49.68` / `108.34 ms`** | — | — | — | `3.89×` / `6.15×` / `8.36×` vs scalar; `--vision dynamic` saves `930 MiB` |

---

## Test Environment

| Component | Specification |
|---|---|
| **GPU** | Single AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, `24,560 MiB` VRAM); live Radeon AI PRO R9700 (`gfx1201`): **`NOT_RUN`** (offline `gfx1201` compile & 0-spill audit verified) |
| **Toolchain** | ROCm 10.2.0 (`clang++` Clang 24.0.0 HIP compiler, `hipBLASLt`, `rocBLAS`, C++20) on both Windows x64 (portable release bundle) and Linux x64 |
| **CPU Offload ISA** | Runtime-dispatched `avx512_vnni` (also supports `avx512`, `avx2`, `scalar`) |
| **Windows Checkpoint** | Split GGUF `Qwen4-35B-A3B-UD-IQ4_XS` (`00001/00002`, `40` trunk layers: `30` GDN + `10` QSA, `256` experts, `IQ4_XS`/`Q4_K` MoE, `Q8_0` Layer-1 PLE streamed with `--ple-cache-mib 64`, `Q6_K` LM head, `248,320` vocab, SHA-256 `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`) |
| **Linux Checkpoint** | Split GGUF `Qwen4-35B-A3B-UD-IQ3_XXS` (`IQ3_XXS` MoE, `IQ4_NL` Layer-1 PLE, `Q6_K` LM head) |
| **Vision Projector** | `mmproj-Qwen4-35B-A3B-BF16.gguf` (`447M`, `334` tensors, `qwen3vl_merger`, `861.00 MiB`, SHA-256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`, still images only) |
| **Methodology** | Engine throughput uses warmup + 5-trial median (`g4_engine_bench` / Linux CLI); HTTP/SSE scaling uses warmup + 3-trial median (`cache_prompt=false`, `ignore_eos=true`, `temperature=0`, `--no-thinking`). Precision computes FP64 KLD/PPL over all `248,320` raw logits (Qwen4 has no logit softcap). |

---

## 1. Precision (KLD / PPL / Logit Error)

### 1A. `UD-IQ4_XS` Prefill Precision (Windows RX 7900 XTX, 1,024 Positions)

Measured on RX 7900 XTX (`gfx1100`, ROCm 10.2.0, Windows x64) using the exact same two raw-text fixtures as [Gemma 4 §1](./BENCHMARKS_GEMMA4.md#1-precision-kld--ppl--logit-error): the first `512` tokens from `01_tls_networking.txt` and `02_libpng_graphics.txt` (`1,024` total scored positions, `1,022` next-token PPL targets, corpus SHA-256 `f1db536fa5f1b79df94d80fd6100bf384a42f7e600865c044935ec843c68d927`, [fixture provenance](../tools/fixtures/translation_en_ko_p10k/README.md)).

- **Oracle**: FailNot sequential FP32 activations (`G4_QWEN4_ACT_MODE=fp32`) + `f32/f32` KV cache (`PrefillBackend::sequential`, eager, `offload=0`).
- **Candidates**: FailNot default production path (`act=f16`, `P1b` WMMA prefill, `prefill_passes=1`, `prefill_chunk=1024`, paged KV, `offload=0`, `--ple-cache-mib 64`).
- **Metrics**: Computed in FP64 across all `248,320` logits. `KLD = D_KL(P_oracle || P_candidate)` in nats (linear p99). Rank ties favor lower token IDs.

| Mode | K/V | KV Transform | Mean KLD ↓ | Med KLD ↓ | p99 KLD ↓ | Top-1 (%) ↑ | Logit Cosine ↑ | Logit RMS ↓ | PPL (ΔPPL %) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FailNot Oracle (sequential FP32) | `f32/f32` | `none` | `0.000000` | `0.000000` | `0.000000` | `100.000` | `1.000000` | `0.000000` | `6.61985` (`0.00%`) |
| **FailNot Default (`P1b` WMMA)** | **`f16/f16`** | `none` | **`0.020615`** | **`0.003294`** | **`0.257876`** | **`95.703`** | **`0.992134`** | **`0.325530`** | `6.63154` (`+0.18%`) |
| FailNot Default (`P1b` WMMA) | `q8_0/q8_0` | `none` | `0.029631` | `0.004640` | `0.405750` | `93.848` | `0.990475` | `0.360386` | `6.58521` (`-0.52%`) |
| FailNot Default (`P1b` WMMA) | `q8_0/q4_0` | `none` | `0.053034` | `0.011240` | `0.720840` | `93.359` | `0.981473` | `0.494682` | `6.61727` (`-0.04%`) |
| FailNot Default (`P1b` WMMA) | `q8_0/q4_0` | `hadamard` | `0.045554` | `0.009991` | `0.639695` | `93.945` | `0.984186` | `0.461042` | `6.54774` (`-1.09%`) |
| **FailNot Default (`P1b` WMMA)** | `q8_0/q4_0` | **`hadamard_bms`** | **`0.042951`** | **`0.009190`** | **`0.522015`** | `93.652` | **`0.984585`** | **`0.454611`** | `6.44917` (`-2.58%`) |

<details>
<summary>Full secondary prefill metrics (`UD-IQ4_XS`: Max KLD, Top-5 overlap, Mean |Δp|, Max abs logit error)</summary>

| Mode | K/V | KV Transform | ΔPPL (%) | Max KLD | Top-5 overlap (%) | Mean \|Δp\| (ref top-1) | Max abs logit error |
|---|---|---|---:|---:|---:|---:|---:|
| FailNot Oracle (sequential FP32) | `f32/f32` | `none` | `0.00000` | `0.000000` | `100.000` | `0.000000` | `0.000000` |
| FailNot Default (`P1b` WMMA) | `f16/f16` | `none` | `+0.17659` | `0.732188` | `92.754` | `0.026489` | `6.347447` |
| FailNot Default (`P1b` WMMA) | `q8_0/q8_0` | `none` | `-0.52323` | `1.738537` | `91.309` | `0.032960` | `7.660638` |
| FailNot Default (`P1b` WMMA) | `q8_0/q4_0` | `none` | `-0.03904` | `2.136578` | `87.578` | `0.048600` | `10.649317` |
| FailNot Default (`P1b` WMMA) | `q8_0/q4_0` | `hadamard` | `-1.08926` | `2.242671` | `89.160` | `0.043326` | `8.399109` |
| FailNot Default (`P1b` WMMA) | `q8_0/q4_0` | `hadamard_bms` | `-2.57836` | `1.918321` | `88.594` | `0.041875` | `8.278298` |

</details>

### 1B. `UD-IQ4_XS` Single-Token Decode Precision (Windows RX 7900 XTX, 256 Positions)

Measured on the same two fixtures using `512` prefix tokens + `128` single-token decode continuations + `1` held-out next-token target per fixture (`2 × 641` IDs, corpus SHA-256 `af9fa169caed511d3caa47c63b40bbd575cdcca041d2bef03ba32236b5a9296b`). Each mode populated its own KV cache with its own prefill path, then ran `128` sequential `B=1` decode calls; metrics therefore include any rounding carried over from prefill (identical to [Gemma 4 §1C](./BENCHMARKS_GEMMA4.md#1c-single-token-decode-precision)).

| Mode | K/V | KV Transform | PPL | ΔPPL (%) | Mean KLD ↓ | Med KLD ↓ | p99 KLD ↓ | Max KLD ↓ | Top-1 (%) ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FailNot Oracle (seq FP32) | `f32/f32` | `none` | `5.89741` | `0.00%` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `100.000` |
| **FailNot Default (graph)** | **`f16/f16`** | `none` | `5.70976` | `-3.18%` | **`0.028994`** | **`0.002715`** | **`0.417067`** | `1.103635` | `94.141` |
| FailNot Default (eager) | `f16/f16` | `none` | `5.80629` | `-1.55%` | `0.026018` | `0.002124` | `0.602728` | `1.081910` | `95.703` |
| FailNot Default (graph) | `q8_0/q8_0` | `none` | `5.76354` | `-2.27%` | `0.031702` | `0.003040` | `0.533532` | `1.228951` | **`95.703`** |
| FailNot Default (graph) | `q8_0/q4_0` | `none` | `5.73139` | `-2.82%` | `0.055132` | `0.009324` | `0.722378` | `1.541624` | `91.016` |
| **FailNot Default (graph)** | `q8_0/q4_0` | **`hadamard`** | `5.61381` | `-4.81%` | **`0.046598`** | `0.006871` | **`0.546023`** | **`0.884248`** | `92.969` |
| FailNot Default (graph) | `q8_0/q4_0` | `hadamard_bms` | `5.84242` | `-0.93%` | `0.057981` | `0.006739` | `0.810112` | `2.989675` | `92.578` |

> **Graph vs Eager cross-process control**: Comparing `default_f16_f16` (graph) directly against `default_f16_f16_eager` across separate process launches measured `Mean KLD = 0.017331`, `Med KLD = 0.002252`, `Top-1 = 97.656%`, `Cosine = 0.992474` because default `hipBLASLt` WMMA prefill (`det=0`) allows non-deterministic split-K reduction order across launches, which occasionally flips borderline `top-8/256` MoE router boundaries. Within a single process with matched KV state, `f16_fdot2` decode HIP Graph vs eager parity is bit-exact (`0.0f`, verified in `qwen4_elastic_test` and `qwen4_qsa_attn_test`).

<details>
<summary>Full secondary decode metrics (`UD-IQ4_XS`: Top-5 overlap, Mean |Δp|, Logit Cosine, Logit RMS, Max abs error)</summary>

| Mode | K/V | KV Transform | Top-5 overlap (%) | Mean \|Δp\| | Mean cosine | Logit RMS | Max abs logit error |
|---|---|---|---:|---:|---:|---:|---:|
| FailNot Oracle (seq FP32) | `f32/f32` | `none` | `100.000` | `0.000000` | `1.000000` | `0.000000` | `0.000000` |
| FailNot Default (graph) | `f16/f16` | `none` | `91.406` | `0.032378` | `0.990752` | `0.338599` | `6.639832` |
| FailNot Default (eager) | `f16/f16` | `none` | `91.875` | `0.027708` | `0.991524` | `0.321564` | `6.432245` |
| FailNot Default (graph) | `q8_0/q8_0` | `none` | `92.188` | `0.032151` | `0.989828` | `0.357306` | `5.588373` |
| FailNot Default (graph) | `q8_0/q4_0` | `none` | `88.672` | `0.050987` | `0.979938` | `0.493005` | `6.771679` |
| FailNot Default (graph) | `q8_0/q4_0` | `hadamard` | `88.984` | `0.043507` | `0.981414` | `0.477219` | `6.232027` |
| FailNot Default (graph) | `q8_0/q4_0` | `hadamard_bms` | `88.906` | `0.044118` | `0.982834` | `0.461517` | `8.775408` |

</details>

### 1C. `UD-IQ3_XXS` Precision vs CPU FP64 (Linux RX 7900 XTX, 3,072 Positions)

Measured on Linux RX 7900 XTX against an independent CPU FP64 matmul oracle (`QW_FP64_MATMUL=1`, `f32` KV) across `12 prompts × 256 tokens = 3,072` positions (pooled reference PPL = `3.258800`).

| Path | Mode / Description | KV | Mean KLD ↓ | Med KLD ↓ | p99 KLD ↓ | Top-1 `/3072` ↑ | ΔPPL (%) |
|---|---|---|---:|---:|---:|---:|---:|
| **Sequential Decode** | **Default `f16_fdot2` (production)** | `f16` | **`0.00519`** | **`0.00004`** | — | **`3026`** (`98.50%`) | `+0.18%` |
| Sequential Decode | `fp32_ref` oracle (`f16` KV ceiling) | `f16` | `0.00408` | `0.00000` | `0.05050` | `3054` (`99.41%`) | `+0.18%` |
| Sequential Decode | `fp32_ref` + `f32` KV (exact sanity ceiling) | `f32` | **`8.57e-13`** | `6.11e-14` | `1.15e-11` | **`3072`** (`100.00%`) | `+0.00%` |
| **Chunked Prefill** | **Default `P1b` WMMA (`det=1` / `det=0`)** | `f16` | **`0.008869`** / `0.010496` | **`0.000121`** / `0.000119` | `0.12767` | **`3005`** (`97.82%`) | `+0.20%` |
| Chunked Prefill | `all_fp32` (`f16` KV ceiling) | `f16` | `0.004534` | `0.000000` | `0.05049` | `3053` (`99.38%`) | `+0.34%` |
| Chunked Prefill | `all_fp32` + `f32` KV (sanity ceiling) | `f32` | **`0.000000`** | **`0.000000`** | `0.00000` | **`3072`** (`100.00%`) | `+0.00%` |

<details>
<summary>Historical `UD-IQ3_XXS` ablation sweeps (Prefill `P0..P16` & legacy `q8_1_dp4a` Decode `D0..D7`)</summary>

#### Prefill Ablation (`3,072` Rows, ref PPL = `3.2588`, all matched `12/12` final-token argmax)

| Variant | Description | `det=1` Mean KLD | `det=1` Med KLD | `det=1` p99 KLD | Top-1 `/3072` | ΔPPL% (`det=1`) | `det=0` Mean KLD | `P=256` tok/s (paired Δ%) | `P=1024` tok/s (paired Δ%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0` | `tiled4` baseline (`f16` KV) | `0.008865` | `0.000184` | `0.12759` | `3005` | `+0.14%` | `0.010531` | `3,708.0` (ref) | `6,338.9` (ref) |
| **`P1b`** | **`output_hc + lm_head` `f16-round` (default)** | `0.008869` | **`0.000121`** | `0.12767` | `3005` | `+0.20%` | `0.010496` | `3,729.1` (`-0.26%`) | `6,337.1` (`-0.33%`) |
| `P7` | All 80 HC full FP32 (`w_down/w_up`) | `0.008156` | `0.000132` | `0.13731` | `3018` | `+0.00%` | `0.010754` | `1,560.7` (`-57.94%`) | `1,818.9` (`-71.31%`) |
| `P14` | `moe_f16=0` (`Q8_1 dp4a` MoE prefill) | `0.016427` | `0.000458` | `0.24283` | `2981` | `-0.39%` | `0.020655` | `3,635.7` (`-1.58%`) | `6,081.7` (`-4.04%`) |
| `P15` | All dense + PLE + out FP32, MoE WMMA | `0.007993` | `0.000044` | `0.13492` | `3017` | `+0.24%` | `0.007993` | `471.6` (`-87.26%`) | `478.4` (`-92.45%`) |
| `P16_f16kv` | `all_fp32` (`f16` KV ceiling) | `0.004534` | `0.000000` | `0.05049` | `3053` | `+0.34%` | `0.004534` | `297.6` (`-91.95%`) | `315.1` (`-95.01%`) |

#### Decode Ablation (`3,072` Rows, ref PPL = `3.2588`; legacy `q8_1_dp4a` decode pruned in `v1.2.0`)

| Variant | Path | KV | Mean KLD ↓ | Med KLD ↓ | p99 KLD ↓ | Top-1 `/3072` ↑ | PPL (ΔPPL%) |
|---|---|---|---:|---:|---:|---:|---:|
| `D0` | Legacy `q8_1_dp4a` *(removed)* | `f16` | `0.03429` | `0.00088` | `0.36666` | `2949` | `3.3063` (`+1.46%`) |
| `D3` | `HC` (80 blk) `fp32_ref` | `f16` | `0.02022` | `0.00062` | `0.28394` | `2959` | `3.2690` (`+0.31%`) |
| `D4b` | Dense `f16-round`, MoE `q8_1` | `f16` | `0.01815` | `0.00043` | `0.25687` | `2965` | `3.2832` (`+0.75%`) |
| `D5` *(sim)* | All ops incl. MoE `f16-round` (`fdot2` equiv) | `f16` | `0.00694` | `0.00006` | `0.09740` | `3026` | `3.2718` (`+0.40%`) |
| **`dec_f16`** *(integrated)* | **Default `f16_fdot2` production path** | `f16` | **`0.00519`** | **`0.00004`** | — | **`3026`** | **`+0.180%`** |
| `D6` | All ops `fp32_ref` | `f16` | `0.00408` | `0.00000` | `0.05050` | `3054` | `3.2648` (`+0.18%`) |
| `D7` | All ops `fp32_ref` | `f32` | **`8.57e-13`** | `6.11e-14` | `1.15e-11` | **`3072`** | `3.2588` (`+0.00%`) |

</details>

---

## 2. Short & Long-Context Prefill + Decode Throughput

### 2A. `UD-IQ4_XS` Engine Prefill & Batch Throughput (`g4_engine_bench`, Windows x64, 5-Trial Median)

Measured on the Windows x64 portable release bundle (`g4_engine_bench.exe`, `100% GPU-resident`, `f16/f16` paged KV, `G=128`, `--prefill-backend wmma --prefill-chunk 1024 --native-prefill-chunk 1024 --prefill-passes 1 --decode-graph --greedy --ignore-eos`, `G4_PLE_CACHE_MIB=64`).

| Prompt (`P`) & Concurrency | Warm Prefill Median (tok/s) | Prefill Peak (tok/s) | Warm Decode Median (tok/s) | Decode Peak (tok/s) | Per-Session Decode (tok/s) | VRAM (Used / Free) |
|---|---:|---:|---:|---:|---:|---:|
| **`P=4,096`, `B=1`** (`C=8K`) | **`5,898.2`** | `5,907.2` | **`189.13`** | `189.72` | `189.13` | `19,954 / 4,606 MiB` |
| **`P=4,096`, `B=2`** (`C=8K`) | **`5,933.4`** | **`5,942.7`** | **`295.69`** | `296.13` | `147.85` | `20,181 / 4,379 MiB` |
| **`P=4,096`, `B=4`** (`C=8K`) | **`5,891.6`** | `5,909.8` | **`479.06`** | `479.39` | `119.77` | `20,637 / 3,923 MiB` |
| **`P=16,384`, `B=1`** (`C=24K`) | **`5,667.4`** | `5,682.2` | **`187.57`** | `188.00` | `187.57` | `20,300 / 4,260 MiB` |
| `P=256`, `B=1` (`C=4K`, short) | `3,606.1` | `3,606.1` | **`196.33`** | `197.55` | `196.33` | `19,868 / 4,692 MiB` |
| `P=256`, `B=2` (`C=4K`, short) | `3,590.8` | `3,590.8` | **`307.14`** | `308.07` | `153.57` | `20,012 / 4,548 MiB` |
| `P=256`, `B=4` (`C=4K`, short) | `3,582.6` | `3,582.6` | **`501.11`** | **`502.82`** | `125.28` | `20,303 / 4,257 MiB` |

### 2B. `UD-IQ4_XS` Short-to-Long Context Scaling (`failnot-server`, Windows x64, 3-Trial Median)

Measured end-to-end over OpenAI-compatible HTTP/SSE (`/v1/chat/completions`, `stream=true`, `cache_prompt=false`, `ignore_eos=true`, `temperature=0`, `--no-thinking`, `--ple-cache-mib 64`, `G=128`, `100% GPU-resident`). Because Qwen4's 10 full-attention layers use QSA Top-512 sparse block selection (`2,048` active KV tokens per layer once `P > 2,048`) and its 30 GDN layers are O(1) recurrent, decode throughput stays above **`171 tok/s` at `46.5K`** (`f16/f16`) and **`165 tok/s` at `93K`** (`K8V4 + Hadamard`).

| Scenario / KV Config | Context Pool (`C`) | Prompt (`P`) | Warm Prefill (tok/s) | TTFT (`s`) | Warm Decode (tok/s) | Decode Retention vs `P=285` |
|---|---:|---:|---:|---:|---:|---:|
| Default `f16/f16` (`B=1`) | `65,536` | `285` | `2,784.1` | `0.10 s` | **`182.98`** | `100.0%` (ref) |
| Default `f16/f16` (`B=1`) | `65,536` | `998` | **`5,454.2`** | `0.18 s` | **`180.49`** | `98.6%` |
| `--fast` `f16/f16` (`B=1`, Qwen4 default path) | `16,384` | `994` | **`5,438.1`** | `0.18 s` | **`179.61`** | `98.2%` |
| Default `f16/f16` (`B=1`, QSA sparse active) | `65,536` | `3,852` | **`5,466.9`** | `0.70 s` | **`175.50`** | `95.9%` |
| Default `f16/f16` (`B=1`, QSA sparse active) | `65,536` | `11,192` | **`5,521.1`** | `2.03 s` | **`176.00`** | `96.2%` |
| Default `f16/f16` (`B=1`, QSA sparse active) | `65,536` | `27,906` | **`5,431.1`** | `5.14 s` | **`173.49`** | `94.8%` |
| **Default `f16/f16` (`B=1`, `46.5K` context)** | `65,536` | **`46,476`** | **`5,318.1`** | **`8.74 s`** | **`171.84`** | **`93.9%`** |
| `K8V4 + Hadamard` (`q8_0/q4_0`, `B=1`) | `131,072` | `1,002` | `5,146.1` | `0.19 s` | **`177.65`** | `97.1%` |
| `K8V4 + Hadamard` (`q8_0/q4_0`, `B=1`) | `131,072` | `46,480` | **`5,317.6`** | `8.74 s` | **`170.83`** | `93.4%` |
| **`K8V4 + Hadamard` (`q8_0/q4_0`, `93K` context)** | `131,072` | **`92,906`** | **`5,124.9`** | **`18.13 s`** | **`165.61`** | **`90.5%`** |
| Concurrent HTTP SSE (`f16/f16`, `B=2`, `G=128`) | `65,536` | `285` | — | — | **`262.05`** (`131.02/sess`) | — |
| Concurrent HTTP SSE (`f16/f16`, `B=4`, `G=128`) | `65,536` | `285` | — | — | **`373.53`** (`93.38/sess`) | — |

> HTTP/SSE `B=2/B=4` figures include client-side JSON/SSE serialization and Windows socket scheduling overhead across concurrent Python threads; pure lockstep engine decode (`g4_engine_bench` §2A) reaches **`307.14 tok/s`** (`B=2`) and **`501.11 tok/s`** (`B=4`).

### 2C. `UD-IQ3_XXS` Linux x64 Throughput

| Measurement Source | Batch | Setup | Prefill (tok/s) | Decode (tok/s) | Notes |
|---|---:|---|---:|---:|---|
| 5-trial paired prefill (`P1b`, `det=0`) | `B=1` | `P=256` / `P=1024`, `f16` KV | `3,729.1` / **`6,337.1`** | — | `T=1` final logit |
| 5-trial text-only server/CLI spot-check | `B=1` | GPU-resident, `graph=1`, no `--mmproj` | — | **`193.91`** | `-0.3%` vs `194.51` pre-mmproj baseline |
| 5-trial text-only server/CLI spot-check | `B=4` | GPU-resident, `graph=1`, no `--mmproj` | — | **`491.96`** agg | `+4.9%` vs `469.16` pre-mmproj baseline |
| `qwen4_elastic_test` (`C=2048`, `P=1216`, `f16` KV) | `B=1` | 100% GPU-resident reference (5 trials) | — | `184.23–189.15` | `ple=IQ4_NL(threads=16)`, `ple_cache_mib=8` |
| `qwen4_elastic_test` (`C=2048`, `P=1216`, `f16` KV) | `B=1` | Elastic pre-mirrored (`16/10240` evicted, coherent mailbox + HIP graph) | — | `180.22–185.63` | `max_logit_error=6.44e-6`, `KLD=0` |

<details>
<summary>Historical Linux `UD-IQ3_XXS` unfused `fp32_ref` cost sweep (5 paired trials, `P=256`, `graph=1`)</summary>

*Measured against the removed `D0` (`q8_1_dp4a`) baseline (`B=1`: 128 steps; `B=4`: `4 × 64` steps) to document the cost of unfused `fp32_ref` fallback.*

| Variant | `B=1` Paired `D0` (tok/s) | `B=1` Candidate (tok/s) | `B=1` Δ% | `B=4` Paired `D0` (tok/s) | `B=4` Candidate (tok/s) | `B=4` Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `D1` (`output_hc + lm_head` `fp32_ref`) | `185.93` | `181.52` | `-2.42%` | `430.89` | `353.72` | `-17.70%` |
| `D3` (`HC` 80 blk `fp32_ref`) | `178.85` | `114.84` | `-35.79%` | `418.94` | `322.41` | `-22.88%` |
| `D4` (Dense trunk `fp32_ref`) | `185.05` | `92.21` | `-50.19%` | `377.58` | `181.01` | `-52.06%` |
| `D6` (All `fp32_ref`) | `173.38` | `83.73` | `-52.24%` | `430.04` | `182.65` | `-57.54%` |

</details>

---

## 3. Elastic VMM, CPU Offload & Windows-Fallback Graphs

### 3A. Live Offload & Non-Atomic Graph Parity (`qwen4_elastic_test` + `g4_infer`, Linux `UD-IQ3_XXS`)

| Scenario | Mode / Env | Max Logit Error | Worst Cosine | Worst KLD | Status |
|---|---|---:|---:|---:| :---: |
| `elastic-pre-mirrored` | Coherent mailbox + HIP graph (`16/10240` evicted, `9` swaps, `0` D2H) | `6.44e-6` | `1.000000000` | `0` | **PASS** |
| `elastic-eager-pinned` | `G4_QWEN4_OFFLOAD_MAILBOX=0` (prefix HIP graph + eager tail) | `9.21e-4` | `0.999999999` | `1.18e-10` | **PASS** |
| `static-auto` | Non-VMM static offload, `G4_QWEN4_OFFLOAD_MAILBOX=0` (`64/10240` cold) | `1.11e-3` | `0.999999998` | `1.10e-10` | **PASS** |
| `staged-ple-graph` | `G4_QWEN4_PLE_COHERENT=0` (Windows non-atomic single HIP graph) | **`0.0`** | **`1.000000000`** | **`0`** | **PASS** |
| `g4_infer` Staged PLE smoke | `G4_QWEN4_PLE_COHERENT=0` vs `=1` (`--ple-cache-mib 64`, `24` tok greedy) | `24/24` exact (`22/23` single-graph steps, `PLE_stall_p50=0.00 us`) | — | — | **PASS** |
| `DFlash 2` + Offload / Reclaim | `verify_dflash2_offload_and_mtp` + post-reclaim (`52` swaps → `0` cold) | `B=1` `24/24`, `B=2` `16/16×2` exact; HIP graph resumed | — | — | **PASS** |

*Also passed in `2ae0e8e`: `elastic-lazy-d2h`, `elastic-vmm-64k`, `online-promo-parity`, and `mailbox-overlap-0-vs-1` (`0.0` bit-exact). See [§6](#6-known-issues--explicit-not_run-gates) for `static-manual-16`.*

### 3B. Static CPU Expert Offload Scaling (`UD-IQ3_XXS`, `avx512_vnni`, 6 Threads, `512` Rows)

| Offload / Layer | `B=1` Decode tok/s (Δ%) | CPU Expert Calls | Decode vs FP64 Mean / Med KLD (Top-1 `/512`) | Prefill `T=128` tok/s (vs GPU KLD) | Prefill `T=256` tok/s (vs GPU KLD) |
|---:|---:|---:|---|---:|---:|
| `0` | `186.55` (`+0.0%`) | `0` | `0.12373` / `0.00378` (`483`) | `1,688.3` (ref) | `2,241.2` (ref) |
| `32` | `111.67` (`-40.1%`) | `20,764` | `0.09842` / `0.00383` (`471`) | `1,360.5` (`0.000000`) | `1,840.3` (`0.000000`) |
| `128` | `47.70` (`-74.4%`) | `82,876` | `0.08882` / `0.00401` (`483`) | `594.2` (`0.000000`) | `926.7` (`0.000000`) |

- **Vectorized `act=f16` CPU offload (`512`-row `off32`)**: vectorized `f16_round` CPU fallback improved `off32_f16` runtime from `49.4 s → 6.81 s`, lowered mean KLD vs GPU-resident from `0.10652 → 0.01651` (`504/512` Top-1), and lowered mean KLD vs CPU FP64 from `0.09842 → 0.02135` (`495/512` Top-1).
- **Cross-layer VMM placement (`G4_QWEN4_VMM_INIT_POLICY`)**: default kept at `reverse`; optional `spread_tail` measured `+5.99%` on VMM 416 warmed and `+19.09%` on VMM 768 warmed.

---

## 4. Native Vision & Dynamic Offload (`--mmproj`)

Measured with real `mmproj-Qwen4-35B-A3B-BF16.gguf` (`weight_bytes = 857.61 MiB`, `scratch@576 = 60.83 MiB`, `total@576 = 918.44 MiB`; `scratch@1024 = 80.53 MiB`, `total@1024 = 938.14 MiB`).

### 4A. Vision Encoder Latency & Parity (`qwen4_vision_test`, 5-Trial Median)

| Input Resolution | Soft Tokens (`S` patches) | BF16 WMMA (`ms`) | Scalar FP32 (`ms`) | Speedup | WMMA vs Scalar Cosine |
|---|---:|---:|---:|---:|---:|
| `512 × 512` | `256` (`1,024`) | **`19.33 ms`** | `75.13 ms` | **`3.89×`** | `0.9998842` |
| `768 × 768` *(default)* | `576` (`2,304`) | **`49.68 ms`** | `305.52 ms` | **`6.15×`** | `0.9998947` |
| `1024 × 1024` | `1,024` (`4,096`) | **`108.34 ms`** | `905.48 ms` | **`8.36×`** | `0.9998943` |
| Varlen packed (`512² + 768²`) | `256 + 576 = 832` | **`68.64 ms`** | — | — | Single vs batch fwd/rev/iso: **`0.000e+00`** |

- **Split GELU oracle (`128 × 128`, 16 tok, 27L vs CPU FP64)**: exact `[ViT=tanh, merger=erf]` achieves `cos=0.9999275`, `max_abs=1.152e-2` (outperforming all-`tanh` `0.9999138` and all-`erf` `0.9998769`).
- **Determinism & leak check**: `3×` repeated `768 × 768` encode is bit-exact (`0.0f`) with `0 B` VRAM delta; `device == host` is bit-exact (`0.0f`).

### 4B. Dynamic Vision Offload (`--vision dynamic`, RX 7900 XTX)

- **Idle VRAM (`@576` `hipMemGetInfo` delta)**: `resident` `964.00 MiB` → `dynamic` **`34.00 MiB`** (**`930.00 MiB` saved**; `857.61 MiB` pinned host RAM, `0 B` persistent GPU weight/scratch arena, `34.00 MiB` rocBLAS/hipBLASLt context; `0.0f` bit-exact parity vs `resident`, `0 B` unmount leak).
- **Warm VMM expert-cache borrow breakdown (`928 MiB` forced borrow, trials 2–5 median)**:
  - `evict`: **`0.56 ms`** · `upload`: **`31.65 ms`** · `encode`: **`50.14 ms`** · `restore`: **`35.20 ms`**
  - Post-borrow decode reuses the same HIP Graph (`17/17` tokens exact, `logit_max_abs = 0.0f`).
  - Hard cap strictly enforced at **`1,588 MiB`** (`1,665,138,688 B`) for both lender capacity and active borrow bytes (`+4 KiB` rejected).
- **Live `failnot-server` `4 × 200K` `K8V4 hadamard` (`global_kv_pages=12500`, `prefill_chunk=1024`, `--vision dynamic`)**:
  - Startup: `elastic_vmm=false`, `offload=0/256 (gpu-resident)`, `required_mib=23774` (vs `resident @576` engaging `elastic_vmm=true` with `11280/12500` mapped KV pages).
  - Turn 1 (`red circle`): `524.3 ms` (`borrowed=232.00 MiB`); Turn 2 prefix-cache hit: `72.0 ms` (`cached_tokens=101/121`, `mounts=1` unchanged); Turn 3 (`blue square`): `161.5 ms` (`borrowed=294.00 MiB`, `evict=13.66 ms`).

---

## 5. Standalone Kernel Microbenchmarks & Dual-Arch Audit

*Separate evidence class: single-matrix loops (`6–20 MB` matrices fit in the 96 MB Infinity Cache; `lm_head` `397.9 MB` is DRAM-cold).*

| Kernel (`Dtype`, Size) | `max_abs` vs FP64-f16x | `B=1` `q8_1` (`us`) | `B=1` `fdot2` (`us`, Δ%) | `B=4` `q8_1` (`us`) | `B=4` `fdot2` (`us`, Δ%) |
|---|---:|---:|---:|---:|---:|
| `lm_head_q6_K` (`[248320,2048]`, 397.9 MB) | `5.54e-7` | `494.25` | **`437.15`** (`-11.6%`) | `480.23` | `614.52` (`+28.0%`) |
| `lm_head_q6_K_argmax` (397.9 MB) | `5.54e-7` | `420.66` | `421.66` (`+0.2%`) | `463.80` | `641.46` (`+38.3%`) |
| `attn_q_q8_0` (`[8192,2048]`, 17.0 MB) | `4.45e-7` | `18.8` | **`13.1`** (`-30.0%`) | `11.8` | `17.1` (`+44.8%`) |
| `qkv_gate_q6_K` (`[12288,2048]`, 19.7 MB) | `5.85e-7` | `28.0` | **`15.8`** (`-43.6%`) | `18.6` | `30.5` (`+63.5%`) |
| `moe_gu_iq3_xxs_8e` (`[512,2048]×8`, 6.1 MB) | `8.48e-6` | `20.2` | **`18.1`** (`-10.6%`) | `42.4` | **`36.0`** (`-15.1%`) |
| `moe_gu_iq4_xs_8e` (`[512,2048]×8`, 8.5 MB) | `3.45e-7` | `14.7` | **`13.4`** (`-9.1%`) | `41.0` | **`38.3`** (`-6.6%`) |

- **Windows x64 CTest verification (`v1.2.0` post-cleanup, RX 7900 XTX, ROCm 10.2.0)**: **`44/44`** runnable unit/kernel/HIP tests passed (`0` failures; `2` fixture-gated tests `memory` and `qwen4_tokenizer_chat` skipped), including `qwen4_qsa_attn`, `qwen4_hc_ple_gdn`, `qwen4_fdot2_dense`, `qwen4_fdot2_moe`, `qwen4_lora`, `qwen4_dflash2_unit_cpu`, `qwen4_kv_transform_cpu`, `qwen4_vision`, `qwen4_cpu_expert`, `qwen4_expert_cache_unit`, `qwen4_multiquant_ple_cpu`, and `quant_parity_bench`.
- **Dual-arch ELF spill audit (`gfx1100;gfx1201`)**: `1,852` kernels/arch (`2ae0e8e`) plus `vision_kernels.hip.o` (`38/38`) and `qwen4_35b_attn.hip.o` (`619/619`) — **`0` VGPR spills, `0` SGPR spills, `0 B` private scratch**.

---

## 6. Known Issues & Explicit `NOT_RUN` Gates

- **Known unresolved test failure (`max_logit_tol = 0.01f` retained untouched)**:
  - `qwen4_elastic_test --only static-manual-16` (`640/10240` cold, `UD-IQ3_XXS`): passes `20/20` under `G4_QWEN4_ACT_MODE=fp32` (`max_abs=1.97e-4`, `KLD=3.03e-11`). Under default `act=f16`, prefill is `0.0` bit-exact, greedy matches `20/20`, and all `B=1` samples pass (`<= 0.00694`), but `B=2` row 1 (`samples 1..8`) exceeds the strict GPU-vs-offload gate (`max_abs=0.96913`, `KLD=5.73e-4`) due to borderline FP16 rounding flips switching top-k routes.
- **`NOT_RUN` gates**:
  - **RDNA4 `gfx1201`**: Live runtime execution is `NOT_RUN` (offline compile and 0-spill audit verified; host isolated ROCm 10.2 SDK also lacks `gfx1201` Tensile/`.kpack` tables).
  - **Full `4 × 200K` (`800,000` live KV tokens) fill**: Admission and short-prompt multimodal/text turns passed (`93K` single-session live fill verified on Windows `K8V4+had`); filling all `800,000` live tokens concurrently is `NOT_RUN`.
  - **Additional checkpoints & modalities**: Real `Q8_0` `mmproj` checkpoint parity, live Qwen4 audio adapter (`qwen3a`), video (`grid_t > 1`), DeepStack layers, and Gemma 4 live `--vision dynamic` checkpoint E2E are `NOT_RUN`.
  - **Long endurance**: Non-EOS `tg=8192 × 5` endurance is `NOT_RUN`.
