# FailNot Benchmarks — Qwen4-35B-A3B

[← Back to README](../README.md) · [Gemma 4 Benchmarks →](./BENCHMARKS_GEMMA4.md) · [CLI Options & Env Vars →](./CLI_OPTIONS.md)

**Contents:** [At a Glance](#at-a-glance-rx-7900-xtx) · [Test Environment](#test-environment) · [1. Precision (KLD / PPL vs FP64)](#1-precision-kld--ppl-vs-cpu-fp64) · [2. Throughput](#2-end-to-end-throughput) · [3. Elastic VMM, CPU Offload & Fallback Graphs](#3-elastic-vmm-cpu-offload--windows-fallback-graphs) · [4. Native Vision & `--vision dynamic`](#4-native-vision--dynamic-offload---mmproj) · [5. Kernel Microbenchmarks & Dual-Arch Audit](#5-standalone-kernel-microbenchmarks--dual-arch-audit) · [6. Known Issues & `NOT_RUN` Gates](#6-known-issues--explicit-not_run-gates)

> [!IMPORTANT]
> End-to-end KLD (`§1`), end-to-end native throughput (`§2`), offload/fallback parity (`§3`), vision encoder timings (`§4`), and standalone single-layer HIP kernel microbenchmarks (`§5`) are **separate evidence classes** and are kept strictly separated below. All precision metrics are evaluated against an independent CPU FP64 matmul reference (`f32` KV), never an external inference engine.

---

## At a Glance (RX 7900 XTX, `UD-IQ3_XXS`)

| Metric | Workload / Mode | Measured Result | Evidence Class |
|---|---|---:|---|
| **Default Decode KLD (`act=f16`, D5)** | `12 × 256` (`3,072` rows vs CPU FP64, ref PPL `3.2588`) | Mean **`0.00519`**, Med **`0.00004`**, Top-1 **`3026/3072`**, ΔPPL `+0.180%` | End-to-end precision |
| **Legacy `q8_1_dp4a` Decode KLD (`D0`)** | Same `3,072`-row corpus (`f16` KV) | Mean `0.03429`, Med `0.00088`, Top-1 `2949/3072`, ΔPPL `+1.46%` | End-to-end precision |
| **Prefill KLD (`P1b`, `det=1` / `det=0`)** | Same `3,072`-row corpus (`f16` KV) | Mean `0.008869` / `0.010496`, Med **`0.000121`** / **`0.000119`**, Last `12/12` | End-to-end precision |
| **Prefill Speed (`P1b`, 5-trial paired)** | `P=256` / `P=1024` (`T=1` final logit, `det=0`) | **`3,729.1`** / **`6,337.1 tok/s`** | End-to-end serving speed |
| **GPU-Resident Decode (`act=f16`)** | Text-only `B=1` / `B=4` (`UD-IQ3_XXS`) | **`193.91 tok/s`** (`B=1`) / **`491.96 tok/s`** agg (`B=4`) | End-to-end serving speed |
| **Vision ViT WMMA (`mmproj-BF16`)** | `512²` (`256` tok) / `768²` (`576` tok) / `1024²` (`1024` tok) | **`19.33 ms`** (`3.89×`) / **`49.68 ms`** (`6.15×`) / **`108.34 ms`** (`8.36×`) | Real projector encode (5-trial median) |
| **Dynamic Vision VRAM (`--vision dynamic`)** | `@576` `mmproj-BF16` (`857.61 MiB` pinned host RAM) | **`964.00 → 34.00 MiB`** (**`930.00 MiB` saved**; `0 B` persistent weight/scratch) | Real runtime `hipMemGetInfo` delta |
| **Dual-Arch Compile & Spill Audit** | `gfx1100;gfx1201` (`llvm-readobj --notes`) | **`1,852` kernels/arch, `0` spills, `0 B` scratch** | Offline ELF audit |

---

## Test Environment

- **GPU**: Single AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, `24,560 MiB` VRAM)
- **Toolchain**: Isolated ROCm 10.2 SDK (`clang++` Clang 24.0.0 HIP compiler, `hipBLASLt`, `rocBLAS`, C++20)
- **CPU Offload ISA**: Runtime-dispatched `avx512_vnni` (also supports `avx512`, `avx2`, `scalar`)
- **Primary Checkpoint**: Split GGUF `Qwen4-35B-A3B-UD-IQ3_XXS` (`40` trunk layers: `30` GDN recurrent + `10` QSA sparse attention, `256` routed experts, Layer-1 `IQ4_NL` PLE streamed from disk / optional host RAM cache, `Q6_K` LM head)
- **Vision Projector**: `mmproj-Qwen4-35B-A3B-BF16.gguf` (`447M`, `334` tensors, `qwen3vl_merger`, `861.00 MiB` file, SHA-256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e`, still images only)
- **Precision Reference**: CPU FP64 matmul oracle (`QW_FP64_MATMUL=1`, `f32` KV), `12 prompts × 256 tokens = 3,072` positions (pooled ref PPL = `3.258800`)

---

## 1. Precision (KLD / PPL vs CPU FP64)

### 1A. Prefill Quality & Paired Speed (`3,072` Rows, ref PPL = `3.2588`)

| Variant | Description | `det=1` Mean KLD | `det=1` Med KLD | `det=1` p99 KLD | Top-1 `/3072` | ΔPPL% (`det=1`) | `det=0` Mean KLD | `P=256` tok/s (paired Δ%) | `P=1024` tok/s (paired Δ%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0` | `tiled4` baseline (`f16` KV) | `0.008865` | `0.000184` | `0.12759` | `3005` | `+0.14%` | `0.010531` | `3,708.0` (ref) | `6,338.9` (ref) |
| **`P1b`** | **`output_hc + lm_head` `f16-round` (default)** | `0.008869` | **`0.000121`** | `0.12767` | `3005` | `+0.20%` | `0.010496` | `3,729.1` (`-0.26%`) | `6,337.1` (`-0.33%`) |
| `P7` | All 80 HC full FP32 (`w_down/w_up`) | `0.008156` | `0.000132` | `0.13731` | `3018` | `+0.00%` | `0.010754` | `1,560.7` (`-57.94%`) | `1,818.9` (`-71.31%`) |
| `P14` | `moe_f16=0` (`Q8_1 dp4a` MoE prefill) | `0.016427` | `0.000458` | `0.24283` | `2981` | `-0.39%` | `0.020655` | `3,635.7` (`-1.58%`) | `6,081.7` (`-4.04%`) |
| `P15` | All dense + PLE + out FP32, MoE WMMA | `0.007993` | `0.000044` | `0.13492` | `3017` | `+0.24%` | `0.007993` | `471.6` (`-87.26%`) | `478.4` (`-92.45%`) |
| `P16_f16kv` | `all_fp32` (`f16` KV ceiling) | `0.004534` | `0.000000` | `0.05049` | `3053` | `+0.34%` | `0.004534` | `297.6` (`-91.95%`) | `315.1` (`-95.01%`) |
| `P16_f32kv` | `all_fp32` + `f32` KV (sanity ceiling) | **`0.000000`** | **`0.000000`** | `0.00000` | **`3072`** | `+0.00%` | — | — | — |

*All prefill variants matched `12/12` final-token argmax predictions. Paired `Δ%` compares interleaved same-process trials against `P0`.*

### 1B. Sequential `B=1` Teacher-Forced Decode Quality (`3,072` Rows, ref PPL = `3.2588`)

| Variant | Path | KV | Mean KLD ↓ | Med KLD ↓ | p99 KLD ↓ | Top-1 `/3072` ↑ | PPL (ΔPPL%) |
|---|---|---|---:|---:|---:|---:|---:|
| `D0` | Legacy `q8_1_dp4a` | `f16` | `0.03429` | `0.00088` | `0.36666` | `2949` | `3.3063` (`+1.46%`) |
| `D3` | `HC` (80 blk) `fp32_ref` | `f16` | `0.02022` | `0.00062` | `0.28394` | `2959` | `3.2690` (`+0.31%`) |
| `D4b` | Dense `f16-round`, MoE `q8_1` | `f16` | `0.01815` | `0.00043` | `0.25687` | `2965` | `3.2832` (`+0.75%`) |
| `D5` *(sim)* | All ops incl. MoE `f16-round` (`fdot2` equiv) | `f16` | `0.00694` | `0.00006` | `0.09740` | `3026` | `3.2718` (`+0.40%`) |
| **`dec_f16`** *(integrated)* | **Default `f16_fdot2` production path** | `f16` | **`0.00519`** | **`0.00004`** | — | **`3026`** | **`+0.180%`** |
| `D6` | All ops `fp32_ref` | `f16` | `0.00408` | `0.00000` | `0.05050` | `3054` | `3.2648` (`+0.18%`) |
| `D7` | All ops `fp32_ref` | `f32` | **`8.57e-13`** | `6.11e-14` | `1.15e-11` | **`3072`** | `3.2588` (`+0.00%`) |

Switching default decode activations from `q8_1_dp4a` (`D0`) to native `f16_fdot2` (`dec_f16`) reduces mean decode KLD by **6.6×** (`0.03429 → 0.00519`) and median KLD by **22×** (`0.00088 → 0.00004`).

---

## 2. End-to-End Throughput

### 2A. Integrated `act=f16` (`f16_fdot2`) Text-Only & Harness Runs (`UD-IQ3_XXS`)

| Measurement Source | Batch | Setup | Throughput (tok/s) | Notes |
|---|---:|---|---:|---|
| 5-trial text-only server/CLI spot-check | `B=1` | GPU-resident, `graph=1`, no `--mmproj` | **`193.91`** | `-0.3%` vs `194.51` pre-mmproj baseline |
| 5-trial text-only server/CLI spot-check | `B=4` | GPU-resident, `graph=1`, no `--mmproj` | **`491.96`** agg | `+4.9%` vs `469.16` pre-mmproj baseline |
| `qwen4_elastic_test` (`C=2048`, `P=1216`, `f16` KV) | `B=1` | 100% GPU-resident reference (5 trials) | `184.23–189.15` | `ple=IQ4_NL(threads=16)`, `ple_cache_mib=8` |
| `qwen4_elastic_test` (`C=2048`, `P=1216`, `f16` KV) | `B=1` | Elastic pre-mirrored (`16/10240` evicted, coherent mailbox + HIP graph) | `180.22–185.63` | `max_logit_error=6.44e-6`, `KLD=0` |

### 2B. Baseline `D0` (`q8_1_dp4a`) vs Unfused `fp32_ref` Reference Sweep (5 Paired Trials, `P=256`, `graph=1`)

*`B=1`: 128 decode steps; `B=4`: `4 × 64` decode steps. Provided to document the cost of unfused `fp32_ref` fallback relative to `D0`.*

| Variant | `B=1` Paired `D0` (tok/s) | `B=1` Candidate (tok/s) | `B=1` Δ% | `B=4` Paired `D0` (tok/s) | `B=4` Candidate (tok/s) | `B=4` Δ% |
|---|---:|---:|---:|---:|---:|---:|
| `D1` (`output_hc + lm_head` `fp32_ref`) | `185.93` | `181.52` | `-2.42%` | `430.89` | `353.72` | `-17.70%` |
| `D3` (`HC` 80 blk `fp32_ref`) | `178.85` | `114.84` | `-35.79%` | `418.94` | `322.41` | `-22.88%` |
| `D4` (Dense trunk `fp32_ref`) | `185.05` | `92.21` | `-50.19%` | `377.58` | `181.01` | `-52.06%` |
| `D6` (All `fp32_ref`) | `173.38` | `83.73` | `-52.24%` | `430.04` | `182.65` | `-57.54%` |

---

## 3. Elastic VMM, CPU Offload & Windows-Fallback Graphs

### 3A. Live Offload & Non-Atomic Graph Parity (`qwen4_elastic_test` + `g4_infer`, `UD-IQ3_XXS`)

| Scenario | Mode / Env | Max Logit Error | Worst Cosine | Worst KLD | Status |
|---|---|---:|---:|---:| :---: |
| `elastic-pre-mirrored` | Coherent mailbox + HIP graph (`16/10240` evicted, `9` swaps, `0` D2H) | `6.44e-6` | `1.000000000` | `0` | **PASS** |
| `elastic-eager-pinned` | `G4_QWEN4_OFFLOAD_MAILBOX=0` (prefix HIP graph + eager tail) | `9.21e-4` | `0.999999999` | `1.18e-10` | **PASS** |
| `static-auto` | Non-VMM static offload, `G4_QWEN4_OFFLOAD_MAILBOX=0` (`64/10240` cold) | `1.11e-3` | `0.999999998` | `1.10e-10` | **PASS** |
| `staged-ple-graph` | `G4_QWEN4_PLE_COHERENT=0` (Windows non-atomic single HIP graph) | **`0.0`** | **`1.000000000`** | **`0`** | **PASS** |
| `g4_infer` Staged PLE smoke | `G4_QWEN4_PLE_COHERENT=0` vs `=1` (`--ple-cache-mib 64`, `24` tok greedy) | `24/24` exact (`22/23` single-graph steps, `PLE_stall_p50=0.00 us`) | — | — | **PASS** |
| `DFlash 2` + Offload / Reclaim | `verify_dflash2_offload_and_mtp` + post-reclaim (`52` swaps → `0` cold) | `B=1` `24/24`, `B=2` `16/16×2` exact; HIP graph resumed | — | — | **PASS** |

*Also passed in `2ae0e8e`: `elastic-lazy-d2h`, `elastic-vmm-64k`, `online-promo-parity`, and `mailbox-overlap-0-vs-1` (`0.0` bit-exact). See [§6](#6-known-issues--explicit-not_run-gates) for `static-manual-16`.*

### 3B. Static CPU Expert Offload Scaling (`D0` Baseline Matrix, `avx512_vnni`, 6 Threads, `512` Rows)

| Offload / Layer | `B=1` Decode tok/s (Δ%) | CPU Expert Calls | Decode vs FP64 Mean / Med KLD (Top-1 `/512`) | Prefill `T=128` tok/s (vs GPU KLD) | Prefill `T=256` tok/s (vs GPU KLD) |
|---:|---:|---:|---|---:|---:|
| `0` | `186.55` (`+0.0%`) | `0` | `0.12373` / `0.00378` (`483`) | `1,688.3` (ref) | `2,241.2` (ref) |
| `32` | `111.67` (`-40.1%`) | `20,764` | `0.09842` / `0.00383` (`471`) | `1,360.5` (`0.000000`) | `1,840.3` (`0.000000`) |
| `128` | `47.70` (`-74.4%`) | `82,876` | `0.08882` / `0.00401` (`483`) | `594.2` (`0.000000`) | `926.7` (`0.000000`) |

- **Separate `512`-row `off32` comparison (`act=f16` vs `q8_1`)**: vectorized `f16_round` CPU fallback improved `off32_f16` runtime from `49.4 s → 6.81 s` (`off32_q8`: `6.78 s`), lowered mean KLD vs GPU-resident from `0.10652 → 0.01651` (`504/512` Top-1), and lowered mean KLD vs CPU FP64 from `0.09842 → 0.02135` (`495/512` Top-1).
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

- **Dual-arch ELF spill audit (`gfx1100;gfx1201`)**: `1,852` kernels/arch (`2ae0e8e`) plus `vision_kernels.hip.o` (`38/38`) and `qwen4_35b_attn.hip.o` (`619/619`) — **`0` VGPR spills, `0` SGPR spills, `0 B` private scratch**.

---

## 6. Known Issues & Explicit `NOT_RUN` Gates

- **Known unresolved test failure (`max_logit_tol = 0.01f` retained untouched)**:
  - `qwen4_elastic_test --only static-manual-16` (`640/10240` cold, `UD-IQ3_XXS`): passes `20/20` under `G4_QWEN4_ACT_MODE=fp32` (`max_abs=1.97e-4`, `KLD=3.03e-11`). Under default `act=f16`, prefill is `0.0` bit-exact, greedy matches `20/20`, and all `B=1` samples pass (`<= 0.00694`), but `B=2` row 1 (`samples 1..8`) exceeds the strict GPU-vs-offload gate (`max_abs=0.96913`, `KLD=5.73e-4`) due to borderline FP16 rounding flips switching top-k routes.
- **`NOT_RUN` gates**:
  - **RDNA4 `gfx1201`**: Live runtime execution is `NOT_RUN` (offline compile and 0-spill audit verified; host isolated ROCm 10.2 SDK also lacks `gfx1201` Tensile/`.kpack` tables).
  - **Windows x64 MSVC / ROCm build & execution**: `NOT_RUN` on the Linux host (Clang `-Wall -Wextra -Wpedantic` syntax audit and PowerShell static validation passed; non-atomic `G4_QWEN4_PLE_COHERENT=0` and `G4_QWEN4_OFFLOAD_MAILBOX=0` paths were exercised on Linux RX 7900 XTX).
  - **Full `4 × 200K` (`800,000` live KV tokens) fill**: Admission and short-prompt multimodal/text turns passed; filling all `800,000` live tokens end-to-end is `NOT_RUN`.
  - **Additional checkpoints**: `UD-IQ4_XS` end-to-end `12 × 256` KLD matrix, real `Q8_0` `mmproj` checkpoint parity, live Qwen4 audio adapter (`qwen3a`), video (`grid_t > 1`), DeepStack layers, and Gemma 4 live `--vision dynamic` checkpoint E2E are `NOT_RUN`.
  - **Long endurance / full CTest sweep**: Non-EOS `tg=8192 × 5` endurance and full `ctest` matrix are `NOT_RUN`.
