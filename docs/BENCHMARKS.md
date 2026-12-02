# FailNot Benchmarks

[← Back to README](../README.md) · [CLI Options & Env Vars →](./CLI_OPTIONS.md)

All measurements below were collected on real hardware using official Gemma 4 checkpoints with original `Q4_0` weights (Sections 1–4: Gemma 4 26B-A4B MoE with zero drafting, `0` MTP tensors, all 30 layers and 128 routed experts; Section 5: Gemma 4 31B Dense QAT across all 60 layers with native single-tensor `k_eq_v` global KV and optional `gemma4-assistant` MTP self-drafting).

---

## Test Environment

| Component | Specification |
|---|---|
| **GPU** | AMD Radeon RX 7900 XTX (`gfx1100`, 24,560 MiB VRAM, standalone compute); live Radeon AI PRO R9700 (`gfx1201`, 32 GiB) execution: **`NOT_RUN`** (offline `gfx1201`-only compile & `llvm-objdump` RDNA4 WMMA ISA verified) |
| **CPU / Host RAM** | AMD Ryzen 5 9600X (6C / 12T, Zen 5, AVX-512 VNNI + AVX2), 30 GiB DDR5 |
| **Toolchain** | ROCm 10.2 (`clang++`, `rocBLAS`, `hipBLASLt`) |
| **LLM Checkpoints** | Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`Q4_0`, `0` MTP tensors); `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (60-layer Dense `Q4_0`, `16.09 GiB`); `mtp-gemma-4-31B-it-Q4_0.gguf` (`gemma4-assistant`, `251.9 MiB`, `0 B` KV) |
| **Vision Projector** | `gemma-4-26B-it-mmproj.gguf` (27-layer Gemma 4 ViT) |
| **Methodology** | Warmup + 5-trial median unless noted; greedy parity checked token-for-token against 100% GPU-resident reference |

---

## 1. 100% GPU-Resident LLM Benchmarks

Measured with `--decode-graph`, `--greedy` (except the non-greedy row), and full 128/128 experts on GPU (`offload=0`).

| Scenario | Mode / KV Config | Warm Prefill (tok/s) | Warm Decode (tok/s) | VRAM (Used / Free) | Parity / Notes |
|---|---|---:|---:|---:|---|
| `10K EN→KO` (`B=1`, `C=16K`) | Default (`skip0`), `f16/f16` | 4,131.7 | **214.4** | 14,662 / 9,898 MiB | **65/65** vs `MODE=0` (5-trial median) |
| `10K EN→KO` (`B=4`, `C=16K`) | Default (`skip0`), `f16/f16` | 4,084.7 | **434.9** | 16,542 / 8,018 MiB | 5-trial median |
| `10K EN→KO` (`B=1`, `C=16K`) | Ultra-Fast (`skip3`), `f16/f16` | **6,298.0** | **214.8** | 14,662 / 9,898 MiB | 54/65 vs `MODE=0` (5-trial median) |
| `10K EN→KO` (`B=4`, `C=16K`) | Ultra-Fast (`skip3`), `f16/f16` | **6,280.5** | **435.1** | 16,542 / 8,018 MiB | 5-trial median |
| `10K EN→KO` (`B=1`, `C=16K`) | Default, `f16/f16` + `--paged-kv` | 4,171.9 | **211.8** | 14,664 / 9,896 MiB | **65/65** exact vs contiguous |
| `10K EN→KO` (`B=1`, `C=16K`) | Default, `f16/q8_0` | 4,131.8 | **175.3** | 14,512 / 10,048 MiB | **65/65** exact vs `f16/f16` |
| `128K Context` (`B=1`, `P=131K`) | Default / Ultra-Fast, `f16/f16` | 2,389.4 / **2,987.9** | **130.0** / **130.4** | 16,906 / 7,654 MiB | 128K-depth decode |
| `20K Generation` (`B=1` / `B=4`) | Default, `f16/f16` (`P=1K`) | 4,502.0 / 4,526.1 | **211.5** / **503.4** | 14,830 / 15,918 MiB | `G=20,000` / `G=5,000×4` |
| `Paged Pool` (`B=4`, `C=256K`) | `f16/f16`, `--kv-pool-tokens 262144` | 4,661.6 | **524.0** | 20,384 / 4,176 MiB | 4,096 pages shared (`P=1K / G=64`) |
| `Paged Pool` (`B=4`, `C=256K`) | `q8_0/q8_0`, `--kv-pool-tokens 524288` | 4,631.4 | **505.0** | 20,134 / 4,426 MiB | 8,192 pages shared (`P=1K / G=64`) |
| `4 × 200K` (`B=4`, `C=200K`) | Default, `q8_0/q8_0` | 4,626.2 | **508.5** | 22,994 / 1,566 MiB | Full `4 × 200K` on 1 GPU (`P=1K / G=64`) |
| `Non-Greedy` (`B=1`, `P=1K`) | Default sampler vs `--greedy` | — | **223.0** vs 223.9 | 14,422 MiB (`+0 MiB`) | `0.4%` step overhead (`G=128`) |

---

## 2. Dynamic Elastic VMM Pool (`--elastic-offload`, Default on Auto-Offload)

When worst-case static VRAM exceeds available GPU memory, FailNot automatically creates a shared pool of `32 MiB` ROCm hardware VMM slabs (`10` physical handles per slab: `26` global KV pages or `10` MoE experts). At startup, experts remain **0/128 offloaded** on GPU until live KV usage crosses the initial mapped capacity; idle tail KV slabs are automatically reclaimed back to GPU experts after a 2-second cooldown.

### A. Real `4 × 200K f16/f16` on Single 24 GiB GPU (`elastic_vmm_test`)

Worst-case static requirement: `30,826 MiB` → Elastic VMM shares `481` slabs (`1,770` pinned + `2,070` elastic experts; `455,936` initial KV tokens before first eviction, `800,384` max KV tokens; `6,615 MiB` host mirror RAM).

| Workload | Offload State | Warm Decode (5-trial median) | Parity vs 100% GPU Ref (`241.87 tok/s`) |
|---|---|---:|---|
| Short tail-chunk prefill (`n=7 < 16`) | `0/128` resident | — | **16/16 EXACT** |
| `B=1` short decode (`P=19, G=32`) | `0/128` resident | **233.49 tok/s** | **32/32 EXACT** |
| `B=4` simultaneous decode (`P=19, G=32`) | `0/128` resident | **647.34 agg tok/s** (`161.83`/session) | **4 × 32/32 EXACT** |

> **Scope & `NOT_RUN` Gate**: The `4 × 200K f16/f16` rows above verify elastic admission, `0/128` VMM-mapped execution, and simultaneous `B=4` short-prompt decode (`P=19, G=32`). Filling all `800,000` live tokens across 4 sessions end-to-end and measuring sustained decode at full 800K depth is **`NOT_RUN`**.

### B. Dynamic Eviction → Rebalance → Cooldown Reclamation Lifecycle (`14,800 MiB` Budget)

`2 × 32K f16/f16` under `--vram-budget-mib 14800` (`40` shared slabs, `36` elastic expert slabs, `104` initial KV pages → grows session 1 to `10,240` tokens triggering `3` slab evictions = `30` experts → `23` W-TinyLFU expert swaps → session reset + 2s cooldown expiry → non-forced reclamation of all `3` slabs).

| Mirror Mode (Startup Host RAM) | Stage A: `0/128` Resident | Stage B: `3` Slabs Evicted (`30/3840` cold) | Post-Rebalance (`23` swaps) | Stage C: Reclaimed `0/128` |
|---|---:|---:|---|---:|
| **`pre-mirrored`** (`1,160 MiB`, 0-copy evict) | **234.51 tok/s** (`32/32`) | **216.45 tok/s** (`32/32`, grow `2.60s`) | **32/32 EXACT** | **233.95 tok/s** (`32/32`) |
| **`lazy-d2h`** (`11 MiB`, on-demand D2H) | **233.68 tok/s** (`32/32`) | **215.23 tok/s** (`32/32`, grow `2.62s`) | **32/32 EXACT** | **233.52 tok/s** (`32/32`) |

---

## 3. Static Hybrid CPU-GPU MoE Offload (`--offload-experts-per-layer` / `--no-elastic-offload`)

Measured via `failnot-server` (`--decode-graph` via coherent mailbox, W-TinyLFU expert rebalancing, Ryzen 5 9600X `6` threads, 5-trial median). Default mode is **lossless FP32** (`32/32` exact greedy parity); `G4_CPU_Q8_ACT=1` is an opt-in approximate integer path.

| Offload (VRAM Saved) | CPU ISA | **Lossless FP32 (Default, Exact Parity)** | Opt-in `Q8_0` (`G4_CPU_Q8_ACT=1`) |
|---|---|---:|---:|
| `k=0/128` (100% GPU) | — | **240.7 tok/s** | 240.2 tok/s |
| `k=16/128` (`-1.50 GiB`, focused) | `AVX-512` | **219.6 tok/s** (cold `175.1`) | 220.2 tok/s (cold `179.1`) |
| `k=32/128` (`-2.99 GiB`, focused) | `AVX-512` | **216.5 tok/s** (cold `136.4`) | 216.9 tok/s (cold `146.6`) |
| `k=32/128` (`-2.99 GiB`, focused) | `AVX2` | **215.0 tok/s** (cold `119.1`) | 215.7 tok/s |
| `k=32/128` (`-2.99 GiB`, mixed 512-tok) | `AVX-512` | **185.5 tok/s** (cold `140.1`) | 189.3 tok/s (cold `141.4`) |
| `k=64/128` (`-5.98 GiB`, focused) | `AVX-512` | **198.1 tok/s** (cold `97.1`) | 201.0 tok/s (cold `99.0`) |
| `k=64/128` (`-5.98 GiB`, focused) | `AVX2` | **180.5 tok/s** (cold `94.6`) | 194.9 tok/s |
| `k=64/128` (`-5.98 GiB`, mixed 512-tok) | `AVX-512` / `AVX2` | **124.0** / **114.5 tok/s** | 131.2 / 130.9 tok/s |
| `k=128/128` (100% CPU MoE) | `AVX-512` / `AVX2` | **38.3** / **32.9 tok/s** | 40.5 / 40.2 tok/s |
| `4 × 200K f16/f16` `B=4` static (`67/128`) | `AVX-512` / `AVX2` | **222.8** / **201.8 agg tok/s** | 243.4 agg tok/s *(AVX-512)* |

---

## 4. Native Vision & Parallel Multi-Image (`--mmproj`)

Measured on live `failnot-server --mmproj` (`1024×1024` PNGs, `--no-prefix-cache --greedy`, 64 output tokens, 5-trial median). Real 27-layer `mmproj` WMMA vs FP32 scalar oracle: `cosine = 0.99996422`, repeated-encode VRAM growth `0 B`.

| Workload | Prompt Tokens | Default (`skip0`) TTFT (Decode) | `G4_ULTRA_FAST=1` (`skip3`) TTFT (Decode) | Notes |
|---|---:|---:|---:|---|
| Single `1024×1024` (`280` tier) | 283 | **134.86 ms** (`235.8 tok/s`) | **106.97 ms** (`235.4 tok/s`) | Zero-copy device handoff |
| Single `1024×1024` (`560` tier) | 556 | **277.93 ms** (`228.6 tok/s`) | **229.07 ms** (`228.5 tok/s`) | Zero-copy device handoff |
| Single `1024×1024` (`1120` tier) | 1,116 | **659.98 ms** (`227.4 tok/s`) | **568.22 ms** (`227.1 tok/s`) | Zero-copy device handoff |
| **10-image packed** (`70` tier, `--vision-batch-tokens auto`) | 684 | **277.07 ms** (`230.6 tok/s`) | **215.38 ms** (`230.3 tok/s`) | Parallel CPU decode + Varlen Packed ViT |

### Memory Stability, Prefix Cache & Stress Gates

- **Multimodal Prefix Cache (`1120` tier, `ptok=1291`, `cached=1248`)**: Cold `866.58 ms` → Warm **`46.10 ms`** (**18.8×** speedup, bit-exact greedy parity).
- **Steady-State Host `VmRSS` (5 consecutive distinct `1120` PNG requests)**: `733.9 → 733.9 → 734.0 → 734.0 → 734.0 MiB` (`+0.1 MiB`, zero leak).
- **4 × 64 MP (`8000×8000` PNG) & SSE Abort Stress (`tests/track_a_stress_test.py`)**:
  - Peak live `VmRSS` delta across 609 samples (2 ms polling) with 256 MiB in-flight RGB semaphore: **`400.3 MiB`** (no multi-GiB spike).
  - Raw TCP SSE abort (`shutdown(SHUT_RDWR)` + `close()`): cancellation detected and slot released in **`51 ms`**, follow-up request returned exact reply cleanly.

---

## 5. Gemma 4 31B Dense QAT + Native `k_eq_v`, Fused WMMA & MTP Speculative Assistant

All 31B measurements below were collected on live RX 7900 XTX (`gfx1100`, multi-arch `gfx1100;gfx1201` binary) using `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (`16.09 GiB` `Q4_0`) and `mtp-gemma-4-31B-it-Q4_0.gguf` (`251.9 MiB` `Q4_0`, `0 B` KV — sharing target layers 58 & 59 KV). **Live Radeon AI PRO R9700 (`gfx1201`) execution is `NOT_RUN`** (offline `31b`-only `gfx1201` compilation and `llvm-objdump --mcpu=gfx1201` verified `1,106` RDNA4 `v_wmma_f32_16x16x16_f16` instructions).

### A. Short-Context Decode & MTP Linear vs Tree (`failnot-server` & `gemma4_31b_mtp_test`, 5-Trial Median)

Measured with `--decode-graph`, `--fast-attention`, `--no-prefix-cache`, `--greedy`, `f16/f16` `k_eq_v` KV, fused `m31b::q4_*_b1_31b` / `q4_verify_*_31b` WMMA kernels (`G4_31B_VERIFY_WMMA=1`), fused `q4_lm_head_argmax_31b`, All-in-One K-Step GPU Draft Graph (0 inter-step CPU syncs), and optional `--mtp-tree` (`batch=2` depth-parallel Top-2 speculative tree + O(1) GPU KV compaction). Both lossless `two_pass` (`G4_31B_VERIFY_FAST=0`, default) and 1-pass `fast_fp16` (`G4_31B_VERIFY_FAST=1`) achieved **100% exact token-for-token greedy parity** against target-only 31B (including `>1024`-token SWA ring-wrap rollback & tree compaction and repeat/presence/frequency penalties).

| Workload | Config | `two_pass` Decode (tok/s) | `G4_31B_VERIFY_FAST=1` (tok/s) | Speedup (`fast_fp16` vs `B=1`) | Avg tok / round | Parity |
|---|---|---:|---:|---:|---:|---|
| Tech Explanation (`G=64`, `gemma4_31b_mtp_test`) | Target `B=1` (no MTP) | 37.38 | 38.10 | 1.00× | 1.00 | Reference |
| Tech Explanation (`G=64`) | Linear `K=1` (GPU Graph) | 37.28 | 48.96 | 1.29× | — | **64/64 EXACT** |
| Tech Explanation (`G=64`) | Linear `K=3` (GPU Graph) | 56.03 | 73.04 | 1.92× | — | **64/64 EXACT** |
| Tech Explanation (`G=64`) | Linear `K=5` (GPU Graph) | 57.63 | 79.03 | 2.07× | — | **64/64 EXACT** |
| Tech Explanation (`G=64`) | Linear `K=6` (GPU Graph) | 68.12 | 85.41 | 2.24× | — | **64/64 EXACT** |
| Tech Explanation (`G=64`) | **Linear `K=7` (GPU Graph)** | **71.37** | **90.34** | **2.37×** | 3.94 | **64/64 EXACT** |
| Tech Explanation (`G=64`) | Tree `B=8` (`--mtp-tree`) | 58.34 | 78.94 | 2.07× | 3.50 | **64/64 EXACT** |
| C++20 Coding (`G=128`, `failnot-server`) | Target `B=1` (no MTP) | 37.17 | 37.67 | 1.00× | 1.00 | Reference |
| C++20 Coding (`G=128`, `failnot-server`) | Linear `K=3` | 55.68 | 72.71 | 1.93× | 3.05 | **EXACT** |
| C++20 Coding (`G=128`, `failnot-server`) | Linear `K=5` | 63.01 | 82.90 | 2.20× | 3.56 | **EXACT** |
| C++20 Coding (`G=128`, `failnot-server`) | Linear `K=6` | 65.72 | 83.64 | 2.22× | 3.66 | **EXACT** |
| C++20 Coding (`G=128`, `failnot-server`) | Linear `K=7` | 68.74 | 87.12 | 2.31× | 3.88 | **EXACT** |
| C++20 Coding (`G=128`, `failnot-server`) | **Tree `B=8` (`--mtp-tree`)** | **80.37** | **95.75** *(peak 101.5)* | **2.54×** | **4.57** | **EXACT** |
| EN→KO Translation (`G=128`, `failnot-server`) | Target `B=1` (no MTP) | 36.50 | 37.17 | 1.00× | 1.00 | Reference |
| EN→KO Translation (`G=128`, `failnot-server`) | Linear `K=3` | 50.91 | 65.88 | 1.77× | 2.70 | **EXACT** |
| EN→KO Translation (`G=128`, `failnot-server`) | Linear `K=5` | 59.00 | 76.29 | 2.05× | 3.26 | **EXACT** |
| EN→KO Translation (`G=128`, `failnot-server`) | Linear `K=6` | 63.65 | 80.95 | 2.18× | 3.53 | **EXACT** |
| EN→KO Translation (`G=128`, `failnot-server`) | **Linear `K=7`** | **64.22** | **84.24** | **2.27×** | **3.74** | **EXACT** |
| EN→KO Translation (`G=128`, `failnot-server`) | Tree `B=8` (`--mtp-tree`) | 60.94 | 77.47 | 2.08× | 3.53 | **EXACT** |

> **Linear vs Tree Selection**: Linear K-step GPU-chained Graph (`--no-mtp-tree`, default) wins on long-context (`15K`), EN→KO translation, and technical explanation, while confidence-adaptive Top-2 Tree drafting (`--mtp-tree`) wins decisively on structured C++20 code generation (`95.75` vs `87.12 tok/s`, `4.57` vs `3.88 tok/round`). Default verify precision stays lossless `two_pass` (`G4_31B_VERIFY_FAST=0`) with `G4_31B_VERIFY_FAST=1` opt-in for `+22–29%` higher decode speed.

### B. Long-Context 31B (`15K`, `k_eq_v` FP16 & Q8_0, `failnot-server`, 5-Trial Median)

Measured on `failnot-server` (`B=1`, `C=16K`, `P=15,034` tokens, `G=64`, `--no-prefix-cache --greedy`, `--prefill-chunk 512`, `--decode-graph --fast-attention`). Prior baseline (`Q4Blas31B` + legacy attention, `P=14,036`): `f16 skip0 B=1` prefill `309.6` / decode `27.94 tok/s`, best MTP `K=3` decode `53.64 tok/s`, `ULTRA_FAST` prefill `447.1–453.3 tok/s`.

| Mode / KV Config | Warm Prefill (tok/s) | Warm Decode (tok/s) | Speedup (vs same-KV `B=1`) | Acceptance (`α`) / Avg tok | Required VRAM | Parity |
|---|---:|---:|---:|---|---:|---|
| `f16/f16` (`k_eq_v`), `skip0`, Target `B=1` | 418.4 | 34.56 | 1.00× | — / 1.00 | 18,511 MiB | Reference |
| `f16/f16` (`k_eq_v`), `skip0`, Linear `K=7` (`two_pass`) | 420.5 | **75.35** | **2.18×** | `0.593` / `5.15` | 18,770 MiB | **EXACT** |
| `f16/f16` (`k_eq_v`), `skip0`, Linear `K=7` (`G4_31B_VERIFY_FAST=1`) | 422.5 | **92.54** | **2.68×** | `0.593` / `5.15` | 18,770 MiB | **EXACT** |
| `f16/f16` (`k_eq_v`), `skip0`, Tree `B=8` (`G4_31B_VERIFY_FAST=1`) | 419.5 | 79.79 | 2.31× | `0.495` / `4.47` | 18,770 MiB | **EXACT** |
| `f16/f16` (`k_eq_v`), `G4_ULTRA_FAST=1`, Target `B=1` | **681.3** | 34.50 | 1.00× | — / 1.00 | 18,511 MiB | Reference |
| `f16/f16` (`k_eq_v`), `G4_ULTRA_FAST=1`, Linear `K=7` (`fast_fp16`) | **686.0** | **92.18** | **2.67×** | `0.593` / `5.15` | 18,770 MiB | **EXACT** |
| `q8_0/q8_0` (`k_eq_v`), `skip0`, Target `B=1` | 439.9 | 35.77 | 1.00× | — / 1.00 | 17,824 MiB | Reference |
| `q8_0/q8_0` (`k_eq_v`), `skip0`, Linear `K=7` (`fast_fp16`) | 440.3 | **94.34** | **2.64×** | `0.593` / `5.15` | 18,083 MiB | **EXACT** |
| `q8_0/q8_0` (`k_eq_v`), `G4_ULTRA_FAST=1`, Linear `K=7` (`fast_fp16`) | **707.7** | **93.69** | **2.62×** | `0.593` / `5.15` | 18,083 MiB | `NOT_RUN` *(no `q8_0 ULTRA_FAST B=1` ref row)* |

> **Honest Hardware Prefill Roofline & Admission Scope**:
> - **Prefill Roofline**: Gemma 4 31B Dense performs `61.39 GFLOPs/token` (`8.05×` 26B-A4B's `7.62 GFLOPs/token`). At RX 7900 XTX's theoretical `122.8 TFLOPS` FP16 WMMA silicon peak, the absolute zero-overhead physics ceiling is `2,000 tok/s`. Fused register-dequant `q4_prefill_gemm_31b` + `q4_prefill_gate_up_gelu_31b` raised `15K` end-to-end prefill from `309.6 → 418.4–440.3 tok/s` (`skip0`, `+35–42%`) and `447.1 → 686.0–707.7 tok/s` (`G4_ULTRA_FAST=1`, `+53–56%`), while long-context decode jumped from `27.94 → 34.56–35.77 tok/s` (`B=1`) and `53.64 → 75.35` (`two_pass`) / **`92.54–94.34 tok/s`** (`G4_31B_VERIFY_FAST=1`).
> - **Long-Context Admission (`gemma4_31b_mtp_test`, inspected with `k_eq_v` + `252 MiB` MTP)**: `1×128K FP16` = `22.71 GiB` (fits 24 GiB RX 7900 XTX), `1×200K Q8_0` = `21.38 GiB` (fits 24 GiB RX 7900 XTX), `4×200K Q4_0` = `26.39 GiB` (fits 32 GiB R9700). Full live 128K/200K/4×200K end-to-end fill & decode on 31B is **`NOT_RUN`**; 26B-A4B regression spot-check (`failnot-server`, `P=15,728` FP16, `14,744 MiB`) verified `3,971.2 tok/s` (`skip0`) / `6,024.9 tok/s` (`G4_ULTRA_FAST=1`) prefill and `189.45 / 182.64 tok/s` decode (zero edits to any 26B kernel or math).
