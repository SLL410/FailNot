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

All 31B measurements below were collected on live RX 7900 XTX (`gfx1100`, multi-arch `gfx1100;gfx1201` binary) using `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (`16.09 GiB` `Q4_0`) and `mtp-gemma-4-31B-it-Q4_0.gguf` (`251.9 MiB` `Q4_0`, `0 B` KV — sharing target layers 58 & 59 KV). **Live Radeon AI PRO R9700 (`gfx1201`) execution is `NOT_RUN`** (offline `31b`-only `gfx1201` compilation, `llvm-readobj --notes` 0-spill audit across all 404 WMMA + 68 kernel + WMMA attention kernels, and `llvm-objdump --mcpu=gfx1201` verified `1,864/1,864` WMMA + `714/714` attention = 100% 4-VGPR RDNA4 `v_wmma_f32_16x16x16_f16` instructions).

### A. Short-Context Decode & MTP Linear (`K=1..15`) vs `SpineTree16` (`failnot-server`, 5-Trial Median)

Measured on live `failnot-server` (`--sessions 1 --context 4096 --decode-graph --fast-attention --no-prefix-cache --greedy`, `f16/f16` `k_eq_v` KV, `G=128`, `18,111 MiB` target-only / `18,370 MiB` with MTP). Phase-4 integrates fused `B=1..16` WMMA verify (`G4_31B_VERIFY_WMMA=1`) with 0-launch fused pre-packed FP16 activations (`x_fp16`/`out_fp16`), fused global `q_eff` emission, fused attention `out_fp16` (eliminating 60 FP32→FP16 casts), branchless VGPR-lean norms, fast direct-X non-temporal `q4_verify_lm_head_argmax_31b` with exact monotonic `tanhf` skip, HIP-Graph-captured `step_verify_tree` (`B<=16`), and 0-sync GPU-chained 7-depth 16-node `SpineTree16` drafting (`--mtp-tree`). Every mode across both lossless `two_pass` (`G4_31B_VERIFY_FAST=0`, default) and 1-pass `fast_fp16` (`G4_31B_VERIFY_FAST=1`) achieved **100% exact token-for-token greedy parity** against target-only 31B (`B=1`).

| Workload | Config | `two_pass` Decode (tok/s) | `G4_31B_VERIFY_FAST=1` (tok/s) | Peak (`fast_fp16`) | Speedup (`fast_fp16` vs `B=1`) | Acceptance (`α`) / Avg tok | Parity |
|---|---|---:|---:|---:|---:|---|---|
| C++20 Coding (`P=71, G=128`) | Target `B=1` (no MTP) | 41.24 | 41.24 | 41.26 | 1.00× | — / 1.00 | Reference |
| C++20 Coding (`P=71, G=128`) | Linear `K=7` (GPU Graph) | **93.81** | 141.50 | 141.69 | 3.43× | `0.577` / `5.08` | **EXACT** |
| C++20 Coding (`P=71, G=128`) | Linear `K=11` (GPU Graph) | — | 139.01 | 139.11 | 3.37× | `0.398` / `5.29` | **EXACT** |
| C++20 Coding (`P=71, G=128`) | Linear `K=15` (GPU Graph) | — | 130.29 | 130.43 | 3.16× | `0.300` / `5.29` | **EXACT** |
| C++20 Coding (`P=71, G=128`) | **`SpineTree16` (`--mtp-tree`, `B=16`)** | 91.70 | **152.93** | **153.12** | **3.71×** | `0.333` / **`6.05`** | **EXACT** |
| EN→KO Translation (`P=107, G=128`) | Target `B=1` (no MTP) | 41.08 | 41.08 | 41.09 | 1.00× | — / 1.00 | Reference |
| EN→KO Translation (`P=107, G=128`) | Linear `K=7` (GPU Graph) | 76.85 | 117.12 | 117.18 | 2.85× | `0.505` / `4.10` | **EXACT** |
| EN→KO Translation (`P=107, G=128`) | Linear `K=11` (GPU Graph) | — | 127.75 | 127.84 | 3.11× | `0.378` / `4.88` | **EXACT** |
| EN→KO Translation (`P=107, G=128`) | Linear `K=15` (GPU Graph) | — | 119.27 | 119.37 | 2.90× | `0.284` / `4.88` | **EXACT** |
| EN→KO Translation (`P=107, G=128`) | **`SpineTree16` (`--mtp-tree`, `B=16`)** | **78.39** | **131.96** | **132.04** | **3.21×** | `0.300` / **`5.08`** | **EXACT** |

> **Linear vs `SpineTree16` Selection**: `--mtp-tree` (`SpineTree16`) stays cleanly **opt-in** because under default lossless `two_pass` verify (`G4_31B_VERIFY_FAST=0`), Linear `K=7` edges out `SpineTree16` on C++20 (`93.81` vs `91.70 tok/s`). With `G4_31B_VERIFY_FAST=1`, `SpineTree16` wins decisively across **all** tested suites — C++20 (**`152.93`** vs `141.50 tok/s`), EN→KO (**`131.96`** vs `117.12 tok/s`), and 15K (**`93.51`** vs `82.85 tok/s`) — with **100% exact greedy parity** (verified also across `>1024`-token SWA ring-wrap rollback/compaction, repeat/presence/frequency penalties, sequential reset graph reuse, `step_burst`, and paged-KV 64-token boundaries in `gemma4_31b_mtp_test`).

### B. Long-Context 31B (`15K`, `k_eq_v` FP16 & Q8_0, `failnot-server`, 5-Trial Median)

Measured on `failnot-server` (`B=1`, `C=16K`, `P=15,117` tokens, `G=64`, `--no-prefix-cache --greedy`, default `--prefill-chunk 1024`, `--decode-graph --fast-attention`). Fused `q4_prefill_qkv_31b` (3-proj local & 2-proj `k_eq_v` global) + `N=1024` tile prefill lifted `15K` prefill from `418.4 → 505.6 tok/s` (`skip0`, `+20.8%`) and `686.0 → 881.7 tok/s` (`G4_ULTRA_FAST=1`, `+28.5%`), while Phase-4 decode optimizations lifted `B=1` from `34.56 → 37.48 tok/s` and `SpineTree16` `fast_fp16` to **`93.51 tok/s`** (`+12.9%` over same-prompt `Linear K=7`).

| Mode / KV Config | Warm Prefill (tok/s) | Warm Decode (tok/s) | Peak Decode | Speedup (vs `f16 B=1`) | Acceptance (`α`) / Avg tok | Required VRAM | Parity |
|---|---:|---:|---:|---:|---|---:|---|
| `f16/f16` (`k_eq_v`), `skip0`, Target `B=1` | **505.6** | 37.48 | 37.50 | 1.00× | — / 1.00 | 18,591 MiB | Reference |
| `f16/f16` (`k_eq_v`), `skip0`, Linear `K=7` (`two_pass`) | 504.4 | 56.68 | 56.71 | 1.51× | `0.336` / `3.32` | 18,850 MiB | **EXACT** |
| `f16/f16` (`k_eq_v`), `skip0`, Linear `K=7` (`G4_31B_VERIFY_FAST=1`) | 504.1 | 82.85 | 82.90 | 2.21× | `0.336` / `3.32` | 18,850 MiB | **EXACT** |
| `f16/f16` (`k_eq_v`), `skip0`, **`SpineTree16` (`G4_31B_VERIFY_FAST=1`)** | 503.7 | **93.51** | **93.53** | **2.49×** | `0.218` / **`4.20`** | 18,850 MiB | **EXACT** |
| `f16/f16` (`k_eq_v`), `G4_ULTRA_FAST=1`, Linear `K=7` (`fast_fp16`) | **881.7** | 78.66 | 78.70 | 2.10× | `0.312` / `3.15` | 18,850 MiB | Exact vs `SpineTree16` |
| `f16/f16` (`k_eq_v`), `G4_ULTRA_FAST=1`, **`SpineTree16` (`fast_fp16`)** | **881.7** | **93.46** | **93.51** | **2.49×** | `0.218` / **`4.20`** | 18,850 MiB | **EXACT** *(vs `K=7`)* |
| `q8_0/q8_0` (`k_eq_v`), `G4_ULTRA_FAST=1`, Linear `K=7` (`fast_fp16`) | **879.4** | 82.21 | 82.28 | 2.19× | `0.336` / `3.32` | 18,155 MiB | Exact vs `SpineTree16` |
| `q8_0/q8_0` (`k_eq_v`), `G4_ULTRA_FAST=1`, **`SpineTree16` (`fast_fp16`)** | **879.3** | **92.91** | **93.01** | **2.48×** | `0.218` / **`4.20`** | 18,155 MiB | **EXACT** *(vs `K=7`)* |

> **Honest Hardware Prefill Roofline, Admission & Regression Scope**:
> - **Prefill Roofline**: Gemma 4 31B Dense performs `61.39 GFLOPs/token` (`8.05×` 26B-A4B's `7.62 GFLOPs/token`). At RX 7900 XTX's theoretical `122.8 TFLOPS` FP16 WMMA silicon peak, the absolute zero-overhead physics ceiling is `2,000 tok/s`. Fused register-dequant `q4_prefill_qkv_31b` + `q4_prefill_gemm_31b` + `q4_prefill_gate_up_gelu_31b` (`N=1024` chunking) raised `15K` end-to-end prefill from the original `Q4Blas31B` baseline `309.6 → 505.6 tok/s` (`skip0`, `+63.3%`) and `447.1 → 881.7 tok/s` (`G4_ULTRA_FAST=1`, `+97.2%`).
> - **Long-Context Admission (`gemma4_31b_mtp_test`, inspected with `k_eq_v` + `252 MiB` MTP + `max(1×72, 16×32)` attention workspace)**: `1×128K FP16` = **`22.69 GiB`** (down from `22.71 GiB`, fits 24 GiB RX 7900 XTX), `1×200K Q8_0` = **`21.37 GiB`** (down from `21.38 GiB`, fits 24 GiB RX 7900 XTX), `4×200K Q4_0` = **`26.37 GiB`** (down from `26.39 GiB`, fits 32 GiB R9700). Full live 128K/200K/4×200K end-to-end fill & decode on 31B is **`NOT_RUN`**.
> - **26B-A4B MoE Regression Check (`failnot-server`, `P=15,117` FP16, `G=64`, `14,744 MiB`, 5-trial median)**: `4,270.5 tok/s` (`skip0`) / `6,674.0 tok/s` (`G4_ULTRA_FAST=1`) prefill and `207.79` / `207.68 tok/s` decode (zero regression; zero edits to any 26B file).
