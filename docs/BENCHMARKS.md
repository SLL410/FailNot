# FailNot Benchmarks

[← Back to README](../README.md) · [CLI Options & Env Vars →](./CLI_OPTIONS.md)

All measurements below were collected on real hardware using official Gemma 4 checkpoints with original `Q4_0` weights (Sections 1–4: Gemma 4 26B-A4B MoE with zero drafting, `0` MTP tensors, all 30 layers and 128 routed experts; Section 5: Gemma 4 31B Dense QAT across all 60 layers with native single-tensor `k_eq_v` global KV and optional `gemma4-assistant` MTP self-drafting; Section 6: Gemma 4 26B-A4B MoE with optional dedicated `gemma4-assistant` MTP self-drafting).

---

## Test Environment

| Component | Specification |
|---|---|
| **GPU** | AMD Radeon RX 7900 XTX (`gfx1100`, 24,560 MiB VRAM, standalone compute); live Radeon AI PRO R9700 (`gfx1201`, 32 GiB) execution: **`NOT_RUN`** (offline `gfx1201`-only compile & `llvm-objdump` RDNA4 WMMA ISA verified) |
| **CPU / Host RAM** | AMD Ryzen 5 9600X (6C / 12T, Zen 5, AVX-512 VNNI + AVX2), 30 GiB DDR5 |
| **Toolchain** | ROCm 10.2 (`clang++`, `rocBLAS`, `hipBLASLt`) |
| **LLM Checkpoints** | Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`Q4_0`, `0` MTP tensors); `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` (`gemma4-assistant`, `225.2 MiB`, `0 B` KV); `gemma-4-31B-it-qat-UD-Q4_K_XL.gguf` (60-layer Dense `Q4_0`, `16.09 GiB`); `mtp-gemma-4-31B-it-Q4_0.gguf` (`gemma4-assistant`, `251.9 MiB`, `0 B` KV) |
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
> - **26B-A4B MoE Regression Check (`failnot-server`, `P=15,089` FP16, `G=64`, `14,744 MiB`, 5-trial median)**: `4,305.1 tok/s` (`skip0`) / `6,672.9 tok/s` (`G4_ULTRA_FAST=1`) prefill and `208.47` / `207.98 tok/s` decode (zero regression).

---

## 6. Gemma 4 26B-A4B MoE + Dedicated MTP Speculative Assistant (`mtp-gemma-4-26B-A4B-it-Q4_0.gguf`)

All 26B+MTP measurements below were collected on live RX 7900 XTX (`gfx1100`, ROCm 10.2) using `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`13.57 GiB` `Q4_0`, 128 routed experts) and `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` (`225.2 MiB` `Q4_0` — `81.2 MiB` 4-layer body + `144.0 MiB` LM head, `0 B` extra KV — sharing target layer 28 local SWA and layer 29 dual-KV global cache). When MTP is detached, overhead is strictly **`0 B` VRAM** (`verify_work` slab `~14 MiB` is allocated lazily only on `attach_mtp()`). **Live Radeon AI PRO R9700 (`gfx1201`) runtime execution and full `4 × 200K` end-to-end fill remain `NOT_RUN`** (3-config `all`/`26b`/`31b` builds across `gfx1100;gfx1201` and offline `gfx1201` 0-spill / 4-VGPR RDNA4 WMMA ISA verified).

### A. Short-Context Decode (`failnot-server`, 5-Trial Median, `G=128`)

Measured on live `failnot-server` (`--sessions 1 --context 4096 --decode-graph --fast-attention --tiled-prefill-attention --no-prefix-cache --greedy`, `f16/f16` KV, `14,504 MiB` target-only / `14,744 MiB` with MTP). Verify uses HIP-Graph-captured grouped unique-expert **100% FP32-exact** MoE (`verify_moe_{gate_up_gelu,down}_26b`), parallel Dense FFN DAG (`dense_stream`), split-by-4 fused vec4 router+top8, cooperative single-KV-read verify attention, and non-temporal `q4_verify_lm_head_argmax_26b`. Every mode achieved **100% exact token-for-token greedy parity** vs Target `B=1`.

| Workload | Config | `two_pass` Decode (tok/s) | `G4_26B_VERIFY_FAST=1` (tok/s) | Peak (`fast_fp16`) | Speedup (`fast_fp16` vs `B=1`) | Acceptance (`α`) / Avg tok | Parity |
|---|---|---:|---:|---:|---:|---|---|
| C++20 Coding (`P=101, G=128`) | Target `B=1` (no MTP) | 239.93 | 239.93 | 240.02 | 1.00× | — / 1.00 | Reference |
| C++20 Coding (`P=101, G=128`) | Linear `K=3` (GPU Graph) | 330.70 | 340.37 | 340.99 | 1.42× | `0.752` / `3.26` | **EXACT** |
| C++20 Coding (`P=101, G=128`) | Linear `K=4` (Default) | 315.96 | 326.39 | 328.99 | 1.36× | `0.645` / `3.53` | **EXACT** |
| C++20 Coding (`P=101, G=128`) | **Linear `K=5` (GPU Graph)** | **343.31** | **355.55** | **355.70** | **1.48×** | `0.647` / **`4.23`** | **EXACT** |
| C++20 Coding (`P=101, G=128`) | Linear `K=7` (GPU Graph) | 334.70 | 345.00 | 345.46 | 1.44× | `0.541` / `4.70` | **EXACT** |
| C++20 Coding (`P=101, G=128`) | `SpineTree8` (`--mtp-tree`, `B=8`) | 325.70 | 337.06 | 337.72 | 1.40× | `0.596` / `4.54` | **EXACT** |
| C++20 Coding (`P=101, G=128`) | Linear `K=5`, `--mtp-min-prob 0.35` | — | 351.01 | 351.84 | 1.46× | `0.647` / `4.23` | **EXACT** |
| EN→KO Translation (`P=104, G=128`) | Target `B=1` (no MTP) | 239.52 | 239.52 | 239.84 | 1.00× | — / 1.00 | Reference |
| EN→KO Translation (`P=104, G=128`) | **Linear `K=3` (GPU Graph)** | **243.08** | **250.50** | **250.93** | **1.05×** | `0.583` / `2.75` | **EXACT** |
| EN→KO Translation (`P=104, G=128`) | Linear `K=4` (Default) | 216.82 | 224.99 | 225.87 | 0.94× | `0.476` / `2.88` | **EXACT** |
| EN→KO Translation (`P=104, G=128`) | Linear `K=5` (GPU Graph) | 216.80 | 224.70 | 225.39 | 0.94× | `0.453` / `3.24` | **EXACT** |
| EN→KO Translation (`P=104, G=128`) | Linear `K=5`, `--mtp-min-prob 0.35` | — | 240.72 | 240.81 | 1.01× | `0.504` / `3.24` | **EXACT** |
| EN→KO Translation (`P=104, G=128`) | `SpineTree8` (`--mtp-tree`, `B=8`) | 229.20 | 237.21 | 237.77 | 0.99× | `0.445` / `3.72` | **EXACT** |

### B. Long-Context Decode (`10K` & `15K`, `f16` & `q8_0`, `failnot-server`, 5-Trial Median, `G=64`)

Measured on `failnot-server` (`B=1`, `C=16K`, `--no-prefix-cache --greedy`, default `--prefill-chunk 1024`, `--decode-graph --fast-attention --tiled-prefill-attention`).

| Depth & Mode / KV Config | Warm Prefill (tok/s) | Warm Decode (tok/s) | Peak Decode | Speedup (vs same-KV `B=1`) | Acceptance (`α`) / Avg tok | Required VRAM | Parity |
|---|---:|---:|---:|---:|---|---:|---|
| `10K` (`P=10,000`) `f16/f16`, `skip0`, Target `B=1` | 4,423.4 | 215.44 | 216.24 | 1.00× | — / 1.00 | 14,744 MiB | Reference |
| `10K` (`P=10,000`) `f16/f16`, `skip0`, Linear `K=4` (`two_pass`) | 4,415.4 | 335.16 | 336.90 | 1.56× | `0.828` / `4.20` | 14,988 MiB | **EXACT** |
| `10K` (`P=10,000`) `f16/f16`, `skip0`, **Linear `K=4` (`fast_fp16`)** | 4,407.5 | **347.51** | **348.63** | **1.61×** | `0.828` / `4.20` | 14,988 MiB | **EXACT** |
| `10K` (`P=10,000`) `q8_0/q8_0`, `skip0`, Target `B=1` | 4,393.0 | 172.08 | 172.49 | 1.00× | — / 1.00 | 14,453 MiB | Reference |
| `10K` (`P=10,000`) `q8_0/q8_0`, `G4_ULTRA_FAST=1`, **Linear `K=4` (`fast_fp16`)** | **6,932.6** | **345.42** | **346.45** | **2.01×** | `0.828` / `4.20` | 14,697 MiB | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, Target `B=1` | 4,305.1 | 208.47 | 208.89 | 1.00× | — / 1.00 | 14,744 MiB | Reference |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, Linear `K=4` (`two_pass`) | 4,296.0 | 305.66 | 306.40 | 1.47× | `0.758` / `3.94` | 14,988 MiB | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, **Linear `K=4` (`fast_fp16`)** | 4,277.3 | **317.48** | **318.12** | **1.52×** | `0.758` / `3.94` | 14,988 MiB | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, Linear `K=5` (`fast_fp16`) | 4,275.9 | 311.14 | 311.76 | 1.49× | `0.667` / `4.20` | 14,988 MiB | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `skip0`, `SpineTree8` (`fast_fp16`) | 4,275.1 | 274.07 | 274.41 | 1.31× | `0.571` / `4.20` | 14,988 MiB | **EXACT** |
| `15K` (`P=15,089`) `f16/f16`, `G4_ULTRA_FAST=1`, Target `B=1` | **6,672.9** | 207.98 | 208.14 | 1.00× | — / 1.00 | 14,744 MiB | Reference |
| `15K` (`P=15,089`) `f16/f16`, `G4_ULTRA_FAST=1`, **Linear `K=4` (`fast_fp16`)** | **6,659.2** | **314.44** | **315.82** | **1.51×** | `0.758` / `3.94` | 14,988 MiB | **EXACT** |
| `15K` (`P=15,089`) `q8_0/q8_0`, `skip0`, Target `B=1` | 4,275.1 | 164.58 | 164.77 | 1.00× | — / 1.00 | 14,453 MiB | Reference |
| `15K` (`P=15,089`) `q8_0/q8_0`, `skip0`, **Linear `K=4` (`fast_fp16`)** | 4,273.2 | **315.62** | **316.30** | **1.92×** | `0.758` / `3.94` | 14,697 MiB | **EXACT** |
| `15K` (`P=15,089`) `q8_0/q8_0`, `G4_ULTRA_FAST=1`, **Linear `K=4` (`fast_fp16`)** | **6,650.3** | **316.12** | **316.33** | **1.92×** | `0.758` / `3.94` | 14,697 MiB | **EXACT** |

> **MoE vs Dense MTP Takeaways & Scope**:
> - Because unique active routed experts `E[U(B)]` scale with verify batch `B` on 26B-A4B MoE, **Linear `K=4` (`B=5`, default)** and **Linear `K=5` (`B=6`)** consistently beat `SpineTree8` (`B=8`) across every tested workload (reaching **`355.55 tok/s`** on C++20, **`347.51 tok/s`** at 10K, and **`317.48 tok/s`** at 15K `f16` / **`316.12 tok/s`** at 15K `q8_0` — up to **`2.01×`** over `q8_0 B=1` — all 100% exact greedy parity). On lower-acceptance Korean translation (`α ≈ 0.48–0.58`), smaller `K=3` (`250.50 tok/s`) or `--mtp-min-prob 0.35` (`240.72 tok/s`) prevents wasted unique-expert reads.
> - **Parity & Regression Gates**: `gemma4_26b_mtp_test` verifies 100% exact greedy parity across Linear `K=1..7`, `SpineTree8`, `two_pass` & `fast_fp16`, `>1024` SWA ring wrap (both chunked `local_cap=1535` and `sequential` `local_cap=1024`), paged `q8_0` KV, tight `kv_pool=64`, repeat/presence/frequency penalties, `step_burst(rem=1)`, `reset()` graph reuse, `truncate()`, `sample_prefill_logits()`, and Elastic VMM `0/128` native pointer-table execution. 31B+MTP spot-check (`41.10 tok/s` `B=1`, `144.32 tok/s` `SpineTree16 fast_fp16`, exact) confirms zero regression.
> - **Explicit `NOT_RUN` Disclosures**: Live Radeon AI PRO R9700 (`gfx1201`) runtime execution and full `4 × 200K` end-to-end fill are **`NOT_RUN`**.

---

## 7. Lossless Dual-Issue 24-Bit FP32 (`v_dual_fmac_f32`) Verify Kernels (Default `VERIFY_FAST=0`)

Default lossless verify mode (`G4_31B_VERIFY_FAST=0` / `G4_26B_VERIFY_FAST=0`) now dispatches pipelined RDNA3/RDNA4 dual-issue `v_dual_fmac_f32` pure 24-bit IEEE-754 FP32 multi-vector Q4_0 kernels (`addrspace(4)` wave-uniform `s_load_b128` scalar K$ reads for activations, coalesced 16B `uint4` weight prefetch into bank-free LDS, `rel_l2 <= 5e-7` vs FP64 oracle) strictly on `(model, B, shape)` slices proven faster than `two_pass` WMMA on 5-trial cold-VRAM RX 7900 XTX benchmarks, plus upgraded scalar-K$ VOPD LM head argmax kernels across all verify batch sizes (`31B B=5..16`, `26B B=2..8`). All `fast_fp16` (`--fast`) paths are untouched (`0` regression). **Live Radeon AI PRO R9700 (`gfx1201`) execution is `NOT_RUN`** (offline dual-arch `gfx1100;gfx1201` compile, `0` VGPR/SGPR spills & `0` private scratch across all `492` 31B + `278` 26B = `770` kernels via `llvm-readobj --notes`, and `llvm-objdump --mcpu=gfx1100/--mcpu=gfx1201` VOPD emission verified: up to `100.0%` `v_dual_fmac_f32` on `ExactTile` `B=4/8` GEMM & QKV).

### A. 5-Trial Cold-VRAM RX 7900 XTX Microbenchmark Gate (`two_pass` WMMA vs Promoted Dual-FP32)

| Model & Suite (`VERIFY_FAST=0`) | Batch `B` | Baseline `two_pass` WMMA | Promoted Dual-FP32 | Speedup / Delta | LM Head Argmax (Before → After) |
|---|---:|---:|---:|---:|---|
| **31B 60L Verify Linear** | `B=4` | `40.74 ms` | **`25.78 ms`** | **`1.58×` (`-36.7%`)** | — *(B≤4 path)* |
| **31B 60L Verify Linear** | `B=8` | `38.52 ms` | **`37.42 ms`** | **`-1.10 ms` (`-2.9%`)** | `2.8126 → 2.4112 ms` (**`-14.3%`**) |
| **31B 60L Verify Linear** | `B=16` | `48.28 ms` | `47.93 ms` *(WMMA kept)* | — | `5.0535 → 3.7369 ms` (**`-26.0%`**) |
| **26B 30L Shared Verify** | `B=4` | `4.980 ms` | **`3.903 ms`** | **`1.28×` (`-21.6%`)** | `0.9016 → 0.7982 ms` (**`-11.5%`**) |
| **26B 30L Shared Verify** | `B=5` | `4.243 ms` | **`3.480 ms`** | **`1.22×` (`-18.0%`)** | `1.0204 → 0.8240 ms` (**`-19.2%`**) |
| **26B 30L Shared Verify** | `B=6` | `3.706 ms` | **`3.229 ms`** | **`1.15×` (`-12.9%`)** | `1.3447 → 1.1523 ms` (**`-14.3%`**) |
| **26B 30L Shared Verify** | `B=8` | `3.523 ms` | **`3.486 ms`** | **`-1.1%`** | `1.5859 → 1.0741 ms` (**`-32.3%`**) |

> **Zero-Regression `fast_fp16` Spot-Check (Cold-VRAM 5-Trial Median)**: 31B `fast_fp16 x_fp16+out_fp16` `B=8: 24.33 ms` (was `24.53 ms`), `B=16: 25.57 ms` (was `25.67 ms`); 26B `fast_fp16` `B=4..8: 3.084 / 2.889 / 2.902 / 2.930 ms` (was `3.102 / 2.925 / 2.936 / 2.978 ms`).

### B. 5-Trial Live `failnot-server` RX 7900 XTX Lossless Validation (`VERIFY_FAST=0`, `--greedy --no-prefix-cache`)

Measured on live `failnot-server` (`--sessions 1`, `f16/f16` KV, `temperature=0.0`, SSE 5-trial median) with 100% character-for-character greedy parity verified against Target `B=1` on the exact same prompt and build.

| Model & Prompt | Config | Precision | Warm Prefill (tok/s) | Warm Decode (tok/s) | Peak Decode | Speedup vs `B=1` | Acceptance (`α`) / Avg tok | Parity |
|---|---|---|---:|---:|---:|---:|---|---|
| **31B** C++20 (`P=87, G=128`) | Target `B=1` | FP32 | — | `41.26` | `41.26` | `1.00×` | — / `1.00` | Reference |
| **31B** C++20 (`P=87, G=128`) | **Linear `K=5` (`B=6`)** | **Lossless 24-bit Dual-FP32** | — | **`106.50`** | **`106.58`** | **`2.58×`** | `0.655` / `4.23` | **EXACT** |
| **31B** C++20 (`P=87, G=128`) | Linear `K=7` (`B=8`) | Lossless Dual-FP32 + WMMA | — | `93.44` | `93.50` | `2.26×` | `0.546` / `4.70` | **EXACT** |
| **31B** C++20 (`P=87, G=128`) | `SpineTree16` (`B=16`) | Lossless WMMA + Dual-FP32 LM | — | `78.22` | `78.32` | `1.90×` | `0.283` / `5.08` | **EXACT** |
| **31B** C++20 (`P=87, G=128`) | `SpineTree16` (`B=16`) | `fast_fp16` *(spot-check)* | — | `133.59` | `133.80` | `3.24×` | `0.283` / `5.08` | **EXACT** |
| **31B** EN→KO (`P=99, G=128`) | Target `B=1` | FP32 | — | `41.20` | `41.21` | `1.00×` | — / `1.00` | Reference |
| **31B** EN→KO (`P=99, G=128`) | **Linear `K=5` (`B=6`)** | **Lossless 24-bit Dual-FP32** | — | **`93.86`** | **`93.88`** | **`2.28×`** | `0.605` / `3.97` | **EXACT** |
| **31B** EN→KO (`P=99, G=128`) | Linear `K=7` (`B=8`) | Lossless Dual-FP32 + WMMA | — | `82.74` | `82.75` | `2.01×` | `0.501` / `4.46` | **EXACT** |
| **31B** EN→KO (`P=99, G=128`) | `SpineTree16` (`B=16`) | Lossless WMMA + Dual-FP32 LM | — | `70.78` | `70.86` | `1.72×` | `0.264` / `4.88` | **EXACT** |
| **31B** EN→KO (`P=99, G=128`) | `SpineTree16` (`B=16`) | `fast_fp16` *(spot-check)* | — | `122.68` | `122.72` | `2.98×` | `0.264` / `4.88` | **EXACT** |
| **26B** C++20 (`P=87, G=128`) | Target `B=1` | FP32 | — | `238.54` | `238.68` | `1.00×` | — / `1.00` | Reference |
| **26B** C++20 (`P=87, G=128`) | Linear `K=3` (`B=4`) | **Lossless 24-bit Dual-FP32** | — | `338.66` | `340.34` | `1.42×` | `0.708` / `3.07` | **EXACT** |
| **26B** C++20 (`P=87, G=128`) | **Linear `K=4` (`B=5`, default)** | **Lossless 24-bit Dual-FP32** | — | **`354.08`** | **`356.25`** | **`1.48×`** | `0.702` / `3.71` | **EXACT** |
| **26B** C++20 (`P=87, G=128`) | Linear `K=5` (`B=6`) | **Lossless 24-bit Dual-FP32** | — | **`330.69`** | `332.42` | `1.39×` | `0.629` / `4.06` | **EXACT** |
| **26B** C++20 (`P=87, G=128`) | Linear `K=5` (`B=6`) | `fast_fp16` *(same-prompt)* | — | `326.90` | `328.70` | `1.37×` | `0.629` / `4.06` | **EXACT** |
| **26B** `15K` (`P=15,295, G=64`) | Target `B=1` | FP32 | `4,317.0` | `208.60` | `209.13` | `1.00×` | — / `1.00` | Reference |
| **26B** `15K` (`P=15,295, G=64`) | **Linear `K=4` (`B=5`, default)** | **Lossless 24-bit Dual-FP32** | `4,304.8` | **`301.88`** | **`303.69`** | **`1.45×`** | `0.652` / `3.50` | **EXACT** |
| **26B** `15K` (`P=15,295, G=64`) | Linear `K=4` (`B=5`) | `fast_fp16` *(same-prompt)* | `4,292.8` | `294.43` | `295.29` | `1.41×` | `0.652` / `3.50` | **EXACT** |

> **Key Live Findings**: On **31B lossless (`VERIFY_FAST=0`)**, pure 24-bit Dual-FP32 `Linear K=5` (`B=6`) reaches **`106.50 tok/s`** on C++20 (`+14.0%` over same-prompt `Linear K=7`) and **`93.86 tok/s`** on EN→KO (`+13.4%` over `Linear K=7`). On **26B lossless (`VERIFY_FAST=0`)**, default `Linear K=4` (`B=5`) reaches **`354.08 tok/s`** on C++20 and **`301.88 tok/s`** on 15K — outperforming same-prompt `fast_fp16` (`294.43 tok/s` at 15K, `326.90` vs `330.69 tok/s` at C++20 `K=5`) with full 24-bit IEEE-754 FP32 precision and **100% exact greedy parity**. Live R9700 (`gfx1201`) runtime remains **`NOT_RUN`**.
