# FailNot Benchmarks

[← Back to README](../README.md) · [CLI Options & Env Vars →](./CLI_OPTIONS.md)

All measurements below were collected on real hardware using official Gemma 4 checkpoints with zero drafting (`draft_enabled: false`, `0` MTP tensors), all 30 layers, all 128 routed experts (`top-8`), and original `Q4_0` weights.

---

## Test Environment

| Component | Specification |
|---|---|
| **GPU** | AMD Radeon RX 7900 XTX (`gfx1100`, 24,560 MiB VRAM, standalone compute) |
| **CPU / Host RAM** | AMD Ryzen 5 9600X (6C / 12T, Zen 5, AVX-512 VNNI + AVX2), 30 GiB DDR5 |
| **Toolchain** | ROCm 10.2 (`clang++`, `rocBLAS`, `hipBLASLt`) |
| **LLM Checkpoint** | Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`Q4_0`, `0` MTP tensors) |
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
