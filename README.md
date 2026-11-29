# Gemma 4 26B-A4B Native HIP Engine — Windows x64 Portable

**Languages**: **English** | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

Native Windows x64 HIP port and self-contained portable ZIP packager for **Gemma 4 26B-A4B** (`Q4_0` GGUF) targeting **AMD RDNA3 (`gfx1100`, wave32)** GPUs.

- **Pure Autoregressive & Native Contract**: Zero drafting (`draft_enabled: false`, `0` MTP tensors), full 30 layers (25 local 1024-token sliding-window rings + 5 global full-attention layers), all 128 routed experts (`top-8`), original `Q4_0` weights, FP32 norm/RoPE/softmax/accumulation, no CPU offload or context truncation.
- **Device Paged Global KV Cache & Independent K/V Quantization**: Optional 64-token shared paged global KV pool (`--paged-kv`, `--kv-pool-tokens <N|auto>`) dynamically shares global KV capacity across sessions with instant reclamation on `reset()`, alongside independent `--kv-k-format` / `--kv-v-format` (`f16`, `q8_0`, `q4_0`) up to **256K** context.
- **Zero-Overhead GPU Sampler**: 100% GPU-side top-K / min-P / top-P / temperature sampler (`--decode-graph` capture-safe, `0 B` extra VRAM) enabled by default, with deterministic `--greedy` opt-in.
- **Windows Port Highlights**: Win32 memory-mapped GGUF loader (>15 GB support), built-in C++20 SHA-256, and self-contained ZIP packager (`scripts/build_windows_portable.ps1`) bundling executables, HIP/rocBLAS/hipBLASLt DLLs, Tensile kernel tables, and batch launchers. Prebuilt releases are published on [GitHub Releases](https://github.com/ALV0118/Fail-Not/releases).

---

## Execution Environment & Quick Start (Windows 10/11 x64)

### Requirements
- **GPU**: AMD RDNA3 `gfx1100` (wave32, e.g., Radeon RX 7900 XTX 24 GB) with up-to-date AMD Adrenalin driver
- **Runtime**: Visual C++ 2022 Redistributable (x64) + any compatible Gemma 4 26B-A4B `Q4_0` GGUF checkpoint
- **Building Locally**: AMD HIP SDK / ROCm for Windows (`clang++`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3

### Build Portable ZIP Locally
```powershell
.\scripts\build_windows_portable.ps1
# Or specify an explicit HIP SDK directory:
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```
Outputs: `dist\gemma4-26b-a4b-win64-portable\` and `dist\gemma4-26b-a4b-win64-portable.zip`.

### Run Portable Bundle
```bat
:: Default mode (skip0 + non-greedy GPU sampling)
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Korean: The meeting starts at nine tomorrow morning."

:: 4-session shared paged global KV pool (256K FP16 desktop-safe, or --kv-pool-tokens auto)
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144 ^
  --diagnostic run --chat --max-output 256 --text "Hello"

:: Benchmark
bench_gemma4.bat C:\path\to\model.gguf --greedy
```

### Key Runtime Modes
- **Prefill**: Default `skip0` (exact 2-pass FP16 WMMA) | `set G4_ULTRA_FAST=1` (`skip3`, 1.5× faster) | `set G4_FP16_PREFILL_FAST_WMMA=0` (0-bit exact FP32)
- **Sampling**: Default non-greedy (`--temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 42`) | `--greedy` (deterministic argmax)
- **KV Cache**: `--kv-format <f16|q8_0|q4_0>`, `--kv-k-format <fmt>`, `--kv-v-format <fmt>`, `--paged-kv --kv-pool-tokens <N|auto>`

---

## Recommended Settings (Single 24 GB GPU)

On Windows desktop (DWM + browser sharing the GPU), keep at least `3–4 GiB` free VRAM using the desktop-safe presets below.

| Batch | Target Context | Recommended Flags | Measured VRAM (Used / Free) | Notes |
|---:|---|---|---:|---|
| **B=1** | Up to **256K** | `--kv-format f16` *(default)* | `19,462 / 5,098 MiB` | Lossless FP16 + fastest native decode (`227.8 tok/s`) |
| **B=2** | Up to **256K** | `--kv-format q8_0` *(desktop)* / `--kv-k-format f16 --kv-v-format q8_0` *(quality)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0` keeps `65/65` exact greedy match on 10K EN→KO |
| **B=4** | Mixed up to **256K** *(paged)* | `--kv-format f16 --paged-kv --kv-pool-tokens 262144` *(desktop)* / `auto` *(474K)* | `20,384 / 4,176 MiB` / `24,398 / 162 MiB` | Lossless FP16 shared dynamically across 4 sessions (`524.0–524.6 tok/s`) |
| **B=4** | Mixed up to **256K** *(paged)* | `--kv-format q8_0 --paged-kv --kv-pool-tokens 524288` *(desktop)* | `20,134 / 4,426 MiB` | 512K shared Q8_0 pool across 4 sessions (`505.0 tok/s`) |
| **B=4** | Full **4 × 200K** | `--kv-k-format q8_0 --kv-v-format q4_0` *(desktop)* / `q8_0/q8_0` *(dedicated)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | All 4 sessions simultaneously at 200K (`476.4` / `508.5 tok/s`) |
| **B=4** | Full **4 × 256K** | `--kv-format q4_0` *(desktop)* / `--kv-k-format q8_0 --kv-v-format q4_0` *(dedicated)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | 1,048,576 total tokens on 1 card (`491.1` / `475.8 tok/s`) |

---

## Representative Benchmarks (Reference — Measured on Linux)

Measured on standalone **AMD Radeon RX 7900 XTX (`gfx1100`, 24,560 MiB VRAM)** running Linux ROCm on the shared engine codebase with official Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`Q4_0`, `0` MTP tensors, `--decode-graph`, `--greedy`). Test suite: `ctest` **28/28 PASS**.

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

> **Linux Users**: See the [`gemma4-26b-a4b`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b) branch and [GitHub Releases](https://github.com/ALV0118/Fail-Not/releases).
