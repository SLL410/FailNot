<div align="center">

# FailNot

**Native C++20/HIP Inference Engine for Gemma 4 (`26B-A4B` & `31B`) on AMD RDNA3/RDNA4 (Linux & Windows)**

[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows%20x64-2ea44f?style=flat-square)](#requirements)
[![GPU](https://img.shields.io/badge/GPU-AMD%20RDNA3%2F4%20gfx1100%20%C2%B7%20gfx1201-ed1c24?style=flat-square)](#requirements)
[![Model](https://img.shields.io/badge/Models-Gemma%204%2026B--A4B%20%26%2031B%20Q4__0-4285f4?style=flat-square)](#quick-start)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**English** · [한국어](README.ko.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

[Quick Start](#quick-start) · [Recommended Settings](#recommended-settings-single-24-gb-gpu) · [CLI Options & Env Vars](docs/CLI_OPTIONS.md) · [Benchmarks](docs/BENCHMARKS.md)

</div>

---

**FailNot** runs **Gemma 4 26B-A4B MoE** (30 layers: 25 local 1024-token sliding-window rings + 5 global attention layers, 128 routed experts `top-8`) and **Gemma 4 31B Dense** (60 layers) natively on AMD RDNA3 (`gfx1100`) and RDNA4 (`gfx1201`, offline-verified) GPUs from `Q4_0` GGUF checkpoints with FP32 norm/RoPE/softmax/accumulation. Dedicated MTP drafting (`--mtp-model auto`) is strictly opt-in (`+0 B` VRAM when omitted).

- **Unified Linux & Windows Codebase & Portable Releases**: Single `gemma4` branch with self-contained [GitHub Releases](https://github.com/SLL410/FailNot/releases) for both **Linux x64** (`gfx1100;gfx1201`, `.tar.gz`) and **Windows x64** (`gfx1100`, `.zip`) — bundled with ROCm 10.2 runtime libraries.
- **OpenAI HTTP/SSE Server (`failnot-server`)**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` (200/503), 4-session continuous batching, unified `--fast`, Thinking ON/OFF with `--thinking-budget`, Gemma 4 tool calling, prefix cache reuse, and automatic GPU selection (`--gpu`, `--devices`, `--list-gpus`) that skips unsupported APU iGPUs on both Linux (`/sys/class/kfd`) and Windows (HIP).
- **Dynamic Elastic VMM & Lossless Hybrid Offload**: Automatically shares `32 MiB` ROCm hardware VMM slabs between Global KV and MoE experts when worst-case VRAM exceeds free memory (falling back safely to static paged KV / DMA offload on Windows WDDM), backed by lossless FP32 AVX-512 VNNI/AVX-512/AVX2 CPU MoE execution.
- **Opt-in Parallel Native Vision (`--mmproj`)**: 27-layer Gemma 4 ViT (`70`/`140`/`280`/`560`/`1120` tiers) with parallel CPU decode (256 MiB in-flight RGB cap), Varlen Packed ViT batching, zero-copy device handoff, and multimodal KV prefix caching (`+0 B` VRAM when omitted).
- **Paged Global KV & Independent K/V Quantization**: 64-token shared paged global KV pool (`--paged-kv`, `--kv-pool-tokens <N|auto>`) with independent `--kv-k-format` / `--kv-v-format` (`f16`, `q8_0`, `q4_0`) up to **256K** context.

> **Documentation**
> - Full CLI flag & `G4_*` environment variable reference: **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**
> - Full RX 7900 XTX speed & precision benchmarks (KLD / PPL vs FP32 & llama.cpp, 26B-A4B, 31B, MTP, Elastic VMM, Offload, Vision): **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**

---

## Requirements

- **GPU**: AMD RDNA3 `gfx1100` (e.g. Radeon RX 7900 XTX 24 GB; live-verified on Linux & Windows) or RDNA4 `gfx1201` (offline-verified; live runtime `NOT_RUN`)
- **Models**: Compatible Gemma 4 `26B-A4B` or `31B` `Q4_0` GGUF checkpoint (plus optional `mmproj` GGUF for vision and optional dedicated `--mtp-model` GGUF)
- **Prebuilt Portable Releases ([GitHub Releases](https://github.com/SLL410/FailNot/releases))** — **no ROCm installation required**:
  - **Linux x64**: `amdgpu` kernel driver (`/dev/kfd`), `failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable.tar.gz`
  - **Windows x64**: AMD Adrenalin / HIP GPU driver, `failnot-gemma4-all-gfx1100-win64-portable.zip`
- **Source Build**:
  - **Linux**: ROCm/HIP SDK (`clang++` or `hipcc`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3
  - **Windows**: ROCm 10.2+ Windows HIP SDK (`clang++`, `ld.lld.exe`, `rocBLAS`, `hipBLASLt`), Visual Studio 2022 Build Tools (`vcvars64.bat`), CMake >= 3.25, Ninja, Python 3

---

## Quick Start

### Option A: Prebuilt Portable Binary ([GitHub Releases](https://github.com/SLL410/FailNot/releases))

Place `.gguf` checkpoints in `model/` (and optional vision projectors in `mmproj/`) for zero-argument auto-discovery, or pass a model path explicitly.

#### Linux x64

```bash
tar -xzf failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable.tar.gz
cd failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable

# Inspect detected AMD GPUs
./serve_gemma4.sh --list-gpus

# Start OpenAI-compatible HTTP/SSE server (http://127.0.0.1:8080, 4-session Paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# One-shot CLI inference
./run_gemma4.sh /path/to/model.gguf \
  --sessions 1 --context 16384 --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'
```

#### Windows x64

```cmd
:: Extract failnot-gemma4-all-gfx1100-win64-portable.zip and open a terminal inside it

:: Inspect detected AMD GPUs
serve_gemma4.bat --list-gpus

:: Start OpenAI-compatible HTTP/SSE server (http://127.0.0.1:8080)
serve_gemma4.bat C:\path\to\model.gguf ^
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 ^
  --paged-kv --kv-pool-tokens 262144

:: One-shot CLI inference
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --chat --max-output 256 ^
  --text "Translate into Korean: The meeting starts at nine tomorrow morning."

:: Portable prefill/decode benchmark
bench_gemma4.bat C:\path\to\model.gguf --prompt-tokens 15000 --generated-tokens 64 --greedy
```

### Option B: Build from Source

#### Linux

```bash
# Auto-detects ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm (default HIP_ARCH=gfx1100)
./tools/build.sh
ctest --test-dir build --output-on-failure

# Build a self-contained Linux portable archive
./tools/package_linux_portable.sh
```

#### Windows (PowerShell)

```powershell
# Builds g4_infer, failnot-server, g4_engine_bench, g4_inspect, g4_device_probe
# and packages dist\failnot-gemma4-all-gfx1100-win64-portable.zip (+ .sha256)
.\tools\package_windows_portable.ps1 -HipPath "C:\path\to\rocm-10.2.0" -Models all -HipArch gfx1100
```

---

## Recommended Settings (Single 24 GB GPU)

> [!TIP]
> When sharing the GPU with a display/compositor or browser, pass `--vram-reserve-mib 2048` (or `3072`–`4096`) to reserve extra free VRAM headroom for the desktop.

| Goal | Sessions / Context | Recommended Flags | Notes |
|---|---|---|---|
| **Fastest Single-User** | `B=1`, up to **256K** | `--sessions 1 --context 262144 --kv-format f16` | Lossless FP16, ~5 GiB free VRAM (`26B-A4B`) |
| **Desktop 4-Session Server** *(default)* | `B=4`, mixed **256K** | `--sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144` | Lossless FP16 shared dynamically (~4.1 GiB free VRAM) |
| **High-Capacity Desktop Server** | `B=4`, mixed **256K** | `--sessions 4 --context 262144 --kv-format q8_0 --paged-kv --kv-pool-tokens 524288` | 512K shared Q8_0 pool (~4.4 GiB free VRAM) |
| **Full `4 × 200K` (100% GPU)** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0` *(desktop)*<br>`--sessions 4 --context 200000 --kv-format q8_0` *(dedicated GPU)* | 100% GPU-resident across all 4 sessions |
| **Full `4 × 200K` Lossless FP16 KV** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-format f16 --paged-kv` *(auto Elastic VMM)* | Starts `0/128` offloaded; dynamically shares `32 MiB` VMM slabs with experts on Linux (static paged KV / DMA fallback on WDDM) |
| **Multimodal Vision Server** | `B=4`, text + images | Add `--mmproj /path/to/mmproj.gguf --vision-max-tokens 280 --vision-batch-tokens auto` | Parallel CPU decode (256 MiB cap) + Varlen Packed ViT |
| **Unified Fast / MTP Mode** | Any | Add `--fast` (and optional `--mtp-model auto`) | Fastest measured profile per model; MTP stays opt-in (`+0 B` VRAM when omitted) |
| **1.5× Faster Prefill** | Any | Set `G4_ULTRA_FAST=1` | Skips low-byte WMMA correction passes (`skip3`) |

See **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)** for every CLI flag and `G4_*` variable, and **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for measured speed, parity, and precision (KLD / PPL / logit error) tables.

---

## License

FailNot's original code is licensed under the [MIT License](LICENSE).

- Embedded assembly kernel, stb_image, and code adapted from ggml retain their upstream notices: [Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- Bundled ROCm components retain their respective licenses: [AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 model weights and vision projectors are distributed separately under their own terms: [Google's Gemma 4 license](https://gemma.ai/resources/apache-2/)
