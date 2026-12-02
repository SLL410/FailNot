<div align="center">

# FailNot

**Native C++20/HIP Inference Engine for Gemma 4 26B-A4B on AMD RDNA3 (`gfx1100`)**

[![Platform](https://img.shields.io/badge/Platform-Linux%20x64-2ea44f?style=flat-square)](#requirements)
[![GPU](https://img.shields.io/badge/GPU-AMD%20RDNA3%20gfx1100-ed1c24?style=flat-square)](#requirements)
[![Model](https://img.shields.io/badge/Model-Gemma%204%2026B--A4B%20Q4__0-4285f4?style=flat-square)](#quick-start)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**English** · [한국어](README.ko.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

[Quick Start](#quick-start) · [Recommended Settings](#recommended-settings-single-24-gb-gpu) · [CLI Options & Env Vars](docs/CLI_OPTIONS.md) · [Benchmarks](docs/BENCHMARKS.md)

</div>

---

**FailNot** runs **Gemma 4 26B-A4B** (`Q4_0` GGUF) natively on AMD RDNA3 (`gfx1100`, wave32) with zero drafting (`0` MTP tensors), all 30 layers (25 local 1024-token sliding-window rings + 5 global attention layers), all 128 routed experts (`top-8`), and FP32 norm/RoPE/softmax/accumulation.

- **OpenAI HTTP/SSE Server (`failnot-server`)**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` (200/503), 4-session continuous batching, Thinking ON/OFF with `--thinking-budget`, Gemma 4 tool calling, and prefix cache reuse.
- **Dynamic Elastic VMM & Lossless Hybrid Offload**: Automatically shares `32 MiB` ROCm hardware VMM slabs between Global KV and MoE experts when worst-case VRAM exceeds free memory (keeping `0/128` offloaded until KV demand grows, then reclaiming idle slabs back to GPU), backed by lossless FP32 AVX-512/AVX2 CPU MoE execution.
- **Opt-in Parallel Native Vision (`--mmproj`)**: 27-layer Gemma 4 ViT (`70`/`140`/`280`/`560`/`1120` tiers) with parallel CPU decode (256 MiB in-flight RGB cap), Varlen Packed ViT batching, zero-copy device handoff, and multimodal KV prefix caching (`+0 B` VRAM when omitted).
- **Paged Global KV & Independent K/V Quantization**: 64-token shared paged global KV pool (`--paged-kv`, `--kv-pool-tokens <N|auto>`) with independent `--kv-k-format` / `--kv-v-format` (`f16`, `q8_0`, `q4_0`) up to **256K** context.

> **Documentation**
> - Full CLI flag & `G4_*` environment variable reference: **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**
> - Full RX 7900 XTX benchmark tables (GPU-resident, Elastic VMM, CPU-GPU offload, Vision): **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**

---

## Requirements

- **GPU**: AMD RDNA3 `gfx1100` (wave32, e.g. Radeon RX 7900 XTX 24 GB)
- **Model**: Compatible Gemma 4 26B-A4B `Q4_0` GGUF checkpoint (plus optional `mmproj` GGUF for vision)
- **Portable Binary**: Linux x86_64 with `amdgpu` kernel driver (`/dev/kfd`) — **no ROCm installation required**
- **Source Build**: Linux ROCm/HIP SDK (`clang++` or `hipcc`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3

---

## Quick Start

### Option A: Prebuilt Portable Binary ([GitHub Releases](https://github.com/SLL410/FailNot/releases))

```bash
tar -xzf gemma4-26b-a4b-linux-x64-portable.tar.gz
cd gemma4-26b-a4b-linux-x64-portable

# Start OpenAI-compatible HTTP/SSE server (http://127.0.0.1:8080, 4-session Paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# One-shot CLI inference
./run_gemma4.sh /path/to/model.gguf \
  --sessions 1 --context 16384 --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'
```

### Option B: Build from Source

```bash
# Auto-detects ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm (default HIP_ARCH=gfx1100)
./tools/build.sh
ctest --test-dir build --output-on-failure

# Build a self-contained Linux portable archive
./tools/package_linux_portable.sh
```

---

## Recommended Settings (Single 24 GB GPU)

> [!TIP]
> When sharing the GPU with a display/compositor or browser, pass `--vram-reserve-mib 2048` (or `3072`–`4096`) to reserve extra free VRAM headroom for the desktop.

| Goal | Sessions / Context | Recommended Flags | Notes |
|---|---|---|---|
| **Fastest Single-User** | `B=1`, up to **256K** | `--sessions 1 --context 262144 --kv-format f16` | Lossless FP16, ~5 GiB free VRAM |
| **Desktop 4-Session Server** *(default)* | `B=4`, mixed **256K** | `--sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144` | Lossless FP16 shared dynamically (~4.1 GiB free VRAM) |
| **High-Capacity Desktop Server** | `B=4`, mixed **256K** | `--sessions 4 --context 262144 --kv-format q8_0 --paged-kv --kv-pool-tokens 524288` | 512K shared Q8_0 pool (~4.4 GiB free VRAM) |
| **Full `4 × 200K` (100% GPU)** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0` *(desktop)*<br>`--sessions 4 --context 200000 --kv-format q8_0` *(dedicated GPU)* | 100% GPU-resident across all 4 sessions |
| **Full `4 × 200K` Lossless FP16 KV** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-format f16 --paged-kv` *(auto Elastic VMM)* | Starts `0/128` offloaded; dynamically shares `32 MiB` VMM slabs with experts |
| **Multimodal Vision Server** | `B=4`, text + images | Add `--mmproj /path/to/mmproj.gguf --vision-max-tokens 280 --vision-batch-tokens auto` | Parallel CPU decode (256 MiB cap) + Varlen Packed ViT |
| **1.5× Faster Prefill** | Any | Prefix with `G4_ULTRA_FAST=1` | Skips low-byte WMMA correction passes (`skip3`) |

See **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)** for every CLI flag and `G4_*` variable, and **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for measured throughput and parity numbers.

---

> **Windows Users**: See the [`gemma4-26b-a4b-windows`](https://github.com/SLL410/FailNot/tree/gemma4-26b-a4b-windows) branch.

## License

FailNot's original code is licensed under the [MIT License](LICENSE).

- Embedded assembly kernel, stb_image, and code adapted from ggml retain their upstream notices: [Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- Bundled ROCm components retain their respective licenses: [AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 model weights and vision projectors are distributed separately under their own terms: [Google's Gemma 4 license](https://gemma.ai/resources/apache-2/)
