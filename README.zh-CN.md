<div align="center">

# FailNot

**面向 AMD RDNA3 (`gfx1100`) 的 Gemma 4 26B-A4B 原生 C++20/HIP 推理引擎**

[![Platform](https://img.shields.io/badge/Platform-Linux%20x64-2ea44f?style=flat-square)](#环境要求)
[![GPU](https://img.shields.io/badge/GPU-AMD%20RDNA3%20gfx1100-ed1c24?style=flat-square)](#环境要求)
[![Model](https://img.shields.io/badge/Model-Gemma%204%2026B--A4B%20Q4__0-4285f4?style=flat-square)](#快速开始)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[English](README.md) · [한국어](README.ko.md) · [日本語](README.ja.md) · **简体中文**

[快速开始](#快速开始) · [推荐配置](#推荐配置单卡-24-gb) · [CLI 参数与环境变量](docs/CLI_OPTIONS.md) · [性能基准测试](docs/BENCHMARKS.md)

</div>

---

**FailNot** 在 **AMD RDNA3 (`gfx1100`, wave32)** GPU 上以纯自回归方式原生运行 **Gemma 4 26B-A4B** (`Q4_0` GGUF)，零草稿解码（`0` 个 MTP 张量），完整保留 30 层（25 层 1024 局部滑动窗口环形缓存 + 5 层全局注意力）、128 路由专家（`top-8`）及 FP32 归一化/RoPE/Softmax/累加。

- **OpenAI 兼容 HTTP/SSE 服务 (`failnot-server`)**: 支持 `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`(200/503)、4 会话连续批处理、Thinking 开关与 `--thinking-budget`、Gemma 4 Tool Calling 及前缀缓存复用。
- **动态 Elastic VMM 与无损 CPU-GPU 混合卸载**: 最坏显存需求超出空闲显存时，自动通过 `32 MiB` ROCm 硬件 VMM Slab 在全局 KV 与 MoE 专家间动态共享显存（启动时 `0/128` 驻留 GPU，按需驱逐并空闲自动回收），CPU 端默认采用无损 FP32 AVX-512/AVX2 计算。
- **可选并行原生视觉 (`--mmproj`)**: 内置 27 层 Gemma 4 ViT（`70`/`140`/`280`/`560`/`1120` 档位），支持多线程 CPU 解码（256 MiB 内存上限）、Varlen Packed ViT 打包批处理、零拷贝设备交接与多模态 KV 前缀缓存（省略时 `+0 B` 显存）。
- **Paged 全局 KV 与 K/V 独立量化**: 64-token 共享分页全局 KV 池（`--paged-kv`, `--kv-pool-tokens <N|auto>`）及 `--kv-k-format` / `--kv-v-format`（`f16`, `q8_0`, `q4_0`），最高支持 **256K** 上下文。

> **完整文档**
> - 全部 CLI 启动参数与 `G4_*` 环境变量参考：**[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**
> - RX 7900 XTX 完整基准测试（纯 GPU、Elastic VMM、混合卸载、视觉）：**[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**

---

## 环境要求

- **GPU**: AMD RDNA3 `gfx1100` (wave32，如 Radeon RX 7900 XTX 24 GB)
- **模型**: 兼容的 Gemma 4 26B-A4B `Q4_0` GGUF 权重（视觉模式另需 `mmproj` GGUF）
- **Linux 便携版**: 具备 `amdgpu` 内核驱动（`/dev/kfd`）的 Linux x86_64 — **无需预装 ROCm**
- **源码构建**: 标准 Linux ROCm/HIP SDK（`clang++` 或 `hipcc`、`ld.lld`、`rocBLAS`、`hipBLASLt`）、CMake >= 3.25、Ninja、Python 3

---

## 快速开始

### 方式 A：直接运行预编译便携版 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))

```bash
tar -xzf gemma4-26b-a4b-linux-x64-portable.tar.gz
cd gemma4-26b-a4b-linux-x64-portable

# 启动 OpenAI 兼容 HTTP/SSE 服务 (http://127.0.0.1:8080，4 会话 Paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# 命令行单次推理
./run_gemma4.sh /path/to/model.gguf \
  --sessions 1 --context 16384 --chat --max-output 256 \
  --text 'Translate into Chinese: The meeting starts at nine tomorrow morning.'
```

### 方式 B：源码编译

```bash
# 自动检测 ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm (默认 HIP_ARCH=gfx1100)
./tools/build.sh
ctest --test-dir build --output-on-failure

# 打包自包含 Linux 便携版
./tools/package_linux_portable.sh
```

---

## 推荐配置（单卡 24 GB）

> [!TIP]
> 若与桌面显示器或浏览器共用 GPU，建议附加 `--vram-reserve-mib 2048`（或 `3072`–`4096`）为桌面合成器预留充足显存余量。

| 场景 | 并发 / 上下文 | 推荐参数 | 说明 |
|---|---|---|---|
| **单用户最高速度** | `B=1`, 最高 **256K** | `--sessions 1 --context 262144 --kv-format f16` | 无损 FP16，剩余显存约 5 GiB |
| **桌面 4 会话默认服务** | `B=4`, 混合 **256K** | `--sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144` | 4 会话动态共享无损 FP16（剩余约 4.1 GiB） |
| **大容量桌面服务** | `B=4`, 混合 **256K** | `--sessions 4 --context 262144 --kv-format q8_0 --paged-kv --kv-pool-tokens 524288` | 512K 共享 Q8_0 池（剩余约 4.4 GiB） |
| **满载 `4 × 200K` (100% GPU)** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0` *(桌面)*<br>`--sessions 4 --context 200000 --kv-format q8_0` *(独享 GPU)* | 4 会话全部 100% 驻留 GPU |
| **满载 `4 × 200K` 无损 FP16 KV** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-format f16 --paged-kv` *(自动 Elastic VMM)* | 启动 `0/128` 驻留，按需共享 `32 MiB` VMM Slab |
| **多模态视觉服务** | `B=4`, 文本 + 图像 | 附加 `--mmproj /path/to/mmproj.gguf --vision-max-tokens 280 --vision-batch-tokens auto` | 并行 CPU 解码（256 MiB 上限）+ Varlen Packed ViT |
| **1.5× 高速 Prefill** | 任意 | 启动时设置 `G4_ULTRA_FAST=1` | 跳过低字节 WMMA 校正遍 (`skip3`) |

全部启动参数与 `G4_*` 环境变量见 **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**，详细实测数据见 **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**。

---

> **Windows 用户**: 请参见 [`gemma4-26b-a4b-windows`](https://github.com/SLL410/FailNot/tree/gemma4-26b-a4b-windows) 分支。

## 许可证

FailNot 的原始代码采用 [MIT License](LICENSE) 许可。

- 内嵌汇编内核、stb_image 及源自 ggml 的代码均保留其上游许可声明：[Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- 便携包内包含的 ROCm 组件遵循各自许可证：[AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 模型权重与视觉投影器依据各自独立条款分发：[Google's Gemma 4 license](https://gemma.ai/resources/apache-2/)
