<div align="center">

# FailNot

**面向 AMD RDNA3/RDNA4 (Linux · Windows) 的 Gemma 4 (`26B-A4B` & `31B`) 与 Qwen4 (`35B-A3B`) 原生 C++20/HIP 推理引擎**

[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows%20x64-2ea44f?style=flat-square)](#环境要求)
[![GPU](https://img.shields.io/badge/GPU-AMD%20RDNA3%2F4%20gfx1100%20%C2%B7%20gfx1201-ed1c24?style=flat-square)](#环境要求)
[![Model](https://img.shields.io/badge/Models-Gemma%204%20%26%20Qwen4--35B--A3B-4285f4?style=flat-square)](#快速开始)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[English](README.md) · [한국어](README.ko.md) · [日本語](README.ja.md) · **简体中文**

[快速开始](#快速开始) · [推荐配置](#推荐配置单卡-24-gb) · [CLI 参数与环境变量](docs/CLI_OPTIONS.md) · [Gemma 4 基准测试](docs/BENCHMARKS_GEMMA4.md) · [Qwen4 基准测试](docs/BENCHMARKS_QWEN4.md)

</div>

---

**FailNot** 在 AMD RDNA3 (`gfx1100`) 及 RDNA4 (`gfx1201`，已离线验证) GPU 上原生运行 **Gemma 4 26B-A4B MoE**（30 层：25 层 1024 局部滑动窗口环形缓存 + 5 层全局注意力，128 路由专家 `top-8`）、**Gemma 4 31B Dense**（60 层）及 **Qwen4-35B-A3B MoE**（40 主干层：30 层 GDN 循环 + 10 层 QSA 稀疏注意力，256 路由专家，分片 GGUF，Layer-1 PLE NVMe/RAM 流式加载，D5 `f16_fdot2` 解码，可选 GGUF LoRA），保持 FP32 归一化/RoPE/Softmax/累加。专用 MTP 草稿解码（`--mtp-model auto`，Gemma 4）为显式可选功能，省略时额外显存为 `+0 B`。

- **Linux · Windows 统一代码库与便携发行包**：单一 `gemma4` 分支同步提供 **Linux x64**（`gfx1100;gfx1201`, `.tar.gz`）和 **Windows x64**（`gfx1100`, `.zip`）自包含 [GitHub Releases](https://github.com/SLL410/FailNot/releases)（内置 ROCm 10.2 运行时库）。
- **OpenAI 兼容 HTTP/SSE 服务 (`failnot-server`)**：支持 `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`(200/503)、4 会话连续批处理、统一 `--fast`、Thinking 开关与 `--thinking-budget`、Gemma 4 与 Qwen4 Tool Calling、前缀缓存复用，并在 Linux（`/sys/class/kfd`）与 Windows（HIP）上自动跳过不支持的 APU 核显（`--gpu`, `--devices`, `--list-gpus`）。
- **动态 Elastic VMM 与混合卸载**：最坏显存需求超出空闲显存时，自动通过 ROCm 硬件 VMM Slab 在全局 KV 与 MoE 专家间动态共享显存（Windows WDDM 下自动安全回退至静态 Paged KV / DMA 卸载及 staged/prefix HIP Graph），CPU 端采用 AVX-512 VNNI/AVX-512/AVX2 计算。
- **可选并行原生视觉 (`--mmproj`, `--vision resident|dynamic`)**：内置 Gemma 4（`gemma4v`，`70`/`140`/`280`/`560`/`1120`）与 Qwen4（`qwen3vl_merger`，`16..4096`，默认 `576`）静态图像 27 层 ViT，支持多线程 CPU 解码（256 MiB 上限）、Varlen Packed ViT、零拷贝设备交接与多模态 KV 前缀缓存（省略时 `+0 B` 显存）。`--vision dynamic` 将权重常驻锁页内存，仅在图像编码时临时上载 GPU（Qwen4-35B 支持最多 `1,588 MiB` MoE 专家缓存 VMM 借用；Gemma 4 与非 VMM 驱动使用空闲显存 `hipMalloc`）。
- **Paged 全局 KV 与 K/V 独立量化**：64-token 共享分页全局 KV 池（`--paged-kv`, `--kv-pool-tokens <N|auto>`）、`--kv-k-format` / `--kv-v-format`（`f16`, `q8_0`, `q4_0`）及 Qwen4 可选 `--kv-transform`（`hadamard`, `bms`, `hadamard_bms`），最高支持 **256K** 上下文。

> **完整文档**
> - 全部 CLI 启动参数与 `G4_*` 环境变量参考：**[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**
> - Gemma 4 (`26B-A4B` · `31B`) RX 7900 XTX 速度与精度基准测试：**[docs/BENCHMARKS_GEMMA4.md](docs/BENCHMARKS_GEMMA4.md)**
> - Qwen4 (`35B-A3B`) RX 7900 XTX 速度、FP64 KLD、卸载与动态视觉基准测试：**[docs/BENCHMARKS_QWEN4.md](docs/BENCHMARKS_QWEN4.md)**

---

## 环境要求

- **GPU**：AMD RDNA3 `gfx1100`（如 Radeon RX 7900 XTX 24 GB；Linux 与 Windows 实机已验证）或 RDNA4 `gfx1201`（离线验证完成，实机运行 `NOT_RUN`）
- **模型**：兼容的 Gemma 4（`26B-A4B` / `31B` `Q4_0`）或 Qwen4（`35B-A3B`，请将分片 GGUF 全部放在同一目录）权重（可选：静态图像 `mmproj` GGUF、Gemma 4 `--mtp-model` GGUF、Qwen4 `--lora` GGUF）
- **预编译便携版 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))** — **无需预装 ROCm**：
  - **Linux x64**：具备 `amdgpu` 内核驱动（`/dev/kfd`），`failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable.tar.gz`
  - **Windows x64**：安装 AMD Adrenalin / HIP 驱动，`failnot-gemma4-all-gfx1100-win64-portable.zip`
- **源码构建**：
  - **Linux**：ROCm/HIP SDK（`clang++` 或 `hipcc`、`ld.lld`、`rocBLAS`、`hipBLASLt`）、CMake >= 3.25、Ninja、Python 3
  - **Windows**：ROCm 10.2+ Windows HIP SDK（`clang++`、`ld.lld.exe`、`rocBLAS`、`hipBLASLt`）、Visual Studio 2022 Build Tools（`vcvars64.bat`）、CMake >= 3.25、Ninja、Python 3

---

## 快速开始

### 方式 A：直接运行预编译便携版 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))

将 `.gguf` 模型放入 `model/` 目录（视觉投影器放入 `mmproj/`）即可无参数自动识别，也可显式传入模型路径。

#### Linux x64

```bash
tar -xzf failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable.tar.gz
cd failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable

# 查看检测到的 AMD GPU
./serve_gemma4.sh --list-gpus

# 启动 OpenAI 兼容 HTTP/SSE 服务 (http://127.0.0.1:8080，4 会话 Paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# 命令行单次推理
./run_gemma4.sh /path/to/model.gguf \
  --sessions 1 --context 16384 --chat --max-output 256 \
  --text 'Translate into Chinese: The meeting starts at nine tomorrow morning.'
```

#### Windows x64

```cmd
:: 解压 failnot-gemma4-all-gfx1100-win64-portable.zip 并在解压目录内打开终端

:: 查看检测到的 AMD GPU
serve_gemma4.bat --list-gpus

:: 启动 OpenAI 兼容 HTTP/SSE 服务 (http://127.0.0.1:8080)
serve_gemma4.bat C:\path\to\model.gguf ^
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 ^
  --paged-kv --kv-pool-tokens 262144

:: 命令行单次推理
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --chat --max-output 256 ^
  --text "Translate into Chinese: The meeting starts at nine tomorrow morning."

:: 便携版 Prefill/Decode 性能测试
bench_gemma4.bat C:\path\to\model.gguf --prompt-tokens 15000 --generated-tokens 64 --greedy
```

### 方式 B：源码编译

#### Linux

```bash
# 自动检测 ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm (默认 HIP_ARCH=gfx1100)
./tools/build.sh
ctest --test-dir build --output-on-failure

# 打包自包含 Linux 便携版
./tools/package_linux_portable.sh
```

#### Windows (PowerShell)

```powershell
# 编译可执行文件并打包 dist\failnot-gemma4-all-gfx1100-win64-portable.zip (+ .sha256)
.\tools\package_windows_portable.ps1 -HipPath "C:\path\to\rocm-10.2.0" -Models all -HipArch gfx1100
```

---

## 推荐配置（单卡 24 GB）

> [!TIP]
> 若与桌面显示器或浏览器共用 GPU，建议附加 `--vram-reserve-mib 2048`（或 `3072`–`4096`）为桌面合成器预留充足显存余量。

| 场景 | 并发 / 上下文 | 推荐参数 | 说明 |
|---|---|---|---|
| **单用户最高速度** | `B=1`, 最高 **256K** | `--sessions 1 --context 262144 --kv-format f16` | 无损 FP16，剩余显存约 5 GiB (`26B-A4B`) |
| **桌面 4 会话默认服务** | `B=4`, 混合 **256K** | `--sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144` | 4 会话动态共享无损 FP16（剩余约 4.1 GiB） |
| **大容量桌面服务** | `B=4`, 混合 **256K** | `--sessions 4 --context 262144 --kv-format q8_0 --paged-kv --kv-pool-tokens 524288` | 512K 共享 Q8_0 池（剩余约 4.4 GiB） |
| **满载 `4 × 200K` (100% GPU)** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0` *(桌面)*<br>`--sessions 4 --context 200000 --kv-format q8_0` *(独享 GPU)* | 4 会话全部 100% 驻留 GPU |
| **满载 `4 × 200K` 无损 FP16 KV** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-format f16 --paged-kv` *(自动 Elastic VMM)* | Linux 动态共享 `32 MiB` VMM Slab（Windows WDDM 自动回退静态 Paged KV / DMA） |
| **多模态视觉服务** | `B=4`, 文本 + 图像 | 附加 `--mmproj auto --vision resident` *（或 `--vision dynamic`）* | 默认 `280` tok (Gemma 4) / `576` tok (Qwen4)；`dynamic` 节省空闲显存（VMM 借用仅限 Qwen4-35B，Gemma 4 使用空闲显存 `hipMalloc`） |
| **Qwen4 `4 × 200K` + 动态视觉** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0 --kv-transform hadamard --paged-kv --mmproj auto --vision dynamic` | 空闲时保持 `0/256` 常驻，仅在图像编码期间临时借用 VMM 专家 Slab |
| **统一高速 / MTP 模式** | 任意 | 附加 `--fast`（可选 `--mtp-model auto`） | 按 Gemma 4 模型选择最优配置；省略 MTP 时 `+0 B` 显存 |
| **1.5× 高速 Prefill** | 任意 | 启动时设置 `G4_ULTRA_FAST=1` | 跳过低字节 WMMA 校正遍 (`skip3`，Gemma 4) |

全部启动参数与 `G4_*` 环境变量见 **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**，Gemma 4 基准测试见 **[docs/BENCHMARKS_GEMMA4.md](docs/BENCHMARKS_GEMMA4.md)**，Qwen4-35B-A3B 基准测试见 **[docs/BENCHMARKS_QWEN4.md](docs/BENCHMARKS_QWEN4.md)**。

---

## 许可证

FailNot 的原始代码采用 [MIT License](LICENSE) 许可。

- 内嵌汇编内核、stb_image 及源自 ggml 的代码均保留其上游许可声明：[Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- 便携包内包含的 ROCm 组件遵循各自许可证：[AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 与 Qwen4 模型权重及视觉投影器依据各自独立条款分发：[Google's Gemma 4 license](https://gemma.ai/resources/apache-2/) · Qwen4 Apache-2.0 权重条款
