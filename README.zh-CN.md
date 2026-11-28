# Gemma 4 26B-A4B 原生 HIP 推理引擎 — Windows x64 便携版

**语言**: [English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | **简体中文**

面向 **AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** 的 **Gemma 4 26B-A4B** (`Q4_0` GGUF) 原生 Windows 64 位 HIP 移植与独立便携 ZIP 打包分支。

- **无草稿 / 无投机解码**: 仅使用标准贪婪自回归解码（`draft_enabled: false`，`0` 个 MTP 张量）。
- **完整保留原始模型结构**: 全部 30 层（25 层 1024 滑动窗口环形缓存局部注意力 + 5 层全局注意力）、全部 128 路由专家（`top-8`）、原始 `Q4_0` 权重、FP16 KV 缓存及 FP32 残差/归一化/RoPE/Softmax/累加/路由计算。无 CPU 卸载、无额外权重压缩、无上下文截断。
- **Windows 移植特性**:
  - Win32 内存映射 GGUF 加载器（`CreateFileW` / `CreateFileMappingW` / `MapViewOfFile`，支持 >15 GB 模型文件）
  - `g4_engine_bench.exe` 内置纯 C++20 流式 SHA-256（无需外部哈希程序）
  - 便携 ZIP 打包脚本（`scripts/build_windows_portable.ps1`）：自动打包 `g4_infer.exe`、`g4_engine_bench.exe`、`g4_inspect.exe`、`g4_device_probe.exe`、HIP/rocBLAS/hipBLASLt DLL、Tensile 内核库及批处理启动器
  - GitHub Actions 工作流（`.github/workflows/build-windows-portable.yml`）：自动构建并上传 `gemma4-26b-a4b-win64-portable.zip`

---

## 预填充（Prefill）运行模式

| 模式 | 环境变量 | 说明 |
|---|---|---|
| **默认模式 (`skip0`)** | *(无需设置)* | Full 2-pass (`hi + lo/256`) Dense + MoE（`BN=64`，融合 GELU→FP16 拆分）+ FP16 WMMA Global/Local Attention（`hipBLASLt` `1982`/`1969`，FP32 Softmax 与累加）。 |
| **极速模式 (`skip3`)** | `set G4_ULTRA_FAST=1` *(或 `set G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE（`BN=64`，8 KB LDS）+ FP16 WMMA Global/Local Attention。 |
| **0-Bit 精确模式 (`MODE=0`)** | `set G4_FP16_PREFILL_FAST_WMMA=0` | 与独立 FP16-KV 基准逐比特一致的 FP32 有序 Dense/MoE 与 FP32 注意力路径。 |

---

## 运行环境与编译（Windows 10/11 x64）

### 运行要求（便携 ZIP）
- AMD Radeon RX 7900 XTX (`gfx1100`) 及最新版 AMD Software: Adrenalin Edition 驱动
- Visual C++ 2022 Redistributable (x64)
- 本地模型文件：`gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`

### 在 Windows 本地构建便携 ZIP
需安装 AMD HIP SDK / ROCm for Windows（含 `clang++`、`ld.lld`、`rocBLAS`、`hipBLASLt`）、CMake >= 3.25、Ninja 与 Python 3：

```powershell
.\scripts\build_windows_portable.ps1
# 或手动指定 HIP SDK 目录：
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```

生成产物：
- 便携目录：`dist\gemma4-26b-a4b-win64-portable\`
- 便携压缩包：`dist\gemma4-26b-a4b-win64-portable.zip`

### 运行便携包
解压 `gemma4-26b-a4b-win64-portable.zip` 后运行：

```bat
:: 默认模式 (skip0, 高精度)
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Korean: The meeting starts at nine tomorrow morning."

:: 极速模式 (skip3)
set G4_ULTRA_FAST=1
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Hello"

:: 基准测试（默认 5,000 token，可追加参数）
bench_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf
```

---

## 参考基准测试与测试条件

> **平台验证说明**：以下全部实测数据均在 **Linux ROCm `10.2.0a20261022`** + 单卡 **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB VRAM)** 上基于同一套核心引擎代码测得（`ctest`: 25/25 PASS）。Windows 原生二进制编译及 Windows 实机性能在 Linux 主机上为 `NOT_RUN`，需在 Windows 实机或 `.github/workflows/build-windows-portable.yml` 中验证。

### 通用测试条件
- **模型文件**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`（SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`，266 `Q4_0` + 392 `F32`，0 MTP 张量）
- **参数**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 真实 EN→KO P=10,000 / G=64 五次重复实测（`B=1, 2, 4`, Linux ROCm 10.2）
负载：4 篇真实 10,000-token 翻译文档（`tools/fixtures/translation_en_ko_p10k/`，`--chat-user`），`--context 16384`，`--warmup 1 --repetitions 5`。

#### 默认模式 (`skip0`)
| 并发会话 | Cold Prefill (tok/s / ms) | Warm Prefill 中位数 (最小–最大, tok/s / ms) | Warm Decode 中位数 (tok/s) |
|---:|---:|---:|---:|
| B=1 | 4,176.8 (2,394.2 ms) | 4,168.7 (4,161.3–4,173.7 / 2,398.8 ms) | **216.9** |
| B=2 | 4,166.2 (4,800.5 ms) | 4,147.7 (4,140.3–4,160.1 / 4,822.0 ms) | **320.8** |
| B=4 | 4,141.7 (9,657.8 ms) | 4,116.7 (4,108.0–4,134.7 / 9,716.6 ms) | **440.3** |

#### 极速模式 (`G4_ULTRA_FAST=1` / `skip3`)
| 并发会话 | Cold Prefill (tok/s / ms) | Warm Prefill 中位数 (最小–最大, tok/s / ms) | Warm Decode 中位数 (tok/s) |
|---:|---:|---:|---:|
| B=1 | 6,352.3 (1,574.2 ms) | 6,342.6 (6,338.9–6,355.0 / 1,576.6 ms) | **216.2** |
| B=2 | 6,359.3 (3,145.0 ms) | 6,345.0 (6,332.7–6,351.1 / 3,152.1 ms) | **320.1** |
| B=4 | 6,343.5 (6,305.7 ms) | 6,319.7 (6,315.8–6,335.4 / 6,329.4 ms) | **439.8** |

### 2. 不同提示长度 TTFT 曲线（`B=1`, `G=1`, `--context 12000`, 五次中位数, Linux ROCm 10.2）

| 提示长度 | 默认模式 (`skip0`) Cold / Warm | 极速模式 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 3. 5,000-Token EN→KO 精度与速度对比 vs `llama.cpp`（`B=1`, 相同 5,000 Token ID, Linux ROCm 10.2）

| 引擎 / 模式 | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 Decode (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65-tok 一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | 一致 | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | 一致 | 10/10 | 65/65 |
| **Native 默认 (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **一致** | **10/10** | **65/65** |
| **Native 极速 (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **一致** | **10/10** | **65/65** |

### 未执行项 (`NOT_RUN`)
- Windows 实机 HIP SDK 编译与性能实测：`NOT_RUN`（Linux 主机）
- P=10,000/G=5,000 长生成门控与 4 路 200k 并发常驻门控：`NOT_RUN`

> **Linux 用户**: 请查看 [`gemma4-26b-a4b`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b) 分支。
