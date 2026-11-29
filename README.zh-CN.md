# Gemma 4 26B-A4B 原生 HIP 推理引擎 — Windows x64 便携版

**语言**: [English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | **简体中文**

面向 **AMD RDNA3 (`gfx1100`, wave32)** GPU 的 **Gemma 4 26B-A4B** (`Q4_0` GGUF) 原生 Windows 64 位 HIP 移植与自包含便携版 ZIP 打包方案。

- **零草稿 / 无投机解码**: 仅使用无 MTP、无草稿模型的纯自回归解码（`draft_enabled: false`，`0` 个 MTP 张量）。
- **完整保留原生模型契约**: 完整 30 层（25 层局部 1024 滑动窗口环形缓存 + 5 层全局完整注意力）、全部 128 个路由专家（`top-8`）、原始 `Q4_0` 权重、默认 FP16 KV 缓存（支持可选 K/V 独立 KV 缓存量化 `f16`/`q8_0`/`q4_0`）、FP32 残差/归一化/RoPE/Softmax/累加/路由计算。无 CPU 卸载、无额外权重量化、无上下文截断。
- **便携构建与广泛 Gemma 4 权重兼容**: 自动检测 AMD HIP SDK / ROCm for Windows，不绑定固定 ROCm 版本或硬编码权重文件名；支持任意兼容 Gemma 4 26B-A4B `Q4_0` GGUF 及标准 Gemma 4 轮次/通道聊天模板。
- **零显存开销 GPU 采样器（默认非贪婪）**: 默认启用 100% GPU 端双遍 top-K / min-P / top-P / temperature 采样器（兼容 `--decode-graph` 图捕获，额外显存 `0 B`，单步开销 `0.4%`），同时支持 `--greedy` 确定性贪婪解码选项。
- **设备端 Paged 全局 KV 缓存与 K/V 独立量化（最高 256K 上下文）**: 可选的 64-token 共享分页全局 KV 池（`--paged-kv`、`--kv-pool-tokens <N|auto>`）在并发会话间动态共享全局 KV 容量，并在 `reset()` 时即时回收；结合 `--kv-k-format` / `--kv-v-format`（`f16`、`q8_0`、`q4_0`），单张 24 GB 显卡上 4 会话可灵活共享 **256K–474K FP16**（`524.0–524.6 tok/s`）或 **512K Q8_0**（`505.0 tok/s`）池，也可运行高达 `B=4 × 256K`（`q8_0/q4_0` 或 `q4_0/q4_0`）。
- **Windows 移植亮点**:
  - Win32 内存映射 GGUF 加载器（`CreateFileW` / `CreateFileMappingW` / `MapViewOfFile`，支持 >15 GB 权重文件）
  - `g4_engine_bench.exe` 内置纯 C++20 流式 SHA-256（无需外部哈希程序）
  - 便携版 ZIP 打包脚本（`scripts/build_windows_portable.ps1`）：一站式打包 `g4_infer.exe`、`g4_engine_bench.exe`、`g4_inspect.exe`、`g4_device_probe.exe`、HIP/rocBLAS/hipBLASLt DLL、Tensile 内核表与批处理启动器
  - GitHub Actions 工作流（`.github/workflows/build-windows-portable.yml`）自动构建 `gemma4-26b-a4b-win64-portable.zip`

---

## 执行与采样模式

### Prefill 执行模式
| 模式 | 环境变量 | 说明 |
|---|---|---|
| **默认 (`skip0`)** | *(无需设置)* | 完整双遍 (`hi + lo/256`) Dense + MoE (`BN=64`，融合 GELU→FP16 拆分) + FP16 WMMA 全局/局部注意力 (`hipBLASLt` `1982`/`1969`，FP32 Softmax 与累加)。 |
| **超高速模式 (`skip3`)** | `set G4_ULTRA_FAST=1` *(或 `set G4_FAST_WMMA_SKIP_LO=3`)* | 单遍 `hi` Dense + MoE (`BN=64`，8 KB LDS) + FP16 WMMA 全局/局部注意力。 |
| **0-Bit 精确模式 (`MODE=0`)** | `set G4_FP16_PREFILL_FAST_WMMA=0` | 与独立 FP16-KV 参考实现逐比特一致的 FP32 有序 Dense/MoE 与 FP32 注意力路径。 |

### Decode / 采样模式 (`g4_infer.exe` 与 `g4_engine_bench.exe`)
| 模式 | 命令行参数 | 说明 |
|---|---|---|
| **默认（非贪婪）** | *(默认: `--temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 42`)* | 基于 `(seed, session, position)` SplitMix64 RNG 的 GPU 端 top-K / min-P / top-P / temperature 采样器，适合翻译与自然长文生成。 |
| **贪婪模式（可选）** | `--greedy` *(或 `--temp 0`)* | 基于 Softcap logits（`30.0 * tanh(x / 30.0)`）的确定性 argmax 解码，适合精确回归验证与确定性基准测试。 |

### K/V 独立 KV 缓存量化、Paged 全局 KV 池与单卡 (24 GB) 推荐配置
- **KV 格式参数**: `--kv-format <f16|q8_0|q4_0|f32>` 同时设置 K/V（默认 `f16`）；`--kv-k-format <fmt>` 与 `--kv-v-format <fmt>` 可独立覆盖 Key 与 Value 格式（如 `--kv-k-format f16 --kv-v-format q8_0`）。
- **设备端 Paged 全局 KV 池**: `--paged-kv` 与 `--kv-pool-tokens <N|auto>` 为全部 5 个全局层分配共享的 64-token 物理页池（25 个局部 1,024 滑动窗口层保持按会话环形缓冲）。短会话仅占用实际所需页数，剩余容量可立即供长上下文会话使用，并在 `reset()` 时即时回收。
- **上下文上限**: 每会话最高支持 `262,144` (256K) token。在 Windows 桌面环境（DWM 与浏览器共用同一显卡）下，建议使用保留 `3–4 GiB` 以上余量的桌面安全配置。

| 并发 | 单会话上下文 | 推荐 KV (`K / V` 与池) | 实测显存占用 / 剩余 | 说明 |
|---:|---:|---|---:|---|
| **B=1** | 最高 **256K** (`262,144`) | **`f16 / f16`** *(默认)* | `19,462 / 5,098 MiB` | 无损 FP16 精度 + 最快原生解码 (`227.8 tok/s`)。 |
| **B=2** | 最高 **256K** (`262,144`) | **`q8_0 / q8_0`** *(桌面安全)* / **`f16 / q8_0`** *(最高质量)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0` 在 10k EN→KO 保持 `65/65` 完全一致；`q8_0/q8_0` 保留 `4.7 GiB` 余量。 |
| **B=4** | 混合最高 **256K** *(共享池)* | **`f16 / f16` + `--paged-kv --kv-pool-tokens 262144`** *(桌面)* / **`auto`** *(474K)* | `20,384 / 4,176 MiB` / `24,398 / 162 MiB` | 4 会话动态共享无损 FP16 池 (`524.0` / `524.6 tok/s`，如 `200K + 3×16K`)。 |
| **B=4** | 混合最高 **256K** *(共享池)* | **`q8_0 / q8_0` + `--paged-kv --kv-pool-tokens 524288`** *(桌面安全)* | `20,134 / 4,426 MiB` | 4 会话共享 512K Q8_0 池 (`505.0 tok/s`，如 `256K + 128K + 64K + 64K`)。 |
| **B=4** | 全并发 **200K** (`4 × 200K`) | **`q8_0 / q4_0`** *(桌面安全)* / **`q8_0 / q8_0`** *(独享 GPU)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | 4 会话同时满载 200K；`q8_0/q8_0` 汇总解码吞吐达 `508.5 tok/s`。 |
| **B=4** | 全并发 **256K** (`4 × 256K`) | **`q4_0 / q4_0`** *(桌面安全)* / **`q8_0 / q4_0`** *(独享 GPU)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | 单张 24 GB 显卡承载总计 `1,048,576` 上下文 token (`491.1` / `475.8 tok/s`)。 |

---

## 环境要求与构建 (Windows 10/11 x64)

### 运行环境（便携版 ZIP）
- 安装最新 AMD Software: Adrenalin Edition 驱动的 AMD RDNA3 `gfx1100` GPU
- Visual C++ 2022 Redistributable (x64)
- 本地权重文件: 任意兼容 Gemma 4 26B-A4B `Q4_0` GGUF

### 本地构建便携版 ZIP
需要 AMD HIP SDK / ROCm for Windows (`clang++`, `ld.lld`, `rocBLAS`, `hipBLASLt`)、CMake >= 3.25、Ninja、Python 3：

```powershell
.\scripts\build_windows_portable.ps1
# 或手动指定 HIP SDK 目录：
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```

构建产物：
- 便携目录: `dist\gemma4-26b-a4b-win64-portable\`
- 便携压缩包: `dist\gemma4-26b-a4b-win64-portable.zip`

### 运行便携版
解压 `gemma4-26b-a4b-win64-portable.zip` 后即可运行：

```bat
:: 默认模式 (skip0 + 非贪婪 GPU 采样: temp=0.3, top_k=64, top_p=0.95, min_p=0.05)
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Chinese: The meeting starts at nine tomorrow morning."

:: 4 会话共享 Paged 全局 KV 池（256K FP16 桌面安全，或 --kv-pool-tokens auto）
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144 ^
  --diagnostic run --chat --max-output 256 --text "Hello"

:: 确定性贪婪模式
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 --greedy ^
  --text "Hello"

:: 超高速 Prefill 模式 (skip3)
set G4_ULTRA_FAST=1
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Hello"

:: K/V 独立 KV 缓存量化示例（例如 B=2 256K 桌面安全配置）
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 2 --context 262144 --kv-k-format q8_0 --kv-v-format q8_0 ^
  --diagnostic run --chat --max-output 256 --text "Hello"

:: 基准测试（默认 5k token，确定性测试请附加 --greedy）
bench_gemma4.bat C:\path\to\model.gguf --greedy
```

---

## 参考基准测试与测量条件（Linux ROCm 10.2 实测）

> **测量平台说明**: 以下全部数据均在共享引擎代码库上，使用 **Linux ROCm `10.2.0a20261022`** 与独立 **AMD Radeon RX 7900 XTX (`gfx1100`, `24,560 MiB` 显存)** 实测获得（`ctest`: **28/28 PASS**）。

### 通用测试条件
- **权重文件**: Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (SHA-256 `a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891`，266 个 `Q4_0` + 392 个 `F32`，0 个 MTP 张量)
- **参数**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 真实 EN→KO P=10,000 / G=64 五次重复基准测试 (`B=1, 2, 4`)
负载：4 份真实 10,000-token 英韩翻译提示词 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`)，`--context 16384`，`--warmup 1 --repetitions 5`，`--greedy`，热平衡连续测量。

#### 默认模式 (`skip0`)
| 并发会话 | Cold Prefill (tok/s / ms) | Warm Prefill 中位数 (最小–最大, tok/s / ms) | Warm Decode 中位数 (tok/s) | 显存占用 / 剩余 |
|---:|---:|---:|---:|---:|
| B=1 | 4,151.0 (2,409.0 ms) | 4,131.7 (4,130.2–4,137.1 / 2,420.3 ms) | **214.4** | 14,662 / 9,898 MiB |
| B=2 | 4,135.2 (4,836.5 ms) | 4,111.2 (4,104.6–4,127.4 / 4,864.8 ms) | **324.9** | 15,288 / 9,272 MiB |
| B=4 | 4,114.0 (9,723.0 ms) | 4,084.7 (4,073.8–4,100.1 / 9,792.7 ms) | **434.9** | 16,542 / 8,018 MiB |

#### 超高速模式 (`G4_ULTRA_FAST=1` / `skip3`)
| 并发会话 | Cold Prefill (tok/s / ms) | Warm Prefill 中位数 (最小–最大, tok/s / ms) | Warm Decode 中位数 (tok/s) | 显存占用 / 剩余 |
|---:|---:|---:|---:|---:|
| B=1 | 6,332.4 (1,579.2 ms) | 6,298.0 (6,291.6–6,313.3 / 1,587.8 ms) | **214.8** | 14,662 / 9,898 MiB |
| B=2 | 6,329.7 (3,159.7 ms) | 6,298.6 (6,289.2–6,313.2 / 3,175.3 ms) | **325.1** | 15,288 / 9,272 MiB |
| B=4 | 6,315.5 (6,333.6 ms) | 6,280.5 (6,268.4–6,294.3 / 6,368.9 ms) | **435.1** | 16,542 / 8,018 MiB |

### 2. 128K 长上下文 Prefill 与 Decode (`P=131,072`, `G=64`, `B=1`)
- **测试条件**: `--concurrency 1 --context 131200 --prompt-tokens 131072 --generated-tokens 64 --ignore-eos --warmup 1 --repetitions 1 --greedy`。

| 模式 | Cold Prefill (tok/s / 秒) | Warm Prefill (tok/s / 秒) | 128K 深度 Decode (tok/s) | 显存占用 / 剩余 |
|---|---:|---:|---:|---:|
| **默认 (`skip0`)** | **2,400.6** (54.60 s) | **2,389.4** (54.86 s) | **130.0** | 16,906 / 7,654 MiB |
| **超高速 (`G4_ULTRA_FAST=1`)** | **2,997.0** (43.73 s) | **2,987.9** (43.87 s) | **130.4** | 16,906 / 7,654 MiB |

### 3. 20K 长文生成 Decode (`默认 skip0`)
- **测试条件**: `--ignore-eos --warmup 0 --repetitions 1 --greedy`，`P=1,024`。

| 配置 | 总生成 Token | Prefill (tok/s / 秒) | 总 Decode 吞吐 (tok/s / 总耗时) | 显存占用 / 剩余 |
|---|---:|---:|---:|---:|
| `B=1`, `G=20,000`, `--context 24576` | 20,000 tok | 4,502.0 (0.23 s) | **211.5 tok/s** (94.54 s) | 14,830 / 9,730 MiB |
| `B=4`, `G=5,000 × 4`, `--context 8192` | 20,000 tok | 4,526.1 (0.90 s) | **503.4 tok/s** (39.73 s) | 15,918 / 8,642 MiB |

### 4. 默认非贪婪 vs 贪婪解码开销 (`B=1`, `P=1,024`, `G=128`)
- **测试条件**: `--context 4096 --ignore-eos --warmup 1 --repetitions 5`，`--decode-graph`，默认 `skip0`。

| 采样模式 | Warm Decode 中位数 (tok/s) | 显存占用 (`hipMemGetInfo`) | 额外显存 |
|---|---:|---:|---:|
| **默认非贪婪** (`temp=0.3, top_k=64, top_p=0.95, min_p=0.05`) | **223.0** | 14,422 MiB | **0 MiB** |
| **贪婪 (`--greedy`)** | **223.9** | 14,422 MiB | — |

### 5. 显存占用与上下文容量 (`24,560 MiB` RX 7900 XTX)

| 配置 | 显存占用 | 剩余显存 | 相比优化前减少 |
|---|---:|---:|---:|
| `B=1`, `C=16,384` | **14,662 MiB** | 9,898 MiB | -1,024 MiB |
| `B=2`, `C=16,384` | **15,288 MiB** | 9,272 MiB | -1,034 MiB |
| `B=4`, `C=16,384` | **16,542 MiB** | 8,018 MiB | -1,050 MiB |
| `B=1`, `C=131,200` (128K) | **16,906 MiB** | 7,654 MiB | — |
| `B=4`, `C=65,536` | **20,384 MiB** | 4,176 MiB | -1,048 MiB |
| `B=4`, `C=118,528` (单卡 24 GB 最大容量) | **24,384 MiB** | 176 MiB | 每会话 +7,680 ctx |

### 6. 不同提示词长度 TTFT 曲线 (`B=1`, `G=1`, `--context 12000`, 5 次中位数)

| 提示词长度 | 默认 (`skip0`) Cold / Warm | 超高速 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 63.5 ms / **56.1 ms** (2,280 tok/s) | 45.8 ms / **38.1 ms** (3,358 tok/s) |
| 512 tok | 130.4 ms / **126.0 ms** (4,065 tok/s) | 84.6 ms / **79.7 ms** (6,426 tok/s) |
| 1,024 tok | 223.7 ms / **223.7 ms** (4,578 tok/s) | 139.0 ms / **136.9 ms** (7,479 tok/s) |
| 5,000 tok | 1,162.8 ms / **1,165.7 ms** (4,289 tok/s) | 727.9 ms / **732.4 ms** (6,827 tok/s) |
| 10,000 tok | 2,361.2 ms / **2,373.0 ms** (4,214 tok/s) | 1,516.8 ms / **1,525.5 ms** (6,555 tok/s) |

### 7. 10,000-Token EN→KO 各模式精度与速度对比 (`B=1`, `--greedy`, `01_tls_networking.txt`)
- **测试条件**: `--context 16384 --chat-user --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 1 --greedy`。

| 模式 | 10k Cold (tok/s / ms) | 10k Warm (tok/s / ms) | B=1 Decode (tok/s) | 相对 `MODE=0` 65-tok 一致 |
|---|---:|---:|---:|---:|
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,884.9 (5,305 ms) | 1,882.3 (5,313 ms) | 213.3 | 基准 (65/65) |
| **Native 默认 (`skip0`)** | **4,153.4 (2,408 ms)** | **4,146.7 (2,412 ms)** | **215.2** | **65/65 (完全一致)** |
| **Native 超高速 (`G4_ULTRA_FAST=1`)** | **6,424.5 (1,557 ms)** | **6,399.7 (1,563 ms)** | **216.7** | **54/65** |

### 8. K/V 独立 KV 缓存量化基准测试 (`默认 skip0`，`--greedy`)
- **10k EN→KO 精度与速度对比 (`B=1`, `P=10,000`, `G=64`, `C=16,384`, `01_tls_networking.txt`)**:

| KV 格式 (`K / V`) | Warm Prefill (tok/s) | Warm Decode (tok/s) | 显存占用 / 剩余 | 相对 `f16/f16` 65-tok 一致 |
|---|---:|---:|---:|---:|
| **`f16 / f16`** *(默认)* | 4,144.4 | **216.9** | 14,662 / 9,898 MiB | 基准 (65/65) |
| **`f16 / q8_0`** | 4,131.8 | **175.3** | 14,512 / 10,048 MiB | **65/65 (完全一致)** |
| **`q8_0 / q8_0`** | 4,150.2 | **174.8** | 14,366 / 10,194 MiB | 54/65 |
| **`q8_0 / q4_0`** | 4,136.6 | **169.8** | 14,288 / 10,272 MiB | 53/65 |
| **`q4_0 / q4_0`** | 4,138.5 | **170.9** | 14,212 / 10,348 MiB | 53/65 |

- **单卡 24 GB 大上下文容量与 128K 深度实测 (`--ignore-eos`, `--warmup 1 --repetitions 1`, `--greedy`)**:

| 配置 | 提示词 / 生成 | Warm Prefill (tok/s) | Warm Decode (tok/s) | 显存占用 / 剩余 |
|---|---|---:|---:|---:|
| `B=1`, `C=262,144` (256K), `f16 / f16` | `P=1,024 / G=64` | 4,648.8 | **227.8** | **19,462 / 5,098 MiB** |
| `B=2`, `C=262,144` (256K), `f16 / q8_0` | `P=1,024 / G=64` | 4,634.2 | **313.1** | **22,342 / 2,218 MiB** |
| `B=2`, `C=262,144` (256K), `q8_0 / q8_0` | `P=1,024 / G=64` | 4,631.4 | **331.7** | **19,802 / 4,758 MiB** |
| `B=4`, `C=200,000` (200K), `q8_0 / q8_0` | `P=1,024 / G=64` | 4,626.2 | **508.5** | **22,994 / 1,566 MiB** |
| `B=4`, `C=200,000` (200K), `q8_0 / q4_0` | `P=1,024 / G=64` | 4,622.9 | **476.4** | **20,892 / 3,668 MiB** |
| `B=4`, `C=262,144` (256K), `q8_0 / q4_0` | `P=1,024 / G=64` | 4,625.6 | **475.8** | **22,864 / 1,696 MiB** |
| `B=4`, `C=262,144` (256K), `q4_0 / q4_0` | `P=1,024 / G=64` | 4,613.9 | **491.1** | **20,154 / 4,406 MiB** |
| `B=1`, `C=131,200` (128K), `f16 / q8_0` | `P=131,072 / G=64` | 2,408.2 | **82.1** | **16,228 / 8,332 MiB** |
| `B=1`, `C=131,200` (128K), `q8_0 / q8_0` | `P=131,072 / G=64` | 2,402.2 | **79.9** | **15,558 / 9,002 MiB** |

- **设备端 Paged 全局 KV 缓存 (`--paged-kv`, 64-token 页, `--decode-graph`, `--greedy`)**:

| 配置 | 共享池 (页数) | Warm Prefill (tok/s) | Warm Decode (tok/s) | 显存占用 / 剩余 | 一致性 / 条件 |
|---|---|---:|---:|---:|---|
| `B=1`, `C=16,384`, `f16/f16`, `P=10,000` (连续) | — | 4,179.3 | **217.4** | 14,662 / 9,898 MiB | 基准 (`65/65`) |
| `B=1`, `C=16,384`, `f16/f16`, `P=10,000` (`--paged-kv`) | 16,384 tok (256p) | 4,171.9 | **211.8** | 14,664 / 9,896 MiB | **65/65 (完全一致)** |
| `B=4`, `C=262,144`, `f16/f16`, `--kv-pool-tokens 262144` | 262,144 tok (4,096p) | 4,661.6 | **524.0** | **20,384 / 4,176 MiB** | `P=1,024 / G=64` |
| `B=4`, `C=262,144`, `f16/f16`, `--kv-pool-tokens auto` | 474,816 tok (7,419p) | 4,650.2 | **524.6** | **24,398 / 162 MiB** | `P=1,024 / G=64` |
| `B=4`, `C=262,144`, `q8_0/q8_0`, `--kv-pool-tokens 524288` | 524,288 tok (8,192p) | 4,631.4 | **505.0** | **20,134 / 4,426 MiB** | `P=1,024 / G=64` |

> **Linux 用户**: 请参见 [`gemma4-26b-a4b`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b) 分支。
