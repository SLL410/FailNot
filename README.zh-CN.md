# Gemma 4 26B-A4B 原生 HIP 推理引擎 — Windows x64 便携版

**语言**: [English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | **简体中文**

面向 **AMD RDNA3 (`gfx1100`, wave32)** GPU 的 **Gemma 4 26B-A4B** (`Q4_0` GGUF) 原生 Windows x64 HIP 移植与自包含便携版 ZIP 打包方案。

- **纯自回归与完整原生结构**: 零草稿解码（`draft_enabled: false`，`0` 个 MTP 张量），完整 30 层（25 层局部 1024 滑动窗口环形缓存 + 5 层全局注意力）、128 路由专家（`top-8`）、原始 `Q4_0` 权重、FP32 归一化/RoPE/Softmax/累加，无 CPU 卸载或上下文截断。
- **设备端 Paged 全局 KV 缓存与 K/V 独立量化**: 可选 64-token 共享分页全局 KV 池（`--paged-kv`、`--kv-pool-tokens <N|auto>`）在并发会话间动态共享容量并在 `reset()` 时即时回收；支持 `--kv-k-format` / `--kv-v-format`（`f16`/`q8_0`/`q4_0`），单会话最高 **256K** 上下文。
- **OpenAI 兼容 HTTP/SSE 服务、思考模式控制与 Tool Calling**: 内置 `failnot-server.exe`（默认 `http://127.0.0.1:8080`），支持 `/v1/chat/completions`（SSE 流式）、`/v1/completions`、`/v1/models`、`/health`、4 会话连续批处理、Thinking 开关（`--thinking`、`enable_thinking`）与 `reasoning_content` 分离及 `--thinking-budget <N>` 预算截断、Gemma 4 Tool Calling（`tools` / `tool_calls`）及 GPU repeat/presence/frequency 惩罚项。
- **Windows 移植亮点**: Win32 内存映射 GGUF 加载器（支持 >15 GB 文件）、内置 C++20 SHA-256、一站式打包可执行文件/HIP·rocBLAS·hipBLASLt DLL/Tensile 内核表/批处理启动器的本地 ZIP 脚本（`scripts/build_windows_portable.ps1`）。

---

## 运行环境与快速开始 (Windows 10/11 x64)

### 环境要求
- **GPU**: 安装最新 AMD Adrenalin 驱动的 AMD RDNA3 `gfx1100` (wave32，如 Radeon RX 7900 XTX 24 GB)
- **运行环境**: Visual C++ 2022 Redistributable (x64) + 任意兼容的 Gemma 4 26B-A4B `Q4_0` GGUF 权重
- **本地构建**: AMD HIP SDK / ROCm for Windows（`clang++`、`ld.lld`、`rocBLAS`、`hipBLASLt`）、CMake >= 3.25、Ninja、Python 3

### 本地构建便携版 ZIP
```powershell
.\scripts\build_windows_portable.ps1
# 或手动指定 HIP SDK 目录：
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```
产物：`dist\gemma4-26b-a4b-win64-portable\` 与 `dist\gemma4-26b-a4b-win64-portable.zip`。

### 运行便携版
```bat
:: 启动 OpenAI 兼容 HTTP/SSE 服务 (默认 http://127.0.0.1:8080，4 会话 Paged KV)
serve_gemma4.bat C:\path\to\model.gguf ^
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 ^
  --paged-kv --kv-pool-tokens 262144

:: 命令行单次推理 (支持 --thinking, --thinking-budget N, --system, --tools-json)
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Chinese: The meeting starts at nine tomorrow morning."

:: 基准测试
bench_gemma4.bat C:\path\to\model.gguf --greedy
```

### 核心运行参数
- **Prefill**: 默认 `skip0`（无损双遍 FP16 WMMA） | `set G4_ULTRA_FAST=1`（`skip3`，1.5× 提速） | `set G4_FP16_PREFILL_FAST_WMMA=0`（0-bit 精确 FP32）
- **思考与工具调用**: `--thinking` / `--no-thinking`（默认关闭，API `chat_template_kwargs.enable_thinking`）、`--thinking-budget <N>`（达到 N token 后强制关闭 `<channel|>`）、`--system <text>`、OpenAI `tools` / `tool_calls`
- **采样**: `failnot-server.exe` 使用官方 Gemma 4 默认值（`--temp 1.0 --top-k 64 --top-p 0.95 --repeat-penalty 1.0`）；支持 `--min-p`、`--presence-penalty`、`--frequency-penalty`、`--stop`、`--greedy`
- **KV 缓存**: `--kv-format <f16|q8_0|q4_0>`、`--kv-k-format <fmt>`、`--kv-v-format <fmt>`、`--paged-kv --kv-pool-tokens <N|auto>`

---

## 推荐配置（单卡 24 GB）

在 Windows 桌面环境（DWM 与浏览器共用显卡）下，建议使用保留至少 `3–4 GiB` 空闲显存的桌面安全配置。

| 并发 | 目标上下文 | 推荐参数 | 实测显存 (占用 / 剩余) | 说明 |
|---:|---|---|---:|---|
| **B=1** | 最高 **256K** | `--kv-format f16` *(默认)* | `19,462 / 5,098 MiB` | 无损 FP16 + 最快原生解码 (`227.8 tok/s`) |
| **B=2** | 最高 **256K** | `--kv-format q8_0` *(桌面)* / `--kv-k-format f16 --kv-v-format q8_0` *(高质)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0` 在 10K EN→KO 保持 `65/65` 完全一致 |
| **B=4** | 混合最高 **256K** *(Paged)* | `--kv-format f16 --paged-kv --kv-pool-tokens 262144` *(桌面)* / `auto` *(474K)* | `20,384 / 4,176 MiB` / `24,398 / 162 MiB` | 4 会话动态共享无损 FP16 (`524.0–524.6 tok/s`) |
| **B=4** | 混合最高 **256K** *(Paged)* | `--kv-format q8_0 --paged-kv --kv-pool-tokens 524288` *(桌面)* | `20,134 / 4,426 MiB` | 4 会话共享 512K Q8_0 池 (`505.0 tok/s`) |
| **B=4** | 满载 **4 × 200K** | `--kv-k-format q8_0 --kv-v-format q4_0` *(桌面)* / `q8_0/q8_0` *(独享 GPU)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | 4 会话同时 200K (`476.4` / `508.5 tok/s`) |
| **B=4** | 满载 **4 × 256K** | `--kv-format q4_0` *(桌面)* / `--kv-k-format q8_0 --kv-v-format q4_0` *(独享 GPU)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | 单卡承载 1,048,576 上下文 token (`491.1` / `475.8 tok/s`) |

---

## 代表性性能（参考 — Linux 实测）

基于共享引擎代码库、独立 **AMD Radeon RX 7900 XTX (`gfx1100`, 24,560 MiB 显存)**、Linux ROCm 与官方 Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`（`Q4_0`、`0` 个 MTP 张量、`--decode-graph`、`--greedy`）实测。测试套件：`ctest` **30/30 PASS**。

| 场景 | 模式 / KV 配置 | Warm Prefill (tok/s) | Warm Decode (tok/s) | 显存 (占用 / 剩余) | 一致性 / 备注 |
|---|---|---:|---:|---:|---|
| `10K EN→KO` (`B=1`, `C=16K`) | 默认 (`skip0`), `f16/f16` | 4,131.7 | **214.4** | 14,662 / 9,898 MiB | 相对 `MODE=0` **65/65** (5 次中位数) |
| `10K EN→KO` (`B=4`, `C=16K`) | 默认 (`skip0`), `f16/f16` | 4,084.7 | **434.9** | 16,542 / 8,018 MiB | 5 次中位数 |
| `10K EN→KO` (`B=1`, `C=16K`) | 超高速 (`skip3`), `f16/f16` | **6,298.0** | **214.8** | 14,662 / 9,898 MiB | 相对 `MODE=0` 54/65 (5 次中位数) |
| `10K EN→KO` (`B=4`, `C=16K`) | 超高速 (`skip3`), `f16/f16` | **6,280.5** | **435.1** | 16,542 / 8,018 MiB | 5 次中位数 |
| `10K EN→KO` (`B=1`, `C=16K`) | 默认, `f16/f16` + `--paged-kv` | 4,171.9 | **211.8** | 14,664 / 9,896 MiB | 相对连续缓存 **65/65** 完全一致 |
| `10K EN→KO` (`B=1`, `C=16K`) | 默认, `f16/q8_0` | 4,131.8 | **175.3** | 14,512 / 10,048 MiB | 相对 `f16/f16` **65/65** 完全一致 |
| `128K 长上下文` (`B=1`, `P=131K`) | 默认 / 超高速, `f16/f16` | 2,389.4 / **2,987.9** | **130.0** / **130.4** | 16,906 / 7,654 MiB | 128K 深度解码 |
| `20K 长文生成` (`B=1` / `B=4`) | 默认, `f16/f16` (`P=1K`) | 4,502.0 / 4,526.1 | **211.5** / **503.4** | 14,830 / 15,918 MiB | `G=20,000` / `G=5,000×4` |
| `Paged 池` (`B=4`, `C=256K`) | `f16/f16`, `--kv-pool-tokens 262144` | 4,661.6 | **524.0** | 20,384 / 4,176 MiB | 共享 4,096 页 (`P=1K / G=64`) |
| `Paged 池` (`B=4`, `C=256K`) | `q8_0/q8_0`, `--kv-pool-tokens 524288` | 4,631.4 | **505.0** | 20,134 / 4,426 MiB | 共享 8,192 页 (`P=1K / G=64`) |
| `4 × 200K` (`B=4`, `C=200K`) | 默认, `q8_0/q8_0` | 4,626.2 | **508.5** | 22,994 / 1,566 MiB | 单卡 `4 × 200K` (`P=1K / G=64`) |
| `非贪婪采样` (`B=1`, `P=1K`) | 默认采样器 vs `--greedy` | — | **223.0** vs 223.9 | 14,422 MiB (`+0 MiB`) | 单步开销 `0.4%` (`G=128`) |

> **Linux 用户**: 请参见 [`gemma4-26b-a4b`](https://github.com/SLL410/FailNot/tree/gemma4-26b-a4b) 分支与 [GitHub Releases](https://github.com/SLL410/FailNot/releases)。
