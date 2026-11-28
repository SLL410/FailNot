# Gemma 4 26B-A4B 原生 HIP/ROCm 推理引擎 (Linux)

**语言**: [English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | **简体中文**

面向 **AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** 与 ROCm 10.2 深度优化的 **Gemma 4 26B-A4B** (`Q4_0` GGUF) 原生 C++20/HIP 推理引擎。

- **无草稿 / 无投机解码**: 所有吞吐数据均为标准贪婪自回归解码实测结果（`draft_enabled: false`，`0` 个 MTP 张量）。
- **完整保留原始模型结构**: 全部 30 层（25 层 1024 滑动窗口环形缓存局部注意力 + 5 层全局注意力）、全部 128 路由专家（`top-8`）、原始 `Q4_0` 量化权重、FP16 KV 缓存，以及 FP32 残差/归一化/RoPE/Softmax/累加/路由计算。无 CPU 卸载、无额外权重压缩、无上下文截断。
- **精简运行依赖**: 原生只读 `mmap` GGUF 加载器、原生 C++ 分词器与调度器、定制 RDNA3 HIP/WMMA 核函数，以及 `rocBLAS` / `hipBLASLt`。

---

## 预填充（Prefill）运行模式

| 模式 | 环境变量 | 说明 |
|---|---|---|
| **默认模式 (`skip0`)** | *(无需设置)* | Full 2-pass (`hi + lo/256`) Dense + MoE（`BN=64`，融合 GELU→FP16 拆分）+ FP16 WMMA Global/Local Attention（`hipBLASLt` `1982`/`1969`，FP32 Softmax 与累加）。 |
| **极速模式 (`skip3`)** | `G4_ULTRA_FAST=1` *(或 `G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE（`BN=64`，8 KB LDS）+ FP16 WMMA Global/Local Attention。 |
| **0-Bit 精确模式 (`MODE=0`)** | `G4_FP16_PREFILL_FAST_WMMA=0` | 与独立 FP16-KV 基准逐比特一致的 FP32 有序 Dense/MoE 与 FP32 注意力路径（`local_fp16_cache` 回归门控）。 |

---

## 基准测试与测试条件

### 硬件与运行条件
- **GPU**: 单卡 AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, 24 GB VRAM)
- **工具链**: 隔离 ROCm `10.2.0a20261022`（`source /opt/gemma4-rocm10.2/env.sh`，启动器 `/opt/gemma4-rocm10.2/run-7900xtx`）
- **模型文件**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`（SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`，266 个 `Q4_0` + 392 个 `F32` 张量，0 个 MTP 张量）
- **通用参数**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 真实 EN→KO P=10,000 / G=64 五次重复实测（`B=1, 2, 4`）
- **负载**: 4 篇真实 10,000-token 翻译文档（`tools/fixtures/translation_en_ko_p10k/`，`--chat-user`），`--context 16384`，`--warmup 1 --repetitions 5`。

#### 默认模式（`skip0`，无环境变量）
| 并发会话 | Cold Prefill (tok/s / ms) | Warm Prefill 中位数 (最小–最大, tok/s / ms) | Warm Decode 中位数 (tok/s) |
|---:|---:|---:|---:|
| B=1 | 4,176.8 (2,394.2 ms) | 4,168.7 (4,161.3–4,173.7 / 2,398.8 ms) | **216.9** |
| B=2 | 4,166.2 (4,800.5 ms) | 4,147.7 (4,140.3–4,160.1 / 4,822.0 ms) | **320.8** |
| B=4 | 4,141.7 (9,657.8 ms) | 4,116.7 (4,108.0–4,134.7 / 9,716.6 ms) | **440.3** |

#### 极速模式（`G4_ULTRA_FAST=1` / `skip3`）
| 并发会话 | Cold Prefill (tok/s / ms) | Warm Prefill 中位数 (最小–最大, tok/s / ms) | Warm Decode 中位数 (tok/s) |
|---:|---:|---:|---:|
| B=1 | 6,352.3 (1,574.2 ms) | 6,342.6 (6,338.9–6,355.0 / 1,576.6 ms) | **216.2** |
| B=2 | 6,359.3 (3,145.0 ms) | 6,345.0 (6,332.7–6,351.1 / 3,152.1 ms) | **320.1** |
| B=4 | 6,343.5 (6,305.7 ms) | 6,319.7 (6,315.8–6,335.4 / 6,329.4 ms) | **439.8** |

### 2. 不同提示长度 TTFT 曲线（`B=1`, `G=1`, `--context 12000`, 五次中位数）

| 提示长度 | 默认模式 (`skip0`) Cold / Warm | 极速模式 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 3. 5,000-Token EN→KO 精度与速度对比 vs `llama.cpp`（`B=1`，完全相同的 5,000 Token ID）
- **输入**: `01_tls_networking.txt` 前 5,000 个 `chat_user` token（`--context 8192`）。
- **精度基准**: 原生 `MODE=0`（`G4_FP16_PREFILL_FAST_WMMA=0`，已在 2/8-token 上验证与独立 FP16-KV 基准 0-bit 完全一致）。

| 引擎 / 模式 | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 Decode (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65-tok 贪婪一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | 一致 | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | 一致 | 10/10 | 65/65 |
| **Native 默认 (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **一致** | **10/10** | **65/65** |
| **Native 极速 (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **一致** | **10/10** | **65/65** |

### 回归测试与未执行门控
- `ctest --test-dir build --output-on-failure`: **25/25 PASS**（`#3 memory` 因未传模型路径跳过；`local_memory`、`blas_local_attention`、`blas_attention`、`local_fp16_cache`、`blas` 全部通过）。
- 未执行项（`NOT_RUN`）：P=10,000/G=5,000 长生成门控、4 路 200k 并发常驻门控、`skip3` 在全部 4 篇 10k 文档上的一致性对比。

---

## 编译与运行

### 编译
```bash
source /opt/gemma4-rocm10.2/env.sh
./tools/build.sh

# 运行完整测试集
/opt/gemma4-rocm10.2/run-7900xtx ctest --test-dir build --output-on-failure
```

### 推理 (`g4_infer`)
```bash
# 默认模式 (skip0, 高精度)
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model /path/to/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'

# 极速模式 (skip3): 命令前加 G4_ULTRA_FAST=1
# 0-bit 精确模式 (MODE=0): 命令前加 G4_FP16_PREFILL_FAST_WMMA=0
```

### 基准测试 (`g4_engine_bench`)
```bash
/opt/gemma4-rocm10.2/run-7900xtx build/g4_engine_bench \
  --model /path/to/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5 \
  --diagnostic bench_p10k
```

> **Windows 用户**: 请查看 [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) 分支，获取原生 Windows x64 HIP 移植与便携 ZIP 打包脚本。
