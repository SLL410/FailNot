# Gemma 4 26B-A4B 原生 HIP/ROCm 推理引擎 (Linux)

**语言**: [English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | **简体中文**

面向 **AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB 显存)** 与 ROCm 10.2 优化的 **Gemma 4 26B-A4B** (`Q4_0` GGUF) 原生 C++20/HIP 推理引擎。

- **零草稿 / 无投机解码**: 所有吞吐数据均来自无 MTP、无草稿模型的纯自回归解码（`draft_enabled: false`，`0` 个 MTP 张量）。
- **完整保留原生模型契约**: 完整 30 层（25 层局部 1024 滑动窗口环形缓存 + 5 层全局完整注意力）、全部 128 个路由专家（`top-8`）、原始 `Q4_0` 权重、FP16 KV 缓存、FP32 残差/归一化/RoPE/Softmax/累加/路由计算。无 CPU 卸载、无额外量化、无上下文截断。
- **零显存开销 GPU 采样器（默认非贪婪）**: 默认启用 100% GPU 端双遍 top-K / min-P / top-P / temperature 采样器（兼容 `--decode-graph` 图捕获，额外显存 `0 B`，单步开销 `<0.8%`），同时支持 `--greedy` 确定性贪婪解码选项。
- **显存优化工作区（节省 `-1.0 GiB` 显存）**: 共享单一 `hipBLASLt` 句柄、`rocBLAS` 延迟初始化、Prefill 阶段缓冲区复用、紧凑 FP16 注意力临时缓存与双 Prefill 通道按需分配，使单张 24 GB 显卡可承载 128K 单会话（仅占 `16.5 GiB`，剩余 `7.5 GiB`）及 4 并发会话各 `118,528` 上下文。

---

## 执行与采样模式

### Prefill 执行模式
| 模式 | 环境变量 | 说明 |
|---|---|---|
| **默认 (`skip0`)** | *(无需设置)* | 完整双遍 (`hi + lo/256`) Dense + MoE (`BN=64`，融合 GELU→FP16 拆分) + FP16 WMMA 全局/局部注意力 (`hipBLASLt` `1982`/`1969`，FP32 Softmax 与累加)。 |
| **超高速模式 (`skip3`)** | `G4_ULTRA_FAST=1` *(或 `G4_FAST_WMMA_SKIP_LO=3`)* | 单遍 `hi` Dense + MoE (`BN=64`，8 KB LDS) + FP16 WMMA 全局/局部注意力。 |
| **0-Bit 精确模式 (`MODE=0`)** | `G4_FP16_PREFILL_FAST_WMMA=0` | 与独立 FP16-KV 参考实现逐比特一致的 FP32 有序 Dense/MoE 与 FP32 注意力路径（`local_fp16_cache` 回归门禁）。 |

### Decode / 采样模式 (`g4_infer` 与 `g4_engine_bench`)
| 模式 | 命令行参数 | 说明 |
|---|---|---|
| **默认（非贪婪）** | *(默认: `--temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 42`)* | 基于 `(seed, session, position)` SplitMix64 RNG 的 GPU 端 top-K / min-P / top-P / temperature 采样器，适合翻译与自然长文生成。 |
| **贪婪模式（可选）** | `--greedy` *(或 `--temp 0`)* | 基于 Softcap logits（`30.0 * tanh(x / 30.0)`）的确定性 argmax 解码，适合精确回归验证与确定性基准测试。 |

---

## 基准测试与测量条件

### 硬件与测试环境
- **GPU**: 独立 AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, `24,560 MiB` 显存)
- **工具链**: 隔离 ROCm `10.2.0a20261022` (`source /opt/gemma4-rocm10.2/env.sh`，启动器 `/opt/gemma4-rocm10.2/run-7900xtx`)
- **权重文件**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`，266 个 `Q4_0` + 392 个 `F32` 张量，0 个 MTP 张量)
- **通用参数**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 真实 EN→KO P=10,000 / G=64 五次重复基准测试 (`B=1, 2, 4`)
- **负载**: 4 份真实 10,000-token 英韩翻译提示词 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`)，`--context 16384`，`--warmup 1 --repetitions 5`，`--greedy`，热平衡连续测量。

#### 默认模式 (`skip0`，无环境变量)
| 并发会话 | Cold Prefill (tok/s / ms) | Warm Prefill 中位数 (最小–最大, tok/s / ms) | Warm Decode 中位数 (tok/s) | 显存占用 / 剩余 |
|---:|---:|---:|---:|---:|
| B=1 | 4,100.2 (2,438.9 ms) | 4,087.5 (4,084.1–4,090.0 / 2,446.5 ms) | **214.9** | 14,662 / 9,898 MiB |
| B=2 | 4,081.5 (4,900.2 ms) | 4,073.0 (4,066.3–4,083.3 / 4,910.4 ms) | **324.6** | 15,288 / 9,272 MiB |
| B=4 | 4,080.7 (9,802.3 ms) | 4,056.2 (4,050.3–4,063.9 / 9,861.5 ms) | **437.5** | 16,542 / 8,018 MiB |

#### 超高速模式 (`G4_ULTRA_FAST=1` / `skip3`)
| 并发会话 | Cold Prefill (tok/s / ms) | Warm Prefill 中位数 (最小–最大, tok/s / ms) | Warm Decode 中位数 (tok/s) | 显存占用 / 剩余 |
|---:|---:|---:|---:|---:|
| B=1 | 6,303.8 (1,586.3 ms) | 6,284.1 (6,272.9–6,298.0 / 1,591.3 ms) | **214.4** | 14,662 / 9,898 MiB |
| B=2 | 6,306.1 (3,171.6 ms) | 6,271.2 (6,269.3–6,282.0 / 3,189.2 ms) | **325.3** | 15,288 / 9,272 MiB |
| B=4 | 6,288.7 (6,360.6 ms) | 6,256.4 (6,245.2–6,263.2 / 6,393.4 ms) | **436.7** | 16,542 / 8,018 MiB |

### 2. 128K 长上下文 Prefill 与 Decode (`P=131,072`, `G=64`, `B=1`)
- **测试条件**: `--concurrency 1 --context 131200 --prompt-tokens 131072 --generated-tokens 64 --ignore-eos --warmup 1 --repetitions 1`，合成自然语言 token 样本。

| 模式 | Cold Prefill (tok/s / 秒) | Warm Prefill (tok/s / 秒) | 128K 深度 Decode (tok/s) | 显存占用 / 剩余 |
|---|---:|---:|---:|---:|
| **默认 (`skip0`)** | **2,442.5** (53.66 s) | **2,413.2** (54.31 s) | **131.5** | 16,906 / 7,654 MiB |
| **超高速 (`G4_ULTRA_FAST=1`)** | **3,015.9** (43.46 s) | **3,000.0** (43.69 s) | **132.2** | 16,906 / 7,654 MiB |

### 3. 20K 长文生成 Decode (`默认 skip0`)
- **测试条件**: `--ignore-eos --warmup 0 --repetitions 1`，`P=1,024`，合成自然语言 token 样本。

| 配置 | 总生成 Token | Prefill (tok/s / 秒) | 总 Decode 吞吐 (tok/s / 总耗时) | 显存占用 / 剩余 |
|---|---:|---:|---:|---:|
| `B=1`, `G=20,000`, `--context 24576` | 20,000 tok | 4,534.5 (0.23 s) | **213.5 tok/s** (93.70 s) | 14,830 / 9,730 MiB |
| `B=4`, `G=5,000 × 4`, `--context 8192` | 20,000 tok | 4,523.9 (0.91 s) | **473.4 tok/s** (42.25 s) | 15,918 / 8,642 MiB |

### 4. 默认非贪婪 vs 贪婪解码开销 (`B=1`, `P=1,024`, `G=128`)
- **测试条件**: `--context 4096 --ignore-eos --warmup 1 --repetitions 5`，`--decode-graph`，默认 `skip0`。

| 采样模式 | Warm Decode 中位数 (tok/s) | 显存占用 (`hipMemGetInfo`) | 额外显存 |
|---|---:|---:|---:|
| **默认非贪婪** (`temp=0.3, top_k=64, top_p=0.95, min_p=0.05`) | **226.9** | 14,422 MiB | **0 MiB** |
| **贪婪 (`--greedy`)** | **228.6** | 14,422 MiB | — |

### 5. 显存占用与上下文容量 (`24,560 MiB` RX 7900 XTX)
- 基于 `hipMemGetInfo` 端点采样 (`device_used_max_endpoint_sample_bytes`)。原生滑动窗口环形缓存仅在 25 个局部层按每会话 1,024 token 分配，仅 5 个全局层保留完整上下文。

| 配置 | 显存占用 | 剩余显存 | 相比优化前减少 |
|---|---:|---:|---:|
| `B=1`, `C=16,384` | **14,662 MiB** | 9,898 MiB | -1,024 MiB |
| `B=2`, `C=16,384` | **15,288 MiB** | 9,272 MiB | -1,034 MiB |
| `B=4`, `C=16,384` | **16,542 MiB** | 8,018 MiB | -1,050 MiB |
| `B=1`, `C=131,200` (128K) | **16,906 MiB** | 7,654 MiB | — |
| `B=4`, `C=65,536` | **20,410 MiB** | 4,150 MiB | -1,022 MiB |
| `B=4`, `C=118,528` (单卡 24 GB 最大容量) | **24,350 MiB** | 210 MiB | 每会话 +7,680 ctx |

### 6. 不同提示词长度 TTFT 曲线 (`B=1`, `G=1`, `--context 12000`, 5 次中位数)

| 提示词长度 | 默认 (`skip0`) Cold / Warm | 超高速 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 7. 5,000-Token EN→KO 精度与速度对比 vs `llama.cpp` (`B=1`, `--greedy`, 相同 5,000 Token ID)
- **提示词**: `01_tls_networking.txt` 前 5,000 个 `chat_user` token (`--context 8192`)。
- **精度基准**: 原生 `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`，已在 2/8-token 样本上与独立 FP16-KV 参考实现 0-bit 一致验证)。

| 引擎 / 模式 | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 Decode (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65-tok 一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | 一致 | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | 一致 | 10/10 | 65/65 |
| **Native 默认 (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **一致** | **10/10** | **65/65** |
| **Native 超高速 (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **一致** | **10/10** | **65/65** |

### 测试套件验证
- `ctest --test-dir build --output-on-failure`: **25/25 PASS**（`#3 memory` 在未传入模型参数时 Skipped；`local_memory`、`blas_local_attention`、`blas_attention`、`fast_misc` GPU 采样测试、`local_fp16_cache`、`blas` 全部通过）。

---

## 编译与运行

### 编译
```bash
source /opt/gemma4-rocm10.2/env.sh
./tools/build.sh

# 运行完整测试套件
/opt/gemma4-rocm10.2/run-7900xtx ctest --test-dir build --output-on-failure
```

### 推理 (`g4_infer`)
```bash
# 默认模式 (skip0 + 非贪婪 GPU 采样: temp=0.3, top_k=64, top_p=0.95, min_p=0.05)
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model /path/to/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Chinese: The meeting starts at nine tomorrow morning.'

# 自定义非贪婪采样参数:
#   --temp 0.6 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 123
# 确定性贪婪模式:
#   --greedy   (或 --temp 0)
# 超高速 Prefill 模式 (skip3): 前置 G4_ULTRA_FAST=1
# 0-bit 精确 Prefill 模式 (MODE=0): 前置 G4_FP16_PREFILL_FAST_WMMA=0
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
  --greedy --diagnostic bench_p10k
```

> **Windows 用户**: 原生 Windows x64 HIP 编译及便携版 ZIP 打包脚本请参见 [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) 分支。
