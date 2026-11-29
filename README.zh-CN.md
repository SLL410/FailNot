# Gemma 4 26B-A4B 原生 HIP/ROCm 推理引擎 (Linux)

**语言**: [English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | **简体中文**

面向 **AMD RDNA3 (`gfx1100`, wave32)** GPU 与标准 ROCm/HIP (`rocBLAS` + `hipBLASLt`) 优化的 **Gemma 4 26B-A4B** (`Q4_0` GGUF) 原生 C++20/HIP 推理引擎。

- **零草稿 / 无投机解码**: 所有吞吐数据均来自无 MTP、无草稿模型的纯自回归解码（`draft_enabled: false`，`0` 个 MTP 张量）。
- **完整保留原生模型契约**: 完整 30 层（25 层局部 1024 滑动窗口环形缓存 + 5 层全局完整注意力）、全部 128 个路由专家（`top-8`）、原始 `Q4_0` 权重、默认 FP16 KV 缓存（支持可选 K/V 独立 KV 缓存量化 `f16`/`q8_0`/`q4_0`）、FP32 残差/归一化/RoPE/Softmax/累加/路由计算。无 CPU 卸载、无额外权重量化、无上下文截断。
- **便携构建与广泛 Gemma 4 权重兼容**: 自动检测标准 `ROCM_PATH` / `/opt/rocm` 工具链，不绑定固定 ROCm 版本或硬编码权重文件名；支持任意兼容 Gemma 4 26B-A4B `Q4_0` GGUF 及标准 Gemma 4 轮次/通道聊天模板。
- **零显存开销 GPU 采样器（默认非贪婪）**: 默认启用 100% GPU 端双遍 top-K / min-P / top-P / temperature 采样器（兼容 `--decode-graph` 图捕获，额外显存 `0 B`，单步开销 `0.4%`），同时支持 `--greedy` 确定性贪婪解码选项。
- **设备端 Paged 全局 KV 缓存与 K/V 独立量化（最高 256K 上下文）**: 可选的 64-token 共享分页全局 KV 池（`--paged-kv`、`--kv-pool-tokens <N|auto>`）在并发会话间动态共享全局 KV 容量，并在 `reset()` 时即时回收；结合 `--kv-k-format` / `--kv-v-format`（`f16`、`q8_0`、`q4_0`），单张 24 GB 显卡上 4 会话可灵活共享 **256K–474K FP16**（`524.0–524.6 tok/s`）或 **512K Q8_0**（`505.0 tok/s`）池，也可运行高达 `B=4 × 256K`（`q8_0/q4_0` 或 `q4_0/q4_0`）。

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

### K/V 独立 KV 缓存量化、Paged 全局 KV 池与单卡 (24 GB) 推荐配置
- **KV 格式参数**: `--kv-format <f16|q8_0|q4_0|f32>` 同时设置 K/V（默认 `f16`）；`--kv-k-format <fmt>` 与 `--kv-v-format <fmt>` 可独立覆盖 Key 与 Value 格式（如 `--kv-k-format f16 --kv-v-format q8_0`）。
- **设备端 Paged 全局 KV 池**: `--paged-kv` 与 `--kv-pool-tokens <N|auto>` 为全部 5 个全局层分配共享的 64-token 物理页池（25 个局部 1,024 滑动窗口层保持按会话环形缓冲）。短会话仅占用实际所需页数，剩余容量可立即供长上下文会话使用，并在 `reset()` 时即时回收。
- **上下文上限**: 每会话最高支持 `262,144` (256K) token。若与桌面合成器/浏览器共享同一显卡，建议保留至少 `3–4 GiB` 剩余显存。

| 并发 | 单会话上下文 | 推荐 KV (`K / V` 与池) | 实测显存占用 / 剩余 | 说明 |
|---:|---:|---|---:|---|
| **B=1** | 最高 **256K** (`262,144`) | **`f16 / f16`** *(默认)* | `19,462 / 5,098 MiB` | 无损 FP16 精度 + 最快原生解码 (`227.8 tok/s`)。 |
| **B=2** | 最高 **256K** (`262,144`) | **`q8_0 / q8_0`** *(桌面安全)* / **`f16 / q8_0`** *(最高质量)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0` 在 10k EN→KO 保持 `65/65` 完全一致；`q8_0/q8_0` 保留 `4.7 GiB` 余量。 |
| **B=4** | 混合最高 **256K** *(共享池)* | **`f16 / f16` + `--paged-kv --kv-pool-tokens 262144`** *(桌面)* / **`auto`** *(474K)* | `20,384 / 4,176 MiB` / `24,398 / 162 MiB` | 4 会话动态共享无损 FP16 池 (`524.0` / `524.6 tok/s`，如 `200K + 3×16K`)。 |
| **B=4** | 混合最高 **256K** *(共享池)* | **`q8_0 / q8_0` + `--paged-kv --kv-pool-tokens 524288`** *(桌面安全)* | `20,134 / 4,426 MiB` | 4 会话共享 512K Q8_0 池 (`505.0 tok/s`，如 `256K + 128K + 64K + 64K`)。 |
| **B=4** | 全并发 **200K** (`4 × 200K`) | **`q8_0 / q4_0`** *(桌面安全)* / **`q8_0 / q8_0`** *(独享 GPU)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | 4 会话同时满载 200K；`q8_0/q8_0` 汇总解码吞吐达 `508.5 tok/s`。 |
| **B=4** | 全并发 **256K** (`4 × 256K`) | **`q4_0 / q4_0`** *(桌面安全)* / **`q8_0 / q4_0`** *(独享 GPU)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | 单张 24 GB 显卡承载总计 `1,048,576` 上下文 token (`491.1` / `475.8 tok/s`)。 |

---

## 基准测试与测量条件

### 硬件与测试环境
- **GPU**: 独立 AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, `24,560 MiB` 显存)
- **工具链**: 隔离 ROCm `10.2.0a20261022` (`source /opt/gemma4-rocm10.2/env.sh`，启动器 `/opt/gemma4-rocm10.2/run-7900xtx`)
- **权重文件**: Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (SHA-256 `a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891`，266 个 `Q4_0` + 392 个 `F32` 张量，0 个 MTP 张量)
- **通用参数**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 真实 EN→KO P=10,000 / G=64 五次重复基准测试 (`B=1, 2, 4`)
- **负载**: 4 份真实 10,000-token 英韩翻译提示词 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`)，`--context 16384`，`--warmup 1 --repetitions 5`，`--greedy`，热平衡连续测量。

#### 默认模式 (`skip0`，无环境变量)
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
- **测试条件**: `--concurrency 1 --context 131200 --prompt-tokens 131072 --generated-tokens 64 --ignore-eos --warmup 1 --repetitions 1 --greedy`，合成自然语言 token 样本。

| 模式 | Cold Prefill (tok/s / 秒) | Warm Prefill (tok/s / 秒) | 128K 深度 Decode (tok/s) | 显存占用 / 剩余 |
|---|---:|---:|---:|---:|
| **默认 (`skip0`)** | **2,400.6** (54.60 s) | **2,389.4** (54.86 s) | **130.0** | 16,906 / 7,654 MiB |
| **超高速 (`G4_ULTRA_FAST=1`)** | **2,997.0** (43.73 s) | **2,987.9** (43.87 s) | **130.4** | 16,906 / 7,654 MiB |

### 3. 20K 长文生成 Decode (`默认 skip0`)
- **测试条件**: `--ignore-eos --warmup 0 --repetitions 1 --greedy`，`P=1,024`，合成自然语言 token 样本。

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
- 基于 `hipMemGetInfo` 端点采样 (`device_used_max_endpoint_sample_bytes`)。原生滑动窗口环形缓存仅在 25 个局部层按每会话 1,024 token 分配，仅 5 个全局层保留完整上下文。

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
- **精度基准**: 原生 `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`，高精度 2-half FP16-KV 路径)。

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

### 测试套件验证
- `ctest --test-dir build --output-on-failure`: **28/28 PASS**（`#3 memory` 在未传入模型参数时 Skipped；`#17 kv_quant`、覆盖乱序多会话页表 + HIP-Graph + WMMA Prefill 的 `#18 paged_kv`、验证 2048-token 池内非对称 `1500+150+150+100` 共享 + `reset()` 即时回收 + 贪婪完全一致的 `#19 local_paged_kv_model`、`local_gguf`、`local_tokenizer`、`local_fp16_cache` 及所有内核/模型契约测试全部通过）。

---

## 编译与运行

### 环境要求
- **GPU**: AMD RDNA3 `gfx1100` (wave32)
- **工具链**: 包含 `clang++`（或 `hipcc`）、`ld.lld`、`rocBLAS`、`hipBLASLt` 的任意标准 Linux ROCm/HIP SDK，CMake >= 3.25，Ninja，Python 3

### 编译
```bash
# 自动检测 ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm (默认 HIP_ARCH=gfx1100)
./tools/build.sh

# 可选: 指定 GGUF 权重以在 ctest 中启用真实模型集成测试
G4_MODEL=/path/to/model.gguf ./tools/build.sh

# 运行完整测试套件
ctest --test-dir build --output-on-failure
```

### 推理 (`g4_infer`)
```bash
# 默认模式 (skip0 + 非贪婪 GPU 采样: temp=0.3, top_k=64, top_p=0.95, min_p=0.05)
./build/g4_infer \
  --model /path/to/model.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Chinese: The meeting starts at nine tomorrow morning.'

# 4 会话共享 Paged 全局 KV 池 (动态共享 256K FP16，或按剩余显存自动 sizing):
#   --sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144   (或 --kv-pool-tokens auto)
# K/V 独立 KV 缓存量化 (默认: --kv-format f16):
#   --kv-k-format f16 --kv-v-format q8_0    (10k 无损一致，B=2 256K)
#   --kv-k-format q8_0 --kv-v-format q8_0   (B=2 256K 桌面安全 / B=4 512K 共享池)
#   --kv-k-format q8_0 --kv-v-format q4_0   (B=4 200K 桌面安全 / B=4 256K 独享 GPU)
#   --kv-k-format q4_0 --kv-v-format q4_0   (B=4 256K 桌面安全)
# 自定义非贪婪采样参数:
#   --temp 0.6 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 123
# 确定性贪婪模式:
#   --greedy   (或 --temp 0)
# 超高速 Prefill 模式 (skip3): 前置 G4_ULTRA_FAST=1
# 0-bit 精确 Prefill 模式 (MODE=0): 前置 G4_FP16_PREFILL_FAST_WMMA=0
```

### 基准测试 (`g4_engine_bench`)
```bash
./build/g4_engine_bench \
  --model /path/to/model.gguf \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5 \
  --greedy --diagnostic bench_p10k
```

> **Windows 用户**: 原生 Windows x64 HIP 编译及便携版 ZIP 打包脚本请参见 [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) 分支。
