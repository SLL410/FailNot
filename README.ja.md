# Gemma 4 26B-A4B ネイティブ HIP/ROCm エンジン (Linux)

**言語**: [English](README.md) | [한국어](README.ko.md) | **日本語** | [简体中文](README.zh-CN.md)

**AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** および ROCm 10.2 向けに最適化された **Gemma 4 26B-A4B** (`Q4_0` GGUF) ネイティブ C++20/HIP 推論エンジンです。

- **ドラフティング / 投機的デコード不使用**: すべての速度数値は MTP やドラフティングを使用しない通常の自己回帰（greedy）デコード結果です（`draft_enabled: false`、MTP テンソル `0`）。
- **モデル仕様を完全保持**: 全 30 層（ローカル 1024 スライディングウィンドウ・リングキャッシュ 25 層 + グローバルフルアテンション 5 層）、全 128 ルーティングエキスパート（`top-8`）、元 `Q4_0` 量子化、FP16 KV キャッシュ、FP32 残差/正規化/RoPE/Softmax/累積/ルータ演算を維持します。CPU オフロード・追加量子化・コンテキスト切り捨てなし。
- **最小限のランタイム構成**: 読み取り専用 `mmap` GGUF ローダ、ネイティブ C++ トークナイザ／スケジューラ、RDNA3 HIP/WMMA カーネル、`rocBLAS` / `hipBLASLt` のみで動作します。

---

## プリフィル実行モード

| モード | 環境変数 | 説明 |
|---|---|---|
| **デフォルト (`skip0`)** | *(不要)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`, Fused GELU→FP16 分割) + FP16 WMMA Global/Local Attention (`hipBLASLt` `1982`/`1969`, FP32 Softmax/累積)。 |
| **超高速モード (`skip3`)** | `G4_ULTRA_FAST=1` *(または `G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`, 8 KB LDS) + FP16 WMMA Global/Local Attention。 |
| **0-Bit 完全一致 (`MODE=0`)** | `G4_FP16_PREFILL_FAST_WMMA=0` | 独立 FP16-KV オラクルとビット完全一致する FP32 Dense/MoE および FP32 Attention 経路（`local_fp16_cache` 回帰ゲート）。 |

---

## ベンチマークおよび測定条件

### ハードウェア・実行環境
- **GPU**: 単体 AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, 24 GB VRAM)
- **ツールチェーン**: 隔離 ROCm `10.2.0a20261022` (`source /opt/gemma4-rocm10.2/env.sh`, ランチャ `/opt/gemma4-rocm10.2/run-7900xtx`)
- **チェックポイント**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`, `Q4_0` 266 + `F32` 392 テンソル, MTP 0)
- **共通フラグ**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 実文書 EN→KO P=10,000 / G=64 5回計測ベンチマーク (`B=1, 2, 4`)
- **ワークロード**: 10,000 トークン実文書 4 本 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`)、`--context 16384`、`--warmup 1 --repetitions 5`。

#### デフォルト (`skip0`, 環境変数なし)
| 同時セッション | Cold プリフィル (tok/s / ms) | Warm プリフィル中央値 (最小–最大, tok/s / ms) | Warm デコード中央値 (tok/s) |
|---:|---:|---:|---:|
| B=1 | 4,176.8 (2,394.2 ms) | 4,168.7 (4,161.3–4,173.7 / 2,398.8 ms) | **216.9** |
| B=2 | 4,166.2 (4,800.5 ms) | 4,147.7 (4,140.3–4,160.1 / 4,822.0 ms) | **320.8** |
| B=4 | 4,141.7 (9,657.8 ms) | 4,116.7 (4,108.0–4,134.7 / 9,716.6 ms) | **440.3** |

#### 超高速モード (`G4_ULTRA_FAST=1` / `skip3`)
| 同時セッション | Cold プリフィル (tok/s / ms) | Warm プリフィル中央値 (最小–最大, tok/s / ms) | Warm デコード中央値 (tok/s) |
|---:|---:|---:|---:|
| B=1 | 6,352.3 (1,574.2 ms) | 6,342.6 (6,338.9–6,355.0 / 1,576.6 ms) | **216.2** |
| B=2 | 6,359.3 (3,145.0 ms) | 6,345.0 (6,332.7–6,351.1 / 3,152.1 ms) | **320.1** |
| B=4 | 6,343.5 (6,305.7 ms) | 6,319.7 (6,315.8–6,335.4 / 6,329.4 ms) | **439.8** |

### 2. プロンプト長別 TTFT カーブ (`B=1`, `G=1`, `--context 12000`, 5回中央値)

| プロンプト長 | デフォルト (`skip0`) Cold / Warm | 超高速 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 3. 5,000 トークン EN→KO 精度・速度比較 vs `llama.cpp` (`B=1`, 同一 5,000 トークン ID)
- **プロンプト**: `01_tls_networking.txt` 先頭 5,000 `chat_user` トークン (`--context 8192`)。
- **精度基準**: ネイティブ `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`、2/8 トークン独立 FP16-KV オラクルと 0-bit 一致検証済み)。

| エンジン / モード | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 デコード (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65トークン一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | 一致 | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | 一致 | 10/10 | 65/65 |
| **Native デフォルト (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **一致** | **10/10** | **65/65** |
| **Native 超高速 (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **一致** | **10/10** | **65/65** |

### テストおよび未実行ゲート
- `ctest --test-dir build --output-on-failure`: **25/25 PASS** (`#3 memory` はモデル引数なしのため Skipped、`local_memory`, `blas_local_attention`, `blas_attention`, `local_fp16_cache`, `blas` すべて PASS)。
- 未実行ゲート (`NOT_RUN`): P=10,000/G=5,000 長文生成ゲート、4 同時 200k コンテキスト常駐ゲート、`skip3` の 4 文書全 10k 出力一致比較。

---

## ビルドと実行

### ビルド
```bash
source /opt/gemma4-rocm10.2/env.sh
./tools/build.sh

# テスト実行
/opt/gemma4-rocm10.2/run-7900xtx ctest --test-dir build --output-on-failure
```

### 推論 (`g4_infer`)
```bash
# デフォルトモード (skip0, 高精度)
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model /path/to/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'

# 超高速モード (skip3): 先頭に G4_ULTRA_FAST=1 を指定
# 0-bit 完全一致 (MODE=0): 先頭に G4_FP16_PREFILL_FAST_WMMA=0 を指定
```

### ベンチマーク (`g4_engine_bench`)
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

> **Windows ユーザー向け**: ネイティブ Windows x64 HIP ビルドおよびポータブル ZIP パッケージャは [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) ブランチをご覧ください。
