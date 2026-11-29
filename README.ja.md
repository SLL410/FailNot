# Gemma 4 26B-A4B ネイティブ HIP/ROCm エンジン (Linux)

**言語**: [English](README.md) | [한국어](README.ko.md) | **日本語** | [简体中文](README.zh-CN.md)

**AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** および ROCm 10.2 向けに最適化された **Gemma 4 26B-A4B** (`Q4_0` GGUF、公式 Unsloth **`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`** で実測) ネイティブ C++20/HIP 推論エンジンです。

- **ドラフティング / 投機的デコード不使用**: すべてのスループット値は MTP・ドラフティングなしの純粋な自己回帰デコード結果です（`draft_enabled: false`、MTP テンソル `0` 個）。
- **ネイティブモデル構造を完全維持**: 全 30 層（ローカル 1024 スライディングウィンドウ・リングキャッシュ 25 層 + グローバルフルアテンション 5 層）、全 128 ルーテッドエキスパート（`top-8`）、元の `Q4_0` 重み、既定 FP16 KV キャッシュ（選択可能な K/V 独立 KV キャッシュ量子化 `f16`/`q8_0`/`q4_0` 対応）、FP32 残差/正規化/RoPE/ソフトマックス/累積/ルーター演算を保持。CPU オフロード、追加重み量子化、コンテキスト切り捨てはありません。
- **標準 `Q4_0` および公式チャットテンプレート対応**: 標準 FP16 スケール `Q4_0` チェックポイント（`unsloth/gemma-4-26B-A4B-it-qat-GGUF` および互換 `Q4_0` 派生モデル）でベクトル化 FP16 WMMA プリフィルおよび公式 Gemma 4 non-thinking チャットテンプレートをサポートします。
- **ゼロオーバーヘッド GPU サンプラー（非グリーディ既定）**: 100% GPU 側 2-pass top-K / min-P / top-P / temperature サンプラー（`--decode-graph` キャプチャ対応、追加 VRAM `0 B`、ステップあたり `0.4%` オーバーヘッド）を既定で有効化し、決定論的な `--greedy` をオプション選択できます。
- **K/V 独立 KV キャッシュ量子化・256K コンテキスト**: `--kv-k-format` / `--kv-v-format`（`f16`、`q8_0`、`q4_0`、既定 `f16/f16`）の独立指定とゼロバリア wave32 split-K デコード＋WMMA タイルプリフィルにより、単一 24 GB GPU で `B=1 × 256K`（`f16/f16`）、`B=2 × 256K`（`f16/q8_0` または `q8_0/q8_0`）、`B=4 × 200K`（`q8_0/q8_0`、`508.5 tok/s`）、`B=4 × 256K`（`q8_0/q4_0` または `q4_0/q4_0`）を収容します。

---

## 実行モードおよびサンプリングモード

### プリフィル実行モード
| モード | 環境変数 | 説明 |
|---|---|---|
| **既定 (`skip0`)** | *(設定不要)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`、Fused GELU→FP16 分割) + FP16 WMMA Global/Local Attention (`hipBLASLt` `1982`/`1969`、FP32 ソフトマックス・累積)。 |
| **超高速 (`skip3`)** | `G4_ULTRA_FAST=1` *(または `G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`、8 KB LDS) + FP16 WMMA Global/Local Attention。 |
| **0-Bit 厳密 (`MODE=0`)** | `G4_FP16_PREFILL_FAST_WMMA=0` | 独立 FP16-KV オラクルとビット単位で一致する FP32 順序 Dense/MoE および FP32 アテンション（`local_fp16_cache` 回帰ゲート）。 |

### デコード / サンプリングモード (`g4_infer`・`g4_engine_bench`)
| モード | CLI フラグ | 説明 |
|---|---|---|
| **既定（非グリーディ）** | *(既定: `--temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 42`)* | `(seed, session, position)` ベースの SplitMix64 RNG を用いる GPU 側 top-K / min-P / top-P / temperature サンプラー。翻訳や自然な長文生成に推奨。 |
| **グリーディ（選択オプション）** | `--greedy` *(または `--temp 0`)* | Softcap ロジット（`30.0 * tanh(x / 30.0)`）上の決定論的 argmax デコード。厳密な回帰確認や再現性ベンチマークに推奨。 |

### K/V 独立 KV キャッシュ量子化・単一 24 GB カード バッチ別推奨設定
- **CLI フラグ**: `--kv-format <f16|q8_0|q4_0|f32>` で K/V を同時設定（既定 `f16`）、`--kv-k-format <fmt>` と `--kv-v-format <fmt>` で Key と Value を個別に上書きできます（例: `--kv-k-format f16 --kv-v-format q8_0`）。
- **コンテキスト範囲**: セッションあたり最大 `262,144` (256K) トークン。デスクトップ環境やブラウザと GPU を共有する場合は、空き VRAM を最低 `3–4 GiB` 以上残すプリセットを推奨します。

| バッチ | セッション別コンテキスト | 推奨 KV (`K / V`) | 実測 VRAM 使用 / 空き | 備考 |
|---:|---:|---|---:|---|
| **B=1** | 最大 **256K** (`262,144`) | **`f16 / f16`** *(既定)* | `19,462 / 5,098 MiB` | 無劣化 FP16 精度 + 最速ネイティブデコード (`227.8 tok/s`)。 |
| **B=2** | 最大 **256K** (`262,144`) | **`q8_0 / q8_0`** *(デスクトップ安全)* / **`f16 / q8_0`** *(最高品質)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0` は 10k EN→KO で `65/65` 完全一致、`q8_0/q8_0` は `4.7 GiB` 空きを確保。 |
| **B=4** | 最大 **64K** (`65,536`) | **`f16 / f16`** *(既定)* | `20,384 / 4,176 MiB` | 無劣化 FP16 精度、`4.1 GiB` 空き。 |
| **B=4** | **200K** (`200,000`) | **`q8_0 / q4_0`** *(デスクトップ安全)* / **`q8_0 / q8_0`** *(専用 GPU)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | 単一カードで `4 × 200K` 収容、`q8_0/q8_0` は合計 `508.5 tok/s` を記録。 |
| **B=4** | **256K** (`262,144`) | **`q4_0 / q4_0`** *(デスクトップ安全)* / **`q8_0 / q4_0`** *(専用 GPU)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | 単一 24 GB カードで合計 `1,048,576` コンテキストトークンを収容 (`491.1` / `475.8 tok/s`)。 |

---

## ベンチマークおよび測定条件

### ハードウェアと環境
- **GPU**: 単体 AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, wave32, `24,560 MiB` VRAM)
- **ツールチェーン**: 分離 ROCm `10.2.0a20261022` (`source /opt/gemma4-rocm10.2/env.sh`、ランチャー `/opt/gemma4-rocm10.2/run-7900xtx`)
- **チェックポイント**: Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (SHA-256 `a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891`、`Q4_0` 266 個 + `F32` 392 個、MTP 0 個)
- **共通フラグ**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 実 EN→KO P=10,000 / G=64 5 回反復ベンチマーク (`B=1, 2, 4`)
- **ワークロード**: 10,000 トークンの実英韓翻訳プロンプト 4 種 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`)、`--context 16384`、`--warmup 1 --repetitions 5`、`--greedy`、熱平衡連続実行。

#### 既定モード (`skip0`、環境変数なし)
| 同時セッション | Cold プリフィル (tok/s / ms) | Warm プリフィル中央値 (最小–最大, tok/s / ms) | Warm デコード中央値 (tok/s) | VRAM 使用 / 空き |
|---:|---:|---:|---:|---:|
| B=1 | 4,151.0 (2,409.0 ms) | 4,131.7 (4,130.2–4,137.1 / 2,420.3 ms) | **214.4** | 14,662 / 9,898 MiB |
| B=2 | 4,135.2 (4,836.5 ms) | 4,111.2 (4,104.6–4,127.4 / 4,864.8 ms) | **324.9** | 15,288 / 9,272 MiB |
| B=4 | 4,114.0 (9,723.0 ms) | 4,084.7 (4,073.8–4,100.1 / 9,792.7 ms) | **434.9** | 16,542 / 8,018 MiB |

#### 超高速モード (`G4_ULTRA_FAST=1` / `skip3`)
| 同時セッション | Cold プリフィル (tok/s / ms) | Warm プリフィル中央値 (最小–最大, tok/s / ms) | Warm デコード中央値 (tok/s) | VRAM 使用 / 空き |
|---:|---:|---:|---:|---:|
| B=1 | 6,332.4 (1,579.2 ms) | 6,298.0 (6,291.6–6,313.3 / 1,587.8 ms) | **214.8** | 14,662 / 9,898 MiB |
| B=2 | 6,329.7 (3,159.7 ms) | 6,298.6 (6,289.2–6,313.2 / 3,175.3 ms) | **325.1** | 15,288 / 9,272 MiB |
| B=4 | 6,315.5 (6,333.6 ms) | 6,280.5 (6,268.4–6,294.3 / 6,368.9 ms) | **435.1** | 16,542 / 8,018 MiB |

### 2. 128K 長文プリフィルおよびデコード (`P=131,072`, `G=64`, `B=1`)
- **条件**: `--concurrency 1 --context 131200 --prompt-tokens 131072 --generated-tokens 64 --ignore-eos --warmup 1 --repetitions 1 --greedy`、合成自然言語トークンフィクスチャ。

| モード | Cold プリフィル (tok/s / 秒) | Warm プリフィル (tok/s / 秒) | 128K 深度デコード (tok/s) | VRAM 使用 / 空き |
|---|---:|---:|---:|---:|
| **既定 (`skip0`)** | **2,400.6** (54.60 s) | **2,389.4** (54.86 s) | **130.0** | 16,906 / 7,654 MiB |
| **超高速 (`G4_ULTRA_FAST=1`)** | **2,997.0** (43.73 s) | **2,987.9** (43.87 s) | **130.4** | 16,906 / 7,654 MiB |

### 3. 20K 長文デコード (`既定 skip0`)
- **条件**: `--ignore-eos --warmup 0 --repetitions 1 --greedy`、`P=1,024`、合成自然言語トークンフィクスチャ。

| 構成 | 総生成トークン | プリフィル (tok/s / 秒) | 合計デコード (tok/s / 所要時間) | VRAM 使用 / 空き |
|---|---:|---:|---:|---:|
| `B=1`, `G=20,000`, `--context 24576` | 20,000 tok | 4,502.0 (0.23 s) | **211.5 tok/s** (94.54 s) | 14,830 / 9,730 MiB |
| `B=4`, `G=5,000 × 4`, `--context 8192` | 20,000 tok | 4,526.1 (0.90 s) | **503.4 tok/s** (39.73 s) | 15,918 / 8,642 MiB |

### 4. 非グリーディ既定 vs グリーディ・デコード比較 (`B=1`, `P=1,024`, `G=128`)
- **条件**: `--context 4096 --ignore-eos --warmup 1 --repetitions 5`、`--decode-graph`、既定 `skip0`。

| サンプリングモード | Warm デコード中央値 (tok/s) | VRAM 使用 (`hipMemGetInfo`) | 追加 VRAM |
|---|---:|---:|---:|
| **既定 非グリーディ** (`temp=0.3, top_k=64, top_p=0.95, min_p=0.05`) | **223.0** | 14,422 MiB | **0 MiB** |
| **グリーディ (`--greedy`)** | **223.9** | 14,422 MiB | — |

### 5. VRAM 使用量およびコンテキスト容量 (`24,560 MiB` RX 7900 XTX)
- `hipMemGetInfo` エンドポイントサンプル（`device_used_max_endpoint_sample_bytes`）で測定。ネイティブ・スライディングウィンドウ・リングキャッシュにより、25 個のローカル層はセッションあたり 1,024 トークンのみ保持し、5 個のグローバル層のみ全コンテキストを保持します。

| 構成 | VRAM 使用 | VRAM 空き | 最適化前比の削減量 |
|---|---:|---:|---:|
| `B=1`, `C=16,384` | **14,662 MiB** | 9,898 MiB | -1,024 MiB |
| `B=2`, `C=16,384` | **15,288 MiB** | 9,272 MiB | -1,034 MiB |
| `B=4`, `C=16,384` | **16,542 MiB** | 8,018 MiB | -1,050 MiB |
| `B=1`, `C=131,200` (128K) | **16,906 MiB** | 7,654 MiB | — |
| `B=4`, `C=65,536` | **20,384 MiB** | 4,176 MiB | -1,048 MiB |
| `B=4`, `C=118,528` (単一 24 GB 最大収容) | **24,384 MiB** | 176 MiB | +7,680 ctx/sess |

### 6. プロンプト長別 TTFT 推移 (`B=1`, `G=1`, `--context 12000`, 5 回中央値)

| プロンプト長 | 既定 (`skip0`) Cold / Warm | 超高速 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 63.5 ms / **56.1 ms** (2,280 tok/s) | 45.8 ms / **38.1 ms** (3,358 tok/s) |
| 512 tok | 130.4 ms / **126.0 ms** (4,065 tok/s) | 84.6 ms / **79.7 ms** (6,426 tok/s) |
| 1,024 tok | 223.7 ms / **223.7 ms** (4,578 tok/s) | 139.0 ms / **136.9 ms** (7,479 tok/s) |
| 5,000 tok | 1,162.8 ms / **1,165.7 ms** (4,289 tok/s) | 727.9 ms / **732.4 ms** (6,827 tok/s) |
| 10,000 tok | 2,361.2 ms / **2,373.0 ms** (4,214 tok/s) | 1,516.8 ms / **1,525.5 ms** (6,555 tok/s) |

### 7. 10,000 トークン EN→KO モード別精度・速度比較 (`B=1`, `--greedy`, `01_tls_networking.txt`)
- **条件**: `--context 16384 --chat-user --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 1 --greedy`。
- **精度基準**: ネイティブ `MODE=0`（`G4_FP16_PREFILL_FAST_WMMA=0`、高精度 2-half FP16-KV 経路）。

| モード | 10k Cold (tok/s / ms) | 10k Warm (tok/s / ms) | B=1 デコード (tok/s) | `MODE=0` 比 65 トークン一致 |
|---|---:|---:|---:|---:|
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,884.9 (5,305 ms) | 1,882.3 (5,313 ms) | 213.3 | 基準 (65/65) |
| **Native 既定 (`skip0`)** | **4,153.4 (2,408 ms)** | **4,146.7 (2,412 ms)** | **215.2** | **65/65 (完全一致)** |
| **Native 超高速 (`G4_ULTRA_FAST=1`)** | **6,424.5 (1,557 ms)** | **6,399.7 (1,563 ms)** | **216.7** | **54/65** |

### 8. K/V 独立 KV キャッシュ量子化ベンチマーク (`既定 skip0`、`--greedy`)
- **10k EN→KO 精度・速度比較 (`B=1`, `P=10,000`, `G=64`, `C=16,384`, `01_tls_networking.txt`)**:

| KV 形式 (`K / V`) | Warm プリフィル (tok/s) | Warm デコード (tok/s) | VRAM 使用 / 空き | `f16/f16` 比 65 トークン一致 |
|---|---:|---:|---:|---:|
| **`f16 / f16`** *(既定)* | 4,144.4 | **216.9** | 14,662 / 9,898 MiB | 基準 (65/65) |
| **`f16 / q8_0`** | 4,131.8 | **175.3** | 14,512 / 10,048 MiB | **65/65 (完全一致)** |
| **`q8_0 / q8_0`** | 4,150.2 | **174.8** | 14,366 / 10,194 MiB | 54/65 |
| **`q8_0 / q4_0`** | 4,136.6 | **169.8** | 14,288 / 10,272 MiB | 53/65 |
| **`q4_0 / q4_0`** | 4,138.5 | **170.9** | 14,212 / 10,348 MiB | 53/65 |

- **単一 24 GB 高コンテキスト容量および 128K 深度 (`--ignore-eos`, `--warmup 1 --repetitions 1`, `--greedy`)**:

| 構成 | プロンプト / 生成 | Warm プリフィル (tok/s) | Warm デコード (tok/s) | VRAM 使用 / 空き |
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

### テストスイート検証
- `ctest --test-dir build --output-on-failure`: **26/26 PASS**（`#3 memory` はチェックポイント引数未指定時 Skipped、9 種 `{f16,q8_0,q4_0}` K/V ペア + `B=4` + HIP-Graph + WMMA プリフィルを検証する `#17 kv_quant`、`local_memory`、`blas_local_attention`、`blas_attention`、`fast_misc` GPU サンプリングテスト、`local_fp16_cache`、`blas` すべて PASS）。

---

## ビルドと実行

### ビルド
```bash
source /opt/gemma4-rocm10.2/env.sh
./tools/build.sh

# 全テスト実行
/opt/gemma4-rocm10.2/run-7900xtx ctest --test-dir build --output-on-failure
```

### 推論 (`g4_infer`)
```bash
# 既定モード (skip0 + 非グリーディ GPU サンプリング: temp=0.3, top_k=64, top_p=0.95, min_p=0.05)
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --sessions 1 --context 16384 --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --chat --max-output 256 \
  --text 'Translate into Japanese: The meeting starts at nine tomorrow morning.'

# K/V 独立 KV キャッシュ量子化 (既定: --kv-format f16):
#   --kv-k-format f16 --kv-v-format q8_0    (10k 無劣化一致、B=2 256K)
#   --kv-k-format q8_0 --kv-v-format q8_0   (B=2 256K デスクトップ安全 / B=4 200K 専用 GPU)
#   --kv-k-format q8_0 --kv-v-format q4_0   (B=4 200K デスクトップ安全 / B=4 256K 専用 GPU)
#   --kv-k-format q4_0 --kv-v-format q4_0   (B=4 256K デスクトップ安全)
# 非グリーディパラメータ調整:
#   --temp 0.6 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 123
# 決定論的グリーディモード:
#   --greedy   (または --temp 0)
# 超高速プリフィルモード (skip3): 先頭に G4_ULTRA_FAST=1 を付与
# 0-bit 厳密プリフィルモード (MODE=0): 先頭に G4_FP16_PREFILL_FAST_WMMA=0 を付与
```

### ベンチマーク (`g4_engine_bench`)
```bash
/opt/gemma4-rocm10.2/run-7900xtx build/g4_engine_bench \
  --model /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode \
  --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-dir tools/fixtures/translation_en_ko_p10k --chat-user \
  --prompt-tokens 10000 --generated-tokens 64 --warmup 1 --repetitions 5 \
  --greedy --diagnostic bench_p10k
```

> **Windows ユーザー向け**: ネイティブ Windows x64 HIP ビルドおよびポータブル ZIP パッケージャーは [`gemma4-26b-a4b-windows`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b-windows) ブランチをご覧ください。
