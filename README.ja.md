# Gemma 4 26B-A4B ネイティブ HIP エンジン — Windows x64 ポータブル

**言語**: [English](README.md) | [한국어](README.ko.md) | **日本語** | [简体中文](README.zh-CN.md)

**AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** を対象とした **Gemma 4 26B-A4B** (`Q4_0` GGUF) ネイティブ Windows 64-bit HIP ポートおよびポータブル ZIP パッケージャーです。

- **ドラフティング / 投機的デコード不使用**: MTP・ドラフティングなしの純粋な自己回帰デコードのみ使用します（`draft_enabled: false`、MTP テンソル `0` 個）。
- **ネイティブモデル構造を完全維持**: 全 30 層（ローカル 1024 スライディングウィンドウ・リングキャッシュ 25 層 + グローバルフルアテンション 5 層）、全 128 ルーテッドエキスパート（`top-8`）、元の `Q4_0` 重み、FP16 KV キャッシュ、FP32 残差/正規化/RoPE/ソフトマックス/累積/ルーター演算を保持。CPU オフロード、追加量子化、コンテキスト切り捨てはありません。
- **ゼロオーバーヘッド GPU サンプラー（非グリーディ既定）**: 100% GPU 側 2-pass top-K / min-P / top-P / temperature サンプラー（`--decode-graph` キャプチャ対応、追加 VRAM `0 B`、ステップあたり `<0.8%` オーバーヘッド）を既定で有効化し、決定論的な `--greedy` をオプション選択できます。
- **メモリ最適化ワークスペース（`-1.0 GiB` VRAM 削減）**: 単一 `hipBLASLt` ハンドル共有、`rocBLAS` 遅延初期化、プリフィルフェーズ別バッファエイリアシング、コンパクト FP16 アテンションスクラッチ、第 2 プリフィルレーン遅延割り当てにより、24 GB VRAM で 128K 単一セッション（`16.5 GiB` 使用、`7.5 GiB` 空き）および 4 同時セッション最大 `118,528` コンテキストを収容します。
- **Windows ポートの主な特徴**:
  - Win32 メモリマップ GGUF ローダー（`CreateFileW` / `CreateFileMappingW` / `MapViewOfFile`、15 GB 超のチェックポイント対応）
  - `g4_engine_bench.exe` 内の純粋 C++20 ストリーミング SHA-256（外部ハッシュバイナリ不要）
  - ポータブル ZIP パッケージャー（`scripts/build_windows_portable.ps1`）：`g4_infer.exe`、`g4_engine_bench.exe`、`g4_inspect.exe`、`g4_device_probe.exe`、HIP/rocBLAS/hipBLASLt DLL、Tensile カーネルテーブル、バッチランチャーを一括同梱
  - GitHub Actions ワークフロー（`.github/workflows/build-windows-portable.yml`）による `gemma4-26b-a4b-win64-portable.zip` 自動ビルド

---

## 実行モードおよびサンプリングモード

### プリフィル実行モード
| モード | 環境変数 | 説明 |
|---|---|---|
| **既定 (`skip0`)** | *(設定不要)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`、Fused GELU→FP16 分割) + FP16 WMMA Global/Local Attention (`hipBLASLt` `1982`/`1969`、FP32 ソフトマックス・累積)。 |
| **超高速 (`skip3`)** | `set G4_ULTRA_FAST=1` *(または `set G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`、8 KB LDS) + FP16 WMMA Global/Local Attention。 |
| **0-Bit 厳密 (`MODE=0`)** | `set G4_FP16_PREFILL_FAST_WMMA=0` | 独立 FP16-KV オラクルとビット単位で一致する FP32 順序 Dense/MoE および FP32 アテンション。 |

### デコード / サンプリングモード (`g4_infer.exe`・`g4_engine_bench.exe`)
| モード | CLI フラグ | 説明 |
|---|---|---|
| **既定（非グリーディ）** | *(既定: `--temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05 --seed 42`)* | `(seed, session, position)` ベースの SplitMix64 RNG を用いる GPU 側 top-K / min-P / top-P / temperature サンプラー。翻訳や自然な長文生成に推奨。 |
| **グリーディ（選択オプション）** | `--greedy` *(または `--temp 0`)* | Softcap ロジット（`30.0 * tanh(x / 30.0)`）上の決定論的 argmax デコード。厳密な回帰確認や再現性ベンチマークに推奨。 |

---

## 動作要件とビルド (Windows 10/11 x64)

### 実行環境 (ポータブル ZIP)
- 最新 AMD Software: Adrenalin Edition ドライバー導入済み AMD Radeon RX 7900 XTX (`gfx1100`)
- Visual C++ 2022 再頒布可能パッケージ (x64)
- ローカルチェックポイント: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`

### ローカルでのポータブル ZIP ビルド
AMD HIP SDK / ROCm for Windows (`clang++`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3 が必要です:

```powershell
.\scripts\build_windows_portable.ps1
# HIP SDK パスを明示する場合:
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```

出力先:
- ポータブルディレクトリ: `dist\gemma4-26b-a4b-win64-portable\`
- ポータブルアーカイブ: `dist\gemma4-26b-a4b-win64-portable.zip`

### ポータブルバンドルの実行
`gemma4-26b-a4b-win64-portable.zip` を展開して実行します:

```bat
:: 既定モード (skip0 + 非グリーディ GPU サンプリング: temp=0.3, top_k=64, top_p=0.95, min_p=0.05)
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Japanese: The meeting starts at nine tomorrow morning."

:: 決定論的グリーディモード
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 --greedy ^
  --text "Hello"

:: 超高速プリフィルモード (skip3)
set G4_ULTRA_FAST=1
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Hello"

:: ベンチマーク (既定 5k トークン、決定論実行時は --greedy を追加)
bench_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf --greedy
```

---

## 参考ベンチマークおよび測定条件 (Linux ROCm 10.2 実測)

> **測定環境**: 以下の数値はすべて共通エンジンコードベースを **Linux ROCm `10.2.0a20261022`** および単体 **AMD Radeon RX 7900 XTX (`gfx1100`, `24,560 MiB` VRAM)** で実測した結果です（`ctest`: **25/25 PASS**）。

### 共通測定条件
- **チェックポイント**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`、`Q4_0` 266 個 + `F32` 392 個、MTP 0 個)
- **フラグ**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 実 EN→KO P=10,000 / G=64 5 回反復ベンチマーク (`B=1, 2, 4`)
ワークロード: 10,000 トークンの実英韓翻訳プロンプト 4 種 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`)、`--context 16384`、`--warmup 1 --repetitions 5`、`--greedy`、熱平衡連続実行。

#### 既定モード (`skip0`)
| 同時セッション | Cold プリフィル (tok/s / ms) | Warm プリフィル中央値 (最小–最大, tok/s / ms) | Warm デコード中央値 (tok/s) | VRAM 使用 / 空き |
|---:|---:|---:|---:|---:|
| B=1 | 4,100.2 (2,438.9 ms) | 4,087.5 (4,084.1–4,090.0 / 2,446.5 ms) | **214.9** | 14,662 / 9,898 MiB |
| B=2 | 4,081.5 (4,900.2 ms) | 4,073.0 (4,066.3–4,083.3 / 4,910.4 ms) | **324.6** | 15,288 / 9,272 MiB |
| B=4 | 4,080.7 (9,802.3 ms) | 4,056.2 (4,050.3–4,063.9 / 9,861.5 ms) | **437.5** | 16,542 / 8,018 MiB |

#### 超高速モード (`G4_ULTRA_FAST=1` / `skip3`)
| 同時セッション | Cold プリフィル (tok/s / ms) | Warm プリフィル中央値 (最小–最大, tok/s / ms) | Warm デコード中央値 (tok/s) | VRAM 使用 / 空き |
|---:|---:|---:|---:|---:|
| B=1 | 6,303.8 (1,586.3 ms) | 6,284.1 (6,272.9–6,298.0 / 1,591.3 ms) | **214.4** | 14,662 / 9,898 MiB |
| B=2 | 6,306.1 (3,171.6 ms) | 6,271.2 (6,269.3–6,282.0 / 3,189.2 ms) | **325.3** | 15,288 / 9,272 MiB |
| B=4 | 6,288.7 (6,360.6 ms) | 6,256.4 (6,245.2–6,263.2 / 6,393.4 ms) | **436.7** | 16,542 / 8,018 MiB |

### 2. 128K 長文プリフィルおよびデコード (`P=131,072`, `G=64`, `B=1`)
- **条件**: `--concurrency 1 --context 131200 --prompt-tokens 131072 --generated-tokens 64 --ignore-eos --warmup 1 --repetitions 1`。

| モード | Cold プリフィル (tok/s / 秒) | Warm プリフィル (tok/s / 秒) | 128K 深度デコード (tok/s) | VRAM 使用 / 空き |
|---|---:|---:|---:|---:|
| **既定 (`skip0`)** | **2,442.5** (53.66 s) | **2,413.2** (54.31 s) | **131.5** | 16,906 / 7,654 MiB |
| **超高速 (`G4_ULTRA_FAST=1`)** | **3,015.9** (43.46 s) | **3,000.0** (43.69 s) | **132.2** | 16,906 / 7,654 MiB |

### 3. 20K 長文デコード (`既定 skip0`)
- **条件**: `--ignore-eos --warmup 0 --repetitions 1`、`P=1,024`。

| 構成 | 総生成トークン | プリフィル (tok/s / 秒) | 合計デコード (tok/s / 所要時間) | VRAM 使用 / 空き |
|---|---:|---:|---:|---:|
| `B=1`, `G=20,000`, `--context 24576` | 20,000 tok | 4,534.5 (0.23 s) | **213.5 tok/s** (93.70 s) | 14,830 / 9,730 MiB |
| `B=4`, `G=5,000 × 4`, `--context 8192` | 20,000 tok | 4,523.9 (0.91 s) | **473.4 tok/s** (42.25 s) | 15,918 / 8,642 MiB |

### 4. 非グリーディ既定 vs グリーディ・デコード比較 (`B=1`, `P=1,024`, `G=128`)
- **条件**: `--context 4096 --ignore-eos --warmup 1 --repetitions 5`、`--decode-graph`、既定 `skip0`。

| サンプリングモード | Warm デコード中央値 (tok/s) | VRAM 使用 (`hipMemGetInfo`) | 追加 VRAM |
|---|---:|---:|---:|
| **既定 非グリーディ** (`temp=0.3, top_k=64, top_p=0.95, min_p=0.05`) | **226.9** | 14,422 MiB | **0 MiB** |
| **グリーディ (`--greedy`)** | **228.6** | 14,422 MiB | — |

### 5. VRAM 使用量およびコンテキスト容量 (`24,560 MiB` RX 7900 XTX)

| 構成 | VRAM 使用 | VRAM 空き | 最適化前比の削減量 |
|---|---:|---:|---:|
| `B=1`, `C=16,384` | **14,662 MiB** | 9,898 MiB | -1,024 MiB |
| `B=2`, `C=16,384` | **15,288 MiB** | 9,272 MiB | -1,034 MiB |
| `B=4`, `C=16,384` | **16,542 MiB** | 8,018 MiB | -1,050 MiB |
| `B=1`, `C=131,200` (128K) | **16,906 MiB** | 7,654 MiB | — |
| `B=4`, `C=65,536` | **20,410 MiB** | 4,150 MiB | -1,022 MiB |
| `B=4`, `C=118,528` (単一 24 GB 最大収容) | **24,350 MiB** | 210 MiB | +7,680 ctx/sess |

### 6. プロンプト長別 TTFT 推移 (`B=1`, `G=1`, `--context 12000`, 5 回中央値)

| プロンプト長 | 既定 (`skip0`) Cold / Warm | 超高速 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 7. 5,000 トークン EN→KO 精度・速度比較 vs `llama.cpp` (`B=1`, `--greedy`, 同一 5,000 トークン ID)

| エンジン / モード | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 デコード (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65 トークン一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | 一致 | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | 一致 | 10/10 | 65/65 |
| **Native 既定 (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **一致** | **10/10** | **65/65** |
| **Native 超高速 (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **一致** | **10/10** | **65/65** |

> **Linux ユーザー向け**: [`gemma4-26b-a4b`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b) ブランチをご覧ください。
