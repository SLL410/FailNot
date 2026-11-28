# Gemma 4 26B-A4B ネイティブ HIP エンジン — Windows x64 ポータブル

**言語**: [English](README.md) | [한국어](README.ko.md) | **日本語** | [简体中文](README.zh-CN.md)

**AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)** 向け **Gemma 4 26B-A4B** (`Q4_0` GGUF) のネイティブ Windows 64-bit HIP 移植および自己完結型ポータブル ZIP パッケージャブランチです。

- **ドラフティング / 投機的デコード不使用**: MTP やドラフティングを使わない通常の自己回帰（greedy）デコードのみ使用します（`draft_enabled: false`、MTP テンソル `0`）。
- **モデル仕様を完全保持**: 全 30 層（ローカル 1024 スライディングウィンドウ・リングキャッシュ 25 層 + グローバルフルアテンション 5 層）、全 128 ルーティングエキスパート（`top-8`）、元 `Q4_0` 重み、FP16 KV キャッシュ、FP32 残差/正規化/RoPE/Softmax/累積/ルータ演算を維持します。CPU オフロード・追加量子化・コンテキスト切り捨てなし。
- **Windows 移植内容**:
  - Win32 メモリマップ GGUF ローダ (`CreateFileW` / `CreateFileMappingW` / `MapViewOfFile`、15 GB 超のモデル対応)
  - `g4_engine_bench.exe` 向け純 C++20 ストリーミング SHA-256（外部ハッシュツール不要）
  - ポータブル ZIP パッケージャ (`scripts/build_windows_portable.ps1`): `g4_infer.exe`, `g4_engine_bench.exe`, `g4_inspect.exe`, `g4_device_probe.exe` と HIP/rocBLAS/hipBLASLt DLL・Tensile カーネル群・バッチランチャを一括梱包
  - GitHub Actions ワークフロー (`.github/workflows/build-windows-portable.yml`): `gemma4-26b-a4b-win64-portable.zip` をビルド・アップロード

---

## プリフィル実行モード

| モード | 環境変数 | 説明 |
|---|---|---|
| **デフォルト (`skip0`)** | *(不要)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`, Fused GELU→FP16 分割) + FP16 WMMA Global/Local Attention (`hipBLASLt` `1982`/`1969`, FP32 Softmax/累積)。 |
| **超高速モード (`skip3`)** | `set G4_ULTRA_FAST=1` *(または `set G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`, 8 KB LDS) + FP16 WMMA Global/Local Attention。 |
| **0-Bit 完全一致 (`MODE=0`)** | `set G4_FP16_PREFILL_FAST_WMMA=0` | 独立 FP16-KV オラクルとビット完全一致する FP32 Dense/MoE および FP32 Attention 経路。 |

---

## 動作要件とビルド (Windows 10/11 x64)

### 実行要件（ポータブル ZIP）
- AMD Radeon RX 7900 XTX (`gfx1100`) および最新の AMD Software: Adrenalin Edition ドライバ
- Visual C++ 2022 Redistributable (x64)
- ローカルチェックポイント: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`

### Windows ローカルでポータブル ZIP をビルド
AMD HIP SDK / ROCm for Windows (`clang++`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3 が必要です。

```powershell
.\scripts\build_windows_portable.ps1
# HIP SDK のパスを明示する場合:
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```

出力:
- ポータブルフォルダ: `dist\gemma4-26b-a4b-win64-portable\`
- ポータブル ZIP: `dist\gemma4-26b-a4b-win64-portable.zip`

### ポータブルバンドルの実行
`gemma4-26b-a4b-win64-portable.zip` を展開して実行します。

```bat
:: デフォルトモード (skip0, 高精度)
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Korean: The meeting starts at nine tomorrow morning."

:: 超高速モード (skip3)
set G4_ULTRA_FAST=1
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Hello"

:: ベンチマーク実行 (デフォルト 5,000 トークン)
bench_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf
```

---

## 参考ベンチマークおよび測定条件

> **検証環境に関する注記**: 以下の数値は共通エンジンコードベースを **Linux ROCm `10.2.0a20261022`** + 単体 **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB VRAM)** で実測した結果です（`ctest`: 25/25 PASS）。Windows ネイティブバイナリのビルドおよび Windows 実機でのベンチマークは Linux ホスト上では `NOT_RUN` であり、Windows 実機または `.github/workflows/build-windows-portable.yml` にて実行してください。

### 共通条件
- **チェックポイント**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`, `Q4_0` 266 + `F32` 392, MTP 0)
- **フラグ**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. 実文書 EN→KO P=10,000 / G=64 5回計測ベンチマーク (`B=1, 2, 4`, Linux ROCm 10.2)
ワークロード: 10,000 トークン実文書 4 本 (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`)、`--context 16384`、`--warmup 1 --repetitions 5`。

#### デフォルト (`skip0`)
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

### 2. プロンプト長別 TTFT カーブ (`B=1`, `G=1`, `--context 12000`, 5回中央値, Linux ROCm 10.2)

| プロンプト長 | デフォルト (`skip0`) Cold / Warm | 超高速 (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 3. 5,000 トークン EN→KO 精度・速度比較 vs `llama.cpp` (`B=1`, 同一 5,000 トークン ID, Linux ROCm 10.2)

| エンジン / モード | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 デコード (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65トークン一致 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | 一致 | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | 一致 | 10/10 | 65/65 |
| **Native デフォルト (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **一致** | **10/10** | **65/65** |
| **Native 超高速 (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **一致** | **10/10** | **65/65** |

### 未実行ゲート (`NOT_RUN`)
- Windows 実機での HIP SDK ビルドおよび実測ベンチマーク: `NOT_RUN`（Linux ホスト）
- P=10,000/G=5,000 長文生成ゲートおよび 4 同時 200k コンテキスト常駐ゲート: `NOT_RUN`

> **Linux ユーザー向け**: [`gemma4-26b-a4b`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b) ブランチをご覧ください。
