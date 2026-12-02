# FailNot (v1.0.1)

**言語**: [English](README.md) | [한국어](README.ko.md) | **日本語** | [简体中文](README.zh-CN.md)

**FailNot** は **AMD RDNA3 (`gfx1100`, wave32)** GPU 向けの **Gemma 4 26B-A4B** (`Q4_0` GGUF) ネイティブ C++20/HIP 推論エンジン（Linux）です。

- **純粋な自己回帰・ネイティブ構造維持**: ドラフティング不使用（`draft_enabled: false`、MTP `0` 個）、全 30 層（ローカル 1024 リング 25 層 + グローバル 5 層）、全 128 エキスパート（`top-8`）、元の `Q4_0` 重み、FP32 正規化/RoPE/ソフトマックス/累積を保持し、CPU オフロードやコンテキスト切り捨てはありません。
- **オプトイン ネイティブ Vision (`--mmproj`)・プレフィックスキャッシュ再利用**: RDNA3 WMMA FlashAttention とゼロコピーデバイス連携を備えた 27 層 Gemma 4 ViT（`70`/`140`/`280`/`560`/`1120` ティア）およびマルチモーダル KV プレフィックスキャッシュ（`--prefix-cache`、`--shared-prefix-cache`）に対応します。`--mmproj` 省略時はテキスト専用（`+0 B` VRAM）です。
- **デバイス Paged グローバル KV キャッシュ・K/V 独立量子化**: 64 トークン単位の共有 Paged グローバル KV プール（`--paged-kv`、`--kv-pool-tokens <N|auto>`）でセッション間の容量を動的共有・`reset()` 即時回収し、`--kv-k-format` / `--kv-v-format`（`f16`/`q8_0`/`q4_0`）で最大 **256K** コンテキストに対応します。
- **OpenAI 互換 HTTP/SSE サーバー・Thinking 制御・Tool Calling**: 内蔵 `failnot-server`（既定 `http://127.0.0.1:8080`）で `/v1/chat/completions`（SSE ストリーミング・マルチモーダル `image_url`）、`/v1/completions`、`/v1/models`、`/health`、4 セッション連続バッチ、Thinking ON/OFF（`--thinking`、`enable_thinking`）と `reasoning_content` 分離・`--thinking-budget <N>` 強制終了、Gemma 4 Tool Calling（`tools` / `tool_calls`）、GPU repeat/presence/frequency ペナルティに対応します。
- **ポータブルパッケージャーとソースビルド**: 独立実行型 Linux x64 ポータブルパッケージ生成（`./tools/package_linux_portable.sh`、ROCm 未導入環境で実行可能）と標準 ROCm/HIP SDK 自動検出ビルドをサポートします。

---

## 実行環境とクイックスタート

### 要件
- **GPU**: AMD RDNA3 `gfx1100` (wave32、例: Radeon RX 7900 XTX 24 GB)
- **モデル**: 互換 Gemma 4 26B-A4B `Q4_0` GGUF チェックポイント
- **Linux ポータブルリリース**: `amdgpu` カーネルドライバー（`/dev/kfd`）搭載の Linux x86_64 — **ROCm インストール不要**
- **ソースビルド**: 標準 Linux ROCm/HIP SDK（`clang++` または `hipcc`、`ld.lld`、`rocBLAS`、`hipBLASLt`）、CMake >= 3.25、Ninja、Python 3

### 方法 A: ビルド済みポータブル版 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))
```bash
tar -xzf gemma4-26b-a4b-linux-x64-portable.tar.gz
cd gemma4-26b-a4b-linux-x64-portable

# OpenAI 互換 HTTP/SSE サーバー起動 (既定 http://127.0.0.1:8080、4 セッション Paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# CLI 推論実行 (--thinking, --thinking-budget N, --system, --tools-json 対応)
./run_gemma4.sh /path/to/model.gguf \
  --sessions 1 --context 16384 --chat --max-output 256 \
  --text 'Translate into Japanese: The meeting starts at nine tomorrow morning.'
```

### 方法 B: ソースからビルド
```bash
# ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm を自動検出 (既定 HIP_ARCH=gfx1100)
./tools/build.sh
ctest --test-dir build --output-on-failure

# 独立実行型 Linux ポータブルアーカイブを作成
./tools/package_linux_portable.sh
```

### 主な実行オプション
- **プリフィル**: 既定 `skip0` (無劣化 2-pass FP16 WMMA) | `G4_ULTRA_FAST=1` (`skip3`、1.5 倍高速) | `G4_FP16_PREFILL_FAST_WMMA=0` (0-bit 厳密 FP32)
- **Thinking・ツール呼び出し**: `--thinking` / `--no-thinking` (既定 OFF、API `chat_template_kwargs.enable_thinking`)、`--thinking-budget <N>` (N トークン到達時に `<channel|>` を強制挿入)、`--system <text>`、OpenAI `tools` / `tool_calls`
- **サンプリング**: `failnot-server` は公式 Gemma 4 既定値（`--temp 1.0 --top-k 64 --top-p 0.95 --repeat-penalty 1.0`）を採用、`--min-p`、`--presence-penalty`、`--frequency-penalty`、`--stop`、`--greedy` 対応
- **KV キャッシュ・プレフィックス再利用**: `--kv-format <f16|q8_0|q4_0>`, `--kv-k-format <fmt>`, `--kv-v-format <fmt>`, `--paged-kv --kv-pool-tokens <N|auto>`, `--prefix-cache` / `--shared-prefix-cache` / `--no-prefix-cache`
- **Vision (オプトイン)**: `--mmproj <path/to/mmproj.gguf>`, `--vision-max-tokens <70|140|280|560|1120>` (`g4_infer` の `--image <path>`、`failnot-server` の OpenAI `image_url`)

---

## 推奨設定（単一 24 GB GPU）

デスクトップ環境やブラウザと GPU を共有する場合は、空き VRAM を最低 `3–4 GiB` 残す設定を推奨します。

| バッチ | 目標コンテキスト | 推奨フラグ | 実測 VRAM (使用 / 空き) | 備考 |
|---:|---|---|---:|---|
| **B=1** | 最大 **256K** | `--kv-format f16` *(既定)* | `19,462 / 5,098 MiB` | 無劣化 FP16 + 最速デコード (`227.8 tok/s`) |
| **B=2** | 最大 **256K** | `--kv-format q8_0` *(デスクトップ)* / `--kv-k-format f16 --kv-v-format q8_0` *(高品質)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0` は 10K EN→KO で `65/65` 完全一致 |
| **B=4** | 混在 最大 **256K** *(Paged)* | `--kv-format f16 --paged-kv --kv-pool-tokens 262144` *(デスクトップ)* / `auto` *(474K)* | `20,384 / 4,176 MiB` / `24,398 / 162 MiB` | 4 セッションで無劣化 FP16 を動的共有 (`524.0–524.6 tok/s`) |
| **B=4** | 混在 最大 **256K** *(Paged)* | `--kv-format q8_0 --paged-kv --kv-pool-tokens 524288` *(デスクトップ)* | `20,134 / 4,426 MiB` | 4 セッションで 512K Q8_0 プール共有 (`505.0 tok/s`) |
| **B=4** | 全 **4 × 200K** | `--kv-k-format q8_0 --kv-v-format q4_0` *(デスクトップ)* / `q8_0/q8_0` *(専用 GPU)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | 4 セッション同時 200K (`476.4` / `508.5 tok/s`) |
| **B=4** | 全 **4 × 256K** | `--kv-format q4_0` *(デスクトップ)* / `--kv-k-format q8_0 --kv-v-format q4_0` *(専用 GPU)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | 単一カードで計 1,048,576 トークン収容 (`491.1` / `475.8 tok/s`) |

---

## 代表的な性能（実測）

単体 **AMD Radeon RX 7900 XTX (`gfx1100`, 24,560 MiB VRAM)**、公式 Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`（`Q4_0`、MTP `0` 個、`--decode-graph`、`--greedy`）での実測値。テストスイート: `ctest` **30/30 PASS**。

| シナリオ | モード / KV 設定 | Warm プリフィル (tok/s) | Warm デコード (tok/s) | VRAM (使用 / 空き) | 一致 / 備考 |
|---|---|---:|---:|---:|---|
| `10K EN→KO` (`B=1`, `C=16K`) | 既定 (`skip0`), `f16/f16` | 4,131.7 | **214.4** | 14,662 / 9,898 MiB | `MODE=0` 比 **65/65** (5 回中央値) |
| `10K EN→KO` (`B=4`, `C=16K`) | 既定 (`skip0`), `f16/f16` | 4,084.7 | **434.9** | 16,542 / 8,018 MiB | 5 回中央値 |
| `10K EN→KO` (`B=1`, `C=16K`) | 超高速 (`skip3`), `f16/f16` | **6,298.0** | **214.8** | 14,662 / 9,898 MiB | `MODE=0` 比 54/65 (5 回中央値) |
| `10K EN→KO` (`B=4`, `C=16K`) | 超高速 (`skip3`), `f16/f16` | **6,280.5** | **435.1** | 16,542 / 8,018 MiB | 5 回中央値 |
| `10K EN→KO` (`B=1`, `C=16K`) | 既定, `f16/f16` + `--paged-kv` | 4,171.9 | **211.8** | 14,664 / 9,896 MiB | 連続キャッシュ比 **65/65** 完全一致 |
| `10K EN→KO` (`B=1`, `C=16K`) | 既定, `f16/q8_0` | 4,131.8 | **175.3** | 14,512 / 10,048 MiB | `f16/f16` 比 **65/65** 完全一致 |
| `128K 長文` (`B=1`, `P=131K`) | 既定 / 超高速, `f16/f16` | 2,389.4 / **2,987.9** | **130.0** / **130.4** | 16,906 / 7,654 MiB | 128K 深度デコード |
| `20K 長文生成` (`B=1` / `B=4`) | 既定, `f16/f16` (`P=1K`) | 4,502.0 / 4,526.1 | **211.5** / **503.4** | 14,830 / 15,918 MiB | `G=20,000` / `G=5,000×4` |
| `Paged プール` (`B=4`, `C=256K`) | `f16/f16`, `--kv-pool-tokens 262144` | 4,661.6 | **524.0** | 20,384 / 4,176 MiB | 4,096 ページ共有 (`P=1K / G=64`) |
| `Paged プール` (`B=4`, `C=256K`) | `q8_0/q8_0`, `--kv-pool-tokens 524288` | 4,631.4 | **505.0** | 20,134 / 4,426 MiB | 8,192 ページ共有 (`P=1K / G=64`) |
| `4 × 200K` (`B=4`, `C=200K`) | 既定, `q8_0/q8_0` | 4,626.2 | **508.5** | 22,994 / 1,566 MiB | 単一 GPU `4 × 200K` (`P=1K / G=64`) |
| `非グリーディ` (`B=1`, `P=1K`) | 既定サンプラー vs `--greedy` | — | **223.0** vs 223.9 | 14,422 MiB (`+0 MiB`) | ステップ遅延 `0.4%` (`G=128`) |

> **Windows ユーザー向け**: [`gemma4-26b-a4b-windows`](https://github.com/SLL410/FailNot/tree/gemma4-26b-a4b-windows) ブランチをご覧ください。

## ライセンス

FailNot のオリジナルコードは [MIT License](LICENSE) の下でライセンスされています。

- 組み込みアセンブリカーネル、stb_image、および ggml 由来のコードは各アップストリームのライセンス表記を保持します。[Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- ポータブル版に含まれる ROCm コンポーネントは各ライセンスに従います。[AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 モデルの重みおよびビジョンプロジェクターは個別の規約で配布されます。[Google's Gemma 4 license](https://gemma.ai/resources/apache-2/)
