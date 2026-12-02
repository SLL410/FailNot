<div align="center">

# FailNot

**AMD RDNA3 (`gfx1100`) 向け Gemma 4 26B-A4B ネイティブ C++20/HIP 推論エンジン**

[![Platform](https://img.shields.io/badge/Platform-Linux%20x64-2ea44f?style=flat-square)](#要件)
[![GPU](https://img.shields.io/badge/GPU-AMD%20RDNA3%20gfx1100-ed1c24?style=flat-square)](#要件)
[![Model](https://img.shields.io/badge/Model-Gemma%204%2026B--A4B%20Q4__0-4285f4?style=flat-square)](#クイックスタート)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[English](README.md) · [한국어](README.ko.md) · **日本語** · [简体中文](README.zh-CN.md)

[クイックスタート](#クイックスタート) · [推奨設定](#推奨設定単一-24-gb-gpu) · [CLI オプション・環境変数](docs/CLI_OPTIONS.md) · [ベンチマーク](docs/BENCHMARKS.md)

</div>

---

**FailNot** は **AMD RDNA3 (`gfx1100`, wave32)** GPU 上で **Gemma 4 26B-A4B** (`Q4_0` GGUF) をドラフティングなし（`0` MTP テンソル）、全 30 層（ローカル 1024 リング 25 層 + グローバル 5 層）、全 128 エキスパート（`top-8`）、FP32 正規化/RoPE/ソフトマックス/累積で実行するネイティブ推論エンジンです。

- **OpenAI 互換 HTTP/SSE サーバー (`failnot-server`)**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`(200/503)、4 セッション連続バッチ、Thinking ON/OFF・`--thinking-budget`、Tool Calling、プレフィックスキャッシュ再利用に対応します。
- **動的 Elastic VMM・無劣化ハイブリッドオフロード**: 最悪 VRAM が空きメモリを超える場合、`32 MiB` ROCm VMM スラブをグローバル KV と MoE エキスパートで動的共有（起動時は `0/128` GPU 常駐、KV 増加時に退避、アイドル時に自動回収）し、CPU 側は標準で無劣化 FP32 AVX-512/AVX2 を使用します。
- **オプトイン並列ネイティブ Vision (`--mmproj`)**: 27 層 Gemma 4 ViT（`70`/`140`/`280`/`560`/`1120` ティア）、並列 CPU デコード（256 MiB 上限）、Varlen Packed ViT、ゼロコピーデバイス連携、マルチモーダル KV プレフィックスキャッシュに対応します（省略時は `+0 B` VRAM）。
- **Paged グローバル KV・K/V 独立量子化**: 64 トークン共有 Paged グローバル KV プール（`--paged-kv`, `--kv-pool-tokens <N|auto>`）と `--kv-k-format` / `--kv-v-format`（`f16`, `q8_0`, `q4_0`）で最大 **256K** コンテキストに対応します。

> **詳細ドキュメント**
> - 全 CLI フラグ・`G4_*` 環境変数リファレンス: **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**
> - RX 7900 XTX 詳細ベンチマーク（GPU 常駐、Elastic VMM、CPU-GPU オフロード、Vision）: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**

---

## 要件

- **GPU**: AMD RDNA3 `gfx1100` (wave32、例: Radeon RX 7900 XTX 24 GB)
- **モデル**: 互換 Gemma 4 26B-A4B `Q4_0` GGUF チェックポイント（Vision 使用時は `mmproj` GGUF を追加）
- **Linux ポータブルリリース**: `amdgpu` カーネルドライバー（`/dev/kfd`）搭載 Linux x86_64 — **ROCm インストール不要**
- **ソースビルド**: 標準 Linux ROCm/HIP SDK（`clang++` または `hipcc`、`ld.lld`、`rocBLAS`、`hipBLASLt`）、CMake >= 3.25、Ninja、Python 3

---

## クイックスタート

### 方法 A: ビルド済みポータブル版 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))

```bash
tar -xzf gemma4-26b-a4b-linux-x64-portable.tar.gz
cd gemma4-26b-a4b-linux-x64-portable

# OpenAI 互換 HTTP/SSE サーバー起動 (http://127.0.0.1:8080、4 セッション Paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# CLI 推論実行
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

---

## 推奨設定（単一 24 GB GPU）

> [!TIP]
> ディスプレイやブラウザと GPU を共有する場合は、`--vram-reserve-mib 2048`（または `3072`〜`4096`）を指定してデスクトップ用の空き VRAM を確保することを推奨します。

| 用途 | バッチ / コンテキスト | 推奨フラグ | 備考 |
|---|---|---|---|
| **単一ユーザー最速** | `B=1`, 最大 **256K** | `--sessions 1 --context 262144 --kv-format f16` | 無劣化 FP16、空き VRAM 約 5 GiB |
| **デスクトップ 4 セッション標準** | `B=4`, 混在 **256K** | `--sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144` | 無劣化 FP16 動的共有（空き VRAM 約 4.1 GiB） |
| **大容量デスクトップサーバー** | `B=4`, 混在 **256K** | `--sessions 4 --context 262144 --kv-format q8_0 --paged-kv --kv-pool-tokens 524288` | 512K 共有 Q8_0 プール（空き VRAM 約 4.4 GiB） |
| **全 `4 × 200K` (100% GPU)** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0` *(デスクトップ)*<br>`--sessions 4 --context 200000 --kv-format q8_0` *(専用 GPU)* | 4 セッションすべて 100% GPU 常駐 |
| **全 `4 × 200K` 無劣化 FP16 KV** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-format f16 --paged-kv` *(Elastic VMM 自動)* | 起動時 `0/128` GPU 常駐、`32 MiB` VMM スラブを動的共有 |
| **マルチモーダル Vision サーバー** | `B=4`, テキスト + 画像 | `--mmproj /path/to/mmproj.gguf --vision-max-tokens 280 --vision-batch-tokens auto` を追加 | 並列 CPU デコード（256 MiB 上限）+ Varlen Packed ViT |
| **1.5 倍高速プリフィル** | 任意 | 実行時に `G4_ULTRA_FAST=1` を指定 | 下位バイト WMMA 補正パス省略 (`skip3`) |

全 CLI オプション・`G4_*` 環境変数は **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**、詳細な実測ベンチマークは **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** をご覧ください。

---

> **Windows ユーザー向け**: [`gemma4-26b-a4b-windows`](https://github.com/SLL410/FailNot/tree/gemma4-26b-a4b-windows) ブランチをご覧ください。

## ライセンス

FailNot のオリジナルコードは [MIT License](LICENSE) の下でライセンスされています。

- 組み込みアセンブリカーネル、stb_image、および ggml 由来のコードは各アップストリームのライセンス表記を保持します: [Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- ポータブル版に含まれる ROCm コンポーネントは各ライセンスに従います: [AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 モデルの重みおよびビジョンプロジェクターは個別の規約で配布されます: [Google's Gemma 4 license](https://gemma.ai/resources/apache-2/)
