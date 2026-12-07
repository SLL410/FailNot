<div align="center">

# FailNot

**AMD RDNA3/RDNA4 (Linux・Windows) 向け Gemma 4 (`26B-A4B` & `31B`)・Qwen4 (`35B-A3B`) ネイティブ C++20/HIP 推論エンジン**

[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows%20x64-2ea44f?style=flat-square)](#要件)
[![GPU](https://img.shields.io/badge/GPU-AMD%20RDNA3%2F4%20gfx1100%20%C2%B7%20gfx1201-ed1c24?style=flat-square)](#要件)
[![Model](https://img.shields.io/badge/Models-Gemma%204%20%26%20Qwen4--35B--A3B-4285f4?style=flat-square)](#クイックスタート)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[English](README.md) · [한국어](README.ko.md) · **日本語** · [简体中文](README.zh-CN.md)

[クイックスタート](#クイックスタート) · [推奨設定](#推奨設定単一-24-gb-gpu) · [CLI オプション・環境変数](docs/CLI_OPTIONS.md) · [Gemma 4 ベンチマーク](docs/BENCHMARKS_GEMMA4.md) · [Qwen4 ベンチマーク](docs/BENCHMARKS_QWEN4.md)

</div>

---

**FailNot** は AMD RDNA3 (`gfx1100`) および RDNA4 (`gfx1201`、オフライン検証済み) GPU 上で **Gemma 4 26B-A4B MoE**（30 層: ローカル 1024 リング 25 層 + グローバル 5 層、128 エキスパート `top-8`）、**Gemma 4 31B Dense**（60 層）、**Qwen4-35B-A3B MoE**（40 トランク層: GDN 30 層 + QSA 疎アテンション 10 層、256 エキスパート、分割 GGUF、Layer-1 PLE NVMe/RAM ストリーミング、D5 `f16_fdot2` デコード、任意 GGUF LoRA）を FP32 正規化/RoPE/ソフトマックス/累積でネイティブ実行する推論エンジンです。専用 MTP ドラフティング（`--mtp-model auto`、Gemma 4）はオプトインで、省略時は VRAM `+0 B` です。

- **Linux・Windows 統合コードベース＆ポータブルリリース**: 単一の `gemma4` ブランチから **Linux x64**（`gfx1100;gfx1201`, `.tar.gz`）および **Windows x64**（`gfx1100`, `.zip`）の独立実行型 [GitHub Releases](https://github.com/SLL410/FailNot/releases) を提供します（ROCm 10.2 ランタイム同梱）。
- **OpenAI 互換 HTTP/SSE サーバー (`failnot-server`)**: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`(200/503)、4 セッション連続バッチ、統合 `--fast`、Thinking ON/OFF・`--thinking-budget`、Gemma 4・Qwen4 Tool Calling、プレフィックスキャッシュ再利用に対応し、Linux（`/sys/class/kfd`）および Windows（HIP）で APU iGPU を自動除外する GPU 選択（`--gpu`, `--devices`, `--list-gpus`）を備えています。
- **動的 Elastic VMM・ハイブリッドオフロード**: 最悪 VRAM が空きメモリを超える場合、ROCm VMM スラブをグローバル KV と MoE エキスパートで動的共有します（Windows WDDM では静的 Paged KV / DMA オフロードおよび staged/prefix HIP Graph へ安全にフォールバック）。CPU 側は AVX-512 VNNI/AVX-512/AVX2 で動作します。
- **オプトイン並列ネイティブ Vision (`--mmproj`, `--vision resident|dynamic`)**: Gemma 4（`gemma4v`、`70`/`140`/`280`/`560`/`1120`）および Qwen4（`qwen3vl_merger`、`16..4096`、既定 `576`）の静止画 27 層 ViT、並列 CPU デコード（256 MiB 上限）、Varlen Packed ViT、ゼロコピー連携、マルチモーダル KV キャッシュに対応します（省略時は `+0 B` VRAM）。`--vision dynamic` は重みを Pinned RAM に常駐させ、エンコード時のみ GPU へ転送します（Qwen4-35B は最大 `1,588 MiB` の VMM エキスパート借用に対応、Gemma 4・非 VMM は空き VRAM `hipMalloc`）。
- **Paged グローバル KV・K/V 独立量子化**: 64 トークン共有 Paged グローバル KV プール（`--paged-kv`, `--kv-pool-tokens <N|auto>`）、`--kv-k-format` / `--kv-v-format`（`f16`, `q8_0`, `q4_0`）、Qwen4 任意 `--kv-transform`（`hadamard`, `bms`, `hadamard_bms`）で最大 **256K** コンテキストに対応します。

> **詳細ドキュメント**
> - 全 CLI フラグ・`G4_*` 環境変数リファレンス: **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**
> - Gemma 4 (`26B-A4B`・`31B`) RX 7900 XTX 速度・精度ベンチマーク: **[docs/BENCHMARKS_GEMMA4.md](docs/BENCHMARKS_GEMMA4.md)**
> - Qwen4 (`35B-A3B`) RX 7900 XTX 速度・FP64 KLD・オフロード・動的 Vision ベンチマーク: **[docs/BENCHMARKS_QWEN4.md](docs/BENCHMARKS_QWEN4.md)**

---

## 要件

- **GPU**: AMD RDNA3 `gfx1100`（例: Radeon RX 7900 XTX 24 GB; Linux・Windows 実機検証済み）または RDNA4 `gfx1201`（オフライン検証済み、実機ランタイム `NOT_RUN`）
- **モデル**: 互換 Gemma 4（`26B-A4B` / `31B` `Q4_0`）または Qwen4（`35B-A3B`、分割 GGUF は全シャードを同一フォルダに配置）チェックポイント（任意: 静止画用 `mmproj` GGUF、Gemma 4 `--mtp-model` GGUF、Qwen4 `--lora` GGUF）
- **ビルド済みポータブル版 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))** — **ROCm インストール不要**:
  - **Linux x64**: `amdgpu` カーネルドライバー（`/dev/kfd`）、`failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable.tar.gz`
  - **Windows x64**: AMD Adrenalin / HIP GPU ドライバー、`failnot-gemma4-all-gfx1100-win64-portable.zip`
- **ソースビルド**:
  - **Linux**: ROCm/HIP SDK（`clang++` または `hipcc`、`ld.lld`、`rocBLAS`、`hipBLASLt`）、CMake >= 3.25、Ninja、Python 3
  - **Windows**: ROCm 10.2+ Windows HIP SDK（`clang++`、`ld.lld.exe`、`rocBLAS`、`hipBLASLt`）、Visual Studio 2022 Build Tools（`vcvars64.bat`）、CMake >= 3.25、Ninja、Python 3

---

## クイックスタート

### 方法 A: ビルド済みポータブル版 ([GitHub Releases](https://github.com/SLL410/FailNot/releases))

`.gguf` モデルを `model/`（Vision プロジェクターは `mmproj/`）に配置すると引数なしで自動検出されます。パスを明示指定することも可能です。

#### Linux x64

```bash
tar -xzf failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable.tar.gz
cd failnot-gemma4-all-gfx1100-gfx1201-linux-x64-portable

# 検出された AMD GPU を確認
./serve_gemma4.sh --list-gpus

# OpenAI 互換 HTTP/SSE サーバー起動 (http://127.0.0.1:8080、4 セッション Paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# CLI 推論実行
./run_gemma4.sh /path/to/model.gguf \
  --sessions 1 --context 16384 --chat --max-output 256 \
  --text 'Translate into Japanese: The meeting starts at nine tomorrow morning.'
```

#### Windows x64

```cmd
:: failnot-gemma4-all-gfx1100-win64-portable.zip を展開したフォルダ内で実行

:: 検出された AMD GPU を確認
serve_gemma4.bat --list-gpus

:: OpenAI 互換 HTTP/SSE サーバー起動 (http://127.0.0.1:8080)
serve_gemma4.bat C:\path\to\model.gguf ^
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 ^
  --paged-kv --kv-pool-tokens 262144

:: CLI 推論実行
run_gemma4.bat C:\path\to\model.gguf ^
  --sessions 1 --context 16384 --chat --max-output 256 ^
  --text "Translate into Japanese: The meeting starts at nine tomorrow morning."

:: ポータブル プリフィル/デコード ベンチマーク
bench_gemma4.bat C:\path\to\model.gguf --prompt-tokens 15000 --generated-tokens 64 --greedy
```

### 方法 B: ソースからビルド

#### Linux

```bash
# ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm を自動検出 (既定 HIP_ARCH=gfx1100)
./tools/build.sh
ctest --test-dir build --output-on-failure

# 独立実行型 Linux ポータブルアーカイブを作成
./tools/package_linux_portable.sh
```

#### Windows (PowerShell)

```powershell
# 実行ファイルのビルドと dist\failnot-gemma4-all-gfx1100-win64-portable.zip (+ .sha256) 生成
.\tools\package_windows_portable.ps1 -HipPath "C:\path\to\rocm-10.2.0" -Models all -HipArch gfx1100
```

---

## 推奨設定（単一 24 GB GPU）

> [!TIP]
> ディスプレイやブラウザと GPU を共有する場合は、`--vram-reserve-mib 2048`（または `3072`〜`4096`）を指定してデスクトップ用の空き VRAM を確保することを推奨します。

| 用途 | バッチ / コンテキスト | 推奨フラグ | 備考 |
|---|---|---|---|
| **単一ユーザー最速** | `B=1`, 最大 **256K** | `--sessions 1 --context 262144 --kv-format f16` | 無劣化 FP16、空き VRAM 約 5 GiB (`26B-A4B`) |
| **デスクトップ 4 セッション標準** | `B=4`, 混在 **256K** | `--sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144` | 無劣化 FP16 動的共有（空き VRAM 約 4.1 GiB） |
| **大容量デスクトップサーバー** | `B=4`, 混在 **256K** | `--sessions 4 --context 262144 --kv-format q8_0 --paged-kv --kv-pool-tokens 524288` | 512K 共有 Q8_0 プール（空き VRAM 約 4.4 GiB） |
| **全 `4 × 200K` (100% GPU)** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0` *(デスクトップ)*<br>`--sessions 4 --context 200000 --kv-format q8_0` *(専用 GPU)* | 4 セッションすべて 100% GPU 常駐 |
| **全 `4 × 200K` 無劣化 FP16 KV** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-format f16 --paged-kv` *(Elastic VMM 自動)* | Linux で `32 MiB` VMM スラブ動的共有（Windows WDDM は静的 Paged KV / DMA フォールバック） |
| **マルチモーダル Vision サーバー** | `B=4`, テキスト + 画像 | `--mmproj auto --vision resident` *（または `--vision dynamic`）* を追加 | 既定 `280` tok (Gemma 4) / `576` tok (Qwen4)。`dynamic` は待機 VRAM を節約（VMM 借用は Qwen4-35B 専用、Gemma 4 は空き VRAM `hipMalloc`） |
| **Qwen4 `4 × 200K` + 動的 Vision** | `B=4`, **4 × 200K** | `--sessions 4 --context 200000 --kv-k-format q8_0 --kv-v-format q4_0 --kv-transform hadamard --paged-kv --mmproj auto --vision dynamic` | 待機時は `0/256` 常駐を維持し、画像エンコード時のみ VMM スラブを借用 |
| **統合高速 / MTP モード** | 任意 | `--fast`（任意: `--mtp-model auto`）を追加 | Gemma 4 モデル別最適プロファイル、MTP 省略時は `+0 B` VRAM |
| **1.5 倍高速プリフィル** | 任意 | `G4_ULTRA_FAST=1` を指定 | 下位バイト WMMA 補正パス省略 (`skip3`、Gemma 4) |

全 CLI オプション・`G4_*` 環境変数は **[docs/CLI_OPTIONS.md](docs/CLI_OPTIONS.md)**、Gemma 4 ベンチマークは **[docs/BENCHMARKS_GEMMA4.md](docs/BENCHMARKS_GEMMA4.md)**、Qwen4-35B-A3B ベンチマークは **[docs/BENCHMARKS_QWEN4.md](docs/BENCHMARKS_QWEN4.md)** をご覧ください。

---

## ライセンス

FailNot のオリジナルコードは [MIT License](LICENSE) の下でライセンスされています。

- 組み込みアセンブリカーネル、stb_image、および ggml 由来のコードは各アップストリームのライセンス表記を保持します: [Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- ポータブル版に含まれる ROCm コンポーネントは各ライセンスに従います: [AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 および Qwen4 モデルの重み・ビジョンプロジェクターは個別の規約で配布されます: [Google's Gemma 4 license](https://gemma.ai/resources/apache-2/) · Qwen4 Apache-2.0 チェックポイント規約
