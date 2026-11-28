# Gemma 4 26B-A4B Native HIP Engine — Windows x64 Portable

**Languages**: **English** | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

Native Windows 64-bit HIP port and self-contained portable ZIP packager for **Gemma 4 26B-A4B** (`Q4_0` GGUF) targeting **AMD Radeon RX 7900 XTX (`gfx1100`, RDNA3, 24 GB VRAM)**.

- **Zero Drafting / No Speculative Decoding**: Standard greedy autoregressive decoding only (`draft_enabled: false`, `0` MTP tensors).
- **Native Model Contract Preserved**: Full 30 layers (25 local 1024-token sliding-window ring layers + 5 global full-attention layers), all 128 routed experts (`top-8`), original `Q4_0` weights, FP16 KV cache, FP32 residual/norm/RoPE/softmax/accumulation/router arithmetic. No CPU offload, no extra quantization, no context truncation.
- **Windows Port Highlights**:
  - Win32 memory-mapped GGUF loader (`CreateFileW` / `CreateFileMappingW` / `MapViewOfFile`, supports >15 GB checkpoints)
  - Pure C++20 streaming SHA-256 in `g4_engine_bench.exe` (no external hash binary)
  - Portable ZIP packager (`scripts/build_windows_portable.ps1`) bundling `g4_infer.exe`, `g4_engine_bench.exe`, `g4_inspect.exe`, `g4_device_probe.exe`, HIP/rocBLAS/hipBLASLt DLLs, Tensile kernel tables, and batch launchers
  - GitHub Actions workflow (`.github/workflows/build-windows-portable.yml`) building `gemma4-26b-a4b-win64-portable.zip`

---

## Prefill Execution Modes

| Mode | Environment Variables | Description |
|---|---|---|
| **Default (`skip0`)** | *(none)* | Full 2-pass (`hi + lo/256`) Dense + MoE (`BN=64`, fused GELU→FP16 split) + FP16 WMMA Global & Local Attention (`hipBLASLt` `1982`/`1969`, FP32 softmax & accumulation). |
| **Ultra-Fast (`skip3`)** | `set G4_ULTRA_FAST=1` *(or `set G4_FAST_WMMA_SKIP_LO=3`)* | 1-pass `hi` Dense + MoE (`BN=64`, 8 KB LDS) + FP16 WMMA Global & Local Attention. |
| **0-Bit-Exact (`MODE=0`)** | `set G4_FP16_PREFILL_FAST_WMMA=0` | Exact FP32 ordered Dense/MoE + exact FP32 attention matching the independent FP16-KV oracle bit-for-bit. |

---

## Requirements & Build (Windows 10/11 x64)

### Runtime (Portable ZIP)
- AMD Radeon RX 7900 XTX (`gfx1100`) with up-to-date AMD Software: Adrenalin Edition driver
- Visual C++ 2022 Redistributable (x64)
- Local checkpoint: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf`

### Build Compiled Portable ZIP Locally
Requires AMD HIP SDK / ROCm for Windows (`clang++`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, and Python 3:

```powershell
.\scripts\build_windows_portable.ps1
# Or specify an explicit HIP SDK directory:
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```

Outputs:
- Portable directory: `dist\gemma4-26b-a4b-win64-portable\`
- Portable archive: `dist\gemma4-26b-a4b-win64-portable.zip`

### Run the Portable Bundle
Extract `gemma4-26b-a4b-win64-portable.zip` anywhere and run:

```bat
:: Default mode (skip0, high precision)
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Translate into Korean: The meeting starts at nine tomorrow morning."

:: Ultra-Fast mode (skip3)
set G4_ULTRA_FAST=1
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf ^
  --sessions 1 --context 16384 --diagnostic run --chat --max-output 256 ^
  --text "Hello"

:: Benchmark (5k tokens default; pass extra flags as needed)
bench_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf
```

---

## Reference Benchmarks & Test Conditions

> **Platform Verification Note**: All measurements below were executed on **Linux ROCm `10.2.0a20261022`** with standalone **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB VRAM)** on the shared engine codebase (`ctest`: 25/25 PASS). Native Windows binary compilation and Windows runtime benchmarking are `NOT_RUN` on the Linux host and must be executed on Windows or via `.github/workflows/build-windows-portable.yml`.

### Shared Test Conditions
- **Checkpoint**: `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` (SHA-256 `2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd`, 266 `Q4_0` + 392 `F32`, 0 MTP tensors)
- **Flags**: `--kv-format f16 --backend packed4 --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 --fast-attention --tiled-prefill-attention --decode-graph --execution batched_decode --local-attention-splits 32 --global-attention-splits 32`

### 1. Real EN→KO P=10,000 / G=64 Five-Trial Benchmark (`B=1, 2, 4`, Linux ROCm 10.2)
Workload: 4 authentic 10,000-token EN→KO prompts (`tools/fixtures/translation_en_ko_p10k/`, `--chat-user`), `--context 16384`, `--warmup 1 --repetitions 5`.

#### Default Mode (`skip0`)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) |
|---:|---:|---:|---:|
| B=1 | 4,176.8 (2,394.2 ms) | 4,168.7 (4,161.3–4,173.7 / 2,398.8 ms) | **216.9** |
| B=2 | 4,166.2 (4,800.5 ms) | 4,147.7 (4,140.3–4,160.1 / 4,822.0 ms) | **320.8** |
| B=4 | 4,141.7 (9,657.8 ms) | 4,116.7 (4,108.0–4,134.7 / 9,716.6 ms) | **440.3** |

#### Ultra-Fast Mode (`G4_ULTRA_FAST=1` / `skip3`)
| Concurrency | Cold Prefill (tok/s / ms) | Warm Prefill Median (min–max, tok/s / ms) | Warm Decode Median (tok/s) |
|---:|---:|---:|---:|
| B=1 | 6,352.3 (1,574.2 ms) | 6,342.6 (6,338.9–6,355.0 / 1,576.6 ms) | **216.2** |
| B=2 | 6,359.3 (3,145.0 ms) | 6,345.0 (6,332.7–6,351.1 / 3,152.1 ms) | **320.1** |
| B=4 | 6,343.5 (6,305.7 ms) | 6,319.7 (6,315.8–6,335.4 / 6,329.4 ms) | **439.8** |

### 2. TTFT Scaling Curve (`B=1`, `G=1`, `--context 12000`, 5-Trial Median, Linux ROCm 10.2)

| Prompt Length | Default (`skip0`) Cold / Warm | Ultra-Fast (`G4_ULTRA_FAST=1`) Cold / Warm |
|---:|---:|---:|
| 128 tok | 66.6 ms / **56.0 ms** (2,286 tok/s) | 49.7 ms / **40.2 ms** (3,186 tok/s) |
| 512 tok | 132.9 ms / **125.4 ms** (4,083 tok/s) | 88.0 ms / **80.1 ms** (6,389 tok/s) |
| 1,024 tok | 223.3 ms / **219.9 ms** (4,657 tok/s) | 141.3 ms / **136.3 ms** (7,515 tok/s) |
| 5,000 tok | 1,148.8 ms / **1,149.5 ms** (4,350 tok/s) | 723.9 ms / **725.8 ms** (6,889 tok/s) |
| 10,000 tok | 2,330.0 ms / **2,332.8 ms** (4,287 tok/s) | 1,507.4 ms / **1,506.3 ms** (6,639 tok/s) |

### 3. 5,000-Token EN→KO Precision & Speed vs `llama.cpp` (`B=1`, Same 5,000 Token IDs, Linux ROCm 10.2)

| Engine / Mode | 5k Cold (tok/s / ms) | 5k Warm (tok/s / ms) | B=1 Decode (tok/s) | Softcap `max_abs` | Softcap `RMSE` | Top-1 | Top-10 | 65-tok Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp` + ROCm (`FA=on`, `n_batch=1024`) | 3,939.4 (1,269 ms) | 4,543.8 (1,100 ms) | 83.4 | 3.289 | 0.930 | Match | 9/10 | 65/65 |
| Native `MODE=0` (`G4_FP16_PREFILL_FAST_WMMA=0`) | 1,966.5 (2,543 ms) | 1,953.8 (2,559 ms) | 222.7 | 0.000 | 0.000 | Match | 10/10 | 65/65 |
| **Native Default (`skip0`)** | **4,352.3 (1,149 ms)** | **4,349.8 (1,150 ms)** | **222.7** | **0.702** | **0.139** | **Match** | **10/10** | **65/65** |
| **Native Ultra-Fast (`G4_ULTRA_FAST=1`)** | **6,907.0 (724 ms)** | **6,888.6 (726 ms)** | **223.1** | **1.795** | **0.332** | **Match** | **10/10** | **65/65** |

### Unexecuted Gates (`NOT_RUN`)
- Native Windows HIP SDK build & runtime benchmark on Windows hardware: `NOT_RUN` (Linux host)
- P=10,000/G=5,000 long-generation gate and 4 simultaneous 200k-context resident sessions gate: `NOT_RUN`

> **Linux Users**: See the [`gemma4-26b-a4b`](https://github.com/ALV0118/Fail-Not/tree/gemma4-26b-a4b) branch.
