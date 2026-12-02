# FailNot (v1.0.1)

**Languages**: **English** | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

**FailNot** is a native C++20/HIP inference engine for **Gemma 4 26B-A4B** (`Q4_0` GGUF) targeting **AMD RDNA3 (`gfx1100`, wave32)** GPUs on Linux.

- **Pure Autoregressive & Native Contract**: Zero drafting (`draft_enabled: false`, `0` MTP tensors), full 30 layers (25 local 1024-token sliding-window rings + 5 global full-attention layers), all 128 routed experts (`top-8`), original `Q4_0` weights, FP32 norm/RoPE/softmax/accumulation, no CPU offload or context truncation.
- **Opt-in Native Vision (`--mmproj`) & Prefix Cache Reuse**: Native HIP 27-layer Gemma 4 ViT (`70`/`140`/`280`/`560`/`1120` tiers) with RDNA3 WMMA FlashAttention, zero-copy device handoff, and multimodal KV prefix cache reuse (`--prefix-cache`, `--shared-prefix-cache`). Omitting `--mmproj` keeps strictly text-only behavior with `+0 B` VRAM overhead.
- **Device Paged Global KV Cache & Independent K/V Quantization**: Optional 64-token shared paged global KV pool (`--paged-kv`, `--kv-pool-tokens <N|auto>`) dynamically shares global KV capacity across sessions with instant reclamation on `reset()`, alongside independent `--kv-k-format` / `--kv-v-format` (`f16`, `q8_0`, `q4_0`) up to **256K** context.
- **OpenAI HTTP/SSE Server, Thinking Control & Tool Calling**: Built-in `failnot-server` (default `http://127.0.0.1:8080`) with `/v1/chat/completions` (SSE streaming & multimodal `image_url`), `/v1/completions`, `/v1/models`, `/health`, continuous 4-session batching, Thinking ON/OFF (`--thinking`, `enable_thinking`) with `reasoning_content` separation and `--thinking-budget <N>` force-close, Gemma 4 tool calling (`tools` / `tool_calls`), and GPU repeat/presence/frequency penalties.
- **Portable Release & Source Build**: Self-contained Linux x64 portable archive (`./tools/package_linux_portable.sh`, no ROCm installation needed) and source builds that auto-detect standard ROCm/HIP SDKs with no fixed ROCm version or hardcoded checkpoint name.

---

## Execution Environment & Quick Start

### Requirements
- **GPU**: AMD RDNA3 `gfx1100` (wave32, e.g., Radeon RX 7900 XTX 24 GB)
- **Model**: Any compatible Gemma 4 26B-A4B `Q4_0` GGUF checkpoint
- **Linux Portable Release**: Linux x86_64 with `amdgpu` kernel driver (`/dev/kfd`) — **no ROCm installation required**
- **Building from Source**: Any Linux ROCm/HIP SDK (`clang++` or `hipcc`, `ld.lld`, `rocBLAS`, `hipBLASLt`), CMake >= 3.25, Ninja, Python 3

### Option A: Prebuilt Portable Binary ([GitHub Releases](https://github.com/SLL410/FailNot/releases))
```bash
tar -xzf gemma4-26b-a4b-linux-x64-portable.tar.gz
cd gemma4-26b-a4b-linux-x64-portable

# Start OpenAI-compatible HTTP/SSE server (default http://127.0.0.1:8080, 4-session paged KV)
./serve_gemma4.sh /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 --sessions 4 --context 262144 \
  --paged-kv --kv-pool-tokens 262144

# One-shot CLI inference (supports --thinking, --thinking-budget N, --system, --tools-json)
./run_gemma4.sh /path/to/model.gguf \
  --sessions 1 --context 16384 --chat --max-output 256 \
  --text 'Translate into Korean: The meeting starts at nine tomorrow morning.'
```

### Option B: Build from Source
```bash
# Auto-detects ROCM_PATH / ROCM_HOME / hipcc / /opt/rocm (defaults to HIP_ARCH=gfx1100)
./tools/build.sh
ctest --test-dir build --output-on-failure

# Create your own self-contained Linux portable archive
./tools/package_linux_portable.sh
```

### Key Runtime Modes
- **Prefill**: Default `skip0` (exact 2-pass FP16 WMMA) | `G4_ULTRA_FAST=1` (`skip3`, 1.5× faster) | `G4_FP16_PREFILL_FAST_WMMA=0` (0-bit exact FP32)
- **Thinking & Tools**: `--thinking` / `--no-thinking` (default off; API `chat_template_kwargs.enable_thinking`), `--thinking-budget <N>` (force-closes `<channel|>` after N reasoning tokens), `--system <text>`, OpenAI `tools` / `tool_calls`
- **Sampling**: `failnot-server` uses official Gemma 4 defaults (`--temp 1.0 --top-k 64 --top-p 0.95 --repeat-penalty 1.0`); supports `--min-p`, `--presence-penalty`, `--frequency-penalty`, `--stop`, `--greedy`
- **KV Cache & Prefix Reuse**: `--kv-format <f16|q8_0|q4_0>`, `--kv-k-format <fmt>`, `--kv-v-format <fmt>`, `--paged-kv --kv-pool-tokens <N|auto>`, `--prefix-cache` / `--shared-prefix-cache` / `--no-prefix-cache`
- **Vision (Opt-in)**: `--mmproj <path/to/mmproj.gguf>`, `--vision-max-tokens <70|140|280|560|1120>` (`--image <path>` in `g4_infer`, OpenAI `image_url` in `failnot-server`)

---

## Recommended Settings (Single 24 GB GPU)

Keep at least `3–4 GiB` free VRAM when sharing the GPU with a desktop compositor/browser.

| Batch | Target Context | Recommended Flags | Measured VRAM (Used / Free) | Notes |
|---:|---|---|---:|---|
| **B=1** | Up to **256K** | `--kv-format f16` *(default)* | `19,462 / 5,098 MiB` | Lossless FP16 + fastest native decode (`227.8 tok/s`) |
| **B=2** | Up to **256K** | `--kv-format q8_0` *(desktop)* / `--kv-k-format f16 --kv-v-format q8_0` *(quality)* | `19,802 / 4,758 MiB` / `22,342 / 2,218 MiB` | `f16/q8_0` keeps `65/65` exact greedy match on 10K EN→KO |
| **B=4** | Mixed up to **256K** *(paged)* | `--kv-format f16 --paged-kv --kv-pool-tokens 262144` *(desktop)* / `auto` *(474K)* | `20,384 / 4,176 MiB` / `24,398 / 162 MiB` | Lossless FP16 shared dynamically across 4 sessions (`524.0–524.6 tok/s`) |
| **B=4** | Mixed up to **256K** *(paged)* | `--kv-format q8_0 --paged-kv --kv-pool-tokens 524288` *(desktop)* | `20,134 / 4,426 MiB` | 512K shared Q8_0 pool across 4 sessions (`505.0 tok/s`) |
| **B=4** | Full **4 × 200K** | `--kv-k-format q8_0 --kv-v-format q4_0` *(desktop)* / `q8_0/q8_0` *(dedicated)* | `20,892 / 3,668 MiB` / `22,994 / 1,566 MiB` | All 4 sessions simultaneously at 200K (`476.4` / `508.5 tok/s`) |
| **B=4** | Full **4 × 256K** | `--kv-format q4_0` *(desktop)* / `--kv-k-format q8_0 --kv-v-format q4_0` *(dedicated)* | `20,154 / 4,406 MiB` / `22,864 / 1,696 MiB` | 1,048,576 total tokens on 1 card (`491.1` / `475.8 tok/s`) |

---

## Representative Benchmarks

Measured on standalone **AMD Radeon RX 7900 XTX (`gfx1100`, 24,560 MiB VRAM)** with official Unsloth `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`Q4_0`, `0` MTP tensors, `--decode-graph`, `--greedy`). Test suite: `ctest` **30/30 PASS**.

| Scenario | Mode / KV Config | Warm Prefill (tok/s) | Warm Decode (tok/s) | VRAM (Used / Free) | Parity / Notes |
|---|---|---:|---:|---:|---|
| `10K EN→KO` (`B=1`, `C=16K`) | Default (`skip0`), `f16/f16` | 4,131.7 | **214.4** | 14,662 / 9,898 MiB | **65/65** vs `MODE=0` (5-trial median) |
| `10K EN→KO` (`B=4`, `C=16K`) | Default (`skip0`), `f16/f16` | 4,084.7 | **434.9** | 16,542 / 8,018 MiB | 5-trial median |
| `10K EN→KO` (`B=1`, `C=16K`) | Ultra-Fast (`skip3`), `f16/f16` | **6,298.0** | **214.8** | 14,662 / 9,898 MiB | 54/65 vs `MODE=0` (5-trial median) |
| `10K EN→KO` (`B=4`, `C=16K`) | Ultra-Fast (`skip3`), `f16/f16` | **6,280.5** | **435.1** | 16,542 / 8,018 MiB | 5-trial median |
| `10K EN→KO` (`B=1`, `C=16K`) | Default, `f16/f16` + `--paged-kv` | 4,171.9 | **211.8** | 14,664 / 9,896 MiB | **65/65** exact vs contiguous |
| `10K EN→KO` (`B=1`, `C=16K`) | Default, `f16/q8_0` | 4,131.8 | **175.3** | 14,512 / 10,048 MiB | **65/65** exact vs `f16/f16` |
| `128K Context` (`B=1`, `P=131K`) | Default / Ultra-Fast, `f16/f16` | 2,389.4 / **2,987.9** | **130.0** / **130.4** | 16,906 / 7,654 MiB | 128K-depth decode |
| `20K Generation` (`B=1` / `B=4`) | Default, `f16/f16` (`P=1K`) | 4,502.0 / 4,526.1 | **211.5** / **503.4** | 14,830 / 15,918 MiB | `G=20,000` / `G=5,000×4` |
| `Paged Pool` (`B=4`, `C=256K`) | `f16/f16`, `--kv-pool-tokens 262144` | 4,661.6 | **524.0** | 20,384 / 4,176 MiB | 4,096 pages shared (`P=1K / G=64`) |
| `Paged Pool` (`B=4`, `C=256K`) | `q8_0/q8_0`, `--kv-pool-tokens 524288` | 4,631.4 | **505.0** | 20,134 / 4,426 MiB | 8,192 pages shared (`P=1K / G=64`) |
| `4 × 200K` (`B=4`, `C=200K`) | Default, `q8_0/q8_0` | 4,626.2 | **508.5** | 22,994 / 1,566 MiB | Full `4 × 200K` on 1 GPU (`P=1K / G=64`) |
| `Non-Greedy` (`B=1`, `P=1K`) | Default sampler vs `--greedy` | — | **223.0** vs 223.9 | 14,422 MiB (`+0 MiB`) | `0.4%` step overhead (`G=128`) |

> **Windows Users**: See the [`gemma4-26b-a4b-windows`](https://github.com/SLL410/FailNot/tree/gemma4-26b-a4b-windows) branch.

## License

FailNot's original code is licensed under the [MIT License](LICENSE).

- The embedded assembly kernel, stb_image, and code adapted from ggml retain their upstream notices. [Assembly kernel](src/blas_local_pv/LICENSE) · [stb_image](third_party/stb/LICENSE) · [ggml](third_party/ggml/LICENSE)
- Bundled ROCm components retain their respective licenses. The Linux portable packager includes license notices available in the SDK. [AMD ROCm licensing](https://rocm.docs.amd.com/en/docs-10.2.0/about/license.html)
- Gemma 4 model weights and vision projectors are distributed separately under their own terms. Check the specific GGUF distributor's license and notices before redistributing it. [Google's Gemma 4 license](https://gemma.ai/resources/apache-2/)
