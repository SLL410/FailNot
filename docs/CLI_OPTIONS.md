# FailNot CLI Options & Environment Variables

[← Back to README](../README.md) · [Gemma 4 Benchmarks](./BENCHMARKS_GEMMA4.md) · [Qwen4 Benchmarks](./BENCHMARKS_QWEN4.md)

Complete reference for command-line flags (`failnot-server`, `g4_infer`), HTTP endpoints, and runtime environment variables (`G4_*`).

---

## 1. `failnot-server` Options

Usage:
```bash
failnot-server [--model <PATH|NAME|auto>] [options]
```

### Server & Networking

| Flag | Default | Description |
|---|---|---|
| `--model`, `-m <PATH\|NAME\|auto>` | `auto` | Gemma 4 (`26B-A4B`, `31B`) or Qwen4 (`35B-A3B`, keep all split shards together) `.gguf` checkpoint path, filename/shorthand stem in `model/`, or `auto`. When omitted or `auto`, auto-selects if `<model-dir>` contains a unique `.gguf` file; otherwise exits with a list of discovered candidates. |
| `--model-dir <DIR>` | `./model` (or `<exe>/model`) | Directory scanned for local `.gguf` models (overrides `G4_MODEL_DIR`; defaults to `./model` relative to CWD, then `<exe>/model`). |
| `--list-models` | off | Print discovered `.gguf` models in `<model-dir>` and vision projectors in `<mmproj-dir>` (with sizes) and exit `0`. |
| `--gpu <auto\|N>` | `auto` | Explicit-first GPU selector (takes precedence over `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES` and auto-detection; mutually exclusive with `--devices`). When `auto` and neither visibility env var is set, scans Linux KFD sysfs before HIP/HSA init, filters out unsupported APU iGPUs (`gfx1035`/`gfx1036`/`gfx1103`/zero-VRAM), and selects the supported discrete GPU (`gfx1100`/`gfx1200`/`gfx1201`) with the largest VRAM (tie-break: lowest KFD index). When explicit `--gpu N` is passed with env unset, sets `ROCR_VISIBLE_DEVICES=N` & `HIP_VISIBLE_DEVICES=0` before HIP init; when env is already set, preserves env untouched and selects visible device `N`. |
| `--devices <0,1,...>` | *(omitted)* | Explicit comma-separated GPU index list (mutually exclusive with `--gpu`). A single index selects that GPU; multiple indices log the full multi-GPU & heterogeneous (e.g., RDNA3+RDNA4) topology summary and fail closed with an actionable `--gpu <id>` hint until multi-GPU TP/PP execution is enabled. |
| `--list-gpus` | off | Enumerate AMD GPUs purely via Linux KFD sysfs (`/sys/class/kfd/kfd/topology/nodes`, zero HIP/HSA initialization) showing KFD index, `gfx` arch, VRAM MiB, supported/iGPU status, multi-GPU/heterogeneous summary, and auto-selection default, then exit `0`. |
| `--model-name <NAME>` | GGUF filename | Model ID returned by `/v1/models` and response objects. |
| `--host <ADDR>` | `127.0.0.1` | Bind address for the HTTP/SSE server. |
| `--port <PORT>` | `8080` | TCP listen port (`1..65535`). |
| `--help`, `-h` | — | Print help summary and exit. |

### Context, Batching & KV Cache

| Flag | Default | Description |
|---|---|---|
| `--sessions`, `--parallel <1..4>` | `4` | Concurrent continuous-batching slots. |
| `--context`, `--ctx-size <N>` | `32768` | Maximum context length per session (`1..262144`). |
| `--kv-format <FMT>` | `f16` | KV cache storage format for both K and V: `f16`, `q8_0`, `q4_0`, `f32`. |
| `--kv-k-format <FMT>` | `--kv-format` | Independent Key KV format (`f16`, `q8_0`, `q4_0`, `f32`). |
| `--kv-v-format <FMT>` | `--kv-format` | Independent Value KV format (`f16`, `q8_0`, `q4_0`, `f32`). |
| `--kv-transform <MODE>` | `none` | Opt-in Qwen4-35B KV transform: `none`, `hadamard`, `bms`, or `hadamard_bms` (env: `G4_KV_TRANSFORM`). |
| `--paged-kv` | off | Enable 64-token shared paged global KV pool across sessions. |
| `--kv-pool-tokens <N\|auto>` | — | Total shared global KV pool tokens (`auto` sizes to fit free VRAM); implies `--paged-kv`. |
| `--no-keqv-kv` | off (`k_eq_v` on) | Disable single-tensor `k_eq_v` global KV sharing on Gemma 4 31B Dense (falls back to dual K/V buffers for A/B verification; `--keqv-kv` re-enables). |
| `--prefix-cache` | on | Reuse warm idle-slot KV prefixes across requests (isolated per `Authorization` scope). |
| `--no-prefix-cache` | off | Disable prefix cache reuse and immediately free slot KV after each request. |
| `--shared-prefix-cache` | off | Allow anonymous prefix sharing across requests (**trusted single-tenant clients only**). |

### Gemma 4 26B / 31B MTP Speculative Assistant & Unified `--fast` Mode (Opt-in)

| Flag | Default | Description |
|---|---|---|
| `--mtp-model <PATH\|NAME\|auto>` | *(omitted)* | Attach a compatible Gemma 4 MTP assistant checkpoint (`gemma4-assistant`, `0 B` KV): `225.2 MiB` for Gemma 4 26B-A4B (shares target layers 28 & 29 KV; `+0 B` when omitted) or `251.9 MiB` for Gemma 4 31B Dense (shares target layers 58 & 59 KV). Accepts an explicit path, filename/shorthand stem in `<model-dir>`, or `auto` (header-peek disambiguation matching target `embedding_length`). |
| `--mtp-draft-tokens <1..15>` | `4` (26B) / `6` (31B) | Number of speculative draft tokens `K` per verification round (`1..7`, `B_verify <= 8` on 26B-A4B; `1..15`, `B_verify <= 16` on 31B Dense). On 26B-A4B MoE, `K=4` is optimal for general & long-context workloads while `K=5` peaks on high-acceptance coding (`K=3` on lower-acceptance translation). |
| `--mtp-min-prob <F>` | `0.0` | Early-stop MTP drafting when max draft probability drops below `F` in `[0, 1]` (`0.0` disables early-stop and uses the All-in-One K-step GPU draft graph; `0.25..0.35` trims rejected unique-expert reads on lower-acceptance 26B MoE prompts). |
| `--no-mtp-graph` | off (graph on) | Disable HIP Graph capture for the 1-step / K-step / tree GPU-chained MTP draft pass (`--mtp-graph` re-enables). |
| `--mtp-tree` / `--no-mtp-tree` | off (`--no-mtp-tree`) | Enable/disable 0-sync GPU-chained speculative tree drafting (`SpineTree8` `B=8` on 26B-A4B; `SpineTree16` `B=16` on 31B Dense; also configurable via `G4_MTP_TREE=0\|1`). On 31B Dense paired with `G4_31B_VERIFY_FAST=1`, `SpineTree16` gives peak throughput; on 26B-A4B MoE, Linear `K=4..5` is faster than `SpineTree8`. |
| `--fast` / `--no-fast` | off (`G4_FAST=0`) | Unified opt-in fast preset (also configurable via `G4_FAST=1`): enables `ULTRA_FAST` prefill (unless `G4_ULTRA_FAST=0` or explicit `--prefill-passes` is set) and, **only when `--mtp-model` is attached**, enables `fast_fp16` verify (`G4_26B_VERIFY_FAST=1` / `G4_31B_VERIFY_FAST=1` unless explicitly `=0`) plus the fastest MTP schedule for the loaded model (`SpineTree16` on 31B unless `--no-mtp-tree`; Linear `K=4` on 26B). Never force-enables MTP; explicit user flags/env always win. |
| `--lora <PATH>` | *(omitted)* | Optional Qwen4-35B-A3B GGUF LoRA adapter. |
| `--lora-scale <F>` | `1.0` | Scaling factor applied to the loaded Qwen4-35B LoRA adapter (must be finite). |

### VRAM Admission, Elastic VMM & Hybrid CPU-GPU Offload

| Flag | Default | Description |
|---|---|---|
| `--auto-offload` | on | Automatically enable Elastic VMM or hybrid CPU-GPU MoE offload when worst-case VRAM exceeds available VRAM. |
| `--no-auto-offload` | off | Fail strictly at admission instead of enabling offload when VRAM is insufficient. |
| `--elastic-offload` | on | Use ROCm hardware VMM shared `32 MiB` KV↔Expert slabs when auto-offload triggers (keeps `0/128` offloaded until KV demand grows, then reclaims idle slabs). |
| `--no-elastic-offload` | off | Fall back to static CPU-GPU MoE expert offload instead of dynamic VMM slabs. |
| `--offload-experts-per-layer <0..512>` | `0` | Manually offload `N` MoE experts per layer to pinned host RAM (model-capped: up to `128` on Gemma 4 26B, `256` on Qwen4-35B; disables automatic Elastic VMM selection). |
| `--ple-cache-mib <N>` | `0` | Optional host RAM cache in MiB for the Qwen4-35B Layer-1 PLE table (`0` = direct NVMe streaming; env: `G4_PLE_CACHE_MIB`). |
| `--vram-budget-mib <N>` | `0` (full GPU) | Hard cap on usable VRAM in MiB for admission, `--kv-pool-tokens auto`, and auto-offload (`0` = query actual free VRAM). |
| `--vram-reserve-mib <N>` | `256` | Extra free VRAM headroom in MiB reserved for desktop compositor, displays, and driver internals (recommended `2048`–`4096` when sharing a display GPU). |
| `--cpu-threads <N>` | `0` (auto) | CPU thread budget shared by parallel image decoding and CPU MoE execution (`0` = physical core count, clamped to `1..16`). |

### Vision / Multimodal (Opt-in)

| Flag | Default | Description |
|---|---|---|
| `--mmproj <PATH\|NAME\|auto>` | *(omitted)* | Enable native still-image vision encoder (`+0 B` VRAM when omitted; supports Gemma 4 `gemma4v` and Qwen4 `qwen3vl_merger`). Accepts an explicit path, filename/shorthand stem in `mmproj/`, or `auto` (selects unique `.gguf` in `<mmproj-dir>`). |
| `--mmproj-dir <DIR>` | `./mmproj` (or `<exe>/mmproj`) | Directory scanned for local vision projector `.gguf` files (overrides `G4_MMPROJ_DIR`; defaults to `./mmproj` relative to CWD, then `<exe>/mmproj`). |
| `--vision <resident\|dynamic>` | `resident` | Vision encoder residency (requires `--mmproj`). `dynamic` pins projector weights in host RAM (`0 B` persistent GPU weight/scratch arena) and uploads only while encoding images. Qwen4-35B supports ROCm VMM MoE expert cache borrowing up to `1,588 MiB`; Gemma 4 and non-VMM drivers (e.g. Windows WDDM) allocate transiently from free VRAM via `hipMalloc` (leave headroom via explicit `--kv-pool-tokens` or `--vram-reserve-mib` when using `--kv-pool-tokens auto`). |
| `--vision-max-tokens <N>` | `280` (Gemma 4) / `576` (Qwen4) | Per-image soft token budget: Gemma 4 supports `70`, `140`, `280`, `560`, or `1120`; Qwen4 supports `16..4096`. |
| `--vision-batch-tokens <auto\|N>` | `auto` | Packed multi-image ViT batch scratch capacity (`auto` stays at `--vision-max-tokens` in `dynamic` mode to minimize borrow size, or expands up to `1120` in `resident` mode when free VRAM has `>= 512 MiB` headroom; explicit `N` in `[--vision-max-tokens, 4096]`). |

### Thinking, Generation & Sampling Defaults

Request-level JSON parameters override these server defaults per call.

| Flag | Default | Description |
|---|---|---|
| `--thinking` | off | Enable Gemma 4 reasoning channel (`<thought>`) by default (`reasoning_content` separated in API responses). |
| `--no-thinking` | on | Disable thinking channel by default. |
| `--thinking-budget <N>` | `0` (unlimited) | Maximum thinking tokens before force-closing `<channel\|>` (`N > 0` implies `--thinking`). |
| `--max-tokens <N>` | `32768` | Default `max_tokens` when omitted by the client. |
| `--greedy` | off | Deterministic argmax decoding (equivalent to `--temp 0`). |
| `--temp`, `--temperature <F>` | `1.0` | Sampling temperature (official Gemma 4 default `1.0`; `<= 0` selects greedy). |
| `--top-k <N>` | `64` | Top-K candidate cutoff (`1..128`; `1` selects greedy). |
| `--top-p <F>` | `0.95` | Nucleus sampling threshold in `(0, 1]`. |
| `--min-p <F>` | `0.0` | Min-P relative probability floor in `[0, 1]`. |
| `--repeat-penalty <F>` | `1.0` | Multiplicative repeat penalty (`> 0`). |
| `--presence-penalty <F>` | `0.0` | Additive presence penalty in `[-2, 2]`. |
| `--frequency-penalty <F>` | `0.0` | Frequency penalty in `[-2, 2]`. |
| `--repeat-last-n <N>` | `64` | Penalty lookback window in tokens. |
| `--seed <N>` | `42` | Base RNG seed (incremented per request). |

### Execution & Kernel Backends

| Flag | Default | Description |
|---|---|---|
| `--decode-graph` / `--no-decode-graph` | on | Enable/disable HIP Graph capture for decode (also supported during offload via coherent mailbox). |
| `--prefill-backend <BACKEND>` | `wmma` | Prefill engine: `wmma`, `rocblas`, `sequential`. |
| `--prefill-chunk <N>` | `1024` | Prefill chunk size (`1..1024` for `wmma`, `1..128` for `rocblas`). |
| `--backend <BACKEND>` | `packed4` | Linear decode kernel backend: `packed4`, `wave32`, `reference`. |
| `--fast-attention` | on | Enable RDNA3 fast split-KV attention kernels. |
| `--tiled-prefill-attention` | on | Enable tiled flash/WMMA prefill attention. |

---

## 2. `g4_infer` Additional CLI Flags

`g4_infer` shares the model, GPU selection (`--gpu`, `--devices`, `--list-gpus`), KV, offload, vision, sampling, and backend flags above (note: `g4_infer` defaults `--context` to `200000`, `--sessions` to `4`, `--prefill-backend` to `sequential`, `--decode-graph` to off, and `--fast-attention` to off unless passed explicitly; `--context != 200000` requires `--diagnostic <NAME>`).

| Flag | Default | Description |
|---|---|---|
| `--text <TEXT>` | — | UTF-8 prompt string. |
| `--tokens <ID,ID,...>` | — | Comma-separated raw token IDs (mutually exclusive with `--text` / `--image`). |
| `--chat`, `--chat-user` | off | Wrap `--text` in the Gemma 4 chat template. |
| `--system <TEXT>` | — | System prompt (implies `--chat`). |
| `--image <PATH>` | — | Input image file (repeatable, requires `--mmproj`, implies `--chat`). |
| `--tools-json <PATH>` | — | JSON file with OpenAI-format tool declarations (implies `--chat`). |
| `--stop <STR>` | — | Stop string (repeatable). |
| `--max-output <N>` | `16` | Maximum tokens to generate. |
| `--inspect` | off | Print JSON memory/plan inspection and exit without loading weights. |
| `--diagnostic <NAME>` | `""` | Named diagnostic tag (required when overriding `--context` away from `200000` or using `f32` KV). |
| `--prefill-backend ggml` | — | Optional GGML prefill backend (when compiled with `G4_HAS_GGML_PREFILL`). |
| `--prefill-passes <1..3>` | `1` | Multi-pass prefill verification setting. |
| `--local-attention-splits <2..128>` | `32` | Local attention split-K count. |
| `--global-attention-splits <2..128>` | `32` | Global attention split-K count. |
| `--parallel-ffn` | off | Run dense FFN and MoE on parallel streams (mutually exclusive with `--fused-ffn-dag`). |
| `--fused-ffn-dag` | off | Use fused FFN DAG schedule (100% GPU-resident mode only). |
| `--repack-global-output` | off | Repack global attention output projection weights at load time. |
| `--dump-dir <DIR>` | — | Dump per-layer tensors for single-session diagnostics. |
| `--dump-prefix <PATH>` | — | Dump prefix logits/activations to a file path. |

---

## 3. HTTP API Endpoints (`failnot-server`)

| Method & Path | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completions with SSE streaming (`stream: true`), `chat_template_kwargs.enable_thinking`, `tools`/`tool_calls`, and multimodal `image_url` (base64 data URI). |
| `POST /v1/completions` | OpenAI-compatible text completions (streaming and non-streaming). |
| `GET /v1/models` | Lists the loaded model ID. |
| `GET /health` (or `GET /`) | Returns live JSON telemetry (active/queued requests, paged KV usage, Elastic VMM slab/eviction/promotion counters, vision residency telemetry `vision_mode` and dynamic host/arena/mount/borrow counters when `--vision dynamic` is active, MTP speculative telemetry `mtp_attached` / `mtp_draft_tokens` / `mtp_rounds` / `mtp_acceptance_rate` / `mtp_avg_tokens_per_round` with no host paths, prefix cache stats, and discovered local `available_models` / `available_mmproj` inventories). Returns **HTTP `200 OK`** (`"status": "ok"`) when healthy, or **HTTP `503 Service Unavailable`** (`"status": "unavailable"`) if a fatal device VMM mapping corruption occurred. |

---

## 4. Runtime Environment Variables (`G4_*`)

### Model & Projector Discovery

| Variable | Default | Description |
|---|---|---|
| `G4_MODEL_DIR` | `./model` (or `<exe>/model`) | Default directory searched for local `.gguf` models when `--model-dir` is not passed. |
| `G4_MMPROJ_DIR` | `./mmproj` (or `<exe>/mmproj`) | Default directory searched for local vision projector `.gguf` files when `--mmproj-dir` is not passed. |

### Prefill Precision & Speed

| Variable | Default | Description |
|---|---|---|
| `G4_FP16_PREFILL_FAST_WMMA` | `1` | `0` = 0-bit-exact FP32 reference prefill; `1` = lossless 2-pass (`hi + lo/256`) FP16 WMMA prefill; `2` = fast WMMA + fixed-token RMSNorm. |
| `G4_ULTRA_FAST` | `0` | Shorthand for `G4_FAST_WMMA_SKIP_LO=3` (~1.5× faster prefill by skipping both Dense & MoE low-byte correction passes). |
| `G4_FAST_WMMA_SKIP_LO` | `0` (`3` if `G4_ULTRA_FAST=1`) | Bitmask (`0..3`) when `G4_FP16_PREFILL_FAST_WMMA > 0`: bit 0 skips Dense lo-pass, bit 1 skips MoE lo-pass. |
| `G4_FAST_WMMA_ONLINE_ATTN` | `1` | `1` = 1-pass FlashAttention online softmax during fast WMMA prefill. |
| `G4_PREFILL_PARALLEL_DENSE` | `1` | Overlap Dense FFN and MoE during WMMA prefill when VRAM headroom permits. |
| `G4_SECOND_LANE` / `G4_SECOND_LANE_EAGER` | `1` / `0` | Enable overlapped dual-lane chunk prefill (`EAGER=1` allocates at startup instead of lazily). |

### Hybrid Offload & Elastic VMM

| Variable | Default | Description |
|---|---|---|
| `G4_ELASTIC_OFFLOAD` | `1` | Global kill-switch for ROCm VMM Elastic KV↔Expert slabs (`0` forces static offload). |
| `G4_ELASTIC_LAZY_D2H` | `0` | `1` = force `lazy-d2h` host mirroring (0 B startup mirror RAM, D2H copy on eviction, freed on reclamation) instead of auto `pre-mirrored`. |
| `G4_CPU_Q8_ACT` | `0` | `0` = **lossless FP32** CPU MoE activation path (exact greedy parity with GPU); `1` = opt-in `Q8_0` AVX-512 VNNI / AVX2 integer dot path for slightly higher throughput at heavy offload (`k >= 64` / `B=4`). |
| `G4_CPU_ISA` | *(auto)* | Override detected CPU SIMD path for CPU MoE: `avx512_vnni`, `avx512`, `avx2`, or `scalar`. |
| `G4_OFFLOAD_MAILBOX` | `1` | Use zero-copy ROCm coherent GPU↔CPU mailbox for overlapped offload decode and `--decode-graph` capture (`0` forces DMA fallback). |
| `G4_OFFLOAD_PCIE_THRESHOLD` | `4` | Minimum cold tokens routed to an offloaded expert during prefill before streaming weights over PCIe DMA instead of computing on CPU (`1..128`). |
| `G4_KV_TRANSFORM` | `none` | Default `--kv-transform` mode for Qwen4-35B (`none`, `hadamard`, `bms`, `hadamard_bms`). |
| `G4_PLE_CACHE_MIB` | `0` | Default `--ple-cache-mib` host RAM cache size in MiB for Qwen4-35B Layer-1 PLE (`0` = NVMe streaming). |

### Vision & Low-Level Kernel Tuning (Advanced)

| Variable | Default | Description |
|---|---|---|
| `G4_VISION_PROFILE` | `0` | `1` = print per-stage ViT GPU timings to stderr. |
| `G4_GLOBAL_ATTN_WMMA` / `G4_LOCAL_ATTN_WMMA` | `1` / `1` | Toggle RDNA3 WMMA kernels for global/local prefill attention. |
| `G4_WAVE_GLOBAL_ATTN` / `G4_WAVE_LOCAL_ATTN` | `1` / `0` | Toggle wave-cooperative decode attention kernels. |
| `G4_GLOBAL_WAVE_SPLITS` / `G4_LOCAL_WAVE_SPLITS` | `96` / `16` | Wave-cooperative decode split counts (`1..128` / `1..32`). |
| `G4_SINGLE_PASS_ATTN` | `0` | Toggle experimental single-pass decode attention (`G4_LOCAL_SINGLE_SPLITS`, `G4_GLOBAL_SINGLE_SPLITS`). |
| `G4_FUSED_QKV` / `G4_FUSED_QKV_GLOBAL` / `G4_FUSED_QKV_LOCAL` | auto (`1`/`0`) | Override fused QKV projection dispatch. |
| `G4_PERSISTENT_ATTN` / `G4_PERSISTENT_FFN` / `G4_PERSISTENT_CTAS` | `0` / `0` / auto | Opt-in persistent-CTA decode scheduling controls. |
| `G4_MOE_WMMA_3SLICE` | `0` | Experimental 3-slice MoE WMMA mode (`0..2`). |
| `G4_31B_PREFILL_WMMA` | `1` (gfx11/12) | Enable fused register-dequant WMMA GEMM (`q4_prefill_qkv_31b` / `q4_prefill_gemm_31b` / `q4_prefill_gate_up_gelu_31b`) for Gemma 4 31B chunked prefill (`0` falls back to `Q4Blas31B` hipBLASLt). |
| `G4_31B_VERIFY_WMMA` | `1` (gfx11/12) | Enable fused WMMA small-N verify kernels (`q4_verify_*_31b`, fused FP16-X/attention `out_fp16`/`q_eff`, and fused non-temporal `q4_verify_lm_head_argmax_31b`) for 31B `B=2..16` speculative verification (`0` falls back to FP32 `packed_pair<B>`). |
| `G4_31B_VERIFY_FAST` | `0` | `0` = lossless 2-pass (`hi + lo/256`) FP16 WMMA verify; `1` = opt-in 1-pass `fast_fp16` WMMA verify (+51–68% higher decode throughput with `SpineTree16` / Linear; 100% exact greedy parity verified on all tested short & 15K workloads). |
| `G4_26B_VERIFY_FAST` / `G4_VERIFY_FAST` | `0` | `0` = lossless 2-pass (`hi + lo/256`) FP16 shared verify + 100% FP32-exact grouped MoE; `1` = opt-in 1-pass `fast_fp16` shared verify with 0-launch `x_fp16`/`out_fp16` chaining (keeping MoE 100% FP32-exact; 100% exact greedy parity verified across short, 10K, and 15K workloads). `G4_26B_VERIFY_FAST` takes precedence over unified `G4_VERIFY_FAST`. |
| `G4_26B_VERIFY_PARALLEL_DENSE` | `1` | Overlap 26B shared Dense FFN on `dense_stream` with Router + 1-CTA `moe_compact_routes_26b` + MoE inside captured verify HIP Graphs (`0` disables overlap). |
| `G4_FAST` | `0` | `1` = enable unified `--fast` mode by default on `failnot-server` and `g4_infer` (overridden by `--no-fast` or any explicit `G4_ULTRA_FAST=0` / `G4_*_VERIFY_FAST=0` / `--no-mtp-tree` / `--mtp-draft-tokens`). |
| `G4_MTP_TREE` | `0` | `1` = enable 0-sync GPU-chained speculative tree drafting by default (`SpineTree8` on 26B-A4B; `SpineTree16` on 31B Dense; overridden by `--mtp-tree` / `--no-mtp-tree`). |
| `G4_MTP_TREE_BRANCH_PROB` | `0.12` | Minimum secondary candidate probability threshold `[0, 1]` used by the host-orchestrated Top-2 tree fallback (when `--no-mtp-graph`, non-WMMA, or remaining context `< max_verify_batch`). |
