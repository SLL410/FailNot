# gfx1100 kernel research audit

**Status date: 2026-11-17. Research only.** No source implementation, compilation, runtime test, GPU benchmark, or nightly-library validation was performed. “Publicly supported” below means the cited upstream source says the architecture or API is supported; it does not mean it is included in, compatible with, or operational in `/opt/gemma4-rocm10.2` (nightly `10.2.0a20261022`, HIP `7.17.26422`). All candidate gains are hypotheses. Do not claim the 4,000-token/s prefill or 200-token/s decode target from this audit.

## Fixed workload and current measured baseline

The project contract fixes Gemma4 26B A4B GGUF, RX 7900 XTX (`gfx1100`, RDNA3), Q4_0 weights, FP32 activations, FP16 KV, local attention `(Q=16, KV=8, D=256, window=1024)`, global attention `(Q=16, KV=2, D=512, full context)`, exact model semantics, and no speculative decoding or quantization changes. User-provided current figures are `wave32 C1 ≈72 tok/s` decode and `rocBLAS FP32 ≈381 tok/s` prefill. They are treated as reported baselines; this audit did not reproduce them.

CodeGraph located the model's attention shapes and backend selection in `src/model.cpp`, but does not index this project's HIP file. Direct source inspection of `src/kernels.hip` shows:

- Q4_0 block layout is 18 bytes per 32 values. `mv_wave32` assigns a wave32 per row, has each lane consume two adjacent 16-value halves, and reduces with `__shfl_down`; four rows share a 128-thread block. `q4_matvec_batch` and `expert_q4` currently select this path with one output row per wave (`C=1`).
- `routing` launches one block with one active thread and serially scans all experts to select top 8 and softmax weights.
- `expert_q4` gathers only the selected expert rows via `ids`; `expert_reduce` combines the selected outputs. This is a natural grouped-MoE optimization boundary, without changing routing semantics.
- Decode attention uses online softmax partials over resident KV chunks. Prefill attention is in `src/prefill_kernels.hip`; current `src/model.cpp` reports local/global dimensions above and uses a rocBLAS prefill backend as an option.

## Prioritized candidate work

| Priority | Candidate and exact source/API | Workload fit and public evidence | Gaps, risks, next bounded experiment |
|---|---|---|---|
| 1 | **Q4_0 GEMV: improve wave32 lane vectorization and multi-row reuse.** Reference `ggml/src/ggml-cuda/mmvq.cu` and `ggml/src/ggml-cuda/vecdotq.cuh`; architecture-specific dispatch/config is in the same source. Pinned source: [mmvq.cu at llama.cpp `a49db739`](https://github.com/ggml-org/llama.cpp/blob/a49db739fba21964e5a05c4d8c35e352b293242e/ggml/src/ggml-cuda/mmvq.cu), [vecdotq.cuh at same SHA](https://github.com/ggml-org/llama.cpp/blob/a49db739fba21964e5a05c4d8c35e352b293242e/ggml/src/ggml-cuda/vecdotq.cuh). | Direct decode and one-token expert projections. Their GEMV path supports Q4_0, multiple destination columns, and quantized rows; the architecture tables explicitly distinguish RDNA3. The current project already has the same broad wave32-per-row mapping, so focus on the exact quant decode/dot product, vectorized packed loads, accumulator layout, rows-per-wave/block, and reuse of input values across output rows. | These files are CUDA source and their NVIDIA inline assumptions are **not HIP/gfx1100 support evidence**. The cited RDNA3 parameter table is useful algorithm/configuration evidence, not proof its kernel runs on AMD. Exact GGUF Q4_0 packing and FP32 output must remain unchanged. First compare correctness on project-native Q4_0 tensors, then measure isolated GEMV for actual row/column sizes and MoE-selected experts; retain only a repeatable same-build speedup. **Not tested.** |
| 2 | **Prefill attention via CK FMHA / FlashAttention CK, with a gfx1100 WMMA path as a primitive.** CK changelog at pinned [Composable Kernel `dbd7e6d`](https://github.com/ROCm/composable_kernel/blob/dbd7e6d373496b522b59cc0e65cea759ccfe5f67/CHANGELOG.md) says gfx11 FMHA support was added and later retunes FMHA forward at head dimension 128. Public FlashAttention README at pinned [Dao-AILab `9f9742c`](https://github.com/Dao-AILab/flash-attention/blob/9f9742c80e69b3ca28a231c26ef931e98c2c3826/README.md) claims ROCm CK supports RDNA3/4, FP16/BF16 and head dimensions up to 256; it does not document FP32. | Best upstream-backed candidate for the project's local `D=256` attention if an exact-FP32 input path is available through a compatible custom kernel/API. Public direct fit is currently **only partial**: datatype mismatch (project Q/K/V FP32), and framework FlashAttention Triton's documented sliding-window support is WIP. The CK changelog supports gfx11 generically, but its cited tuning statement is only D=128. | CK/FlashAttention exact combination `gfx1100 × FP32 Q × FP16 KV × GQA 16:8 × causal left window 1024 × chunked prefill` is **unverified**. Do not cast activations or change local-window semantics to fit an API. Candidate primitive: use gfx1100 WMMA/rocWMMA for QK and PV tiles while accumulating scores/softmax in FP32; validate against current attention output first. ROCm's [rocWMMA public README](https://github.com/ROCm/rocWMMA/blob/97562d33167f5dda32fa319cc5b4f62815bdd9e3/README.md) lists gfx1100 and includes GEMM/GEMV examples, but does not itself guarantee this fused attention shape or nightly availability. Test D=256 local first, then exact GQA/window/chunk cases. **Not tested.** |
| 3 | **Grouped MoE projections using RDNA3 WMMA tiles plus expert grouping.** Primitive source: [rocWMMA pinned README](https://github.com/ROCm/rocWMMA/blob/97562d33167f5dda32fa319cc5b4f62815bdd9e3/README.md); CK project source is pinned at [rocm-libraries `5e231234`](https://github.com/ROCm/rocm-libraries/tree/5e23123462b664f28da621bf2448d2591eb10768/projects/composable_kernel). | rocWMMA lists gfx1100 support and documents fragment-based MMA, with sample GEMM and GEMV projects. CK 1.3 changelog records dispatcher work for grouped/quantized GEMM in the pinned mono-repo. This supports testing low-level matrix instructions for multi-token expert projections and prefill dense projections. | Public source does not establish that the selected CK grouped-GEMM kernel supports Q4_0 weights, this model's small routed-token groups, or FP32 activations on gfx1100. The current expert path is sparse selected-expert GEMV, while grouped GEMM wins only when enough rows share expert weights. Keep original Q4_0 storage and exact dequantization; matrix-tile use must not imply new weight quantization. Benchmark by measured token grouping and expert occupancy, and keep the current GEMV for C=1 if grouping overhead dominates. **Not tested.** |
| 4 | **Parallel GPU router top-8.** Existing target is `top8` in `src/kernels.hip`. AITER's public HIP top-k implementation is [topk_plain_kernels.cu at AITER `0d894387`](https://github.com/ROCm/aiter/blob/0d894387bbbf43df30bdfcba928f483b94a906e2/aiter/csrc/kernels/topk_plain_kernels.cu); AITER public README at that SHA labels W7900/gfx1100 experimental and says most HIP kernels and some GEMM/attention run on RDNA. | The current one-thread serial scan is an explicit latency candidate. Parallel reduction or staged top-k can reduce router latency. AITER's source exposes a caller-workspace, per-row top-k HIP kernel; AITER lists top-k and grouped-topk APIs in its operator catalog. | AITER top-k is a lower-level primitive reference, not validated for this project's exact expert count, stable tie ordering, nonfinite behavior, or normalized top-8 routing. Since the project uses single-token decode, router savings may matter, but it is not expected to solve the full bandwidth-bound decode target alone. Compare exact IDs and weights against current semantics for ties, NaN/Inf, and all expert counts; then time router independently and in full decode. **Not tested.** |
| 5 | **HIP graph replay for fixed decode launch sequences.** rocBLAS/ROCm 10.1 public graph-safety matrix: [Graph-safe support](https://rocm.docs.amd.com/en/docs-10.1.0/reference/graph-safe-support.html); project rocBLAS call site is `src/blas.cpp` (`rocblas_sgemm`). | rocBLAS is marked graph-safe; HIP graph replay is an API-level candidate for reducing per-token launch/host overhead on repeated decode schedules. Candidate boundary is stable-shape decode, not variable prefill. | This is not evidence that every project allocation, copy, router, custom kernel, or rocBLAS call is graph-capture safe. The local Q4Blas implementation explicitly rejects stream capture at `src/blas.cpp`; this path cannot be captured unchanged. Validate all participating calls and pointer lifetimes before an end-to-end graph experiment. Graph replay cannot remove model compute or weight-bandwidth limits. **Not tested.** |

## Support and exact gaps by library

| Library/path | Public gfx1100 support | Fit to exact requested shapes | Nightly status |
|---|---|---|---|
| AITER | **Experimental** on AMD Pro W7900 gfx1100. Upstream says Triton, most FlyDSL, and most HIP kernels run; some GEMM/attention run; most CK/ASM kernels are CDNA-only. [Pinned README](https://github.com/ROCm/aiter/blob/0d894387bbbf43df30bdfcba928f483b94a906e2/README.md). | Candidate router, GEMV/GEMM and attention components only. No source claim found proving all exact shapes and semantics together. | **Not tested** with ROCm 10.2 nightly; no compatibility inference from AITER's public release wheel matrix. |
| FlashAttention CK | README claims RDNA3/4, FP16/BF16, head dimension ≤256. | Local D=256 dimension fits, but FP32 Q/K/V requested by current prefill interface does not fit its documented dtype envelope; no D=512 global path. Exact GQA/window support is not established by the dimension statement alone. | **Not tested.** |
| FlashAttention Triton / AITER Triton | README claims AMD RDNA, FP16/BF16/FP32 and arbitrary head sizes, but says sliding-window support is WIP. | D=256 local dtype/dimension is plausible, but required local window is an explicit gap. D=512 gfx11 has a separate high-risk caveat: AOTriton maintainers say >256 was intentionally disabled on gfx11 due LDS/register pressure; [issue #168](https://github.com/ROCm/aotriton/issues/168) and [gfx1100 correctness report](https://github.com/pytorch/pytorch/issues/200999). | **Not tested.** Public support claims cannot override shape-level disable/correctness risk. |
| CK | Pinned CK changelog says gfx11 FMHA added; CK is active in ROCm mono-repo. | FMHA support is not blanket support for every head dimension, dtype, causal/local mask, GQA ratio, or layout. D=256 local FP32 input and D=512 global remain unverified; latest cited tuning claim concerns D=128. | **Not tested.** |
| rocWMMA | Public README lists gfx1100 under gfx11 and the API's purpose is MMA; includes sample GEMM/GEMV. | Good primitive candidate for tiled prefill/grouped GEMM. It is not a ready-made exact Q4_0 GEMV or fused attention kernel. D=256/512 attention tiling and numerical contract unverified. | **Not tested.** |
| hipBLASLt | ROCm release notes publicly list gfx11xx support; rocBLAS docs say hipBLASLt defaults are architecture/problem-specific and gfx1100 is not listed among architectures that default to it. [rocBLAS design](https://rocm.docs.amd.com/projects/rocBLAS/en/develop/conceptual/rocblas-design-notes.html). | An independent FP32 GEMM primitive candidate for prefill projections. It does not implement attention, Q4_0 fused GEMV, or MoE routing. Actual solution availability depends on matrix shape and installed kernel database. | **Not tested** on this nightly. Public API/build support is not evidence an appropriate kernel solution exists in this install. |
| rocBLAS | Public ROCm library supports gfx11; Level-3 GEMM routes through Tensile and/or hipBLASLt. rocBLAS design docs say architectures other than named hipBLASLt-default targets use Tensile by default. | Project reports FP32 rocBLAS prefill at ~381 tok/s. Candidate is to preserve it as a baseline and compare per-shape GEMMs/attention primitives; rocBLAS does not supply exact fused attention or quantized GEMV here. | Reported baseline only; **not rerun** for this audit or certified against the stated nightly. |

## Source revisions and evidence limits

Pinned source revisions inspected: AITER `0d894387bbbf43df30bdfcba928f483b94a906e2`; Dao-AILab FlashAttention `9f9742c80e69b3ca28a231c26ef931e98c2c3826`; ROCm/rocm-libraries `5e23123462b664f28da621bf2448d2591eb10768`; ROCm/composable_kernel `dbd7e6d373496b522b59cc0e65cea759ccfe5f67`; ROCm/rocWMMA retired mirror `97562d33167f5dda32fa319cc5b4f62815bdd9e3`; ROCm/aotriton `0face3c6536af33d1c6a20a415584f6d82d33dd8`; ggml-org/llama.cpp `a49db739fba21964e5a05c4d8c35e352b293242e`. ROCm library branch pointers are source snapshots, not release compatibility declarations. No public evidence located here ties these source commits to nightly `10.2.0a20261022` / HIP `7.17.26422`.

The gfx1100 global D=512 attention path is a correctness/availability risk, not a default candidate. Public AOTriton reports say gfx11 `hdim>256` has historically been disabled because of LDS/register constraints; a PyTorch gfx1100 report documents wrong outputs for dimensions above 256 in one efficient backend. Do not infer that every custom D=512 implementation is wrong; retain the existing exact custom implementation as reference and require numerical comparison for every alternative. No image input, sparse attention, speculative decoding, context changes, new quantization, or model substitution is proposed.

## Bounded validation order for later authorized execution

1. Confirm each candidate's exact numerical behavior on synthetic tensors matching the project's layouts, then on actual model intermediates: first Q4_0 wave32 GEMV; then parallel top-8; then local D=256 prefill WMMA/CK primitive; then grouped MoE only where observed rows per expert justify it; finally fixed-shape decode graph capture.
2. Treat global D=512 attention as a separate high-risk gate. Compare output and logits against the current kernel with the model's exact positions, causal masking, GQA, scaling and cache layout; reject silent shape fallback or approximation.
3. Profile the bottleneck after correctness. For each candidate, compare five same-build trials on the actual target; stop after two correctness-repair failures or three variants without improvement. Report prefill tok/s and single-user decode tok/s separately against 4,000 and 200 targets. Synthetic timing, kernel timing, or memory estimates are not end-to-end passes.

All execution and benchmark gates above: **NOT_RUN**.

## Installed hipBLASLt grouped GEMM follow-up — 2026-11-17

**Decision: the installed gfx1100 catalog contains no grouped GEMM solutions.** This supersedes the earlier generic hipBLASLt availability assessment for this specific operation. CPU-only inspection decoded all 49 `.dat.zlib` files with zlib/MessagePack and inspected exported ELF symbols; no HIP API or GPU execution was performed.

Installation: `/opt/gemma4-rocm10.2/.venv/lib/python3.12/site-packages/_rocm_sdk_devel`, hipBLASLt `1.5.0`, ROCm SDK `10.2.0a20261022`.

| Installed evidence | Finding |
|---|---|
| `lib/libhipblaslt.so.1.5` exports | `GroupedGemm` constructors, vector `setProblem`, `getDefaultValueForDeviceUserArguments`, `run(void*, hipStream_t)`, `getAllAlgos`, and algorithm selection/initialization APIs exist. |
| `lib/hipblaslt/library/gfx1100/*.dat.zlib` | 2,077 unique solutions; **zero** with `problemType.groupedGemm=true`. |
| FP16 A/B, FP32 C/D and compute | 36 solutions across all transpose combinations; all `groupedGemm=false`, all `stridedBatched=true`. Shape-specific eligibility remains untested. |
| Master catalog | `TensileLibrary_lazy_gfx1100.dat.zlib` contains 46 grouped predicates, all false. SHA256: `bb529f2343f9fe6397fdc5621c19da62ada38fc4f4f7f4d191664a80e8837d63`. |

The installed `include/hipblaslt/hipblaslt-ext.hpp` matches the [upstream header](https://github.com/ROCm/rocm-libraries/blob/d8756483d66d58e7eac956decdc3abbfeb4b05fd/projects/hipblaslt/library/include/hipblaslt/hipblaslt-ext.hpp) byte-for-byte at revision `d8756483d66d58e7eac956decdc3abbfeb4b05fd`. At that revision, [grouped enumeration](https://github.com/ROCm/rocm-libraries/blob/d8756483d66d58e7eac956decdc3abbfeb4b05fd/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/tensile_host.cpp#L5168) sets `groupedGemm=true`, and the [selection predicate](https://github.com/ROCm/rocm-libraries/blob/d8756483d66d58e7eac956decdc3abbfeb4b05fd/projects/hipblaslt/tensilelite/include/Tensile/ContractionProblemPredicates.hpp#L1813) requires equality. Dense solutions advertising `supportDeviceUserArguments=true` do not thereby qualify for grouped GEMM. Increasing the requested algorithm count cannot supply missing grouped kernels. This is an installed-catalog limitation, not proof of an architectural prohibition or a universal MI-only API restriction. Runtime enumeration/result: **NOT_RUN (not tested)**.

The API can express the intended 128-expert workload: gate/up `(M,K)=(1408,2816)`, down `(2816,704)`, and per-expert `N[e]`. Its [Fixed-MK sample](https://github.com/ROCm/rocm-libraries/blob/d8756483d66d58e7eac956decdc3abbfeb4b05fd/projects/hipblaslt/clients/samples/17_hipblaslt_groupedgemm_fixed_mk_ext/sample_hipblaslt_groupedgemm_fixed_mk_ext.cpp#L142) declares `n={sum_N,1,...}`, then updates device `UserArguments` and calls `run(d_args,stream)`. Here `sum_N=512*8=4096`. This describes the API contract; it does not overcome the absent gfx1100 grouped solutions. The sample's mixed input types must not be copied as this model's precision configuration.

**Handoff:** Main/Sol owns the user-authorized single bounded native pointer-array GEMM tuning experiment. Pointer-array and strided batching require common dimensions within each batch; they do not express arbitrary per-expert N without padding/bucketing. Mean N=32 is not a safe capacity limit. Padding every expert to N=512 would multiply useful GEMM work by 16; any smaller capacity needs explicit overflow handling without dropping routes. Pointer-array shape support, numerical correctness, and speedup remain **NOT_RUN in this audit**. No further research, installation, or GPU work was performed for this persistence update.


## Prefill reuse decision — 2026-11-17 (CPU source audit; not tested)

Main owns `/tmp/g4-llama-upstream` at **054a1babf3f57074b0f63f415fc34bdf13435a64** and its build/benchmark. This section supersedes earlier llama.cpp source-path assumptions: the HIP backend explicitly compiles the `ggml-cuda/*.cu` sources as HIP. No duplicate checkout, build, installation, GPU execution, or production edit was performed here. Engine reuse for prefill and MIT implementation copying are now explicitly authorized. Neither throughput nor numerical acceptance follows from source support.

### Immediate kernel choice

| Candidate | Exact source entry and shape evidence | Decision / unresolved gate |
|---|---|---|
| **Priority 1: floating MoE WMMA + GPU expert worklist** | `mmf.cu::ggml_cuda_mul_mat_f`, `mmf.cuh::mul_mat_f_ids<half2>`, `mmid.cu::ggml_cuda_launch_mm_ids_helper`. F16 weights, F32 activation interface and output; activations are converted to half for WMMA, with FP32 accumulation. RDNA3 uses `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` in `mma.cuh`. Top-8 helper specialization exists. Variable expert counts generate compact GPU tiles, not 128 equal-N GEMMs. Both `(M,K)=(1408,2816)` and `(2816,704)` satisfy M multiple 32 / K multiple 64. | **N=512 is rejected by upstream's performance selector** (`M>1024 && tokens>128`), although the compact-ids launch handles token counts above 16. A bounded native adapter must invoke the floating implementation directly, with transient Q4_0 dequantization to F16 and numerical validation. This is a source-compatible candidate, not a demonstrated speedup. Preserve existing Q4_0 checkpoint and FP16 KV. |
| **Priority 2: upstream Q4_0 MMQ profile** | `mmq.cu::ggml_cuda_mul_mat_q`, `mmq.cuh::mul_mat_q`, Q4_0 tile loader and RDNA3 config. Calls `quantize_scatter_mmq_q8_1_cuda` for broadcast gate/up or `quantize_mmq_q8_1_cuda` for routed inputs. Integer WMMA performs the quantized dot products. | **F32 API input becomes Q8_1 activation data.** This is distinct from F16 WMMA and must have an explicit activation-Q8 profile plus the unchanged quality gate before adoption. Copy authorization does not establish numerical acceptance. Do not describe this as unchanged FP32 arithmetic. RDNA3 gate/up fusion is not established: MMQ's fusion kernel is gated by `TURING_MMA_AVAILABLE`. |
| Whole-engine prefill then native decode | `llama_decode`/`llama_process` can populate GPU KV when KQV is offloaded. Internal cache objects expose storage/views; public memory handle is opaque. | Feasible with a pinned internal bridge, not a drop-in public device-cache export. Benchmark upstream first; shared weight ownership and cache transfer are extra integration work. |

**Important fallback trap:** `GGML_CUDA_FORCE_MMQ=OFF` does not disable MMQ. `GGML_CUDA_FORCE_CUBLAS=ON` rejects MMQ but does not select custom F16 WMMA for Q4_0. At these MoE shapes, the generic fallback in `ggml-cuda.cu::ggml_cuda_mul_mat_id` copies routing IDs to the CPU, synchronizes, and loops over experts. This path also prevents graph capture. Do not select it assuming GPU grouped WMMA.

For the native floating adapter, reuse the GPU worklist/compact gather-scatter and 16-column expert tile scheduling; retain the native router/top-8 semantics. At 512 tokens/top-8, allocate 4096 route entries and the upstream worklist upper bound `ceil(4096/16)+128=384` tiles. This avoids assuming every expert receives exactly 32 tokens. Keep gate/up output ordering and expert-weighted down reduction identical. Reuse only layer-local dequantization scratch; permanently expanding all Q4_0 weights to F16 is not a viable default memory plan.

### Exact source bundle and provenance

All links below are pinned to Main's benchmark revision; preserve the MIT copyright and permission notice in vendored substantial portions, and record revision, source paths and local modifications. License: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/LICENSE

- Floating dispatch: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmf.cu
- Floating kernels/launchers: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmf.cuh
- 16-column explicit instantiation: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/template-instances/mmf-instance-ncols_16.cu
- GPU expert worklist: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmid.cu and https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmid.cuh
- RDNA3 WMMA intrinsics: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mma.cuh#L1383
- Q4_0 dequantization dispatch: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/convert.cu#L555
- MMQ entry and activation conversion: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmq.cu#L318
- MMQ kernels: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmq.cuh
- RDNA3 MMQ tiles: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmq-config-rdna3.cuh
- Dispatch/fallback/graph exclusions: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/ggml-cuda.cu#L2510

Copying a single `.cuh` is insufficient: retain `common.cuh`, `mma.cuh`, `mmid.cuh`, `convert.cuh`, required GGML type/quant definitions and their transitive dependencies. MMQ additionally uses `mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `quantize.cu/.cuh`, config headers and type template instances. Either vendor the pinned backend dependencies or adapt only these launchers to native buffers/stream/workspace; do not recreate the arithmetic or lane layout from prose.

**Build flags for Main (not executed here):** `-DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA=ON -DGGML_HIP_GRAPHS=ON`, with both `GGML_CUDA_FORCE_MMQ` and `GGML_CUDA_FORCE_CUBLAS` OFF for the upstream baseline. The existing isolated environment supplies the HIP toolchain. A native copied translation unit needs HIP compilation for `gfx1100` and `GGML_USE_HIP`; let the pinned compatibility headers derive RDNA3/WMMA macros. `GGML_HIP_MMQ_MFMA` controls CDNA MFMA, not RDNA3 WMMA. HIP source/build linkage: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-hip/CMakeLists.txt

### Minimal GPU-cache bridge if whole-engine prefill wins

1. Use the identical GGUF, explicit token IDs/absolute positions, F16 K/V, native window/rope metadata and GPU KQV offload. Synchronize prefill before consumption. Export last-prompt logits (or final hidden state plus the native head) as well as cache; otherwise the first generated token has no input logits.
2. Bridge `llama_kv_cache_iswa::get_base()/get_swa()` and enumerate actual layer IDs. `llama_kv_cache` has `get_k_storage`, `get_cells`, `get_k/get_v` views; add a narrow internal V-storage/layout descriptor accessor. Export device pointers, actual strides, stream index, cell position/sequence ownership and capacity. There is no reviewed public attach-external-KV-buffer API. Keep context/model owners alive while borrowing pointers.
3. For F16 with non-transposed V, K and V have dimension-fast rows: byte offset `2*(slot*H*D + head*D + dim)` within one stream. Transposed V instead uses `2*((head*D+dim)*capacity + slot)` and may have padded embedding storage. Read actual tensor strides. GPU gather/scatter live cells by absolute position into the native cache; do not assume upstream slot equals native position modulo window. Retain full-layer history and each local layer's live window. Do not apply RoPE a second time.
4. Global shared raw projection does **not** mean cached K equals V: Gemma4 applies learned K normalization plus RoPE, and separate unweighted V RMS normalization without RoPE. Preserve both resulting tensors. Avoid duplicate resident model weights; a shared-buffer ownership bridge or explicit teardown/reload plan is a separate requirement, not solved by exporting KV.

State APIs are not a direct bridge: normal `llama_state_seq_get_data` serializes tensor contents to host. This pin also has **`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`**, which stores tensor snapshots in context-owned device buffers; the returned byte buffer is not a public K/V pointer/stride table and prior snapshots for that sequence are invalidated. It does not remove the internal adapter requirement.

Cache/API sources: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/include/llama.h#L914 ; https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/src/llama-context.cpp#L3300 ; https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/src/llama-kv-cache.h#L169 ; https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/src/llama-kv-cache.cpp#L1409 ; https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/src/llama-kv-cache-iswa.h ; https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/src/models/gemma4.cpp#L278

Attention remains a separate dispatch check: AMD WMMA selection in `fattn.cu` requires D<=256 plus GQA/tile conditions. Local D256 is a source candidate; global D512 does not select that AMD WMMA branch and uses a fallback selection. Do not infer global WMMA throughput from local support. Source: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/fattn.cu#L771

At the initial source-inspection checkpoint, all execution gates were **NOT_RUN (not tested)**. Main's subsequently completed upstream benchmark is recorded below; it does not establish the native bridge's correctness or speed.


## Direct MMQ wrapper and two-pass residual — 2026-11-17

**Source conclusion:** a pinned native bridge around `ggml_cuda_mul_mat_q` is plausible. Two-pass activation Q8 is now an explicitly requested experiment, not an accepted numerical profile. Q4_0 weights and FP16 KV stay unchanged. Runtime, tolerance and performance: **NOT_RUN (not tested)**.

### Exact activation representation on gfx1100

`mmq_get_q8_1_ds_layout(Q4_0)` returns **DS4**. `block_q8_1_mmq` is 144 bytes: a 16-byte header containing four `half2` scale/sum pairs, then 128 signed int8 values. There is one half scale per 32 activations, not a float scale. Quantization actually computes:

```text
amax = max(abs(x[0:32]))
d_inv = FP32(127 / amax)
q[i] = int8(roundf(FP32(x[i] * d_inv)))
d = FP32(1 / d_inv)
d_h = FP16(d)
s_h = FP16(FP32(d * sum(int(q))))
```

Use `roundf` (ties away from zero), not `nearbyint`/round-to-even; use the reciprocal sequence above, not independently recomputed `amax/127`. Prefer reading the actual first-pass packed values over duplicating floating-point expressions. The source comment suggesting a pre-quantization sum is stale: the executable quantizer sums the integer q values.

On the **AMD WMMA Q4_0 path**, `mmq-load-tiles.cuh` subtracts 8 from the weight nibbles before the integer MMA. `mmq-vec-dot.cuh` reads only the low half of DS4 (`d_h`); the stored sum is unused there. Thus the first-pass activation representation is exactly `x_hi[i] = FP32(float(d_h) * int(q[i]))`, apart from subsequent dot-product/accumulation rounding. Do not subtract an idealized float-scale reconstruction, and do not generalize this to the DP4A fallback's offset correction.

Packed activation blocks are transposed, not ordinary row-major Q8_1. For this single-sample MoE case, block index is `(k/128)*n_routes + compact_row`, byte payload index is `k%128`, and scale pair index is `(k%128)/32`. `n_routes=4096`; gate/up's scatter map gives compact rows for each original token/selected-expert slot. Down inputs have distinct token/route rows. Preserve the upstream inverse/forward ID mapping.

### Narrow two-pass proposal

1. Run the upstream high quantizer and MMQ, retaining its packed scratch until residual formation completes.
2. Form `r = FP32(x - x_hi)` in the original activation/route layout. Quantize r and multiply the same Q4_0 weights again. Add the two F32 GEMM outputs **before** GELU/product, router weighting or expert reduction. Keep the same selected expert IDs in both passes.
3. The high-level entry owns temporary packed buffers in its pool; it does not return them. A small vendored factoring of `mmq.cu` can expose/reuse the high buffer and worklist. Two unmodified black-box calls plus a reconstruction kernel are simpler initially but repeat routing/quantization, and an out-of-scope pool pointer is not a safe way to recover the first buffer.
4. **Half-scale underflow matters:** when residual block maximum is below approximately `127*2^-25 = 3.785e-6`, its scale can round to zero. Even normal-sized inputs often produce subnormal second-pass scales. A bounded alternative is power-of-two residual amplification, e.g. `r_scaled=256*r`, followed by `out=out_hi+out_scaled/256`; guard overflow and explicitly handle zero blocks. The upstream quantizer has no explicit `amax==0` branch, so do not rely on NaN-to-int conversion semantics in a new residual helper.

Without scale rounding, the ideal two-pass activation error is about `amax/(254^2)`, but half scales, F32 accumulation and cancellation add error. In particular, output error can scale with the weight-row L1 norm. **Neither that estimate nor a two-pass design guarantees the unchanged 1e-3 acceptance gate.** Validate actual projection intermediates and end-to-end reference comparisons; do not loosen tolerance.

### Wrapper obligations and floating alternative

- Use a persistent `ggml_backend_cuda_context` for the correct device; borrow `ctx.streams[device][ctx.curr_stream_no]` deliberately. Its destructor destroys every non-null stream. Detach a borrowed stream before teardown after pending work completes, or keep an upstream-owned stream with event dependencies. A null/default-stream value triggers creation of another stream.
- Initialize complete stack tensor descriptors including op/precision state. Weights are Q4_0 `[K,M,128,1]`, with `nb[0]=18`, `nb[1]=(K/32)*18`, `nb[2]=M*nb[1]`. Gate/up activations are F32 `[K,1,512,1]`; down activations `[K,8,512,1]`; IDs I32 `[8,512,1,1]`; output F32 `[M,8,512,1]`. Set `dst.op=GGML_OP_MUL_MAT_ID`, zero-initialize metadata and use `ggml_prec_set_src(&dst,GGML_PREC_Q8,1)` if explicit precision is desired. Pass no fusion for this candidate.
- A valid non-owning weight buffer descriptor with `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` is needed: `ggml_backend_buffer_get_usage` asserts non-null. Non-COMPUTE avoids automatic padding writes, **not padding reads**. Preserve initialized readable tensor-end guard padding to `MATRIX_ROW_PADDING=512`: upstream allocation adds 144 bytes for K2816 and 180 bytes for K704 Q4_0 tensors; row strides themselves remain unpadded. Avoid freeing native weight storage through upstream ownership.
- Initialize/warm the context and scratch pools before any later graph-capture experiment; measure both-pass overhead. Reuse the GPU expert worklist if factoring the host function.
- **No direct Q4_0/F16 MMF exists in this pin:** `ggml_cuda_mul_mat_f` accepts F32/F16/BF16 weights only and its selector rejects quantized weights. The alternative is `ggml_get_to_fp16_cuda(Q4_0)` plus `mul_mat_f_ids<half2>`; its F32 activations are also rounded to F16 for MMA. This avoids integer activation Q8 but still changes arithmetic and expands scratch. No source evidence establishes it as faster than the direct MMQ candidate.

Additional pinned evidence:
- Quantizer: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/quantize.cu#L457
- DS4 storage and selection: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmq.cuh#L31
- Signed Q4 loader: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmq-load-tiles.cuh#L211
- Actual AMD scale consumption: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/mmq-vec-dot.cuh#L143
- Stream ownership: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/ggml-cuda.cu#L914
- Allocation guard: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/ggml/src/ggml-cuda/ggml-cuda.cu#L1223

### Closing evidence and precision handoff — 2026-11-17

Read-only inspection of `reports/sprint-llama-prefill.jsonl` confirms Main's upstream ROCm/RX 7900 XTX benchmark, commit `054a1ba`, F16 K/V, flash attention enabled, batch 4096 and microbatch 512. Each result contains five samples:

| Upstream prompt length | Mean tok/s | Standard deviation tok/s | Relation to 4,000 tok/s target |
|---|---:|---:|---|
| 512 | 4222.819364 | 46.725757 | Above target for this upstream benchmark |
| 4096 | 3775.470047 | 36.157973 | Below target for this upstream benchmark |

Main reports integrating a native direct-MMQ bridge with existing device weights, activations and IDs, a fixed 256 MB pool, and `ggmlpasses=1/2/3`. The bridge source was not reviewed in this closing step. The selected integration therefore needs **no engine/KV transfer**; the earlier cache bridge is an alternative only. Native bridge numerical acceptance and speed remain **NOT_RUN in this audit**, independent of the upstream results.

For three passes, keep residual coordinates and output scaling consistent. Define `Qhat(z)` using the actual half scale and signed int8 values consumed by AMD WMMA. One unambiguous recursive scheme is:

```text
z0 = x; g0 = 1
Y += MMQ(W, zj) / gj
z(j+1) = 256 * (zj - Qhat(zj))
g(j+1) = 256 * gj
```

The three output divisors are then **1, 256, 65536**. Alternatively, maintain every residual in original-x units, multiply it by 256 before each correction, and divide every correction by 256; do not mix these two conventions. Add linear outputs in F32 before nonlinear operations, with unchanged routing IDs within the decomposition. Match the quantizer's reciprocal sequence, half rounding and `roundf`, and handle zero blocks explicitly. Further passes reduce activation representation error but do not eliminate GEMM accumulation error or establish the unchanged reference atol/rtol gate. Preserve the recorded pass count, residual scaling and numerical profile with each later correctness/performance result.

This closing update performed only CPU file reads and documentation edits. No GPU commands, builds, installations, production changes or report modifications were performed.


## vLLM comparison and native reuse — 2026-11-17

**Decision:** include vLLM as an unexecuted comparison candidate, with source support for the individual components. Do not claim an exact Gemma4 Q4_0 + gfx1100 + ROCm 10.2 pass, or infer faster kernels from continuous batching. Retain Main's active GGML bridge and C2 work while evaluating the two bounded kernel candidates below. No installation, compilation or GPU work was performed for this section.

Source pins captured on 2026-11-17:
- vLLM: `c84273be384d7faaeadfb36caced2f9d5a112f7f`
- vLLM GGUF plugin: `497542d12327a67f806345438238ea702cadd824`
- vLLM recipes: `fa02ae800b4998a7985e3654116b602fb6c139df`
- AITER: `0d894387bbbf43df30bdfcba928f483b94a906e2`
- Triton AOT tooling inspected: `c2774dc0bc9121d15a2ed0b38ab885179ccae3ad` (not asserted identical to the installed Triton).

### Compatibility intersection

| Requirement | Primary-source finding | Exact target status |
|---|---|---|
| Gemma4 26B-A4B | `gemma4.py` constructs 128/top-8 configuration-driven experts, GELU-tanh, custom routing, per-layer attention shapes and distinct K/V normalization. | Architecture source exists; exact local checkpoint execution **not tested**. |
| GGUF loader | Current vLLM removed in-tree GGUF support in favor of `vllm-gguf-plugin`. Official docs call it experimental and under-optimized. | Core vLLM alone is insufficient; plugin is required. |
| Gemma4 GGUF MoE | Plugin `Gemma4GGUFAdapter` maps packed `ffn_gate_up_exps` and `ffn_down_exps`, splits experts and gate/up, and maps router scale. Its test definition names Gemma4 26B-A4B **Q4_K_M**, BF16 activation configuration. | Source coverage is real, but that test definition is not evidence of a passed Q4_0/Radeon/nightly run. The local oracle uses packed gate/up names, matching this adapter's intended layout. Verify metadata and RoPE config: adapter tests explicitly skip `rope_freqs.weight`. |
| Q4_0 expert GEMMs | Plugin has HIP-compatible C++ Q4_0 MoE kernels and Triton `q4_0_moe_kernel`; config accepts FP16/BF16/FP32 activations. | Packed Q4_0 support exists. Source accepts both project MoE dimensions; numerical/runtime gates **not tested**. |
| Radeon gfx1100 | vLLM's official ROCm requirements explicitly list RX 7900 gfx1100/1101. | Public architecture support, not an end-to-end compatibility certificate. |
| Existing ROCm 10.2 environment | vLLM's pinned base image uses ROCm **10.0.0**, Torch **2.13.0+rocm10.0.0**, Triton **3.8**, AITER **v0.1.29**. Documentation warns bundled binaries may not match other ROCm/PyTorch builds. | Local metadata: Torch **2.16.0a0+rocm10.2.0a20261022**, Triton **3.9.0+gitfc8d31a5.rocm10.2.0a20261022**. No `vllm`/GGUF-plugin or AITER distribution metadata found in this isolated site-packages. Required Torch stable tensor/AOTI headers exist, but build/ABI compatibility is **unverified**. No ready vLLM benchmark was established. |

Compatibility sources:
- Model: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/model_executor/models/gemma4.py#L689
- GGUF migration/status: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/docs/features/quantization/gguf.md
- Adapter: https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/weights_adapter/gemma4.py
- Exact upstream test definition: https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/tests/test_multimodal_gguf.py#L79
- Adapter/RoPE test: https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/tests/test_gemma4_adapter.py
- Radeon and wheel constraints: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/docs/getting_started/installation/gpu.rocm.inc.md#L4
- Pinned build stack: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/docker/Dockerfile.rocm_base#L4
- Official Gemma4 AMD recipe targets MI300/MI350 BF16, not this GGUF/Radeon intersection: https://github.com/vllm-project/recipes/blob/fa02ae800b4998a7985e3654116b602fb6c139df/Google/Gemma4.md#L18

### Actual execution paths and bounded imports

**GGUF MoE does not automatically use CK/AITER.** Plugin `quantization/fused_moe.py::_fused_moe_gguf` selects aligned MoE matrix kernels above 64 tokens and vector kernels at smaller batches. `ops.py` prefers the compiled extension (`VLLM_GGUF_USE_CUDA=1`, also its HIP build); unavailable/disabled extension selects Triton. `VLLM_GGUF_USE_CUDA=0` is an explicit comparison profile, not a speed recommendation. Both matrix paths retain checkpoint Q4_0 bytes.

1. **Floating Q4_0 MoE candidate:** `triton/fused_moe/standard_quant/q4_0.py::q4_0_moe_kernel` dequantizes each Q4_0 block inside the tile and calls `tl.dot` with an FP32 accumulator. It does **not** quantize activations to Q8 despite the enclosing `ggml_moe_a8_triton` name. Tile constants are M=8 token rows, N=64 output rows, K=2 Q4 blocks (=64 elements), 2 warps, 2 stages. K2816/K704 and output rows 1408/2816 fit these blocks; per-expert counts are masked and handled through aligned route indices. Output dtype follows input dtype. FP16 inputs imply FP16 arithmetic operands; the FP32 variant's generated ISA, dot precision and speed require verification. This avoids a full expanded F16 expert buffer but is not a demonstrated improvement over Main's GGML bridge.
2. **Exact-shape attention candidate:** vLLM's Gemma4 config chooses `TRITON_ATTN` for heterogeneous D256/D512 when FA4 is unavailable and no backend is explicitly supplied. This backend advertises FP32 queries and F16 KV, sliding windows and head sizes >=32. `triton_unified_attention.py::kernel_unified_attention`, `reduce_segments` and `_gfx1100_split_kv_segments` contain explicit **gfx1100 D256 and D512** configurations. The D512 prefill entry is `(BLOCK_M,TILE_SIZE,warps,stages)=(64,32,8,1)`; its split-KV decode entry is `(32,8,1)` with target grid fill 64. These are source launch choices, not this audit's benchmark results. Native reuse needs per-sequence positions, block tables, strides, causal/window masks and the FP32 partial-softmax reduction; it does not need a full-engine KV handoff.
3. **C++ plugin kernels, lower priority:** `csrc/gguf/moe.cuh::ggml_moe_q4_0_q8_1_cuda`, `mmq.cuh::ggml_mul_mat_q4_0_q8_1_cuda`, `moe_vec.cuh`, and `gguf_kernel.cu` are concrete HIPify/reuse sources. Their Q4 dot path uses DP4A-style operations and stored-sum correction, with ancestry explicitly attributed to llama.cpp b2899. It is not the current llama.cpp RDNA3 WMMA path. Critically, this plugin's quantizer stores `half(sum(original_x))`, and its dot kernel consumes that sum. Main's current half-scale-only residual formula must **not** be transferred to it unchanged. A raw C++ wrapper must replace Torch allocation/stream wrappers and preserve HIP compatibility, route padding, and all numerical semantics.

Kernel sources:
- Dispatch: https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/quantization/fused_moe.py#L34 and https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/ops.py#L38
- Floating Q4_0 MoE: https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/triton/fused_moe/standard_quant/q4_0.py
- Route/tensor contract: https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/triton/fused_moe/utils.py
- Attention selector: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/model_executor/models/config.py#L525
- Attention dtype/shape declarations: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/v1/attention/backends/triton_attn.py#L321
- gfx1100 attention kernels/configs: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/v1/attention/ops/triton_unified_attention.py#L60
- C++ MoE: https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/csrc/gguf/moe.cuh#L131
- Different quantizer/sum semantics: https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/csrc/gguf/gguf_kernel.cu#L31 and https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/csrc/gguf/vecdotq.cuh#L46

**CK/AITER boundary:** vLLM's `is_rdna_aiter_enabled` explicitly describes RDNA support as Triton-only, with no CK build. The pinned base image prebuilds AITER for gfx942/gfx950. RDNA AITER unified attention is a source candidate, but its vLLM backend lists only FP16/BF16 query dtypes, so it is not the unchanged FP32 activation profile. Default ROCM_ATTN lists heads only through 256; its native HIP paged-attention kernels cover D64/D128. Do not select those as native D512 replacements. AITER's separate gfx1100 Triton configs exist; this is stronger than assuming all AITER is MI-only, but does not supply an exact Q4_0 CK MoE API.

- RDNA boundary: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/_aiter_ops.py#L2382
- AITER backend: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/v1/attention/backends/rocm_aiter_unified_attn.py#L68
- Native ROCM_ATTN head sizes: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/v1/attention/backends/rocm_attn.py#L175
- AITER Triton entry: https://github.com/ROCm/aiter/blob/0d894387bbbf43df30bdfcba928f483b94a906e2/aiter/ops/triton/attention/unified_attention.py
- AITER gfx1100 config: https://github.com/ROCm/aiter/blob/0d894387bbbf43df30bdfcba928f483b94a906e2/aiter/ops/triton/configs/gfx1100/triton/attention/unified_attention/DEFAULT.json

**C++/Rust delivery route:** Triton AOT `tools/compile.py` accepts `--target hip:gfx1100:32`, explicit signature/grid and constexpr choices. Its AMD templates generate `load_*`, `unload_*` and a `hipError_t kernel(hipStream_t, ...)` entry using `hipModuleLoadData`/`hipModuleLaunchKernel`. A C ABI wrapper can serve C++ or Rust FFI without a Python engine in production. Extract the minimal kernel/helper module first: importing full vLLM may initialize devices, and AOT rejects kernels requiring global/profile scratch. AOT compilation, LDS/register fit, runtime linkage and correctness remain **NOT_RUN**; this is not an already built primitive.

- AOT tool: https://github.com/triton-lang/triton/blob/c2774dc0bc9121d15a2ed0b38ab885179ccae3ad/python/triton/tools/compile.py
- HIP C template: https://github.com/triton-lang/triton/blob/c2774dc0bc9121d15a2ed0b38ab885179ccae3ad/third_party/amd/tools/hip/compile.c
- HIP header: https://github.com/triton-lang/triton/blob/c2774dc0bc9121d15a2ed0b38ab885179ccae3ad/third_party/amd/tools/hip/compile.h

License provenance: vLLM/plugin code is Apache-2.0; the plugin's legacy GGML-derived code also records its llama.cpp origin. Preserve applicable license/attribution and modification notices; do not label the entire import MIT. Triton's inspected HIP AOT template is MIT. Plugin license: https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/LICENSE

### C1/C2 acceptance and scheduling comparison

Latest acceptance workload is **P10,000/G10,000 per request**, for C1 and C2. Retain prefill >=4,000 tok/s, C1 decode >=200 tok/s, and the new **C2 aggregate decode >=350 tok/s** target. The P512/P4096 upstream results above do not satisfy this long-run acceptance requirement. No vLLM or native bridge long-run pass is asserted here.

vLLM V1 provides a unified token-budget scheduler, chunked prefill enabled where possible, decode-priority policy, paged KV allocation and continuous admission. These can improve request overlap and latency but cannot establish faster Q4_0 kernels. llama.cpp server also exposes `--parallel` slots and continuous batching **enabled by default**. Compare both under C2 before attributing a weakness to architecture. For the native engine, a useful bounded implementation target is one real two-token decode batch with both sequences' dense projections, combined routed work and separate attention state, followed by a fixed C2 graph where valid. Two serial C1 calls behind a scheduler do not obtain batched weight reuse automatically. At 350 aggregate tok/s, a steady C2 iteration producing two tokens has a total budget of approximately **5.714 ms**; this is arithmetic, not a measured result.

For later authorized comparisons, hold checkpoint bytes, tokenizer/token IDs, P/G lengths, FP16 KV, windows/RoPE, termination policy and device/toolchain constant; report any activation profile difference explicitly. Measure C2 aggregate generated tokens over one common wall-clock decode interval, plus each request's rate, TTFT, ITL distribution and completion. Distinguish simultaneous long prompts from a separately labelled arriving-prefill/decode-overlap test. Keep prefix-cache state comparable and report failures/early termination as incomplete workloads. Use the unchanged numerical gate and five same-build trials when required by the project contract; neither scheduler features nor AOT source availability are acceptance passes.

- vLLM scheduler: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/v1/core/sched/scheduler.py#L691
- Chunked-prefill policy: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/docs/configuration/optimization.md#L87
- llama.cpp continuous batching: https://github.com/ggml-org/llama.cpp/blob/054a1babf3f57074b0f63f415fc34bdf13435a64/tools/server/README.md#L178

Only this audit document was edited. Existing reports and production sources were not modified. Exact-target vLLM execution, native kernel imports and P10,000/G10,000 C1/C2 acceptance: **NOT_RUN (not tested) by this research audit**.

## Closed AOT attention experiment and reproduction (2026-11-17)

**Decision: no production adoption.** All seven saved `reports/vllm-aot-attention*.txt` reports have zero numerical failures at positions 12,003 and 19,007, but every candidate is slower than its paired native attention measurement. These are independent C2 attention primitive experiments, **not a vLLM full-engine benchmark**, prefill result, or P10,000/G10,000 acceptance pass. Earlier AOT `NOT_RUN` statements above describe the earlier research stage; the saved primitive reports now provide the following evidence. No new GPU work was performed for this reproduction artifact.

Five-trial median milliseconds; each cell is native / candidate. Accuracy maxima span the two tested positions; they are observed errors, not general error bounds.

| Saved variant / report suffix | Position 12,003 | Position 19,007 | Largest max-absolute error |
| --- | ---: | ---: | ---: |
| f32-t32-w8 | 0.302919 / 1.67415 | 0.491297 / 2.45161 | 1.51694e-5 |
| f32-t16-w4 | 0.300664 / 2.24316 | 0.493442 / 3.48728 | 1.51694e-5 |
| bf16x6-t32-w8 | 0.302559 / 17.1196 | 0.506714 / 27.0107 | 6.04987e-6 |
| f16x2-t32-w8 | 0.304359 / 1.15547 | 0.486807 / 1.72519 | 1.2666e-5 |
| f16x2-k64 | 0.349617 / 0.451815 | 0.488035 / 0.690338 | 1.63466e-5 |
| f16x2-k64-s32 | 0.356407 / 0.413141 | 0.494214 / 0.643106 | 1.6436e-5 |
| f16x2-k64-s64 | 0.302850 / 0.382506 | 0.496744 / 0.540574 | 1.64062e-5 |

### Rebuild without temporary files or GPU execution

`tools/build_vllm_aot.py` verifies the pinned originals against `third_party/vllm/provenance.json`, extracts exactly 17 upstream JIT functions with AST, and generates an isolated module without importing full vLLM or Torch. The generic compensated helper and K64 main are embedded in the builder; `/tmp/g4-compile-vllm-aot.py`, `/tmp/g4-aot-kchunk.txt`, and old build directories are provenance references only, not rebuild dependencies. The unused duplicate `kernel_unified_attention_original` from the temporary K64 module is omitted. The original upstream reducer is retained unchanged.

```bash
source /opt/gemma4-rocm10.2/env.sh
/opt/gemma4-rocm10.2/.venv/bin/python tools/build_vllm_aot.py   --precision f16x2_k64 --tile 32 --warps 8 --splits 64   --output-dir /tmp/g4-aot-reproduce-k64-s64
```

Use an empty output directory. Choices: `--precision ieee|bf16x6|f16x2|f16x2_k64`, `--tile 16|32`, `--warps 4|8|16`, `--splits 16|32|64`. `--emit-only` emits the source and provenance without importing Triton. The choice grid is a reproduction interface, **not a claim that every combination was compiled, accuracy-tested, or benchmarked**.

Outputs include `kernels.py`, Apache `LICENSE`, source `provenance.json`, both kernels' `.hsaco`, `.amdgcn`, and `.json` metadata, `launch_config.txt`, `precision.txt`, and `build_manifest.json`. Metadata records ordered runtime pointer arguments, complete signature/constexpr values, explicit compiler options, compiler/package versions, relevant environment overrides, target and SHA-256 hashes. The manifest marks GPU execution `NOT_RUN` and production adoption false. Launch-file rows encode kernel name, threads/block, LDS bytes, and three grid dimensions. The main grid remains `(3, 2, splits)` and reducer `(2, 16, 1)`; padded main work returns early. Reducer always uses four warps. `precision.txt` uses the existing runner label `f16x2_compensated` for both compensated choices; the manifest records the exact variant.

Fixed contract: two sequences with one query token each, QH16/KVH2/D512, FP32 Q/output and FP16 KV, page size 16, cache element strides `(16384,1024,512,1)`, query/output strides `(8192,512)`, block-table row stride 2048, query starts `[0,1,2]`, score scale 1, causal full attention, no KV quantization or optional bias/window features. Supply valid page-table entries even for padded tile lookups. Segment output scratch is `2*16*splits*512` FP32 elements; maxima and sums each use `2*16*splits` FP32 elements. This is a fixed decode specialization, not a general model attention API.

`ieee` and `bf16x6` explicitly set FP32 dot precision. `f16x2` preserves loaded FP16 KV, splits FP32 Q/P as `high=half(x)`, `low=half((x-float(high))*256)`, and combines two FP32 dot results with residual scale 1/256. K64 additionally consumes Q/K in 64-element chunks while preserving the upstream segment reduction. Compensated modes and BF16x6 change transient arithmetic, not stored weights/KV; neither promises IEEE-equivalent results for arbitrary values, overflows, subnormals or NaNs. Existing accuracy passes do not relax the acceptance tolerance. Compiler options reproduce the temporary script: one stage and FP fusion enabled; denormal flushing is explicitly disabled. Environment overrides are recorded for diagnosis.

Verification for this artifact: the four generated active JIT function sets match the saved experiment ASTs (excluding only the unused K64 duplicate); **one CPU-only compile passed** for `ieee`, tile16/warps4/splits16, including both main and reducer and saved code objects. Other combinations were **not tested by this builder validation**; GPU execution and model acceptance were **NOT_RUN**. No engine or CMake changes.

Pinned Apache-2.0 sources and authors are preserved in generated modules and the provenance manifest:

- Unified attention: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/v1/attention/ops/triton_unified_attention.py
- Helpers: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/vllm/v1/attention/ops/triton_attention_helpers.py
- License: https://github.com/vllm-project/vllm/blob/c84273be384d7faaeadfb36caced2f9d5a112f7f/LICENSE
- Reference compiler: ROCm Triton `3.9.0+gitfc8d31a5.rocm10.2.0a20261022`, https://github.com/ROCm/triton/tree/fc8d31a5439ec9842557a284dc7ca61aee69246b
