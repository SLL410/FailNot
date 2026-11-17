# hipgemma — frozen Gemma4 ROCm baseline

Project-owned C++20/HIP inference for the local Gemma4 26B A4B GGUF. The engine parses GGUF through a read-only mapping, keeps packed Q4_0/F32 weights on the GPU, runs native model/attention/MoE kernels, and owns greedy generation. Its tokenizer and scheduler are native C++.

Frozen on 2026-11-17 at the user's requested decode ~222 / prefill ~3.4k baseline. The measurements are from separate workloads:

| Frozen profile | Workload | Five-trial median | Numerical status |
| --- | --- | ---: | --- |
| Native paired decode | C2, P10,000/G10,000 per session | 223.32 aggregate tokens/s; minimum 222.78 | Independent FP16 gate remains FAIL |
| Single-pass GGML prefill | C1, P512/G128 | 3448.84 input tokens/s | Fixed numerical comparison FAIL |

`frozen-baseline.json` pins the settings, source hashes and original evidence. The prefill result is not a P10k result, and combining the two rates is not a measured end-to-end result. Later isolated kernel experiments are excluded from the default build and model dispatch.

Build the pinned optional prefill operators, then reproduce either historical profile or run the combined C2 profile:

```bash
./tools/setup_ggml_prefill.sh
./tools/frozen_bench.sh decode /absolute/path/to/model.gguf
./tools/frozen_bench.sh prefill /absolute/path/to/model.gguf
./tools/frozen_bench.sh combined /absolute/path/to/model.gguf
```

The combined profile selects single-pass GGML prefill and native paired decode at P10k/G10k; its full-length performance is unmeasured. The checkpoint and SDK are external dependencies and are not distributed in this repository. Raw profiler traces and tensor dumps remain local; selected results and summaries are included.

**Status: prototype; the complete delivery contract has not passed.** Four 200k FP16-KV sessions exceed this device's VRAM. The independent FP16 numerical comparison fails on the second token; an explicit FP32-KV two-token diagnostic passes. Speed acceptance now requires P10,000/G10,000: 200 tokens/s for C1 decode, 350 aggregate tokens/s for C2 decode and 4000 tokens/s prefill. Translation-quality criteria remain open. See `reports/status.json`, `ENGINE_SPEC.md`, and `BENCHMARK_SPEC.md`.

## Build and test

The tested environment is the isolated ROCm `10.2.0a20261022` installation at `/opt/gemma4-rocm10.2`, targeting the RX 7900 XTX (`gfx1100`). `environment_lock.json` records the actual environment. The launcher selects the discrete GPU by UUID and excludes the integrated GPU.

```bash
./tools/build.sh
/opt/gemma4-rocm10.2/run-7900xtx ctest --test-dir build --output-on-failure
/opt/gemma4-rocm10.2/run-7900xtx build/model_contract_test \
  gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf --gpu
```

CPU-only tooling can be built with `cmake -S . -B build-cpu -DG4_ENABLE_HIP=OFF`. Sanitizers are available with `-DG4_SANITIZE=ON`. To include actual-checkpoint CPU tests, pass `-DG4_MODEL=/absolute/path/to/model.gguf`.

## Inspect and run

```bash
build/g4_inspect gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --device-bytes 25753026560
```

Inspection exits 2 when its explicit device-memory estimate does not fit; the JSON remains usable. `g4_infer --inspect` reports the runtime arena plan. The default engine configuration remains four 200k sessions and rejects admission on this GPU.

Use a named, explicitly smaller diagnostic to exercise generation:

```bash
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --sessions 1 --context 512 --diagnostic translation-smoke \
  --text 'Translate into Korean. Return only the translation: The meeting starts at nine tomorrow morning.' \
  --chat --max-output 64 --backend reference
```

`--tokens 2,100` accepts token IDs. Text input keeps literal user spellings separate from template special tokens. Chat support is the verified single-user no-thinking subset of the embedded template. Image/audio/video input, drafting, unsupported options and incompatible tensor layouts are rejected. The current CLI has no network service or general system/tool template renderer.

`--backend packed4 --decode-graph --fast-attention --local-attention-splits 32` selects the current optimized decode path with graph replay and fused operators. C1 achieved a five-trial median of 204.96 tokens/s at P512/G512; that short result is not the P10,000/G10,000 acceptance result. `--backend wave32` retains an earlier experimental Q4 candidate. It remains separate from the default because the overall numerical gate is unresolved. No automatic fallback to a different engine occurs.

`--kv-format f32` enables a higher-precision cache only in a named diagnostic. `--prefill-backend rocblas --prefill-chunk 128` enables experimental layerwise chunk prefill using native rocBLAS, exact Q4-to-FP32 weight tiles and FP32 SGEMM. The original local attention window is preserved; local cache storage includes enough extra slots to retain keys needed by early queries in a chunk. No automatic low-precision conversion or fallback is used.

`--prefill-backend wmma --prefill-chunk 512` selects the native hipBLASLt/WMMA prefill path, preserving the exact checkpoint weights with explicitly compensated activation components. `./tools/setup_ggml_prefill.sh` builds a pinned optional ggml HIP operator adapter. Select it with `--prefill-backend ggml --prefill-passes 3`. Single/two-pass ggml modes fail the fixed numerical comparison; three passes pass only the short FP32-KV diagnostic. See `THIRD_PARTY.md` for the revision and license.

Current long-workload reproduction, substituting concurrency 1 or 2:

```bash
flock /tmp/g4-gpu-sprint.lock /opt/gemma4-rocm10.2/run-7900xtx build/g4_engine_bench \
  --model gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --concurrency 2 --context 32768 --diagnostic p10k-g10k \
  --prompt-tokens 10000 --generated-tokens 10000 --prefill-chunk 10000 \
  --backend packed4 --prefill-backend wmma --native-prefill-chunk 512 \
  --ignore-eos --decode-graph --fast-attention --local-attention-splits 32 \
  --execution batched_decode --output reports/p10k-g10k-c2.jsonl
```

## Evidence reproduction

```bash
python3 tools/capture_manifest.py --model gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf
python3 tools/run_diagnostics.py --model gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf
```

Diagnostics serialize GPU measurements, use five trials after warmup, and record both kernel choices at C=1/2/4. Defaults are P=32, 16 timed autoregressive steps plus one excluded prime, context 128, independent session state and explicit EOS suppression. They do not satisfy the proposed long-document profiles. Pass `--execution batched_decode --backends wave32 --report-name bench-batched` to use actual shared batched projections/MoE and one token readback per batch. The default unbatched mode remains available for controlled comparisons. Scheduler pages remain metadata separate from the actual device cache.

Use `--prefill-backend rocblas --prompt-tokens 128 --context 256 --report-name bench-rocblas` to measure the explicit rocBLAS prefill candidate. This is an experiment, not a quality acceptance claim. Raw modes, precision, actual input/output counts and hashes are recorded.

For numerical verification:

```bash
/opt/gemma4-rocm10.2/run-7900xtx build/g4_infer \
  --model gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --sessions 1 --context 64 --diagnostic numerical-reference \
  --tokens 2,100 --dump-dir reports/quality/native-current
/opt/gemma4-rocm10.2/run-7900xtx python3 tools/reference_check.py \
  --checkpoint gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf \
  --tokens 2,100 --kv-dtype float16 \
  --output reports/quality/reference-current --native reports/quality/native-current \
  --atol 0.001 --rtol 0.001 --topk 10
```

The verification script reconstructs checkpoint values and independent equations using PyTorch tensor operations. It does not call a complete model runtime. Python/PyTorch are offline verification dependencies only. Failure is reported with a nonzero exit status, raw errors, hashes and routing diagnostics; do not increase thresholds after seeing the outcome.

## Remaining work

Resolve the device-memory/precision contract, pass the default numerical gate, then complete translation-quality evaluation, high-throughput prefill tuning, paged-device KV integration, mixed-load service cancellation/streaming and actual long-context tests. Batched decode and native rocBLAS prefill now have explicit implementations and diagnostic tests; their remaining gates are recorded separately. Kernel unit tests, short generation and reserved logical capacity do not replace those gates. All targets remain unchanged.
