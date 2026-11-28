# Native dependency and reference provenance

The model/decode runtime is project-owned C++20/HIP. An optional prefill adapter directly links pinned ggml HIP operators; it does not invoke libllama or delegate scheduling/generation. The user explicitly authorized existing-engine reuse for prefill. Python/PyTorch are offline numerical verification tools.

| Component | Use | Pin/evidence | License |
| --- | --- | --- | --- |
| AMD HIP | Allocation, dispatch, synchronization, native kernels | ROCm distribution 10.2.0a20261022; HIP 7.17.26422, binary/runtime details in environment_lock.json | Installed SDK license |
| AMD rocBLAS | Explicit experimental chunk prefill FP32 SGEMM | 5.8.0.d8756483; exact shared-library hash and header in environment_lock.json | MIT |
| AMD hipBLASLt | Explicit WMMA prefill path, per-shape native algorithm selection, FP16 input components with FP32 accumulation/output | Installed ROCm 10.2 SDK; library hash and version in environment_lock.json | MIT |
| ggml HIP | Optional C++/HIP MMQ dense and routed-expert prefill operators | llama.cpp `054a1babf3f57074b0f63f415fc34bdf13435a64`; `tools/setup_ggml_prefill.sh` | MIT, retained in `third_party/ggml/LICENSE` |
| C++ standard library | Loader, tokenizer, scheduler, host control | Compiler/build in environment_lock.json and reports/build-provenance.json | Toolchain distribution licenses |

The native rocBLAS adapter calls the installed library; it does not vendor its source. It explicitly reserves a bounded workspace and uses default FP32 math with atomics disabled. Unsupported shapes and library failures return errors.

The following earlier architecture/format references were inspected independently of the optional operator dependency above:

- [Google Gemma](https://github.com/google-deepmind/gemma/tree/9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3), Apache-2.0: model equations, MoE scale ordering and routing.
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/9214bdb554544c35e4a9e2c2e8b75d8cfee330ab), MIT: GGUF tensor mappings and Q4_0 byte layout. No runtime/model forward is linked.
- Independent tokenizer fixtures and their pinned source hashes are documented in `src/tokenizer.cpp` and `tests/tokenizer_test.cpp`.

Project HIP kernels are original implementations of those equations and formats. Internal adaptations are noted in source comments. Model checkpoint licensing is separate from the runtime dependencies and is recorded from the checkpoint metadata in model_manifest.json.

The ggml adapter uses original Q4_0 weights and native-owned FP32 activations/KV layout. Upstream MMQ internally converts activations to Q8. `--prefill-passes 1` is that single pass; passes 2/3 add explicitly scaled residual corrections. Single and two-pass modes fail the fixed short numerical comparison and are experimental. Three passes pass the two-token FP32-KV comparison only; this is not a long-context or default FP16 quality pass. Private ggml context ABI requires the exact source revision and matching `GGML_HIP_GRAPHS` build.

The isolated vLLM attention experiment vendors `triton_unified_attention.py` and its helper from vLLM revision `c84273be384d7faaeadfb36caced2f9d5a112f7f`. Apache-2.0 licensing, original notices and exact source hashes are preserved under `third_party/vllm/`. `tools/build_vllm_aot.py` produces explicitly labeled AOT adaptations for the standalone C++/HIP benchmark. These kernels are not selected by the frozen model runtime, and no full vLLM engine is linked.

The local D256 prefill PV kernel specializes the MIT-licensed FP32 AMD SGEMM assembly from [seb-v/fp32_sgemm_amd](https://github.com/seb-v/fp32_sgemm_amd/tree/abf7530c379b5d37a5976dafd72e3197de74739e) at revision `abf7530c379b5d37a5976dafd72e3197de74739e`. The source and license are in `src/blas_local_pv/`.
