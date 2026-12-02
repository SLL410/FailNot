# Third-Party Provenance: ggml

- Upstream project: ggml / llama.cpp (`https://github.com/ggml-org/llama.cpp`)
- Component: `ggml` HIP/CUDA operator references (`ggml/src/ggml-cuda/mmq.cu`, `ggml/src/ggml-cuda/common.cuh`)
- License: MIT License (see `third_party/ggml/LICENSE`, Copyright (c) 2023-2026 The ggml authors)
- Pinned upstream revision: `054a1babf3f57074b0f63f415fc34bdf13435a64`
- Usage:
  - `src/ggml_prefill.hip` adapts the `Q4_0` MMQ prefill accumulation structure from `ggml-cuda/mmq.cu` (built only when `G4_GGML_SOURCE_DIR` and `G4_GGML_BUILD_DIR` point to the pinned revision enforced in `CMakeLists.txt`).
  - `src/q4_i8x3.hip` follows the RDNA3 packed-dot intrinsic pattern from `ggml-cuda/common.cuh` (optional experiment target `G4_BUILD_EXPERIMENTS`).
  - `tools/package_linux_portable.sh` bundles `third_party/ggml/LICENSE` in portable releases alongside `README.md` attribution.
