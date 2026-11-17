# FP16 cache mismatch audit

**Scope:** CPU-side review of existing diagnostics and current native/reference sources only. No GPU, implementation, or benchmark work was performed. The gate remains `atol=rtol=0.001`.

## Finding

The evidence points to ordinary cross-implementation FP32 rounding being amplified by the FP16 KV boundary and later recurrent computation, rather than a structural model-semantic error. The FP32 two-token control passes; FP16 fails. This is still a real failure at the declared tolerance, not grounds to relax the gate.

The earliest exact cache divergence is `token_0/key_layer_0`: the pre-cast FP32 maximum absolute difference is `7.15e-7`, yet 8/2,048 values round to different FP16 bit patterns (maximum 1 ULP). `token_0/value_layer_0` differs in 5/2,048 half values (also max 1 ULP). Thus the discontinuity is at conversion of already slightly different projection/norm/RoPE results, not evidence that one side uses a different cache dtype or format. The diagnostic finds 56,403 differing half elements across 120 K/V tensors, with later-layer ULP counts affected by values near zero.

For numerical-gate order, the first failing ordinary layer output in `reference-expert-order-f16/reference_report.json` is `token_1/layer_13.f32`: 4 elements fail, max absolute difference `0.0049744`. The more detailed pre-cache/attention comparison in `cache-rounding-diagnosis.json` finds the first threshold-crossing intermediate earlier at `token_1/attention_layer_9.f32`: 2 elements fail, max absolute difference `0.0042496`. These are different checkpoints in the dump pipeline; neither is the first raw FP32 K/V mismatch. The final second-token raw-logit error is `0.0145507` (100,788 elements fail).

The strongest causal evidence is the existing explicitly non-independent intervention: feeding native pre-cache K/V into the reference, then applying the same FP16 storage boundary, makes all 66 compared layer/hidden/logit checks pass; second-token raw-logit max absolute error is `0.00009012`. This isolates the current discrepancy to pre-cache K/V numerical differences and their downstream effect. Router IDs match in the failing FP16 report, so an expert-selection semantic change is not implicated. The report does not prove general correctness beyond this two-token case.

## Source comparison and recommendation

The oracle in `tools/reference_check.py` uses PyTorch `F.linear` with TF32 disabled and highest FP32 matmul precision; its RMS reduction is `x.square().mean()` followed by `rsqrt`, and RoPE uses PyTorch `pow/cos/sin`. It explicitly converts K/V to FP16 after K RoPE and V normalization. Native `src/kernels.hip` computes Q4 GEMV with its own per-thread accumulation and tree/wave reduction (`mv_wave32`/`mv`), uses its HIP RMS reduction, computes RoPE with `pow/sin/cos`, and stores with `Storage(k[i])` in `copykv`. The cache conversion itself is not shown to be wrong: the raw values differ before that cast, and the CPU diagnostic applies the same NumPy FP16 conversion to both arrays.

**Recommendation:** do not change cache layout, force a different half-rounding mode, or loosen tolerance. A narrowly scoped candidate is to make the native Q/K/V projection accumulation and its immediate normalization/RoPE path reproduce the oracle's FP32 results closely enough that values near half-way boundaries land on the same FP16 values. Start with layer-0 K/V and compare pre-cast values plus exact half bits; use the same check at token 1 before trying deeper layers. The likely native touch points are the Q4 GEMV accumulation in `src/kernels.hip` and the current Q/K/V projection call path in `src/model.cpp`. The exact operator responsible among projection, RMS reduction, and RoPE has **not** been isolated, and no particular arithmetic rewrite is yet demonstrated to fix it. Treat the candidate as an experiment requiring the unchanged 66-check gate; retain it only if it passes without changing model semantics.

Do not “fix” this by casting Q/K/V earlier, storing FP32 KV, matching native KV in the oracle, or biasing values across FP16 midpoints. The existing injected-KV report is causal diagnosis only, not an independent accuracy pass.

## Evidence provenance

- `reports/quality/cache-diagnosis.md` records the original controlled observations and cautions.
- `reports/quality/cache-rounding-diagnosis.json` records the 240 intermediate checks and FP16 bit comparisons.
- Latest order-corrected reports: `reports/quality/reference-expert-order-f16/reference_report.json` (FAIL, 20/66) and `reports/quality/reference-expert-order-f32/reference_report.json` (PASS).
- `reports/quality/reference-injected-native-kv/reference_report.json` is explicitly `independent_reference=false`; its pass is only the KV intervention described above.
- The checker records Google source revision `9e1f74131ba9d45e5fe6ae7bb3941d9f2abb39c3` and ggml revision `9214bdb554544c35e4a9e2c2e8b75d8cfee330ab`; runtime metadata reports PyTorch `2.16.0a0+rocm10.2.0a20261022` and HIP `7.17.26422`.

Further GPU validation: **NOT_RUN**.
