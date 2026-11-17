# Cache-boundary numerical diagnosis

The original elementwise threshold remains `abs(native-reference) <= 0.001 + 0.001*abs(reference)`.

Three controlled observations isolate the short-prefix failure:

1. The native FP32 KV diagnostic agrees with the independent FP32 KV reference on all 66 layer/hidden/logit comparisons for tokens `[2,100]`. Raw-logit maximum absolute errors are 0.00007081 and 0.00023627. This is a short diagnostic pass, not a long-context or translation-quality pass.
2. Independent FP16 KV execution still fails that threshold. Its first layer has only a few differently rounded FP16 entries despite small FP32 differences. Differences grow across the second token; `cache-rounding-diagnosis.json` records per-layer pre-rounding error and exact half-bit mismatches.
3. When the independent reference is explicitly injected with the native pre-cache K/V values, then applies the same FP16 storage conversion, all compared layer/hidden/logit tensors pass. Raw-logit maximum absolute errors become 0.00007725 and 0.00009012. This is a diagnostic intervention, not an independent reference pass. The script records `independent_reference=false` and keeps its numerical gate `NOT_RUN`.

The evidence localizes the observed discrepancy to differing K/V values entering the FP16 storage boundary and their downstream propagation. It does not prove every native operator correct on all inputs or exclude other long-context errors. The cause of the small initial FP32 differences includes reduction and elementary-function ordering; exact attribution among them has not been established.

FP32 KV is an explicitly named diagnostic only. Its larger memory budget is accounted for; it is not substituted for the four-session capacity target. The default FP16 numerical gate remains FAIL, and no tolerance was relaxed.

Evidence: `reference-fp32-diagnostic/reference_report.json`, `reference-fp16-intermediates/reference_report.json`, `reference-injected-native-kv/reference_report.json`, `cache-rounding-diagnosis.json`.

After correcting expert output-scale ordering, the independent FP32 two-token comparison still passes all 66 checks (wave32 backend; second-token raw-logit max absolute error 0.000258386). The FP16 comparison still fails 20 of 66 checks (reference backend; second-token raw-logit max absolute error 0.0145507). The scale correction is retained for reference operation order, not presented as a solution to the cache-boundary discrepancy. See `reference-expert-order-f16/` and `reference-expert-order-f32/`.
