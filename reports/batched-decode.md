# Native batched decode validation

The same model implementation now executes shared dense projections and MoE work across up to four independent sessions, with one successor readback per decode batch. No token drafting is used. Causal attention remains session-specific.

Correctness: C1/C2/C4 with FP16 and FP32 KV match the existing serial implementation in the tested logits and successor IDs. C4 wave32 results are also bitwise equal, including mixed prefix lengths and reversed session ordering. Invalid inputs reject the whole batch before progress; execution failures invalidate participating sessions until reset. These are serial-equivalence tests, not substitutes for independent model-reference gates.

| Concurrency | Aggregate decode median tok/s | Host completion p95 ms |
| ---: | ---: | ---: |
| 1 | 71.95 | 14.15 |
| 2 | 99.57 | 20.61 |
| 4 | 124.64 | 33.00 |

Same-build C4 unbatched baseline: 68.98 tok/s and 102.36 ms p95; batched: 124.64 tok/s and 33.00 ms p95. The aggregate throughput ratio is 1.807.

Workload is P=32, 16 timed autoregressive steps plus an excluded prime, context128, five trials after warmup, explicit EOS suppression and no prefix sharing. These diagnostic numbers do not meet or redefine the requested 250/350 targets.

Sources: `bench-batched-v2-summary.json`, `bench-unbatched-v2-summary.json`, `model-batch-f16-wave32.txt`, `model-batch-f32-wave32.txt`, and `profiles/batched-v2/`. Default FP16 independent numerical correctness remains unresolved; FP32 two-token diagnostic correctness passes separately.
