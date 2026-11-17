# Benchmark protocol

## Current targets and workload scope

The user's 2026-11-17 sprint instruction sets single-user decode to 200 tokens/s and prefill to 4000 tokens/s, with decode first. These replace the draft's 250/3500 sprint numbers. The two-hour limit starts at goal elapsed 7095 seconds and ends at 14295 seconds. The numeric targets do not establish a context-independent speed guarantee. `reports/performance-sprint.json` preserves this deadline and all historical diagnostics. The latest explicit user instruction requires P10,000/G10,000 for speed acceptance, including C=2 decode at 350 aggregate tokens/s. Earlier P512 and P4096 results do not satisfy that workload.

| Target | Requested number | Provisional interpretation | Confirmation |
| --- | ---: | --- | --- |
| C=1 decode | 200 | Single-user actual autoregressive tokens/s | Numeric target confirmed; report each context separately |
| C=2 decode | 350 | Aggregate generated tokens/s | Confirmed; P10,000/G10,000 per session |
| C=4 decode | 350 | Aggregate generated tokens/s | Pending |
| Prefill | 4000 | Newly computed non-padding input tokens/s | Numeric target confirmed; context scope remains explicit |
| Context/session | 200k | 200,000 input+output tokens | Pending decimal/base and accounting |
| Speed context | P10,000/G10,000 | Independent prompt and generated tokens per session; configured capacity 32,768 | Explicit user instruction |
| KV precision/quality | Unspecified | FP16 diagnostic only | Pending |
| Translation corpus/language pairs | Unspecified | Smoke checks only | Pending |
| p95 ITL and quality loss budget | Unspecified | Report, never invent thresholds | Pending |

No overall performance/quality acceptance follows from a short-workload speed result. Targets are changed only by the user's explicit instruction.

## Workload matrix

Current speed acceptance uses exactly 10,000 prompt tokens and 10,000 timed autoregressive decode steps per session, C=1 and C=2, fresh state, one complete warmup and five trials. The excluded prefill successor is separately disclosed. Historical extension candidates are prompt lengths 512, 4096, 32768, 131072 and 199488 with 512 outputs at concurrency 1, 2 and 4. The last row stays within 200,000 total tokens. Each session has independent input/state. Sharing, synthetic padding, skipped prefix tokens, warmup and dummy outputs do not contribute to throughput. Fixed-length EOS suppression must be explicit and separate from normal-EOS translation trials.

Named short diagnostics may be used during implementation; every such record must contain the actual lengths and the fact that it is not an acceptance profile. Teacher-forced numerical checks and synthetic kernel benchmarks have separate record kinds and cannot satisfy autoregressive decode goals.

## Timing

- Prefill measures only newly computed non-padding input tokens. Report included kernel/selection/synchronization work; no cache-hit numerator.
- The common engine decode interval begins after every session's prefill and prime token. Count only additional actual target-model next-token computations completed in that interval. Exclude the prime token from the numerator; disclose any EOS handling.
- Per-session throughput uses each session's completed count and its own defined interval. Report TPOT and token completion intervals p50/p95/p99. Host completion time is not GPU-event time or network token arrival time.
- TTFT includes queue/tokenization/prefill/selection only when measured from request acceptance. The native benchmark's prefill-to-prime time is an engine diagnostic, not a service TTFT claim.
- HIP events bracket repeated microbenchmark work without a synchronization per kernel. Model generation currently returns an actual selected token at each step; this existing completion boundary is included, not added solely for measurement.
- Do not infer VRAM peak from one `hipMemGetInfo` sample. Report planned allocation, sampled usage and profiler-measured peak separately.

## Reproduction and statistics

Use one executable/source digest, checkpoint SHA, environment hash, backend, precision, tokenizer/template, seed and cache policy for a comparison. Record cold load, compile, warmup and capture separately. Warm up before five independent trials with fresh session state. Report raw samples, median, minimum, standard deviation, failures and actual counts. Never select only the fastest repetition or multiply isolated kernel improvements into an engine claim.

Synthetic `g4_kernel_bench` results use deterministic Q4 blocks and HIP events. Its direct versus graph modes isolate a fixed kernel workload. They do not demonstrate whole-model graph replay. `g4_engine_bench` records its scheduling mode explicitly; round-robin unbatched execution is not claimed as optimized continuous GPU batching.

## Required gates

Separate statuses: model mapping, numerical correctness, tokenizer/template, translation quality, actual four-session 800k capacity, context-specific speed, cancellation/isolation/service stability, and production dependency/profile audit. Each is `PASS`, `FAIL`, `NOT_RUN`, or `PENDING_INPUT` with a concrete evidence path. All required gates must pass before delivery is complete.
