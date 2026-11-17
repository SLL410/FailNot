# Native Gemma4 engine contract

Read `/home/user/.codex/RTK.md` before shell work. Use CodeGraph on this repository before code discovery; initialize or sync its index when necessary. Keep comments and documentation in English, progress updates in English, and final chat reports in Korean.

This project owns GGUF loading and weight mapping, the model forward plan, prefill/decode, scheduling, KV/state lifetime, token selection and termination. Native HIP and independently validated low-level libraries are permitted. The user later authorized reusing an existing engine for prefill only, or closely adapting its implementation. The decode runtime remains project-owned. Vendor permitted upstream low-level code with its license and exact revision; validate prefill KV/layout handoff and precision explicitly. This later instruction supersedes the initial no-engine-delegation boundary for the prefill portion.

The local checkpoint, ROCm 10.2, no drafting, text-only input, four simultaneous 200k sessions and requested speed targets remain fixed goals. Reject images and every speculative/drafting path. Preserve native attention windows, full layers, all routed experts, position semantics and checkpoint quantization. Do not add quantization, offload, context truncation or a different model without user authorization.

Research was dispatched using GPT-6 Luna and implementation using GPT-6.1 Sol. Keep independent worker write scopes disjoint. Record source provenance and revisions. Agent self-identification is not runtime invocation evidence.

Keep unconfirmed benchmark interpretations unresolved. CPU tests, synthetic tensors, reserved page counts, kernel timings and real model tests are separate evidence. Mark unexecuted gates `NOT_RUN`; never present a prototype or a memory estimate as an end-to-end capacity or speed pass. Use native sliding-window memory budgeting, not all-history storage for local layers.

Current isolated toolchain: `source /opt/gemma4-rocm10.2/env.sh`; target launcher: `/opt/gemma4-rocm10.2/run-7900xtx`. Never alter system ROCm or GPU settings as a silent fallback. No fast-math or new approximation without numerical validation. Do not log user prompt content in telemetry by default.

Bound candidate experiments: validate correctness first, profile the actual bottleneck, compare five same-build trials, and retain only measured improvements. Stop an individual candidate after two failed correctness repairs or three non-improving variants; report rather than silently lowering acceptance targets.
