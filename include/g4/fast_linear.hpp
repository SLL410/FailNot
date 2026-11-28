#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace g4::gpu {
// Experimental gfx1100/wave32 Q4_0 kernels. No device query, allocation, sync,
// activation conversion, weight repacking, or persistent process-wide state.
// Validate the current device's wave32 support before using/capturing calls.
enum class FastQ4Variant { packed4, rows2, rows4 };
const char* fast_q4_variant_name(FastQ4Variant variant) noexcept;

// w[experts,rows,cols] uses the original consecutive 18-byte Q4_0 blocks:
// FP16 scale, then 16 bytes, low nibbles first, values biased by 8.
// Batch item b selects expert ids[b], or expert 0 when ids is null.
// Input: x + (b / group_size) * input_stride (stride is in floats).
// Output: y[b * rows + row]. Examples:
//   dense: input_stride=cols, group_size=1; shared input: input_stride=0;
//   routed gate/up: batch=tokens*8, input_stride=cols, group_size=8;
//   routed down: batch=tokens*8, input_stride=cols, group_size=1.
// group_size need not divide batch. Nonzero input_stride must be >=cols.
// cols must be a positive multiple of 32; batch is 1..65535. w must be
// two-byte aligned, x/y float aligned. Buffers must not overlap; all pointers
// are device pointers. Invalid device IDs produce NaN without reading w/x.
// Invalid host parameters throw invalid_argument; launch errors throw
// runtime_error. Async execution errors remain the caller's responsibility.
void fast_q4_matvec(const void* w, const float* x, float* y, int rows, int cols,
                    int batch = 1, const int32_t* ids = nullptr, int experts = 1,
                    size_t input_stride = 0, int group_size = 1,
                    hipStream_t stream = nullptr);

// Three bounded candidates for same-build measurement. The entry point above
// uses packed4, except routed 2816x704 down projections use rows4. Selection
// follows the five-trial C1/C4 synthetic gfx1100 GPU measurements in
// reports/sprint-fast-linear-c{1,4}.jsonl; engine speed remains a separate gate.
void fast_q4_matvec_variant(const void* w, const float* x, float* y, int rows,
                            int cols, int batch, const int32_t* ids, int experts,
                            size_t input_stride, int group_size,
                            FastQ4Variant variant, hipStream_t stream = nullptr);

struct FastQ4Projection {
    const void* weights = nullptr;
    float* output = nullptr;
    int rows = 0;
};
// Fuse two or three independent packed-Q4 projections with identical FP32 X
// and cols. projections is a HOST array, copied by value into kernel arguments;
// weight/output pointers inside it are DEVICE pointers. No array upload, scratch,
// persistent packing, expert selection, allocation, or synchronization.
// X[b] = x + b*input_stride, with stride=0 for a shared input and otherwise
// stride>=cols. Outputs are independent [batch,projection.rows] row-major
// arrays and must not overlap X, weights, or one another. All ordinary packed4
// shape/alignment contracts apply. The reduction order matches packed4.
// A contiguous range of workgroup tiles belongs to each projection, so unequal
// row counts do not create empty dispatch ranges. Individual matvec APIs and
// their backend selection are unchanged. count must be 2 or 3.
void fast_q4_multi_project(const FastQ4Projection* projections, int count,
                            const float* x, int cols, int batch = 1,
                            size_t input_stride = 0, hipStream_t stream = nullptr);

// Opt-in 256-thread geometry, eight independent one-row waves; same packed4
// arithmetic and contracts. Never selected by the existing dispatchers.
// Rejected for performance: reports/sprint-fast-linear-launch256-summary.txt.
void fast_q4_matvec_256(const void* w, const float* x, float* y, int rows, int cols,
    int batch = 1, const int32_t* ids = nullptr, int experts = 1,
    size_t input_stride = 0, int group_size = 1, hipStream_t stream = nullptr);
void fast_q4_multi_project_256(const FastQ4Projection* projections, int count,
    const float* x, int cols, int batch = 1, size_t input_stride = 0,
    hipStream_t stream = nullptr);

// Dense MLP: out[b,row] = GELU(w_gate[row] dot X[b]) * (w_up[row] dot X[b]).
// Uses the same FP32 dot/reduction order and GELU equation as packed4 followed
// by gelu_gate. Each wave reuses X for the two independent weight matrices.
// No gate/up intermediate buffers, bias, normalization, or expert routing.
// Both weights have [rows,cols] original Q4_0 layout; X/output contracts match
// multi_project. cols is typically 2816 and rows 2112 for this checkpoint.
void fast_q4_gate_up(const void* gate_weights, const void* up_weights,
                     const float* x, float* out, int rows, int cols,
                     int batch = 1, size_t input_stride = 0,
                     hipStream_t stream = nullptr);

// One launch for independent dense Q4 FFN down and F32 router projections.
// down_w[down_rows,down_cols] Q4_0, down_x[batch,down_cols];
// router_w[router_rows,router_cols] F32, router_x[batch,router_cols]. Each
// input has its own stride in floats (0=shared, otherwise >=its column count).
// Outputs are separate contiguous [batch,rows] arrays; all buffers disjoint.
// Router uses exactly the existing mv's 256-thread strided accumulation and
// shared-memory reduction tree, preserving nonfinite propagation. Q4 uses
// packed4 arithmetic order, with eight independent waves per workgroup.
// No normalization, top-k, input scaling, status flags, allocation, or sync.
void fast_q4_down_router(const void* down_w, const float* down_x, float* down_y,
                          int down_rows, int down_cols,
                          const float* router_w, const float* router_x,
                          float* router_y, int router_rows, int router_cols,
                          int batch = 1, size_t down_stride = 0,
                          size_t router_stride = 0, hipStream_t stream = nullptr);
// Same per-thread dots and exact reduction grouping, with one workgroup
// barrier followed by an ordered first-wave tree. Original mixed entry point
// is retained for a same-build comparison. Select only after bitwise/model gates.
void fast_q4_down_router_ordered(const void* down_w, const float* down_x,
                                  float* down_y, int down_rows, int down_cols,
                                  const float* router_w, const float* router_x,
                                  float* router_y, int router_rows,
                                  int router_cols, int batch = 1,
                                  size_t down_stride = 0,
                                  size_t router_stride = 0, hipStream_t stream = nullptr);

// Phase 2b fused entrypoint: one launch for dense Q4 FFN down, F32 router
// projection (router_rows==128), and hierarchical wave32 top-8 routing sort.
// sync_counter is a 4-byte device uint32_t initialized to 0 once by caller;
// the last finishing router CTA resets it to 0 before exit (safe for graph
// replay). router_y[batch,128], ids[batch,8], route_weights[batch,8] are
// disjoint device outputs. Preserves bitwise parity with
// fast_q4_down_router_ordered followed by top8_batch_sort_candidate(variant=1).
void fast_q4_down_router_top8(const void* down_w, const float* down_x,
                              float* down_y, int down_rows, int down_cols,
                              const float* router_w, const float* router_x,
                              float* router_y, int32_t* ids,
                              float* route_weights, uint32_t* sync_counter,
                              int router_rows, int router_cols, int batch = 1,
                              size_t down_stride = 0, size_t router_stride = 0,
                              hipStream_t stream = nullptr);

// Wave 4b fused F32 router projection (128 x cols) + hierarchical wave32 top-8
// sort for batch 1..4 (used by G4_PARALLEL_DENSE where dense down runs on
// dense_stream). Reads router_w ONCE across all batch tokens (128 CTAs x 256
// threads); sync_counter is 1 self-resetting uint32_t (HIP Graph safe).
// Preserves bitwise parity with f32_matvec_batch + top8_batch_sort_candidate(1).
void fast_f32_router_top8(const float* router_w, const float* router_x,
                          float* router_y, int32_t* ids, float* route_weights,
                          uint32_t* sync_counter, int router_rows,
                          int router_cols, int batch = 1,
                          size_t router_stride = 0,
                          hipStream_t stream = nullptr);

// Phase 2b fused entrypoint: one launch for QKV Q4 projections plus
// QK-RMSNorm, NeoX RoPE, and FP16/FP32 KV cache scatter across batch 1..4.
// head_counters points to 32 zero-initialized device uint32_t counters (self-
// resetting per head, safe for graph replay). tmp_k/tmp_v hold intermediate
// raw K/V [batch,kv_heads,head_dim] (tmp_v may be null when value_from_key).
// Preserves bitwise parity with fast_q4_multi_project + fast_qkv_cache_batch.
struct FastQ4QkvFusedParams {
    int batch = 1;
    int query_heads = 16;
    int kv_heads = 8;
    int head_dim = 256;
    int cols = 2816;
    uint32_t capacity = 0;
    bool ring = false;
    bool value_from_key = false;
    bool kv_fp32 = false;
    float eps = 1e-6f;
    uint64_t cache_row_offsets[4]{};
};
void fast_q4_qkv_transform_fused(
    const void* q_w, const void* k_w, const void* v_w, const float* x,
    float* out_q, float* tmp_k, float* tmp_v, void* cache_k, void* cache_v,
    const uint32_t* positions, const float* rope_tables,
    const float* q_norm_weight, const float* k_norm_weight,
    uint32_t* head_counters, const FastQ4QkvFusedParams& params,
    hipStream_t stream = nullptr);

// Phase 2c fused entrypoint: one launch for Attn Output Proj (rows==2816,
// cols multiple of 32) plus H2816 post_attention_norm_three in the last CTA.
// sync_counter is a 4-byte zero-initialized device uint32_t (self-resetting).
// att_in may alias router_out, residual may alias residual_out, and
// tmp_att_raw may alias moe_out (all phases separated by device fence).
// Preserves bitwise parity with fast_q4_matvec + fast_post_attention_norm_three.
void fast_q4_attn_out_post_norm(
    const void* out_w, const float* att_in, float* tmp_att_raw,
    int cols, const float* residual, const float* post_weight,
    const float* dense_weight, const float* moe_weight,
    const float* router_scale, float* residual_out, float* dense_out,
    float* moe_out, float* router_out, uint32_t* sync_counter,
    int batch, float eps, float router_scalar, hipStream_t stream = nullptr);

// Opt-in C1 DAG fusion. All pointers are device pointers; buffers are disjoint.
// First stage: dense GELU(gate)*up from x[cols], independently F32 router from
// router_x[router_cols]. Router matches the original logical 256-thread tree.
// No allocation, synchronization, input conversion, or default dispatch change.
void fast_q4_gate_up_router(const void* gate_w, const void* up_w, const float* x,
    float* out, int rows, int cols, const float* router_w, const float* router_x,
    float* router_y, int router_rows, int router_cols, hipStream_t stream = nullptr);
// Second stage, after caller's top8: dense down and selected expert GELU(gate)*up.
// expert_w[experts,2*hidden,expert_cols], expert_x[expert_cols] shared across IDs,
// expert_y[selected,hidden]. Invalid IDs write NaN. Original packed4 FP32 order.
void fast_q4_dense_down_expert_gate_up(const void* down_w, const float* down_x,
    float* down_y, int down_rows, int down_cols, const void* expert_w,
    const float* expert_x, const int32_t* ids, float* expert_y, int experts = 128,
    int selected = 8, int hidden = 704, int expert_cols = 2816,
    hipStream_t stream = nullptr);

// Opt-in exact-byte repack experiment, never selected by existing entry points.
// Tiles contain 16 rows, separate FP16-scale and transposed uint32 payload
// planes. Original nibbles/scales are copied without requantization. Tail rows
// are zero padded. Caller owns a 256-byte-aligned buffer of the returned size.
enum class FastQ4RepackVariant { split2, split4, split8 };
size_t fast_q4_repack_bytes(int rows, int cols, int experts = 1);
void fast_q4_repack(const void* original_q4, void* repacked, size_t bytes,
                     int rows, int cols, int experts = 1, hipStream_t stream = nullptr);
// Same X grouping, IDs, output, shape and disjoint-buffer contracts as matvec.
// Split-K changes FP32 reduction order; validate <=1e-3 absolute error. Do not
// promote without >=20% additional improvement over the selected packed kernel.
void fast_q4_repacked_matvec(const void* repacked, size_t bytes,
                              const float* x, float* y, int rows, int cols,
                              int batch = 1, const int32_t* ids = nullptr,
                              int experts = 1, size_t input_stride = 0,
                              int group_size = 1,
                              FastQ4RepackVariant variant = FastQ4RepackVariant::split8,
                              hipStream_t stream = nullptr);

// Independent original-layout candidate: one lane consumes one full Q4 block
// (16 packed bytes and 32 FP32 activations). No repacking or precision change.
// All ordinary matvec contracts apply; production dispatcher is untouched.
void fast_q4_block32(const void* w, const float* x, float* y, int rows, int cols,
                      int batch = 1, const int32_t* ids = nullptr, int experts = 1,
                      size_t input_stride = 0, int group_size = 1,
                      hipStream_t stream = nullptr);

// Bounded experimental fdot2 path; the production entry point is unchanged.
// Synthetic accuracy passed, performance did not improve; do not promote from
// reports/sprint-fast-linear-fdot2-c1.jsonl to the engine's default backend.
// Verify the HOST Q4 byte span once before opting in for the corresponding
// immutable DEVICE weights. Checks every distinct scale against all 16 possible
// nibbles for an exact finite FP32 -> FP16 -> FP32 round trip. Invalid spans
// return false; no HIP runtime calls. This is a weight proof, not an activation
// or end-to-end accuracy certificate.
bool fast_q4_weights_exact_half(const void* host_q4, size_t bytes) noexcept;

// Scratch stores two binary16 activation parts per FP32 value and one fallback
// flag per distinct input. It must be four-byte aligned and disjoint from all
// other buffers. Prepare overwrites its entire used extent, without allocation,
// synchronization, or atomics. Signature/layout must match prepared GEMV calls.
size_t fast_q4_fdot2_workspace_bytes(int cols, int batch, size_t input_stride,
                                    int group_size = 1);
void fast_q4_fdot2_prepare(const float* x, void* scratch, size_t bytes,
                           int cols, int batch, size_t input_stride,
                           int group_size = 1, hipStream_t stream = nullptr);

// gfx1100/wave32 only. Prepared X = half(X) + half(256*(X-half(X)))/256;
// this approximates FP32 and MUST pass the caller's numerical acceptance gate.
// No activation int8, weight requantization, or persistent expanded weights.
// Inputs with nonfinite/overflowing halves or an unrepresented nonzero
// residual use the original FP32 packed4 algorithm per input group. Nonzero
// subnormal high halves also fall back; low-half subnormals are accepted only
// under the same independent numerical validation requirement as dual halves.
// If exact_weights_verified is false, use production packed4/rows4 directly;
// scratch can then be null. Otherwise scratch must have been prepared from
// exactly this x/shape after its last modification, on the ordered stream.
void fast_q4_fdot2_prepared(const void* w, const float* x, float* y, int rows,
                            int cols, int batch, const int32_t* ids, int experts,
                            size_t input_stride, int group_size,
                            bool exact_weights_verified, const void* scratch,
                            size_t bytes, hipStream_t stream = nullptr);
// Convenience two-launch candidate; both preparation and GEMV must be timed.
void fast_q4_fdot2_matvec(const void* w, const float* x, float* y, int rows,
                          int cols, int batch, const int32_t* ids, int experts,
                          size_t input_stride, int group_size,
                          bool exact_weights_verified, void* scratch,
                          size_t bytes, hipStream_t stream = nullptr);
} // namespace g4::gpu
