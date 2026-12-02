#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace g4::gpu {
// Experimental N=1 WMMA. w[experts,rows,cols] stays packed Q4_0. ids may be
// null (expert 0); x[b*input_stride], with stride=0 for shared X. Output[b,rows].
// Every decoded weight must round-trip through half exactly; status bits:
// 1 invalid expert ID, 2 nonfinite input/output, 4 input half overflow,
// 8 inexact weight. Status is required, sticky, and never cleared here.
// Activation = half(X)+half(256*(X-half(X)))/256; both terms accumulate FP32.
// Must pass independent numerical acceptance before model integration.
void decode_q4_wmma_vector(const void* weights, const float* x, float* out,
                            int rows, int cols, int batch, const int32_t* ids,
                            int experts, size_t input_stride, uint32_t* status,
                            hipStream_t stream=nullptr);
// Independent expert epilogue candidates below retain original FP32 packed-Q4
// arithmetic. These two epilogues do not issue WMMA or downcast X.
// Device buffers are disjoint, packed weights two-byte aligned, floats aligned.
// No allocation, device query, synchronization or hidden global state; caller
// validates wave32 gfx1100 before capture. Invalid device IDs produce NaN.
// These entry points are opt-in until same-build/full-model gates pass.
// w[experts,2*hidden,cols] contains gate rows then up rows. x[cols] is shared
// by selected expert IDs. out[selected,hidden] is GELU(gate)*up, with the
// repository's tanh-GELU equation and packed4 FP32 reduction boundary.
void decode_q4_expert_gate_up(const void* w, const float* x, const int32_t* ids,
                               float* out, int experts=128, int selected=8,
                               int hidden=704, int cols=2816,
                               hipStream_t stream=nullptr);
// Bounded batch 1..4, sharing w. x[batch,cols], ids[batch,selected],
// out[batch,selected,hidden]. C2 and eight-selection C4 reuse matching expert
// weights across two independent inputs, retaining each vector's packed4 FP32
// reduction order. C4 pairs successive sessions selecting an expert, irrespective
// of slot; duplicate selections receive that session's result. Other selection
// counts use the independent C4 grid. C1 forwards with batch=1.
void decode_q4_expert_gate_up_batch(const void* w, const float* x, const int32_t* ids,
                                     float* out, int experts, int selected,
                                     int hidden, int cols, int batch,
                                     hipStream_t stream=nullptr);
// w[experts,rows,cols], x[selected,cols], scales[experts]. Writes
// out[selected,rows] = FP32(gemv) * scales[ids]. Routing probability reduction
// must happen afterward, preserving the existing scale rounding boundary.
// Uses the validated packed4 rows4 reduction order for each output row.
void decode_q4_expert_down_scaled(const void* w, const float* x, const int32_t* ids,
                                   const float* scales, float* out,
                                   int experts=128, int selected=8,
                                   int rows=2816, int cols=704,
                                   hipStream_t stream=nullptr);
// C1 fused down projection and ordered reduction of exactly eight selections.
// w[experts,rows,cols] is original Q4_0; x[8,cols], ids[8], scales[experts],
// route[8], out[rows]. No exdown intermediate or scratch allocation is needed.
// One wave per selected expert preserves packed4's per-row FP32 FMA/shuffle
// order. Then round(dot*scale) before fmaf(route,scaled,acc) in selection order
// 0..7, exactly matching fast_scale_reduce_experts. Invalid IDs yield NaN.
// Device/layout/lifetime contracts above apply. rows_per_cta is 2, 4, or 8;
// these are bounded tuning candidates, not changes to arithmetic semantics.
void decode_q4_expert_down_reduce(const void* w, const float* x, const int32_t* ids,
                                   const float* scales, const float* route, float* out,
                                   int experts=128, int rows=2816, int cols=704,
                                   int rows_per_cta=4, hipStream_t stream=nullptr);
// Bounded batch 1..4, sharing w and scales. x[batch,8,cols], ids[batch,8],
// route[batch,8], out[batch,rows]. Grid y selects the token. The same ordered
// scale/reduction and invalid-ID NaN behavior apply; the C1 API forwards here.
void decode_q4_expert_down_reduce_batch(const void* w, const float* x, const int32_t* ids,
                                         const float* scales, const float* route, float* out,
                                         int experts, int rows, int cols, int rows_per_cta,
                                         int batch, hipStream_t stream=nullptr);

// Phase 2c fused entrypoint: one launch for MoE down_reduce_batch (rows==2816)
// plus H2816 ffn_finish_next_norm per token in each token's last CTA.
// sync_counters points to batch zero-initialized device uint32_t counters
// (self-resetting per token, safe for HIP Graph replay).
// out may alias residual/dense_raw/moe_raw; next_norm disjoint from out/weights.
// Preserves bitwise parity with decode_q4_expert_down_reduce_batch followed by
// fast_ffn_finish_next_norm.
void decode_q4_expert_down_reduce_finish(
    const void* w, const float* x, const int32_t* ids,
    const float* scales, const float* route, float* moe_raw,
    const float* dense_raw, const float* residual,
    const float* dense_weight, const float* moe_weight,
    const float* final_weight, const float* layer_scale,
    const float* next_weight, float* out, float* next_norm,
    uint32_t* sync_counters, int experts, int rows, int cols,
    int rows_per_cta, int batch, float eps=1e-6f,
    hipStream_t stream=nullptr);

// Wave 4b resident-CTA persistent FFN mega-kernel: collapses all 6 FFN stages
// per layer (post_attention_norm_three -> Dense gate_up || Router -> Top-8 ->
// Dense down || MoE gate_up -> MoE down_reduce -> ffn_finish_next_norm) into
// ONE launch per layer (-150 dispatches/step across 30 layers).
// Fixed Gemma 4 26B-A4B dimensions: H=2816, dense_hidden=2112, experts=128,
// selected=8, moe_hidden=704, batch=1..4.
// grid_sync points to 2 device uint32_t words initialized to 0 once by caller
// (monotonic epoch + self-resetting arrival counter; HIP Graph replay safe).
// Supports exact model.cpp buffer aliasing (att_raw==moe_in, residual==residual_out==out,
// dense_in==next_norm). Preserves exact FP32 math & bitwise parity.
struct PersistentFfnParams {
    const float* att_raw = nullptr;         // [B, 2816] (tmp)
    const float* residual = nullptr;        // [B, 2816] (x)
    float* residual_out = nullptr;          // [B, 2816] (x)
    float* dense_in = nullptr;              // [B, 2816] (norm)
    float* moe_in = nullptr;                // [B, 2816] (tmp)
    float* router_in = nullptr;             // [B, 2816] (att)
    float* dense_gate = nullptr;            // [B, 2112] (gate)
    float* dense_out = nullptr;             // [B, 2816] (dense)
    float* router_logits = nullptr;         // [B, 128]  (router)
    int32_t* router_ids = nullptr;          // [B, 8]    (ids)
    float* router_weights = nullptr;        // [B, 8]    (route_weights)
    float* moe_act = nullptr;               // [B, 8, 704] (exact)
    float* moe_raw = nullptr;               // [B, 2816] (moe)
    float* out = nullptr;                   // [B, 2816] (x)
    float* next_norm = nullptr;             // [B, 2816] (norm; optional if next_norm_w==nullptr)
    const float* post_attn_norm_w = nullptr;
    const float* ffn_norm_w = nullptr;
    const float* pre_ffw_norm_2_w = nullptr;
    const float* router_scale_w = nullptr;
    const void* dense_gate_w = nullptr;     // Q4_0 [2112, 2816]
    const void* dense_up_w = nullptr;       // Q4_0 [2112, 2816]
    const void* dense_down_w = nullptr;     // Q4_0 [2816, 2112]
    const float* router_w = nullptr;        // F32  [128, 2816]
    const void* moe_gate_up_w = nullptr;    // Q4_0 [128, 1408, 2816]
    const void* moe_down_w = nullptr;       // Q4_0 [128, 2816, 704]
    const float* moe_down_scale_w = nullptr;// F32  [128]
    const float* post_ffw_norm_1_w = nullptr;
    const float* post_ffw_norm_2_w = nullptr;
    const float* post_ffw_norm_w = nullptr;
    const float* layer_scale_w = nullptr;   // F32  [1]
    const float* next_norm_w = nullptr;     // F32  [2816] (optional)
    uint32_t* grid_sync = nullptr;          // 2 zero-initialized uint32_t device words
    int batch = 1;
    float eps = 1e-6f;
    float router_scalar = 0.f;              // 1.f / sqrtf(2816.f)
};
void decode_persistent_ffn_layer(const PersistentFfnParams& params,
                                 hipStream_t stream=nullptr);

// --- Hybrid CPU-GPU Offload Pointer-Table & Coherent Mailbox Decode Kernels ---
// Fixed Gemma 4 26B-A4B decode mailbox slot (allocated in hipHostMallocCoherent | hipHostMallocMapped).
// Supports B = 1..4 batched decode inside HIP Graph replay without per-layer host sync!
struct alignas(64) OffloadMailboxLayer {
    // Written by GPU (release, system scope), polled by CPU (acquire).
    uint32_t req_seq;
    uint32_t batch_size;      // 1..4
    uint32_t cold_count;      // 0..32
    uint32_t _pad0[13];
    int32_t  cold_tok[32];    // token index 0..3
    int32_t  cold_eid[32];    // original expert ID 0..127
    int32_t  cold_slot[32];   // output slot = tok*8 + k (0..31)
    // Written by CPU (release), polled by GPU (acquire, system scope).
    alignas(64) uint32_t done_seq;
    uint32_t _pad1[15];
    // Coherent activation & cold-output payload (only written/read when cold_count > 0).
    alignas(64) float input_buf[4 * 2816];
    alignas(64) float cold_out[32 * 2816];
};

// Monotonic step counter increment (captured once at top of HIP decode graph).
void decode_offload_increment_step(uint32_t* d_step_seq, hipStream_t stream=nullptr);

// Inspects ids[batch*8] against d_gu_ptrs[128] (nullptr = cold), increments d_expert_hits[128].
// Zero-miss fast path: writes *d_has_cold = 0 and exits immediately (< 1 us, zero CPU wakeup).
// Cold path: writes *d_has_cold = 1, copies tmp_in[batch*H] + cold descriptors to coherent mailbox,
// and publishes req_seq at system scope WITHOUT waiting so GPU immediately overlaps Dense+Hot work.
void decode_offload_mailbox_dispatch(const int32_t* ids, const float* tmp_in,
                                     const void* const* d_gu_ptrs,
                                     uint32_t* d_expert_hits,
                                     uint32_t* d_has_cold,
                                     const uint32_t* d_step_seq,
                                     OffloadMailboxLayer* mailbox_dev,
                                     int batch, int hidden_dim,
                                     hipStream_t stream=nullptr,
                                     const uint32_t* d_timeout_flag=nullptr);

// Waits for CPU cold expert completion only if *d_has_cold != 0 (0.3 us bypass if 0).
// Sets *d_timeout_flag = 1 on bounded spin timeout to prevent permanent GPU hangs.
void decode_offload_mailbox_wait(const uint32_t* d_has_cold,
                                 const uint32_t* d_step_seq,
                                 const OffloadMailboxLayer* mailbox_dev,
                                 uint32_t* d_timeout_flag,
                                 hipStream_t stream=nullptr);

// Pointer-table variant of decode_q4_expert_gate_up_batch: skips any expert whose
// d_gu_ptrs[e] == nullptr (cold). Uses identical packed4 FP32 arithmetic & B=1/2/4 dedup.
void decode_q4_expert_gate_up_ptr_batch(const void* const* d_gu_ptrs,
                                         const float* x, const int32_t* ids,
                                         float* out, int experts, int selected,
                                         int hidden, int cols, int batch,
                                         hipStream_t stream=nullptr);

// Pointer-table variant of decode_q4_expert_down_reduce_batch: computes hot experts
// (d_dn_ptrs[e] != nullptr) via packed4 Row22 and reads cold experts (nullptr) from
// cold_out_slots[(token*8 + k)*rows + r], preserving exact k=0..7 scale*route FP32 order.
void decode_q4_expert_down_reduce_ptr_batch(const void* const* d_dn_ptrs,
                                            const float* x, const int32_t* ids,
                                            const float* scales, const float* route,
                                            const float* cold_out_slots,
                                            float* out, int experts, int rows, int cols,
                                            int rows_per_cta, int batch,
                                            hipStream_t stream=nullptr);
} // namespace g4::gpu
