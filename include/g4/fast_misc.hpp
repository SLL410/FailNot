#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace g4::gpu {
// Native candidate kernels; all pointers are device pointers. No allocation or
// synchronization. Invalid host arguments throw invalid_argument; launch errors
// throw runtime_error. Disjoint buffers except RMSNorm permits x == out.
// Routing supports exactly 128 experts and batch 1..1024 (sort candidate <=512). Descending logits,
// lowest ID ties; any nonfinite row gives all IDs=-1 and weights=NaN.
// Selected expf evaluation and FP32 summation retain the serial top8 order.
void top8_fast(const float* logits, int experts, int32_t* ids, float* weights,
               hipStream_t stream = nullptr);
void top8_batch_fast(const float* logits, int experts, int32_t* ids,
                     float* weights, int batch, hipStream_t stream = nullptr);
// Opt-in bounded exact sorting candidates; production top8_fast is unchanged.
// gfx1100 wave32 required. Same layout, failure/tie/FP32 normalization contract.
// 0: block bitonic128; 1: four wave32 sorts, then bitonic merge of their top8.
void top8_batch_sort_candidate(const float* logits, int experts, int32_t* ids,
                                float* weights, int batch, int variant,
                                hipStream_t stream = nullptr);

// Vocab 1..262144, batch 1..512. Scratch must be 4-byte aligned and remain
// exclusive to this invocation until its stream completes; safe for capture.
size_t argmax_fast_workspace_bytes(int vocab, int batch = 1);
// Reject any nonfinite ORIGINAL logit. Transform EVERY logit by
// softcap*tanhf(x/softcap) before comparison; softcap=0 disables transformation.
// Lowest ID wins transformed FP32 ties. Invalid row gives ID=-1/value=NaN.
void argmax_fast_checked(const float* logits, int vocab, int32_t* index,
                         void* workspace, size_t workspace_bytes,
                         float* value = nullptr, float softcap = 30.f,
                         hipStream_t stream = nullptr);
void argmax_batch_fast_checked(const float* logits, int vocab, int32_t* ids,
                               int batch, void* workspace,
                               size_t workspace_bytes, float* values = nullptr,
                               float softcap = 30.f,
                               hipStream_t stream = nullptr);

struct SampleConfig {
    float temperature = 0.3f;
    int top_k = 64;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float softcap = 30.f;
    uint64_t seed = 42;
};
size_t sample_fast_workspace_bytes(int vocab, int batch = 1);
// GPU-side Top-K / Min-P / Top-P / Temperature sampler (HIP-graph capture safe).
// Rejects any nonfinite original logit (writes -1). Uses positions[row] on device
// when positions != nullptr, else single_position, for per-step SplitMix64 RNG.
void sample_batch_fast_checked(const float* logits, int vocab, int32_t* ids,
                               int batch, const uint32_t* positions,
                               uint32_t single_position, void* workspace,
                               size_t workspace_bytes, const SampleConfig& cfg,
                               hipStream_t stream = nullptr);
// Per-row device SampleConfig variant (HIP-graph capture safe; supports mixed
// greedy / non-greedy / softcap rows in a single captured graph).
void sample_batch_fast_checked_per_row(const float* logits, int vocab, int32_t* ids,
                                       int batch, const uint32_t* positions,
                                       uint32_t single_position, void* workspace,
                                       size_t workspace_bytes,
                                       const SampleConfig* device_cfgs,
                                       hipStream_t stream = nullptr);
// In-place softcap + repeat/presence/frequency penalties ONLY for rows where pen_lens[row] > 0.
// Rows with pen_lens[row] == 0 return immediately untouched. HIP-graph capture safe.
void apply_logit_penalties_batch(float* logits, int vocab, int batch,
                                 const uint32_t* pen_ids, const uint32_t* pen_counts,
                                 const uint32_t* pen_lens, int max_pen_len,
                                 const float* repeat_penalties,
                                 const float* presence_penalties,
                                 const float* frequency_penalties,
                                 float softcap, hipStream_t stream = nullptr);

// Contiguous independent FP32 rows, cols in {256,512,2816}; rows > 0.
// Direct weight (no +1), null weight means unweighted. FP32 scalar arithmetic
// and wave reductions change summation order: validate against rms_norm with
// abs(a-r) <= 3e-6 + 3e-6*abs(r) on representative model tensors before enabling.
void rms_norm_fast(const float* x, const float* weight, float* out, int rows,
                   int cols, float eps, hipStream_t stream = nullptr);

// H=2816 only. Same 256-thread accumulation mapping and stride-128,64,...,1
// addition tree as rms_norm, including runtime FP32 division by cols.
// Direct weight, null means unweighted; x==out allowed, weight disjoint.
// Exact output parity is a GPU gate, not a claim established by compilation.
void rms_norm_2816_ordered(const float* x, const float* weight, float* out,
                           int rows, float eps, hipStream_t stream = nullptr);
// Same ordered tree for the model's three row widths: 256,512,2816. Keeps
// original threadIdx.x + 256*j accumulation mapping, with no reassociation.
void fast_norm_exact(const float* x, const float* weight, float* out, int rows,
                      int cols = 2816, float eps = 1e-6f,
                      hipStream_t stream = nullptr);

// Fuse rms_norm(x,nullptr) -> scale(input_scale) -> mul(channel_scale).
// x/out[rows,2816], channel_scale[2816], rows 1..512. Pass the SAME host FP32
// input_scale used by the unfused path (1/std::sqrt(float(2816))). No reassociation:
// out = round(round(round(x*inv)*input_scale)*channel_scale[col]).
// eps and input_scale must be finite, eps > 0. x==out allowed; channel disjoint.
void router_input_2816(const float* x, const float* channel_scale, float* out,
                       int rows, float eps, float input_scale,
                       hipStream_t stream = nullptr);

// One original-order H2816 variance, three independent outputs [rows,2816]:
// dense/moe = round(round(x*inv)*their_weight[col]); router =
// round(round(round(x*inv)*router_scalar)*router_scale[col]). All weights [2816]
// are required. Outputs must be pairwise disjoint; x may equal one output.
// Weights must be disjoint from outputs. rows 1..512; eps > 0, scalar finite.
void rms_norm_three(const float* x, const float* dense_weight,
                     const float* moe_weight, const float* router_scale,
                     float* dense_out, float* moe_out, float* router_out,
                     int rows, float eps, float router_scalar,
                     hipStream_t stream = nullptr);

// H2816 post-attention learned RMS -> residual add -> triple pre-FFN RMS.
// r=round(residual+RMS(att_raw,post_weight)), then the same three outputs as
// rms_norm_three(r,...). Also writes r to residual_out. Both reductions and
// all FP32 multiply/add boundaries match the original kernel sequence.
// All four outputs [rows,2816] pairwise disjoint. Inputs may alias outputs,
// including residual_out==residual and moe_out==att_raw. Weights disjoint from
// outputs. Required weights[2816], rows 1..512, finite eps>0/router_scalar.
void fast_post_attention_norm_three(const float* att_raw, const float* residual,
                                     const float* post_weight,
                                     const float* dense_weight,
                                     const float* moe_weight,
                                     const float* router_scale,
                                     float* residual_out, float* dense_out,
                                     float* moe_out, float* router_out,
                                     int rows, float eps, float router_scalar,
                                     hipStream_t stream = nullptr);
// Opt-in exact preload schedules for the same operation/alias contract.
// variant 0: preload all six input vectors before the first reduction.
// variant 1: preload raw/post/residual first, then triple weights before the
// second reduction. Production fast_post_attention_norm_three stays unchanged.
// Candidate prefill row range: 1..1024.
void fast_post_attention_norm_three_candidate(
    const float* att_raw, const float* residual, const float* post_weight,
    const float* dense_weight, const float* moe_weight, const float* router_scale,
    float* residual_out, float* dense_out, float* moe_out, float* router_out,
    int rows, float eps, float router_scalar, int variant,
    hipStream_t stream = nullptr);

// H2816 FFN finish in one CTA per row. All inputs are RAW, before learned RMS:
// d=RMS(dense_raw,dense_weight), m=RMS(moe_raw,moe_weight),
// z=round(d+m), out=round(round(residual+RMS(z,final_weight))*layer_scale[0]).
// All three RMS reductions match the original 256-thread FMA/order. Separate
// FP32 multiply/add boundaries retained. Weights[2816], layer_scale[1] required.
// rows 1..512, cols==2816, eps>0 finite. out may equal residual/dense_raw/moe_raw;
// weights/scale disjoint from out. No allocation, scratch, or synchronization.
void fast_ffn_finish(const float* dense_raw, const float* moe_raw,
                      const float* residual, const float* dense_weight,
                      const float* moe_weight, const float* final_weight,
                      const float* layer_scale, float* out, int rows,
                      int cols = 2816, float eps = 1e-6f,
                      hipStream_t stream = nullptr);
// Also emits next_norm=RMS(out,next_weight) after the rounded layer-scale output.
// next_weight[2816] is the NEXT layer's attn_norm (or final output_norm for the
// last layer). next_norm[rows,2816] must be disjoint from out/weights. Other
// alias/shape rules match fast_ffn_finish; all four original RMS trees retained.
void fast_ffn_finish_next_norm(const float* dense_raw, const float* moe_raw,
                                const float* residual, const float* dense_weight,
                                const float* moe_weight, const float* final_weight,
                                const float* layer_scale, const float* next_weight,
                                float* out, float* next_norm, int rows,
                                int cols = 2816, float eps = 1e-6f,
                                hipStream_t stream = nullptr);
// Opt-in exact preload schedules; same arithmetic/alias contract as above.
// 0: preload all input/weight vectors before initial RMS reductions.
// 1: preload dense/MoE weights with their inputs, then residual/final/next
// weights before the combined-vector reduction. Production API unchanged.
// Candidate prefill row range: 1..1024.
void fast_ffn_finish_next_norm_candidate(
    const float* dense_raw, const float* moe_raw, const float* residual,
    const float* dense_weight, const float* moe_weight, const float* final_weight,
    const float* layer_scale, const float* next_weight,
    float* out, float* next_norm, int rows, int cols, float eps, int variant,
    hipStream_t stream = nullptr);
// Additionally fuse original scale_expert_outputs -> reduceexpert. exdown_raw
// [rows,8,2816] MUST be unscaled; ids/route_weights[rows,8], scales[experts].
// Each scaled=round(exdown*scales[id]) precedes the original ordered FMA
// accumulation moe=fmaf(route_weight,scaled,moe), starting at +0 for 8 experts.
// Invalid IDs yield NaN without out-of-bounds scale reads. exdown disjoint from
// out; out may equal dense_raw/residual. Other rules match fast_ffn_finish.
void fast_ffn_finish_experts(const float* dense_raw, const float* exdown_raw,
                              const int32_t* ids, const float* expert_scales,
                              const float* route_weights, const float* residual,
                              const float* dense_weight, const float* moe_weight,
                              const float* final_weight, const float* layer_scale,
                              float* out, int rows, int cols = 2816,
                              int experts = 128, float eps = 1e-6f,
                              hipStream_t stream = nullptr);

// Parallel H2816 expert scale -> ordered reduce in one launch: 11 CTAs per row,
// one thread per output channel, eight experts in original order. exdown_raw
// [rows,8,2816] is UNSCALED; ids/route_weights[rows,8], scales[experts],
// moe_raw[rows,2816]. Same rounded scaled product and fmaf chain as the original
// two kernels. Buffers disjoint. Invalid IDs yield NaN without out-of-bounds
// scale reads. rows 1..1024; experts defaults to 128. No allocation/sync.
void fast_scale_reduce_experts(const float* exdown_raw, const int32_t* ids,
                                const float* scales, const float* route_weights,
                                float* moe_raw, int rows, int experts = 128,
                                hipStream_t stream = nullptr);

// Original-order H2816 RMSNorm -> add residual -> optional device scalar scale.
// out = round(residual + round(round(x*inv)*weight)); then, if supplied,
// out = round(out*device_layer_scale[0]). Null weight means unweighted.
// cols must be 2816. x/out/residual[rows,cols], weight[cols]. x==out and/or
// residual==out allowed; weight and device_layer_scale must be disjoint from out.
void fast_norm_residual(const float* x, const float* weight,
                        const float* residual, float* out, int rows,
                        int cols = 2816, float eps = 1e-6f,
                        const float* device_layer_scale = nullptr,
                        hipStream_t stream = nullptr);

// Tables[batch,768] in floats: local 128 pairs then full 256 pairs; each pair
// stores {sin,cos}. Exactly the existing double position*pow(base,-2*j/dim)
// /factor formula and float(sin/cos) casts; bases 10000/1000000, dims 256/512.
// full_factors[256] is the checkpoint table (or null for no division factor).
// Read device positions on every launch/replay. Batch 1..1024; caller owns
// table memory and must preserve it through all consuming layer launches.
size_t rope_tables_workspace_bytes(int batch);
void prepare_rope_tables(const uint32_t* positions, int batch, float* sincos,
                          const float* full_factors = nullptr,
                          hipStream_t stream = nullptr);
// Apply the prepared local/full table to BOTH Q and K in one launch.
// Q[batch,query_heads,head_dim], K[batch,kv_heads,head_dim], disjoint in-place
// buffers, head_dim 256 or 512 (full rotary dimension, NeoX half-split).
// Norms stay separate. Tables/factors must match the active model checkpoint.
void fast_qk_rope(float* q, float* k, int batch, int query_heads, int kv_heads,
                   int head_dim, const float* sincos,
                   hipStream_t stream = nullptr);
// Rotate only K when the final layer's prefill output is unused.
void prefill_key_rope(float* k,int batch,int heads,int dim,const float* tables,hipStream_t stream=nullptr);
} // namespace g4::gpu
