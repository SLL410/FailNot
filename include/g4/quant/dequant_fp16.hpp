#pragma once

// Tier 1 universal multi-quant GPU dequantization (-> FP16), K/M-tiled
// dequantization for hipBLASLt prefill GEMM, and embedding row lookup (-> FP32)
// across all 21 standard GGML types.

#include "g4/quant/types.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4::quant {

// Dequantizes full matrix w[rows, cols] (at expert_idx) to row-major FP16 dst[rows, cols].
void dequant_to_fp16(const TensorRef& w,
                     __half* dst,
                     hipStream_t stream = nullptr,
                     int expert_idx = 0);

// Dequantizes sub-tile [row_start : row_start+row_count, col_start : col_start+col_count]
// of w (at expert_idx) into contiguous row-major FP16 dst[row_count, col_count].
// col_start and col_count must be multiples of ggml_block_elements(w.dtype).
void dequant_tile_to_fp16(const TensorRef& w,
                          __half* dst,
                          int row_start,
                          int row_count,
                          int col_start,
                          int col_count,
                          hipStream_t stream = nullptr,
                          int expert_idx = 0);

// Gathers `count` rows indexed by device pointer `ids[count]` from `embd[vocab, hidden]`
// and writes FP32 `out[count, hidden]` multiplied by `scale`.
// Supports all 21 GGML types directly (with specialized fast paths for IQ4_NL, Q6_K, Q8_0,
// Q4_K, F16, BF16, F32 and direct row-dequant kernels for all remaining types).
void quant_embed_lookup(const TensorRef& embd,
                        const uint32_t* ids,
                        float* out,
                        int count,
                        float scale = 1.0f,
                        hipStream_t stream = nullptr);

// Strided K-slice FP32 -> FP16 activation conversion helpers for QuantBlas.
void cast_fp32_to_fp16_strided(const float* src,
                               __half* dst,
                               int n_rows,
                               int k_tile,
                               int k_total,
                               int k_offset,
                               hipStream_t stream = nullptr);

// Lossless 2-pass FP32 split: x = x_hi + x_lo / 256.0f (both FP16).
void split_fp32_to_fp16_strided(const float* src,
                                __half* dst_hi,
                                __half* dst_lo,
                                int n_rows,
                                int k_tile,
                                int k_total,
                                int k_offset,
                                hipStream_t stream = nullptr);

} // namespace g4::quant
