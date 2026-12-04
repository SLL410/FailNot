#include "qwen4_35b_kv_transform.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace g4::qwen4 {
namespace {

inline void hip_check(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(
            std::string("qwen4_35b_kv_transform HIP: ") + hipGetErrorString(e));
    }
}

inline void require(bool ok, const char* msg) {
    if (!ok) {
        throw std::invalid_argument(std::string("qwen4_35b_kv_transform: ") + msg);
    }
}

inline const int32_t* session_page_table_ptr(const KvTransformCacheView& kv) noexcept {
    return kv.page_table
        ? (kv.page_table + size_t(kv.session_id) * size_t(kv.page_table_stride))
        : nullptr;
}

// ============================================================================
// 1. Standalone Wave32 FWHT-256 Verification Kernel (Contiguous & Strided)
// ============================================================================

template <bool Strided>
__global__ __launch_bounds__(32)
void kv_transform_fwht_256_kernel(
    const float* __restrict__ in_vec,
    float* __restrict__ out_vec,
    uint32_t num_vectors) {
    const uint32_t vid = blockIdx.x;
    if (vid >= num_vectors) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);

    const float* __restrict__ src = in_vec + size_t(vid) * size_t(kKvTransformHeadDim);
    float* __restrict__ dst = out_vec + size_t(vid) * size_t(kKvTransformHeadDim);

    float v[8];
    if constexpr (!Strided) {
        const float4 a = reinterpret_cast<const float4*>(src)[lane * 2 + 0];
        const float4 b = reinterpret_cast<const float4*>(src)[lane * 2 + 1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;

        fwht_256_wave32_contiguous(v);

        reinterpret_cast<float4*>(dst)[lane * 2 + 0] = make_float4(v[0], v[1], v[2], v[3]);
        reinterpret_cast<float4*>(dst)[lane * 2 + 1] = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            v[b] = src[(b << 5) + lane];
        }

        fwht_256_wave32_strided(v);

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            dst[(b << 5) + lane] = v[b];
        }
    }
}

// ============================================================================
// 2. 64-Token Page-Seal BMS + Hadamard Kernel
// ============================================================================

template <KvFormat SrcFmt, KvFormat DstFmt, bool FromBuffer>
__device__ __forceinline__ void seal_page_tensor_impl(
    const unsigned char* __restrict__ src_page,
    unsigned char* __restrict__ dst_page,
    uint16_t* __restrict__ mu_out,
    uint8_t* __restrict__ sealed_out,
    uint32_t phys_page,
    uint32_t kh,
    uint32_t num_kv_heads,
    bool apply_hadamard,
    bool apply_bms,
    bool write_sealed) {
    const uint32_t tid = threadIdx.x;
    const int lane     = static_cast<int>(tid & 31u);
    const int wave     = static_cast<int>(tid >> 5);

    constexpr size_t src_row_bytes = kv_head_row_bytes(SrcFmt, uint32_t(kKvTransformHeadDim));
    constexpr size_t dst_row_bytes = kv_head_row_bytes(DstFmt, uint32_t(kKvTransformHeadDim));
    const size_t src_tok_bytes = size_t(num_kv_heads) * src_row_bytes;
    const size_t dst_tok_bytes = size_t(num_kv_heads) * dst_row_bytes;

    const size_t meta_idx = size_t(phys_page) * size_t(num_kv_heads) + size_t(kh);

    if (!apply_bms) {
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t j = uint32_t(wave) * 8u + r;
            float v[8];
            kv_xform_load_head_8_contig_d256<SrcFmt>(
                src_page + size_t(j) * src_tok_bytes, lane, v);
            if (apply_hadamard) {
                fwht_256_wave32_contiguous(v, lane);
            }
            kv_xform_store_head_8_contig_d256<DstFmt>(
                v, dst_page + size_t(j) * dst_tok_bytes, lane);
        }
        if (write_sealed && sealed_out != nullptr && tid == 0u) {
            sealed_out[meta_idx] = 0u;
        }
        return;
    }

    // Pass 1: exact FP32 sum across all 64 tokens (8 tokens per wave).
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t j = uint32_t(wave) * 8u + r;
        float v[8];
        kv_xform_load_head_8_contig_d256<SrcFmt>(
            src_page + size_t(j) * src_tok_bytes, lane, v);
        if (apply_hadamard) {
            fwht_256_wave32_contiguous(v, lane);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum[i] += v[i];
        }
    }

    __shared__ float s_sum[8][kKvTransformHeadDim]; // 8 KiB LDS
    const int d0 = lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_sum[wave][d0 + i] = sum[i];
    }
    __syncthreads();

    // 256 threads reduce 8 waves -> 1 FP16-rounded mean per channel.
    {
        const float tot =
            ((s_sum[0][tid] + s_sum[1][tid]) + (s_sum[2][tid] + s_sum[3][tid])) +
            ((s_sum[4][tid] + s_sum[5][tid]) + (s_sum[6][tid] + s_sum[7][tid]));
        const __half mu_h = __float2half_rn(tot * (1.0f / float(kKvTransformPageTokens)));
        if (mu_out != nullptr) {
            reinterpret_cast<__half*>(mu_out + meta_idx * size_t(kKvTransformHeadDim))[tid] = mu_h;
        }
        // Subtract exact FP16-rounded mean so stored residuals absorb FP16 quantization of mu.
        s_sum[0][tid] = __half2float(mu_h);
    }
    __syncthreads();

    float mu[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        mu[i] = s_sum[0][d0 + i];
    }

    // Pass 2: subtract mu and quantize residuals into destination page buffer.
    // Safe even when FromBuffer == false (in-place): all Pass 1 reads completed before __syncthreads(),
    // and each wave writes exclusively to its own 8 disjoint token slots.
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t j = uint32_t(wave) * 8u + r;
        float v[8];
        kv_xform_load_head_8_contig_d256<SrcFmt>(
            src_page + size_t(j) * src_tok_bytes, lane, v);
        if (apply_hadamard) {
            fwht_256_wave32_contiguous(v, lane);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] -= mu[i];
        }
        kv_xform_store_head_8_contig_d256<DstFmt>(
            v, dst_page + size_t(j) * dst_tok_bytes, lane);
    }

    if (write_sealed && sealed_out != nullptr && tid == 0u) {
        sealed_out[meta_idx] = 1u;
    }
}

template <KvFormat SrcFmt, KvFormat DstFmt, bool FromBuffer>
__global__ __launch_bounds__(256)
void kv_page_seal_bms_kernel(
    const unsigned char* __restrict__ src_buf,
    unsigned char* __restrict__ cache_buf,
    const int32_t* __restrict__ page_table,
    uint16_t* __restrict__ mu_out,
    uint8_t* __restrict__ sealed_out,
    uint32_t start_logical_page,
    uint32_t num_kv_heads,
    bool apply_hadamard,
    bool apply_bms,
    bool write_sealed) {
    const uint32_t p_rel = blockIdx.x;
    const uint32_t kh    = blockIdx.y;

    const uint32_t logical_page = start_logical_page + p_rel;
    const uint32_t phys_page = page_table
        ? static_cast<uint32_t>(page_table[logical_page])
        : logical_page;
    const uint32_t base_slot = phys_page << kKvTransformPageShift;

    constexpr size_t src_row_bytes = kv_head_row_bytes(SrcFmt, uint32_t(kKvTransformHeadDim));
    constexpr size_t dst_row_bytes = kv_head_row_bytes(DstFmt, uint32_t(kKvTransformHeadDim));
    const size_t src_tok_bytes = size_t(num_kv_heads) * src_row_bytes;
    const size_t dst_tok_bytes = size_t(num_kv_heads) * dst_row_bytes;

    unsigned char* __restrict__ dst_page =
        cache_buf + size_t(base_slot) * dst_tok_bytes + size_t(kh) * dst_row_bytes;
    const unsigned char* __restrict__ src_page = FromBuffer
        ? (src_buf + (size_t(p_rel) * size_t(kKvTransformPageTokens)) * src_tok_bytes +
           size_t(kh) * src_row_bytes)
        : dst_page;

    seal_page_tensor_impl<SrcFmt, DstFmt, FromBuffer>(
        src_page, dst_page, mu_out, sealed_out,
        phys_page, kh, num_kv_heads, apply_hadamard, apply_bms, write_sealed);
}

template <KvFormat Fmt>
__global__ __launch_bounds__(256)
void kv_page_seal_bms_decode_if_full_kernel(
    unsigned char* __restrict__ cache_buf,
    const int32_t* __restrict__ page_table,
    uint16_t* __restrict__ mu_out,
    uint8_t* __restrict__ sealed_out,
    const uint32_t* __restrict__ device_pos,
    uint32_t num_kv_heads,
    bool write_sealed) {
    const uint32_t pos = device_pos[0];
    if ((pos & kKvTransformPageMask) != kKvTransformPageMask) {
        return;
    }

    const uint32_t kh = blockIdx.x;
    const uint32_t logical_page = pos >> kKvTransformPageShift;
    const uint32_t phys_page = page_table
        ? static_cast<uint32_t>(page_table[logical_page])
        : logical_page;
    const uint32_t base_slot = phys_page << kKvTransformPageShift;

    constexpr size_t row_bytes = kv_head_row_bytes(Fmt, uint32_t(kKvTransformHeadDim));
    const size_t tok_bytes = size_t(num_kv_heads) * row_bytes;
    unsigned char* __restrict__ page_ptr =
        cache_buf + size_t(base_slot) * tok_bytes + size_t(kh) * row_bytes;

    // Unsealed decode append already applied FWHT if Hadamard is enabled.
    seal_page_tensor_impl<Fmt, Fmt, false>(
        page_ptr, page_ptr, mu_out, sealed_out,
        phys_page, kh, num_kv_heads, false, true, write_sealed);
}

// ============================================================================
// 3. Unsealed Page Append Kernel (Prefill Tail & Decode T=1)
// ============================================================================

template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(32)
void kv_append_unsealed_transform_kernel(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    unsigned char* __restrict__ cache_k,
    unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ page_table,
    uint16_t* __restrict__ mu_k,
    uint16_t* __restrict__ mu_v,
    uint8_t* __restrict__ sealed_out,
    uint32_t start_pos,
    const uint32_t* __restrict__ device_pos,
    uint32_t num_kv_heads,
    bool apply_hadamard) {
    const uint32_t tok = blockIdx.x;
    const uint32_t kh  = blockIdx.y;
    const int lane     = static_cast<int>(threadIdx.x & 31u);

    const uint32_t pos = device_pos ? device_pos[0] : (start_pos + tok);
    const uint32_t logical_page = pos >> kKvTransformPageShift;
    const uint32_t in_page      = pos & kKvTransformPageMask;
    const uint32_t phys_page = page_table
        ? static_cast<uint32_t>(page_table[logical_page])
        : logical_page;
    const uint32_t slot = (phys_page << kKvTransformPageShift) | in_page;

    const size_t src_off = (size_t(tok) * size_t(num_kv_heads) + size_t(kh)) * size_t(kKvTransformHeadDim);

    // K path
    {
        const float* __restrict__ kp = k_src + src_off;
        const float4 a = reinterpret_cast<const float4*>(kp)[lane * 2 + 0];
        const float4 b = reinterpret_cast<const float4*>(kp)[lane * 2 + 1];
        float kv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        if (apply_hadamard) {
            fwht_256_wave32_contiguous(kv, lane);
        }
        constexpr size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(kKvTransformHeadDim));
        unsigned char* __restrict__ k_dst =
            cache_k + (size_t(slot) * size_t(num_kv_heads) + size_t(kh)) * k_row_bytes;
        kv_xform_store_head_8_contig_d256<KFmt>(kv, k_dst, lane);
    }

    // V path
    {
        const float* __restrict__ vp = v_src + src_off;
        const float4 a = reinterpret_cast<const float4*>(vp)[lane * 2 + 0];
        const float4 b = reinterpret_cast<const float4*>(vp)[lane * 2 + 1];
        float vv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        if (apply_hadamard) {
            fwht_256_wave32_contiguous(vv, lane);
        }
        constexpr size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(kKvTransformHeadDim));
        unsigned char* __restrict__ v_dst =
            cache_v + (size_t(slot) * size_t(num_kv_heads) + size_t(kh)) * v_row_bytes;
        kv_xform_store_head_8_contig_d256<VFmt>(vv, v_dst, lane);
    }

    // Mark active page unsealed and clear stale mu on the first token of a page.
    const size_t meta_idx = size_t(phys_page) * size_t(num_kv_heads) + size_t(kh);
    if (sealed_out != nullptr && lane == 0) {
        sealed_out[meta_idx] = 0u;
    }
    if (in_page == 0u) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        if (mu_k != nullptr) {
            reinterpret_cast<uint4*>(mu_k + meta_idx * size_t(kKvTransformHeadDim))[lane] = zero4;
        }
        if (mu_v != nullptr) {
            reinterpret_cast<uint4*>(mu_v + meta_idx * size_t(kKvTransformHeadDim))[lane] = zero4;
        }
    }
}

template <KvFormat DstFmt>
__global__ __launch_bounds__(32)
void kv_append_unsealed_single_tensor_kernel(
    const float* __restrict__ src,
    unsigned char* __restrict__ cache_buf,
    const int32_t* __restrict__ page_table,
    uint16_t* __restrict__ mu_buf,
    uint8_t* __restrict__ sealed_out,
    uint32_t start_pos,
    const uint32_t* __restrict__ device_pos,
    uint32_t num_kv_heads,
    bool apply_hadamard,
    bool write_sealed) {
    const uint32_t tok = blockIdx.x;
    const uint32_t kh  = blockIdx.y;
    const int lane     = static_cast<int>(threadIdx.x & 31u);

    const uint32_t pos = device_pos ? device_pos[0] : (start_pos + tok);
    const uint32_t logical_page = pos >> kKvTransformPageShift;
    const uint32_t in_page      = pos & kKvTransformPageMask;
    const uint32_t phys_page = page_table
        ? static_cast<uint32_t>(page_table[logical_page])
        : logical_page;
    const uint32_t slot = (phys_page << kKvTransformPageShift) | in_page;

    const size_t src_off = (size_t(tok) * size_t(num_kv_heads) + size_t(kh)) * size_t(kKvTransformHeadDim);
    const float* __restrict__ p = src + src_off;
    const float4 a = reinterpret_cast<const float4*>(p)[lane * 2 + 0];
    const float4 b = reinterpret_cast<const float4*>(p)[lane * 2 + 1];
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    if (apply_hadamard) {
        fwht_256_wave32_contiguous(v, lane);
    }

    constexpr size_t row_bytes = kv_head_row_bytes(DstFmt, uint32_t(kKvTransformHeadDim));
    unsigned char* __restrict__ dst =
        cache_buf + (size_t(slot) * size_t(num_kv_heads) + size_t(kh)) * row_bytes;
    kv_xform_store_head_8_contig_d256<DstFmt>(v, dst, lane);

    const size_t meta_idx = size_t(phys_page) * size_t(num_kv_heads) + size_t(kh);
    if (write_sealed && sealed_out != nullptr && lane == 0) {
        sealed_out[meta_idx] = 0u;
    }
    if (in_page == 0u && mu_buf != nullptr) {
        reinterpret_cast<uint4*>(mu_buf + meta_idx * size_t(kKvTransformHeadDim))[lane] =
            make_uint4(0u, 0u, 0u, 0u);
    }
}

// ============================================================================
// 4. Standalone Exact Page-Level Attention Reference Verification Kernel
// ============================================================================

template <KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(32)
void kv_attn_reference_transform_kernel(
    const float* __restrict__ q_in,
    const unsigned char* __restrict__ cache_k,
    const unsigned char* __restrict__ cache_v,
    const int32_t* __restrict__ page_table,
    const uint16_t* __restrict__ mu_k,
    const uint16_t* __restrict__ mu_v,
    const uint8_t* __restrict__ sealed_flags,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    float attn_scale,
    bool apply_hadamard,
    bool apply_bms,
    float* __restrict__ out) {
    const uint32_t qh = blockIdx.x;
    if (qh >= num_heads) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);

    const uint32_t gqa_ratio = num_heads / num_kv_heads;
    const int kh = static_cast<int>(qh / gqa_ratio);

    const float* __restrict__ qp = q_in + size_t(qh) * size_t(kKvTransformHeadDim);
    const float4 qa = reinterpret_cast<const float4*>(qp)[lane * 2 + 0];
    const float4 qb = reinterpret_cast<const float4*>(qp)[lane * 2 + 1];
    float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};

    if (apply_hadamard) {
        fwht_256_wave32_contiguous(qv, lane);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] *= attn_scale;
    }

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t num_pages = kv_pages_for_tokens(seq_len);
    for (uint32_t lp = 0u; lp < num_pages; ++lp) {
        const uint32_t page_start = lp << kKvTransformPageShift;
        const uint32_t rem = seq_len - page_start;
        const uint32_t n_tok = (rem < kKvTransformPageTokens) ? rem : kKvTransformPageTokens;
        const uint32_t phys_page = page_table
            ? static_cast<uint32_t>(page_table[lp])
            : lp;
        const size_t meta_idx = size_t(phys_page) * size_t(num_kv_heads) + size_t(kh);
        const bool is_sealed =
            apply_bms && (sealed_flags != nullptr) && (sealed_flags[meta_idx] != 0u) &&
            (mu_k != nullptr) && (mu_v != nullptr);

        const uint16_t* mu_k_ptr = is_sealed ? (mu_k + meta_idx * size_t(kKvTransformHeadDim)) : nullptr;
        const uint16_t* mu_v_ptr = is_sealed ? (mu_v + meta_idx * size_t(kKvTransformHeadDim)) : nullptr;

        kv_bms_attend_page_wave32<KFmt, VFmt>(
            phys_page, n_tok, kh, num_kv_heads,
            cache_k, cache_v, mu_k_ptr, mu_v_ptr,
            is_sealed, lane, qv, m, l, acc);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] *= inv_l;
    }
    if (apply_hadamard) {
        fwht_256_wave32_contiguous(acc, lane);
    }

    float* __restrict__ dst = out + size_t(qh) * size_t(kKvTransformHeadDim);
    reinterpret_cast<float4*>(dst)[lane * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    reinterpret_cast<float4*>(dst)[lane * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// ============================================================================
// Template Dispatch Helpers
// ============================================================================

template <KvFormat SrcFmt, bool FromBuffer>
void launch_seal_tensor(
    KvFormat dst_fmt,
    const unsigned char* src_buf,
    unsigned char* cache_buf,
    const int32_t* page_table,
    uint16_t* mu_out,
    uint8_t* sealed_out,
    uint32_t start_logical_page,
    uint32_t num_pages,
    uint32_t num_kv_heads,
    bool apply_hadamard,
    bool apply_bms,
    bool write_sealed,
    hipStream_t stream) {
    const dim3 grid(num_pages, num_kv_heads);
    const dim3 block(256);
    switch (dst_fmt) {
        case KvFormat::f16:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_kernel<SrcFmt, KvFormat::f16, FromBuffer>),
                grid, block, 0, stream,
                src_buf, cache_buf, page_table, mu_out, sealed_out,
                start_logical_page, num_kv_heads, apply_hadamard, apply_bms, write_sealed);
            break;
        case KvFormat::f32:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_kernel<SrcFmt, KvFormat::f32, FromBuffer>),
                grid, block, 0, stream,
                src_buf, cache_buf, page_table, mu_out, sealed_out,
                start_logical_page, num_kv_heads, apply_hadamard, apply_bms, write_sealed);
            break;
        case KvFormat::q8_0:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_kernel<SrcFmt, KvFormat::q8_0, FromBuffer>),
                grid, block, 0, stream,
                src_buf, cache_buf, page_table, mu_out, sealed_out,
                start_logical_page, num_kv_heads, apply_hadamard, apply_bms, write_sealed);
            break;
        case KvFormat::q4_0:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_kernel<SrcFmt, KvFormat::q4_0, FromBuffer>),
                grid, block, 0, stream,
                src_buf, cache_buf, page_table, mu_out, sealed_out,
                start_logical_page, num_kv_heads, apply_hadamard, apply_bms, write_sealed);
            break;
    }
    hip_check(hipGetLastError());
}

void launch_seal_inplace_tensor(
    KvFormat fmt,
    unsigned char* cache_buf,
    const int32_t* page_table,
    uint16_t* mu_out,
    uint8_t* sealed_out,
    uint32_t start_logical_page,
    uint32_t num_pages,
    uint32_t num_kv_heads,
    bool apply_hadamard,
    bool apply_bms,
    bool write_sealed,
    hipStream_t stream) {
    const dim3 grid(num_pages, num_kv_heads);
    const dim3 block(256);
    switch (fmt) {
        case KvFormat::f16:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_kernel<KvFormat::f16, KvFormat::f16, false>),
                grid, block, 0, stream,
                nullptr, cache_buf, page_table, mu_out, sealed_out,
                start_logical_page, num_kv_heads, apply_hadamard, apply_bms, write_sealed);
            break;
        case KvFormat::f32:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_kernel<KvFormat::f32, KvFormat::f32, false>),
                grid, block, 0, stream,
                nullptr, cache_buf, page_table, mu_out, sealed_out,
                start_logical_page, num_kv_heads, apply_hadamard, apply_bms, write_sealed);
            break;
        case KvFormat::q8_0:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_kernel<KvFormat::q8_0, KvFormat::q8_0, false>),
                grid, block, 0, stream,
                nullptr, cache_buf, page_table, mu_out, sealed_out,
                start_logical_page, num_kv_heads, apply_hadamard, apply_bms, write_sealed);
            break;
        case KvFormat::q4_0:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_kernel<KvFormat::q4_0, KvFormat::q4_0, false>),
                grid, block, 0, stream,
                nullptr, cache_buf, page_table, mu_out, sealed_out,
                start_logical_page, num_kv_heads, apply_hadamard, apply_bms, write_sealed);
            break;
    }
    hip_check(hipGetLastError());
}

void launch_seal_decode_if_full_tensor(
    KvFormat fmt,
    unsigned char* cache_buf,
    const int32_t* page_table,
    uint16_t* mu_out,
    uint8_t* sealed_out,
    const uint32_t* device_pos,
    uint32_t num_kv_heads,
    bool write_sealed,
    hipStream_t stream) {
    const dim3 grid(num_kv_heads);
    const dim3 block(256);
    switch (fmt) {
        case KvFormat::f16:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_decode_if_full_kernel<KvFormat::f16>),
                grid, block, 0, stream,
                cache_buf, page_table, mu_out, sealed_out, device_pos, num_kv_heads, write_sealed);
            break;
        case KvFormat::f32:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_decode_if_full_kernel<KvFormat::f32>),
                grid, block, 0, stream,
                cache_buf, page_table, mu_out, sealed_out, device_pos, num_kv_heads, write_sealed);
            break;
        case KvFormat::q8_0:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_decode_if_full_kernel<KvFormat::q8_0>),
                grid, block, 0, stream,
                cache_buf, page_table, mu_out, sealed_out, device_pos, num_kv_heads, write_sealed);
            break;
        case KvFormat::q4_0:
            hipLaunchKernelGGL(
                (kv_page_seal_bms_decode_if_full_kernel<KvFormat::q4_0>),
                grid, block, 0, stream,
                cache_buf, page_table, mu_out, sealed_out, device_pos, num_kv_heads, write_sealed);
            break;
    }
    hip_check(hipGetLastError());
}

void launch_append_single_tensor(
    KvFormat fmt,
    const float* src,
    unsigned char* cache_buf,
    const int32_t* page_table,
    uint16_t* mu_buf,
    uint8_t* sealed_out,
    uint32_t start_pos,
    const uint32_t* device_pos,
    uint32_t tokens,
    uint32_t num_kv_heads,
    bool apply_hadamard,
    bool write_sealed,
    hipStream_t stream) {
    const dim3 grid(tokens, num_kv_heads);
    const dim3 block(32);
    switch (fmt) {
        case KvFormat::f16:
            hipLaunchKernelGGL(
                (kv_append_unsealed_single_tensor_kernel<KvFormat::f16>),
                grid, block, 0, stream,
                src, cache_buf, page_table, mu_buf, sealed_out,
                start_pos, device_pos, num_kv_heads, apply_hadamard, write_sealed);
            break;
        case KvFormat::f32:
            hipLaunchKernelGGL(
                (kv_append_unsealed_single_tensor_kernel<KvFormat::f32>),
                grid, block, 0, stream,
                src, cache_buf, page_table, mu_buf, sealed_out,
                start_pos, device_pos, num_kv_heads, apply_hadamard, write_sealed);
            break;
        case KvFormat::q8_0:
            hipLaunchKernelGGL(
                (kv_append_unsealed_single_tensor_kernel<KvFormat::q8_0>),
                grid, block, 0, stream,
                src, cache_buf, page_table, mu_buf, sealed_out,
                start_pos, device_pos, num_kv_heads, apply_hadamard, write_sealed);
            break;
        case KvFormat::q4_0:
            hipLaunchKernelGGL(
                (kv_append_unsealed_single_tensor_kernel<KvFormat::q4_0>),
                grid, block, 0, stream,
                src, cache_buf, page_table, mu_buf, sealed_out,
                start_pos, device_pos, num_kv_heads, apply_hadamard, write_sealed);
            break;
    }
    hip_check(hipGetLastError());
}

void launch_append_unsealed_impl(
    const float* k_src,
    const float* v_src,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t start_pos,
    const uint32_t* device_pos,
    uint32_t tokens,
    hipStream_t stream) {
    require(k_src != nullptr && v_src != nullptr, "append_unsealed: null k_src/v_src");
    require(kv_cache.cache_k != nullptr && kv_cache.cache_v != nullptr, "append_unsealed: null cache_k/v");
    require(kv_cache.num_kv_heads > 0u, "append_unsealed: num_kv_heads must be > 0");
    if (tokens == 0u) return;

    const int32_t* pt = session_page_table_ptr(kv_cache);
    auto* ck = static_cast<unsigned char*>(kv_cache.cache_k);
    auto* cv = static_cast<unsigned char*>(kv_cache.cache_v);
    const bool apply_hadamard = mode.has_hadamard();
    const dim3 grid(tokens, kv_cache.num_kv_heads);
    const dim3 block(32);

    // Single fused launch for all 5 canonical KV format pairs.
    if (kv_cache.k_fmt == KvFormat::f16 && kv_cache.v_fmt == KvFormat::f16) {
        hipLaunchKernelGGL(
            (kv_append_unsealed_transform_kernel<KvFormat::f16, KvFormat::f16>),
            grid, block, 0, stream,
            k_src, v_src, ck, cv, pt, bms_meta.mu_k, bms_meta.mu_v, bms_meta.sealed,
            start_pos, device_pos, kv_cache.num_kv_heads, apply_hadamard);
        hip_check(hipGetLastError());
        return;
    }
    if (kv_cache.k_fmt == KvFormat::q8_0 && kv_cache.v_fmt == KvFormat::q8_0) {
        hipLaunchKernelGGL(
            (kv_append_unsealed_transform_kernel<KvFormat::q8_0, KvFormat::q8_0>),
            grid, block, 0, stream,
            k_src, v_src, ck, cv, pt, bms_meta.mu_k, bms_meta.mu_v, bms_meta.sealed,
            start_pos, device_pos, kv_cache.num_kv_heads, apply_hadamard);
        hip_check(hipGetLastError());
        return;
    }
    if (kv_cache.k_fmt == KvFormat::q8_0 && kv_cache.v_fmt == KvFormat::q4_0) {
        hipLaunchKernelGGL(
            (kv_append_unsealed_transform_kernel<KvFormat::q8_0, KvFormat::q4_0>),
            grid, block, 0, stream,
            k_src, v_src, ck, cv, pt, bms_meta.mu_k, bms_meta.mu_v, bms_meta.sealed,
            start_pos, device_pos, kv_cache.num_kv_heads, apply_hadamard);
        hip_check(hipGetLastError());
        return;
    }
    if (kv_cache.k_fmt == KvFormat::q4_0 && kv_cache.v_fmt == KvFormat::q4_0) {
        hipLaunchKernelGGL(
            (kv_append_unsealed_transform_kernel<KvFormat::q4_0, KvFormat::q4_0>),
            grid, block, 0, stream,
            k_src, v_src, ck, cv, pt, bms_meta.mu_k, bms_meta.mu_v, bms_meta.sealed,
            start_pos, device_pos, kv_cache.num_kv_heads, apply_hadamard);
        hip_check(hipGetLastError());
        return;
    }
    if (kv_cache.k_fmt == KvFormat::f32 && kv_cache.v_fmt == KvFormat::f32) {
        hipLaunchKernelGGL(
            (kv_append_unsealed_transform_kernel<KvFormat::f32, KvFormat::f32>),
            grid, block, 0, stream,
            k_src, v_src, ck, cv, pt, bms_meta.mu_k, bms_meta.mu_v, bms_meta.sealed,
            start_pos, device_pos, kv_cache.num_kv_heads, apply_hadamard);
        hip_check(hipGetLastError());
        return;
    }

    // Fallback for any other mixed format pair.
    launch_append_single_tensor(
        kv_cache.k_fmt, k_src, ck, pt, bms_meta.mu_k, bms_meta.sealed,
        start_pos, device_pos, tokens, kv_cache.num_kv_heads, apply_hadamard, false, stream);
    launch_append_single_tensor(
        kv_cache.v_fmt, v_src, cv, pt, bms_meta.mu_v, bms_meta.sealed,
        start_pos, device_pos, tokens, kv_cache.num_kv_heads, apply_hadamard, true, stream);
}

template <KvFormat KFmt>
void dispatch_attn_ref_vfmt(
    KvFormat v_fmt,
    const float* q_in,
    const unsigned char* cache_k,
    const unsigned char* cache_v,
    const int32_t* page_table,
    const uint16_t* mu_k,
    const uint16_t* mu_v,
    const uint8_t* sealed_flags,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    float attn_scale,
    bool apply_hadamard,
    bool apply_bms,
    float* out,
    hipStream_t stream) {
    const dim3 grid(num_heads);
    const dim3 block(32);
    switch (v_fmt) {
        case KvFormat::f16:
            hipLaunchKernelGGL(
                (kv_attn_reference_transform_kernel<KFmt, KvFormat::f16>),
                grid, block, 0, stream,
                q_in, cache_k, cache_v, page_table, mu_k, mu_v, sealed_flags,
                seq_len, num_heads, num_kv_heads, attn_scale, apply_hadamard, apply_bms, out);
            break;
        case KvFormat::f32:
            hipLaunchKernelGGL(
                (kv_attn_reference_transform_kernel<KFmt, KvFormat::f32>),
                grid, block, 0, stream,
                q_in, cache_k, cache_v, page_table, mu_k, mu_v, sealed_flags,
                seq_len, num_heads, num_kv_heads, attn_scale, apply_hadamard, apply_bms, out);
            break;
        case KvFormat::q8_0:
            hipLaunchKernelGGL(
                (kv_attn_reference_transform_kernel<KFmt, KvFormat::q8_0>),
                grid, block, 0, stream,
                q_in, cache_k, cache_v, page_table, mu_k, mu_v, sealed_flags,
                seq_len, num_heads, num_kv_heads, attn_scale, apply_hadamard, apply_bms, out);
            break;
        case KvFormat::q4_0:
            hipLaunchKernelGGL(
                (kv_attn_reference_transform_kernel<KFmt, KvFormat::q4_0>),
                grid, block, 0, stream,
                q_in, cache_k, cache_v, page_table, mu_k, mu_v, sealed_flags,
                seq_len, num_heads, num_kv_heads, attn_scale, apply_hadamard, apply_bms, out);
            break;
    }
    hip_check(hipGetLastError());
}

} // namespace

// ============================================================================
// Public Host API Definitions
// ============================================================================

void kv_page_seal_bms_from_f32(
    const float* k_src,
    const float* v_src,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t start_logical_page,
    uint32_t num_pages,
    hipStream_t stream) {
    require(k_src != nullptr && v_src != nullptr, "seal_from_f32: null k_src/v_src");
    require(kv_cache.cache_k != nullptr && kv_cache.cache_v != nullptr, "seal_from_f32: null cache_k/v");
    require(kv_cache.num_kv_heads > 0u, "seal_from_f32: num_kv_heads must be > 0");
    if (mode.has_bms()) {
        require(bms_meta.mu_k != nullptr && bms_meta.mu_v != nullptr && bms_meta.sealed != nullptr,
                "seal_from_f32: BMS mode requires non-null mu_k, mu_v, sealed");
    }
    if (num_pages == 0u) return;

    const int32_t* pt = session_page_table_ptr(kv_cache);
    launch_seal_tensor<KvFormat::f32, true>(
        kv_cache.k_fmt,
        reinterpret_cast<const unsigned char*>(k_src),
        static_cast<unsigned char*>(kv_cache.cache_k),
        pt, bms_meta.mu_k, bms_meta.sealed,
        start_logical_page, num_pages, kv_cache.num_kv_heads,
        mode.has_hadamard(), mode.has_bms(), false, stream);
    launch_seal_tensor<KvFormat::f32, true>(
        kv_cache.v_fmt,
        reinterpret_cast<const unsigned char*>(v_src),
        static_cast<unsigned char*>(kv_cache.cache_v),
        pt, bms_meta.mu_v, bms_meta.sealed,
        start_logical_page, num_pages, kv_cache.num_kv_heads,
        mode.has_hadamard(), mode.has_bms(), true, stream);
}

void kv_page_seal_bms_from_f16(
    const uint16_t* k_src,
    const uint16_t* v_src,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t start_logical_page,
    uint32_t num_pages,
    hipStream_t stream) {
    require(k_src != nullptr && v_src != nullptr, "seal_from_f16: null k_src/v_src");
    require(kv_cache.cache_k != nullptr && kv_cache.cache_v != nullptr, "seal_from_f16: null cache_k/v");
    require(kv_cache.num_kv_heads > 0u, "seal_from_f16: num_kv_heads must be > 0");
    if (mode.has_bms()) {
        require(bms_meta.mu_k != nullptr && bms_meta.mu_v != nullptr && bms_meta.sealed != nullptr,
                "seal_from_f16: BMS mode requires non-null mu_k, mu_v, sealed");
    }
    if (num_pages == 0u) return;

    const int32_t* pt = session_page_table_ptr(kv_cache);
    launch_seal_tensor<KvFormat::f16, true>(
        kv_cache.k_fmt,
        reinterpret_cast<const unsigned char*>(k_src),
        static_cast<unsigned char*>(kv_cache.cache_k),
        pt, bms_meta.mu_k, bms_meta.sealed,
        start_logical_page, num_pages, kv_cache.num_kv_heads,
        mode.has_hadamard(), mode.has_bms(), false, stream);
    launch_seal_tensor<KvFormat::f16, true>(
        kv_cache.v_fmt,
        reinterpret_cast<const unsigned char*>(v_src),
        static_cast<unsigned char*>(kv_cache.cache_v),
        pt, bms_meta.mu_v, bms_meta.sealed,
        start_logical_page, num_pages, kv_cache.num_kv_heads,
        mode.has_hadamard(), mode.has_bms(), true, stream);
}

void kv_page_seal_bms_inplace(
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t start_logical_page,
    uint32_t num_pages,
    bool apply_hadamard_on_read,
    hipStream_t stream) {
    require(kv_cache.cache_k != nullptr && kv_cache.cache_v != nullptr, "seal_inplace: null cache_k/v");
    require(kv_cache.num_kv_heads > 0u, "seal_inplace: num_kv_heads must be > 0");
    if (mode.has_bms()) {
        require(bms_meta.mu_k != nullptr && bms_meta.mu_v != nullptr && bms_meta.sealed != nullptr,
                "seal_inplace: BMS mode requires non-null mu_k, mu_v, sealed");
    }
    if (num_pages == 0u) return;

    const bool do_hadamard = apply_hadamard_on_read && mode.has_hadamard();
    if (!do_hadamard && !mode.has_bms()) {
        return;
    }

    const int32_t* pt = session_page_table_ptr(kv_cache);
    launch_seal_inplace_tensor(
        kv_cache.k_fmt,
        static_cast<unsigned char*>(kv_cache.cache_k),
        pt, bms_meta.mu_k, bms_meta.sealed,
        start_logical_page, num_pages, kv_cache.num_kv_heads,
        do_hadamard, mode.has_bms(), false, stream);
    launch_seal_inplace_tensor(
        kv_cache.v_fmt,
        static_cast<unsigned char*>(kv_cache.cache_v),
        pt, bms_meta.mu_v, bms_meta.sealed,
        start_logical_page, num_pages, kv_cache.num_kv_heads,
        do_hadamard, mode.has_bms(), true, stream);
}

void kv_page_seal_bms_decode_if_full(
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    const uint32_t* device_pos,
    hipStream_t stream) {
    if (!mode.has_bms()) return;
    require(device_pos != nullptr, "seal_decode_if_full: null device_pos");
    require(kv_cache.cache_k != nullptr && kv_cache.cache_v != nullptr,
            "seal_decode_if_full: null cache_k/v");
    require(bms_meta.mu_k != nullptr && bms_meta.mu_v != nullptr && bms_meta.sealed != nullptr,
            "seal_decode_if_full: BMS mode requires non-null mu_k, mu_v, sealed");
    require(kv_cache.num_kv_heads > 0u, "seal_decode_if_full: num_kv_heads must be > 0");

    const int32_t* pt = session_page_table_ptr(kv_cache);
    launch_seal_decode_if_full_tensor(
        kv_cache.k_fmt,
        static_cast<unsigned char*>(kv_cache.cache_k),
        pt, bms_meta.mu_k, bms_meta.sealed, device_pos, kv_cache.num_kv_heads, false, stream);
    launch_seal_decode_if_full_tensor(
        kv_cache.v_fmt,
        static_cast<unsigned char*>(kv_cache.cache_v),
        pt, bms_meta.mu_v, bms_meta.sealed, device_pos, kv_cache.num_kv_heads, true, stream);
}

void kv_append_unsealed_transform_prefill(
    const float* k_src,
    const float* v_src,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t start_pos,
    uint32_t tokens,
    hipStream_t stream) {
    launch_append_unsealed_impl(
        k_src, v_src, kv_cache, bms_meta, mode, start_pos, nullptr, tokens, stream);
}

void kv_append_unsealed_transform_decode(
    const float* k_src,
    const float* v_src,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    const uint32_t* device_pos,
    hipStream_t stream) {
    require(device_pos != nullptr, "append_unsealed_decode: null device_pos");
    launch_append_unsealed_impl(
        k_src, v_src, kv_cache, bms_meta, mode, 0u, device_pos, 1u, stream);
}

void kv_attn_reference_transform(
    const float* q_in,
    const KvTransformCacheView& kv_cache,
    const KvBmsMetaView& bms_meta,
    KvTransformMode mode,
    uint32_t seq_len,
    float* out,
    int num_heads,
    float attn_scale,
    hipStream_t stream) {
    require(q_in != nullptr && out != nullptr, "attn_ref: null q_in/out");
    require(kv_cache.cache_k != nullptr && kv_cache.cache_v != nullptr, "attn_ref: null cache_k/v");
    require(num_heads > 0 && kv_cache.num_kv_heads > 0u &&
            (uint32_t(num_heads) % kv_cache.num_kv_heads == 0u),
            "attn_ref: num_heads must be a positive multiple of num_kv_heads");
    if (seq_len == 0u) return;

    const int32_t* pt = session_page_table_ptr(kv_cache);
    const auto* ck = static_cast<const unsigned char*>(kv_cache.cache_k);
    const auto* cv = static_cast<const unsigned char*>(kv_cache.cache_v);
    const bool apply_hadamard = mode.has_hadamard();
    const bool apply_bms = mode.has_bms();

    switch (kv_cache.k_fmt) {
        case KvFormat::f16:
            dispatch_attn_ref_vfmt<KvFormat::f16>(
                kv_cache.v_fmt, q_in, ck, cv, pt, bms_meta.mu_k, bms_meta.mu_v, bms_meta.sealed,
                seq_len, uint32_t(num_heads), kv_cache.num_kv_heads, attn_scale,
                apply_hadamard, apply_bms, out, stream);
            break;
        case KvFormat::f32:
            dispatch_attn_ref_vfmt<KvFormat::f32>(
                kv_cache.v_fmt, q_in, ck, cv, pt, bms_meta.mu_k, bms_meta.mu_v, bms_meta.sealed,
                seq_len, uint32_t(num_heads), kv_cache.num_kv_heads, attn_scale,
                apply_hadamard, apply_bms, out, stream);
            break;
        case KvFormat::q8_0:
            dispatch_attn_ref_vfmt<KvFormat::q8_0>(
                kv_cache.v_fmt, q_in, ck, cv, pt, bms_meta.mu_k, bms_meta.mu_v, bms_meta.sealed,
                seq_len, uint32_t(num_heads), kv_cache.num_kv_heads, attn_scale,
                apply_hadamard, apply_bms, out, stream);
            break;
        case KvFormat::q4_0:
            dispatch_attn_ref_vfmt<KvFormat::q4_0>(
                kv_cache.v_fmt, q_in, ck, cv, pt, bms_meta.mu_k, bms_meta.mu_v, bms_meta.sealed,
                seq_len, uint32_t(num_heads), kv_cache.num_kv_heads, attn_scale,
                apply_hadamard, apply_bms, out, stream);
            break;
    }
}

void kv_transform_fwht_256_run_gpu(
    const float* in_vec,
    float* out_vec,
    uint32_t num_vectors,
    bool use_strided_layout,
    hipStream_t stream) {
    require(in_vec != nullptr && out_vec != nullptr, "fwht_256_run_gpu: null buffer");
    if (num_vectors == 0u) return;

    const dim3 grid(num_vectors);
    const dim3 block(32);
    if (use_strided_layout) {
        hipLaunchKernelGGL(
            (kv_transform_fwht_256_kernel<true>),
            grid, block, 0, stream,
            in_vec, out_vec, num_vectors);
    } else {
        hipLaunchKernelGGL(
            (kv_transform_fwht_256_kernel<false>),
            grid, block, 0, stream,
            in_vec, out_vec, num_vectors);
    }
    hip_check(hipGetLastError());
}

} // namespace g4::qwen4
