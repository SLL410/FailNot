#include "g4/kv_quant.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace g4::gpu {
namespace {

void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("kv_quant HIP: ") + hipGetErrorString(e));
}

void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(std::string("kv_quant: ") + msg);
}

__device__ __forceinline__ float wave_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float wave_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 32);
    return v;
}

// Store 1 single head vector of length `dim` (256 or 512) using 1 wave per 32-element block.
// Requires blockDim.x == 256 (8 waves = 256 elems; dim=512 loops twice).
template<KvFormat Fmt>
__device__ __forceinline__ void store_head_row(const float* __restrict__ src,
                                               unsigned char* __restrict__ dst,
                                               int dim) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int passes = dim >> 8; // 1 for 256, 2 for 512
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        const int blk = (p << 3) + wave;
        const float v = src[d];
        if constexpr (Fmt == KvFormat::f32) {
            reinterpret_cast<float*>(dst)[d] = v;
        } else if constexpr (Fmt == KvFormat::f16) {
            reinterpret_cast<__half*>(dst)[d] = __float2half_rn(v);
        } else if constexpr (Fmt == KvFormat::q8_0) {
            const float amax = wave_max(fabsf(v));
            const __half hs = __float2half_rn(amax > 0.f ? amax * (1.f / 127.f) : 0.f);
            const float rs = __half2float(hs);
            const float inv = rs > 0.f ? (1.f / rs) : 0.f;
            int q = __float2int_rn(v * inv);
            q = max(-127, min(127, q));
            reinterpret_cast<int8_t*>(dst)[d] = static_cast<int8_t>(q);
            if (lane == 0) reinterpret_cast<__half*>(dst + dim)[blk] = hs;
        } else if constexpr (Fmt == KvFormat::q4_0) {
            const float amax = wave_max(fabsf(v));
            const __half hs = __float2half_rn(amax > 0.f ? amax * (1.f / 7.f) : 0.f);
            const float rs = __half2float(hs);
            const float inv = rs > 0.f ? (1.f / rs) : 0.f;
            int q = __float2int_rn(v * inv);
            q = max(-7, min(7, q)) + 8;
            const int q_hi = __shfl_down(q, 1, 32);
            if ((lane & 1) == 0) {
                dst[(blk << 4) + (lane >> 1)] = static_cast<uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
            }
            if (lane == 0) reinterpret_cast<__half*>(dst + (dim >> 1))[blk] = hs;
        }
    }
}

// Load element `d` (within 32-element block `d >> 5`) from quantized head row.
template<KvFormat Fmt>
__device__ __forceinline__ float load_head_elem(const unsigned char* __restrict__ row,
                                                int dim, int d) {
    if constexpr (Fmt == KvFormat::f32) {
        return reinterpret_cast<const float*>(row)[d];
    } else if constexpr (Fmt == KvFormat::f16) {
        return __half2float(reinterpret_cast<const __half*>(row)[d]);
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const float s = __half2float(reinterpret_cast<const __half*>(row + dim)[d >> 5]);
        return float(reinterpret_cast<const int8_t*>(row)[d]) * s;
    } else { // q4_0
        const float s = __half2float(reinterpret_cast<const __half*>(row + (dim >> 1))[d >> 5]);
        const uint8_t b = row[d >> 1];
        const int q = ((d & 1) ? int(b >> 4) : int(b & 0xFu)) - 8;
        return float(q) * s;
    }
}

template<KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(256)
void kv_store_prefill_kernel(const float* __restrict__ k, const float* __restrict__ v,
                             unsigned char* __restrict__ ck, unsigned char* __restrict__ cv,
                             int kv_heads, int head_dim, uint32_t start_pos,
                             uint32_t capacity, bool ring,
                             const int32_t* __restrict__ page_table) {
    const int tok = blockIdx.x;
    const int kh = blockIdx.y;
    const uint32_t pos = start_pos + uint32_t(tok);
    const uint32_t slot = page_table
        ? ((uint32_t(page_table[pos >> kKvPageShift]) << kKvPageShift) | (pos & kKvPageMask))
        : (ring ? (pos % capacity) : pos);
    const size_t src_off = (size_t(tok) * kv_heads + kh) * head_dim;
    const size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(head_dim));
    const size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(head_dim));
    const size_t k_dst_off = (size_t(slot) * kv_heads + kh) * k_row_bytes;
    const size_t v_dst_off = (size_t(slot) * kv_heads + kh) * v_row_bytes;
    store_head_row<KFmt>(k + src_off, ck + k_dst_off, head_dim);
    store_head_row<VFmt>(v + src_off, cv + v_dst_off, head_dim);
}

struct ByteOffsets4 { int64_t o[4]; };
struct Sessions4 { uint32_t s[4]; };

template<KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(256)
void kv_store_decode_kernel(const float* __restrict__ k, const float* __restrict__ v,
                            unsigned char* __restrict__ ck, unsigned char* __restrict__ cv,
                            const uint32_t* __restrict__ positions,
                            int kv_heads, int head_dim, uint32_t capacity, bool ring,
                            ByteOffsets4 k_offs, ByteOffsets4 v_offs,
                            const int32_t* __restrict__ page_table,
                            uint32_t page_table_stride, Sessions4 sessions) {
    const int row = blockIdx.x;
    const int kh = blockIdx.y;
    const uint32_t pos = positions[row];
    const uint32_t slot = page_table
        ? ((uint32_t(page_table[size_t(sessions.s[row]) * page_table_stride + (pos >> kKvPageShift)]) << kKvPageShift) | (pos & kKvPageMask))
        : (ring ? (pos % capacity) : pos);
    const size_t src_off = (size_t(row) * kv_heads + kh) * head_dim;
    const size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(head_dim));
    const size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(head_dim));
    unsigned char* dst_k = ck + (page_table ? 0 : k_offs.o[row]) + (size_t(slot) * kv_heads + kh) * k_row_bytes;
    unsigned char* dst_v = cv + (page_table ? 0 : v_offs.o[row]) + (size_t(slot) * kv_heads + kh) * v_row_bytes;
    store_head_row<KFmt>(k + src_off, dst_k, head_dim);
    store_head_row<VFmt>(v + src_off, dst_v, head_dim);
}

// Zero-barrier wave32 split-K GQA decode attention:
//  - Global (Dim=512, Gqa=8, kv_heads=2): 128 threads (4 waves/CTA), each wave owns
//    2 query heads and 16 blocks of 32 elements (lane = elem % 32). Zero __syncthreads()!
//  - Local  (Dim=256, Gqa=2, kv_heads=8):  32 threads (1 wave/CTA), wave owns
//    2 query heads and 8 blocks of 32 elements. Zero __syncthreads()!
template<KvFormat KFmt, KvFormat VFmt, int Dim, int WavesPerCta>
__global__ __launch_bounds__(WavesPerCta * 32)
void decode_attn_quant_split(const float* __restrict__ q,
                             const unsigned char* __restrict__ ck,
                             const unsigned char* __restrict__ cv,
                             const uint32_t* __restrict__ positions,
                             float* __restrict__ partials,
                             int kv_heads, uint32_t capacity, uint32_t window,
                             bool ring, int splits,
                             ByteOffsets4 k_offs, ByteOffsets4 v_offs,
                             const int32_t* __restrict__ page_table,
                             uint32_t page_table_stride, Sessions4 sessions) {
    constexpr int Blocks = Dim / 32; // 8 (local) or 16 (global)
    constexpr int HeadsPerWave = 2;

    const int split = blockIdx.x;
    const int kh = blockIdx.y;
    const int row = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int qh0 = kh * (WavesPerCta * HeadsPerWave) + wave * HeadsPerWave;

    const uint32_t pos = positions[row];
    const uint32_t kv_end = pos + 1;
    const uint32_t kv_begin = (window > 0 && kv_end > window) ? (kv_end - window) : 0u;
    const uint32_t total_len = kv_end - kv_begin;
    const uint32_t chunk = (total_len + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t s_begin = kv_begin + uint32_t(split) * chunk;
    const uint32_t s_end = min(kv_end, s_begin + chunk);

    const size_t part_stride = size_t(Dim + 2);

    if (s_begin >= s_end) {
        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < HeadsPerWave; ++h) {
                float* dst = partials + ((size_t(row) * 16 + (qh0 + h)) * splits + split) * part_stride;
                dst[0] = -INFINITY;
                dst[1] = 0.f;
            }
        }
        return;
    }

    float q0[Blocks], q1[Blocks];
    float acc0[Blocks], acc1[Blocks];
    const float* qrow0 = q + (size_t(row) * 16 + qh0) * Dim;
    const float* qrow1 = qrow0 + Dim;
    #pragma unroll
    for (int b = 0; b < Blocks; ++b) {
        const int d = (b << 5) + lane;
        q0[b] = qrow0[d];
        q1[b] = qrow1[d];
        acc0[b] = 0.f;
        acc1[b] = 0.f;
    }
    float m0 = -INFINITY, l0 = 0.f;
    float m1 = -INFINITY, l1 = 0.f;

    const size_t k_row_bytes = kv_head_row_bytes(KFmt, uint32_t(Dim));
    const size_t v_row_bytes = kv_head_row_bytes(VFmt, uint32_t(Dim));
    const size_t k_tok_bytes = size_t(kv_heads) * k_row_bytes;
    const size_t v_tok_bytes = size_t(kv_heads) * v_row_bytes;
    const int32_t* __restrict__ pt = page_table
        ? (page_table + size_t(sessions.s[row]) * page_table_stride)
        : nullptr;
    const unsigned char* base_k = ck + (pt ? 0 : k_offs.o[row]) + size_t(kh) * k_row_bytes;
    const unsigned char* base_v = cv + (pt ? 0 : v_offs.o[row]) + size_t(kh) * v_row_bytes;

    for (uint32_t t = s_begin; t < s_end; ++t) {
        const uint32_t slot = pt
            ? ((uint32_t(pt[t >> kKvPageShift]) << kKvPageShift) | (t & kKvPageMask))
            : (ring ? (t % capacity) : t);
        const unsigned char* krow = base_k + size_t(slot) * k_tok_bytes;
        float dot0 = 0.f, dot1 = 0.f;
        #pragma unroll
        for (int b = 0; b < Blocks; ++b) {
            const float kv = load_head_elem<KFmt>(krow, Dim, (b << 5) + lane);
            dot0 = fmaf(q0[b], kv, dot0);
            dot1 = fmaf(q1[b], kv, dot1);
        }
        dot0 = wave_sum(dot0);
        dot1 = wave_sum(dot1);

        const float m0_new = fmaxf(m0, dot0);
        const float a0 = isinf(m0) ? 0.f : expf(m0 - m0_new);
        const float p0 = expf(dot0 - m0_new);
        m0 = m0_new;
        l0 = fmaf(l0, a0, p0);

        const float m1_new = fmaxf(m1, dot1);
        const float a1 = isinf(m1) ? 0.f : expf(m1 - m1_new);
        const float p1 = expf(dot1 - m1_new);
        m1 = m1_new;
        l1 = fmaf(l1, a1, p1);

        const unsigned char* vrow = base_v + size_t(slot) * v_tok_bytes;
        #pragma unroll
        for (int b = 0; b < Blocks; ++b) {
            const float vv = load_head_elem<VFmt>(vrow, Dim, (b << 5) + lane);
            acc0[b] = fmaf(acc0[b], a0, p0 * vv);
            acc1[b] = fmaf(acc1[b], a1, p1 * vv);
        }
    }

    float* dst0 = partials + ((size_t(row) * 16 + qh0) * splits + split) * part_stride;
    float* dst1 = partials + ((size_t(row) * 16 + (qh0 + 1)) * splits + split) * part_stride;
    if (lane == 0) {
        dst0[0] = m0; dst0[1] = l0;
        dst1[0] = m1; dst1[1] = l1;
    }
    #pragma unroll
    for (int b = 0; b < Blocks; ++b) {
        const int d = (b << 5) + lane;
        dst0[2 + d] = acc0[b];
        dst1[2 + d] = acc1[b];
    }
}

template<int Dim>
__global__ __launch_bounds__(256)
void decode_attn_quant_reduce(const float* __restrict__ partials,
                              float* __restrict__ out,
                              int splits) {
    constexpr int Passes = Dim / 256;
    const int qh = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t part_stride = size_t(Dim + 2);
    const float* base = partials + (size_t(row) * 16 + qh) * splits * part_stride;

    float m_max = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float ms = base[size_t(s) * part_stride];
        if (ms > m_max) m_max = ms;
    }

    float acc[Passes];
    #pragma unroll
    for (int p = 0; p < Passes; ++p) acc[p] = 0.f;
    float l_sum = 0.f;
    for (int s = 0; s < splits; ++s) {
        const float* ps = base + size_t(s) * part_stride;
        const float ms = ps[0];
        const float ls = ps[1];
        if (ls > 0.f && isfinite(ms)) {
            const float w = expf(ms - m_max);
            l_sum += ls * w;
            #pragma unroll
            for (int p = 0; p < Passes; ++p)
                acc[p] = fmaf(ps[2 + (p << 8) + tid], w, acc[p]);
        }
    }

    const float inv_l = (l_sum > 0.f) ? (1.f / l_sum) : 0.f;
    float* dst = out + (size_t(row) * 16 + qh) * Dim;
    #pragma unroll
    for (int p = 0; p < Passes; ++p)
        dst[(p << 8) + tid] = acc[p] * inv_l;
}

template<KvFormat KFmt, KvFormat VFmt>
void launch_store_prefill(const float* k, const float* v, void* ck, void* cv,
                          int kv_heads, int head_dim, uint32_t start_pos, int tokens,
                          uint32_t capacity, bool ring, hipStream_t stream,
                          const int32_t* page_table) {
    kv_store_prefill_kernel<KFmt, VFmt><<<dim3(tokens, kv_heads), 256, 0, stream>>>(
        k, v, static_cast<unsigned char*>(ck), static_cast<unsigned char*>(cv),
        kv_heads, head_dim, start_pos, capacity, ring, page_table);
    check(hipGetLastError());
}

template<KvFormat KFmt, KvFormat VFmt>
void launch_store_decode(const float* k, const float* v, void* ck, void* cv,
                         const uint32_t* pos, const KvStoreDecodeParams& p,
                         hipStream_t stream) {
    ByteOffsets4 ko{{p.cache_k_byte_offsets[0], p.cache_k_byte_offsets[1],
                     p.cache_k_byte_offsets[2], p.cache_k_byte_offsets[3]}};
    ByteOffsets4 vo{{p.cache_v_byte_offsets[0], p.cache_v_byte_offsets[1],
                     p.cache_v_byte_offsets[2], p.cache_v_byte_offsets[3]}};
    Sessions4 sess{{p.sessions[0], p.sessions[1], p.sessions[2], p.sessions[3]}};
    kv_store_decode_kernel<KFmt, VFmt><<<dim3(p.batch, p.kv_heads), 256, 0, stream>>>(
        k, v, static_cast<unsigned char*>(ck), static_cast<unsigned char*>(cv),
        pos, p.kv_heads, p.head_dim, p.capacity, p.ring, ko, vo,
        p.page_table, p.page_table_stride, sess);
    check(hipGetLastError());
}

template<KvFormat KFmt, KvFormat VFmt>
void launch_decode_attn(const float* q, const void* ck, const void* cv,
                        const uint32_t* pos, float* out, float* partials,
                        const DecodeAttnQuantParams& p, int splits, hipStream_t stream) {
    ByteOffsets4 ko{{p.cache_k_byte_offsets[0], p.cache_k_byte_offsets[1],
                     p.cache_k_byte_offsets[2], p.cache_k_byte_offsets[3]}};
    ByteOffsets4 vo{{p.cache_v_byte_offsets[0], p.cache_v_byte_offsets[1],
                     p.cache_v_byte_offsets[2], p.cache_v_byte_offsets[3]}};
    Sessions4 sess{{p.sessions[0], p.sessions[1], p.sessions[2], p.sessions[3]}};
    const auto* ckb = static_cast<const unsigned char*>(ck);
    const auto* cvb = static_cast<const unsigned char*>(cv);
    if (p.head_dim == 512) {
        decode_attn_quant_split<KFmt, VFmt, 512, 4><<<dim3(splits, p.kv_heads, p.batch), 128, 0, stream>>>(
            q, ckb, cvb, pos, partials, p.kv_heads, p.capacity, p.window, p.ring, splits, ko, vo,
            p.page_table, p.page_table_stride, sess);
        check(hipGetLastError());
        decode_attn_quant_reduce<512><<<dim3(16, p.batch), 256, 0, stream>>>(partials, out, splits);
    } else {
        decode_attn_quant_split<KFmt, VFmt, 256, 1><<<dim3(splits, p.kv_heads, p.batch), 32, 0, stream>>>(
            q, ckb, cvb, pos, partials, p.kv_heads, p.capacity, p.window, p.ring, splits, ko, vo,
            p.page_table, p.page_table_stride, sess);
        check(hipGetLastError());
        decode_attn_quant_reduce<256><<<dim3(16, p.batch), 256, 0, stream>>>(partials, out, splits);
    }
    check(hipGetLastError());
}

template<class Fn>
void dispatch_kv_pair(KvFormat k_fmt, KvFormat v_fmt, Fn&& fn) {
    auto dispatch_v = [&](auto k_tag) {
        constexpr KvFormat K = decltype(k_tag)::value;
        switch (v_fmt) {
            case KvFormat::f16:  fn.template operator()<K, KvFormat::f16>();  break;
            case KvFormat::q8_0: fn.template operator()<K, KvFormat::q8_0>(); break;
            case KvFormat::q4_0: fn.template operator()<K, KvFormat::q4_0>(); break;
            case KvFormat::f32:  fn.template operator()<K, KvFormat::f32>();  break;
        }
    };
    switch (k_fmt) {
        case KvFormat::f16:  dispatch_v(std::integral_constant<KvFormat, KvFormat::f16>{});  break;
        case KvFormat::q8_0: dispatch_v(std::integral_constant<KvFormat, KvFormat::q8_0>{}); break;
        case KvFormat::q4_0: dispatch_v(std::integral_constant<KvFormat, KvFormat::q4_0>{}); break;
        case KvFormat::f32:  dispatch_v(std::integral_constant<KvFormat, KvFormat::f32>{});  break;
    }
}

} // namespace

void kv_store_prefill_quant(const float* k, const float* v,
                            void* cache_k, void* cache_v,
                            KvFormat k_fmt, KvFormat v_fmt,
                            int kv_heads, int head_dim,
                            uint32_t start_pos, int tokens,
                            uint32_t capacity, bool ring,
                            hipStream_t stream,
                            const int32_t* page_table) {
    require(k && v && cache_k && cache_v, "null pointer");
    require(tokens > 0 && kv_heads > 0 && (head_dim == 256 || head_dim == 512) && capacity > 0, "invalid shape");
    require(!page_table || !ring, "paged KV does not support ring mode");
    dispatch_kv_pair(k_fmt, v_fmt, [&]<KvFormat K, KvFormat V>() {
        launch_store_prefill<K, V>(k, v, cache_k, cache_v, kv_heads, head_dim, start_pos, tokens, capacity, ring, stream, page_table);
    });
}

void kv_store_decode_quant(const float* k, const float* v,
                           void* cache_k, void* cache_v,
                           const uint32_t* device_positions,
                           const KvStoreDecodeParams& p,
                           hipStream_t stream) {
    require(k && v && cache_k && cache_v && device_positions, "null pointer");
    require(p.batch >= 1 && p.batch <= 4 && p.kv_heads > 0 && (p.head_dim == 256 || p.head_dim == 512) && p.capacity > 0, "invalid decode store shape");
    dispatch_kv_pair(p.k_fmt, p.v_fmt, [&]<KvFormat K, KvFormat V>() {
        launch_store_decode<K, V>(k, v, cache_k, cache_v, device_positions, p, stream);
    });
}

void decode_attention_quant(const float* q,
                            const void* cache_k, const void* cache_v,
                            const uint32_t* device_positions,
                            float* out,
                            void* workspace, size_t workspace_bytes,
                            const DecodeAttnQuantParams& p,
                            hipStream_t stream) {
    require(q && cache_k && cache_v && device_positions && out && workspace, "null pointer");
    require(p.batch >= 1 && p.batch <= 4 && p.query_heads == 16 &&
            ((p.head_dim == 512 && p.kv_heads == 2) || (p.head_dim == 256 && p.kv_heads == 8)),
            "unsupported decode GQA shape");
    int splits = std::max(1, p.splits);
    if (p.position_upper_bound > 0) {
        const uint32_t max_len = (p.window > 0 && p.position_upper_bound > p.window)
                                     ? p.window
                                     : p.position_upper_bound;
        const int cap_splits = std::max(1, int((max_len + 15u) / 16u));
        splits = std::min(splits, cap_splits);
    }
    const size_t per_split = size_t(p.batch) * 16 * size_t(p.head_dim + 2) * sizeof(float);
    while (splits > 1 && size_t(splits) * per_split > workspace_bytes) splits /= 2;
    require(size_t(splits) * per_split <= workspace_bytes, "insufficient decode attention workspace");
    auto* partials = static_cast<float*>(workspace);
    dispatch_kv_pair(p.k_fmt, p.v_fmt, [&]<KvFormat K, KvFormat V>() {
        launch_decode_attn<K, V>(q, cache_k, cache_v, device_positions, out, partials, p, splits, stream);
    });
}

} // namespace g4::gpu
