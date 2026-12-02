#include "g4/models/gemma4_31b_kernels.hpp"
#include "g4/models/gemma4_31b_blas.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace g4::gpu {
namespace {

constexpr double kInvTwoPi = 0.15915494309189533577;
constexpr double kTwoPi    = 6.28318530717958647692;

void check_hip(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("gemma4_31b_attn HIP: ") + hipGetErrorString(e));
    }
}

void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(std::string("gemma4_31b_attn: ") + msg);
}

__device__ __forceinline__ float wave_sum_32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float wave_max_32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float s_wave[8];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    v = wave_sum_32(v);
    if (lane == 0) s_wave[wave] = v;
    __syncthreads();
    float total = 0.0f;
    if (wave == 0) {
        total = (lane < 8) ? s_wave[lane] : 0.0f;
        total = wave_sum_32(total);
        if (lane == 0) s_wave[0] = total;
    }
    __syncthreads();
    const float result = s_wave[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_max_256(float v) {
    __shared__ float s_wave[8];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    v = wave_max_32(v);
    if (lane == 0) s_wave[wave] = v;
    __syncthreads();
    float total = -INFINITY;
    if (wave == 0) {
        total = (lane < 8) ? s_wave[lane] : -INFINITY;
        total = wave_max_32(total);
        if (lane == 0) s_wave[0] = total;
    }
    __syncthreads();
    const float result = s_wave[0];
    __syncthreads();
    return result;
}

// High-precision range-reduced sin/cos for positions up to 262144+.
__device__ __forceinline__ void rope_sincos_exact(uint32_t pos, double inv_2pi_omega,
                                                  float& sn, float& cs) {
    const double turns = double(pos) * inv_2pi_omega;
    const float rad = float((turns - floor(turns)) * kTwoPi);
    __sincosf(rad, &sn, &cs);
}

// Fast exact range reduction avoiding FP64 libm floor() (~30 VGPR savings).
// Valid for all pos < 2^31 since inv_2pi_omega <= 1/(2*pi) < 0.16 -> turns < 2^29.
__device__ __forceinline__ void rope_sincos_fast_exact(uint32_t pos, double inv_2pi_omega,
                                                       float& sn, float& cs) {
    const double turns = double(pos) * inv_2pi_omega;
    const double whole = double(static_cast<uint32_t>(turns));
    const float rad = float((turns - whole) * kTwoPi);
    __sincosf(rad, &sn, &cs);
}

// Compile-time Gemma 4 proportional RoPE tables for default rope_base = 1e6, D = 512 (64 pairs).
// Static __constant__ initialization requires no hipMemcpyToSymbol and is 100% HIP-Graph safe.
[[maybe_unused]] __device__ __constant__ double kPropInv2PiOmega[64] = {
    1.59154943091895346e-01, 1.50793503507327786e-01, 1.42871344478979007e-01, 1.35365387755177091e-01,
    1.28253767534227098e-01, 1.21515766766563713e-01, 1.15131756803364751e-01, 1.09083140215813224e-01,
    1.03352296618434064e-01, 9.79225313386816731e-02, 9.27780267832463285e-02, 8.79037963594034161e-02,
    8.32856408171725043e-02, 7.89101068851054965e-02, 7.47644480792045707e-02, 7.08365875708014126e-02,
    6.71150830052272551e-02, 6.35890931687857902e-02, 6.02483464069259247e-02, 5.70831107016124065e-02,
    5.40841653207257828e-02, 5.12427739569030344e-02, 4.85506592775688042e-02, 4.59999788120181996e-02,
    4.35833021053073297e-02, 4.12935890723978294e-02, 3.91241694894983241e-02, 3.70687235628585562e-02,
    3.51212635184104532e-02, 3.32761161586246842e-02, 3.15279063357683520e-02, 2.98715412934195262e-02,
    2.83021958306234021e-02, 2.68152982454713112e-02, 2.54065170171546492e-02, 2.40717481876966365e-02,
    2.28071034066034510e-02, 2.16088986036072246e-02, 2.04736432565032211e-02, 1.93980302228169421e-02,
    1.83789261056796667e-02, 1.74133621258468763e-02, 1.64985254732686638e-02, 1.56317511130181497e-02,
    1.48105140217075146e-02, 1.40324218317753758e-02, 1.32952078622173581e-02, 1.25967245154575257e-02,
    1.19349370211248862e-02, 1.13079175085098495e-02, 1.07138393904328902e-02, 1.01509720421649827e-02,
    9.61767575989878193e-03, 9.11239698408394111e-03, 8.63366377371158067e-03, 8.18008151836386622e-03,
    7.75032887553740550e-03, 7.34315392140533121e-03, 6.95737050380479047e-03, 6.59185478682560236e-03,
    6.24554197693404870e-03, 5.91742322109457732e-03, 5.60654266785325615e-03, 5.31199468282154020e-03
};
[[maybe_unused]] __device__ __constant__ float kPropStep4Cs[64] = {
    -6.536436209e-01f, -7.971347423e-01f, -9.008139463e-01f, -9.662585847e-01f,
    -9.966581979e-01f, -9.961683430e-01f, -9.694013633e-01f, -9.210476294e-01f,
    -8.556110543e-01f, -7.772387119e-01f, -6.896240757e-01f, -5.959651595e-01f,
    -4.989615852e-01f, -4.008376411e-01f, -3.033812953e-01f, -2.079916908e-01f,
    -1.157297819e-01f, -2.736847898e-02f, 5.656002733e-02f, 1.357211160e-01f,
    2.099394168e-01f, 2.791655006e-01f, 3.434474421e-01f, 4.029069231e-01f,
    4.577194432e-01f, 5.080981565e-01f, 5.542808521e-01f, 5.965196162e-01f,
    6.350727517e-01f, 6.701985746e-01f, 7.021507524e-01f, 7.311748981e-01f,
    7.575061717e-01f, 7.813676855e-01f, 8.029695392e-01f, 8.225083437e-01f,
    8.401671182e-01f, 8.561154661e-01f, 8.705099548e-01f, 8.834946384e-01f,
    8.952016776e-01f, 9.057520187e-01f, 9.152561033e-01f, 9.238145878e-01f,
    9.315190562e-01f, 9.384527139e-01f, 9.446910559e-01f, 9.503025013e-01f,
    9.553489936e-01f, 9.598865618e-01f, 9.639658449e-01f, 9.676325767e-01f,
    9.709280354e-01f, 9.738894554e-01f, 9.765504073e-01f, 9.789411439e-01f,
    9.810889176e-01f, 9.830182688e-01f, 9.847512884e-01f, 9.863078572e-01f,
    9.877058617e-01f, 9.889613907e-01f, 9.900889129e-01f, 9.911014379e-01f
};
[[maybe_unused]] __device__ __constant__ float kPropStep4Sn[64] = {
    -7.568024953e-01f, -6.038014596e-01f, -4.342052904e-01f, -2.575739650e-01f,
    -8.168498397e-02f, 8.745645970e-02f, 2.454811539e-01f, 3.894499512e-01f,
    5.176192845e-01f, 6.292058366e-01f, 7.241675457e-01f, 8.030102917e-01f,
    8.666241033e-01f, 9.161491066e-01f, 9.528692406e-01f, 9.781305928e-01f,
    9.932807345e-01f, 9.996254130e-01f, 9.983992004e-01f, 9.907470811e-01f,
    9.777143966e-01f, 9.602430022e-01f, 9.391718983e-01f, 9.152409581e-01f,
    8.890966828e-01f, 8.612991718e-01f, 8.323297045e-01f, 8.025984971e-01f,
    7.724523287e-01f, 7.421818313e-01f, 7.120283147e-01f, 6.821900530e-01f,
    6.528280017e-01f, 6.240709415e-01f, 5.960200661e-01f, 5.687530436e-01f,
    5.423275888e-01f, 5.167845863e-01f, 4.921508088e-01f, 4.684412706e-01f,
    4.456612575e-01f, 4.238080706e-01f, 4.028725176e-01f, 3.828401852e-01f,
    3.636925185e-01f, 3.454077355e-01f, 3.279615967e-01f, 3.113280520e-01f,
    2.954797801e-01f, 2.803886382e-01f, 2.660260324e-01f, 2.523632232e-01f,
    2.393715734e-01f, 2.270227492e-01f, 2.152888805e-01f, 2.041426873e-01f,
    1.935575773e-01f, 1.835077200e-01f, 1.739681003e-01f, 1.649145560e-01f,
    1.563238011e-01f, 1.481734382e-01f, 1.404419613e-01f, 1.331087515e-01f
};
[[maybe_unused]] __device__ __constant__ float kPropStep8Cs[64] = {
    -1.455000338e-01f, 2.708475948e-01f, 6.229315316e-01f, 8.673113051e-01f,
    9.866551268e-01f, 9.847027353e-01f, 8.794780061e-01f, 6.966574711e-01f,
    4.641405526e-01f, 2.082000305e-01f, -4.883726835e-02f, -2.896510572e-01f,
    -5.020746730e-01f, -6.786583710e-01f, -8.159195793e-01f, -9.134789131e-01f,
    -9.732132352e-01f, -9.985019327e-01f, -9.936019266e-01f, -9.631595573e-01f,
    -9.118508826e-01f, -8.441332465e-01f, -7.640877090e-01f, -6.753320227e-01f,
    -5.809858227e-01f, -4.836725267e-01f, -3.855454740e-01f, -2.883286951e-01f,
    -1.933652001e-01f, -1.016677413e-01f, -1.396864174e-02f, 6.923346315e-02f,
    1.476312003e-01f, 2.210709199e-01f, 2.895201617e-01f, 3.530399508e-01f,
    4.117615729e-01f, 4.658673827e-01f, 5.155751628e-01f, 5.611255521e-01f,
    6.027720871e-01f, 6.407734387e-01f, 6.753874691e-01f, 7.068667852e-01f,
    7.354555040e-01f, 7.613869925e-01f, 7.848823821e-01f, 8.061496881e-01f,
    8.253833991e-01f, 8.427644231e-01f, 8.584603001e-01f, 8.726256071e-01f,
    8.854024997e-01f, 8.969213427e-01f, 9.073013959e-01f, 9.166515265e-01f,
    9.250709285e-01f, 9.326498334e-01f, 9.394702001e-01f, 9.456063784e-01f,
    9.511257384e-01f, 9.560892644e-01f, 9.605521110e-01f, 9.645641205e-01f
};
[[maybe_unused]] __device__ __constant__ float kPropStep8Sn[64] = {
    9.893582466e-01f, 9.626222418e-01f, 7.822763623e-01f, 4.977661098e-01f,
    1.628240178e-01f, -1.742427131e-01f, -4.759395305e-01f, -7.174039086e-01f,
    -8.857615635e-01f, -9.780862678e-01f, -9.988067487e-01f, -9.571323132e-01f,
    -8.648242727e-01f, -7.344540935e-01f, -5.781654090e-01f, -4.068860716e-01f,
    -2.299043255e-01f, -5.471645421e-02f, 1.129389721e-01f, 2.689305991e-01f,
    4.105215804e-01f, 5.361334369e-01f, 6.451123723e-01f, 7.375138366e-01f,
    8.139136772e-01f, 8.752490428e-01f, 9.226888357e-01f, 9.575314948e-01f,
    9.811268518e-01f, 9.948184108e-01f, 9.999024338e-01f, 9.976004850e-01f,
    9.890424807e-01f, 9.752577343e-01f, 9.571719156e-01f, 9.356082477e-01f,
    9.112916147e-01f, 8.848545540e-01f, 8.568443566e-01f, 8.277307019e-01f,
    7.979134107e-01f, 7.677300309e-01f, 7.374630612e-01f, 7.073466957e-01f,
    6.775730231e-01f, 6.482976536e-01f, 6.196447742e-01f, 5.917116531e-01f,
    5.645726211e-01f, 5.382825718e-01f, 5.128800182e-01f, 4.883897519e-01f,
    4.648251429e-01f, 4.421901231e-01f, 4.204808878e-01f, 3.996873516e-01f,
    3.797943880e-01f, 3.607828824e-01f, 3.426306219e-01f, 3.253130448e-01f,
    3.088038694e-01f, 2.930756190e-01f, 2.781000576e-01f, 2.638485501e-01f
};

// Store 1 head row (D = 256 or 512) from registers/shared into KvFormat row.
// Requires blockDim.x == 256 (8 waves x 32 lanes; each wave handles one 32-element block per pass).
// Layout matches include/g4/kv_format.hpp and src/kv_quant.hip 100%.
template<KvFormat Fmt>
__device__ __forceinline__ void store_kv_head_256(const float* __restrict__ src,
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
            const float amax = wave_max_32(fabsf(v));
            const __half hs = __float2half_rn(amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f);
            const float rs = __half2float(hs);
            const float inv = rs > 0.0f ? (1.0f / rs) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = max(-127, min(127, q));
            reinterpret_cast<int8_t*>(dst)[d] = static_cast<int8_t>(q);
            if (lane == 0) reinterpret_cast<__half*>(dst + dim)[blk] = hs;
        } else if constexpr (Fmt == KvFormat::q4_0) {
            const float amax = wave_max_32(fabsf(v));
            const __half hs = __float2half_rn(amax > 0.0f ? amax * (1.0f / 7.0f) : 0.0f);
            const float rs = __half2float(hs);
            const float inv = rs > 0.0f ? (1.0f / rs) : 0.0f;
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

// Runtime-format store helper (avoids exponential template bloat in KV-store kernels).
__device__ __forceinline__ void store_kv_head_rt(const float* __restrict__ src,
                                                 unsigned char* __restrict__ dst,
                                                 int dim, KvFormat fmt) {
    switch (fmt) {
        case KvFormat::f16:  store_kv_head_256<KvFormat::f16>(src, dst, dim); break;
        case KvFormat::f32:  store_kv_head_256<KvFormat::f32>(src, dst, dim); break;
        case KvFormat::q8_0: store_kv_head_256<KvFormat::q8_0>(src, dst, dim); break;
        case KvFormat::q4_0: store_kv_head_256<KvFormat::q4_0>(src, dst, dim); break;
    }
}

// Load element d = blk * 32 + lane from a KV head row of format Fmt.
template<KvFormat Fmt, int Dim>
__device__ __forceinline__ float load_kv_elem(const unsigned char* __restrict__ row, int d) {
    if constexpr (Fmt == KvFormat::f32) {
        return reinterpret_cast<const float*>(row)[d];
    } else if constexpr (Fmt == KvFormat::f16) {
        return __half2float(reinterpret_cast<const __half*>(row)[d]);
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const float s = __half2float(reinterpret_cast<const __half*>(row + Dim)[d >> 5]);
        return float(reinterpret_cast<const int8_t*>(row)[d]) * s;
    } else { // q4_0
        const float s = __half2float(reinterpret_cast<const __half*>(row + (Dim >> 1))[d >> 5]);
        const uint8_t b = row[d >> 1];
        const int q = ((d & 1) ? int(b >> 4) : int(b & 0xFu)) - 8;
        return float(q) * s;
    }
}

__device__ __forceinline__ float load_kv_elem_rt(const unsigned char* __restrict__ row,
                                                 int dim, int d, KvFormat fmt) {
    switch (fmt) {
        case KvFormat::f16:  return __half2float(reinterpret_cast<const __half*>(row)[d]);
        case KvFormat::f32:  return reinterpret_cast<const float*>(row)[d];
        case KvFormat::q8_0: {
            const float s = __half2float(reinterpret_cast<const __half*>(row + dim)[d >> 5]);
            return float(reinterpret_cast<const int8_t*>(row)[d]) * s;
        }
        case KvFormat::q4_0: {
            const float s = __half2float(reinterpret_cast<const __half*>(row + (dim >> 1))[d >> 5]);
            const uint8_t b = row[d >> 1];
            const int q = ((d & 1) ? int(b >> 4) : int(b & 0xFu)) - 8;
            return float(q) * s;
        }
    }
    return 0.0f;
}

struct Offsets8 { int64_t o[kGemma4_31B_MaxBatch]; };
struct Sessions8 { uint32_t s[kGemma4_31B_MaxBatch]; };
struct Mask8 { uint8_t m[kGemma4_31B_MaxBatch]; };

Offsets8 pack_offsets(const int64_t src[kGemma4_31B_MaxBatch]) {
    Offsets8 r{};
    for (int i = 0; i < kGemma4_31B_MaxBatch; ++i) r.o[i] = src[i];
    return r;
}

Sessions8 pack_sessions(const uint32_t src[kGemma4_31B_MaxBatch]) {
    Sessions8 r{};
    for (int i = 0; i < kGemma4_31B_MaxBatch; ++i) r.s[i] = src[i];
    return r;
}

Mask8 pack_masks(const uint8_t src[kGemma4_31B_MaxBatch]) {
    Mask8 r{};
    for (int i = 0; i < kGemma4_31B_MaxBatch; ++i) r.m[i] = src[i];
    return r;
}

bool ptr_and_offsets_aligned16(const void* ptr, const int64_t offs[kGemma4_31B_MaxBatch],
                               bool separate_caches, int batch) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0) return false;
    const int n = separate_caches ? std::min(batch, kGemma4_31B_MaxBatch) : 1;
    for (int i = 0; i < n; ++i) {
        if ((offs[i] & 15) != 0) return false;
    }
    return true;
}

union Pack8Half {
    uint4 u;
    __half2 h[4];
    __half s[8];
};

template<KvFormat Fmt>
struct RawVec8;

template<>
struct RawVec8<KvFormat::f16> {
    Pack8Half pk;
};

template<>
struct RawVec8<KvFormat::f32> {
    float4 lo;
    float4 hi;
};

template<>
struct RawVec8<KvFormat::q8_0> {
    uint2 q;
    float scale;
};

template<>
struct RawVec8<KvFormat::q4_0> {
    uint32_t q;
    float scale;
};

// Coalesced 8-element vectorized KV load for lane (0..31), covering
// elements [half_offset + lane * 8 .. half_offset + lane * 8 + 7].
// Works identically for D=256 (half_offset=0) and D=512 (half_offset in {0, 256}).
template<KvFormat Fmt, int Dim, bool Aligned16>
__device__ __forceinline__ RawVec8<Fmt> load_kv_raw8(const unsigned char* __restrict__ row,
                                                     int half_offset, int lane) {
    RawVec8<Fmt> r;
    if constexpr (Fmt == KvFormat::f16) {
        const __half* hp = reinterpret_cast<const __half*>(row) + half_offset;
        if constexpr (Aligned16) {
            r.pk.u = reinterpret_cast<const uint4*>(hp)[lane];
        } else {
            const __half* p = hp + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) r.pk.s[c] = p[c];
        }
    } else if constexpr (Fmt == KvFormat::f32) {
        const float* fp = reinterpret_cast<const float*>(row) + half_offset;
        if constexpr (Aligned16) {
            const float4* f4 = reinterpret_cast<const float4*>(fp);
            r.lo = f4[lane * 2];
            r.hi = f4[lane * 2 + 1];
        } else {
            const float* p = fp + lane * 8;
            r.lo = make_float4(p[0], p[1], p[2], p[3]);
            r.hi = make_float4(p[4], p[5], p[6], p[7]);
        }
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const unsigned char* qp = row + half_offset;
        if constexpr (Aligned16) {
            r.q = reinterpret_cast<const uint2*>(qp)[lane];
        } else {
            const unsigned char* p = qp + lane * 8;
            r.q.x = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
            r.q.y = uint32_t(p[4]) | (uint32_t(p[5]) << 8) | (uint32_t(p[6]) << 16) | (uint32_t(p[7]) << 24);
        }
        const int blk = (half_offset >> 5) + (lane >> 2);
        r.scale = __half2float(reinterpret_cast<const __half*>(row + Dim)[blk]);
    } else { // q4_0
        const unsigned char* qp = row + (half_offset >> 1);
        if constexpr (Aligned16) {
            r.q = reinterpret_cast<const uint32_t*>(qp)[lane];
        } else {
            const unsigned char* p = qp + lane * 4;
            r.q = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
        }
        const int blk = (half_offset >> 5) + (lane >> 2);
        r.scale = __half2float(reinterpret_cast<const __half*>(row + (Dim >> 1))[blk]);
    }
    return r;
}

template<KvFormat Fmt>
__device__ __forceinline__ void unpack_kv_raw8(const RawVec8<Fmt>& r, float out[8]) {
    if constexpr (Fmt == KvFormat::f16) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 f = __half22float2(r.pk.h[c]);
            out[2 * c]     = f.x;
            out[2 * c + 1] = f.y;
        }
    } else if constexpr (Fmt == KvFormat::f32) {
        out[0] = r.lo.x; out[1] = r.lo.y; out[2] = r.lo.z; out[3] = r.lo.w;
        out[4] = r.hi.x; out[5] = r.hi.y; out[6] = r.hi.z; out[7] = r.hi.w;
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const float s = r.scale;
        out[0] = float(static_cast<int8_t>(r.q.x & 0xFFu)) * s;
        out[1] = float(static_cast<int8_t>((r.q.x >> 8) & 0xFFu)) * s;
        out[2] = float(static_cast<int8_t>((r.q.x >> 16) & 0xFFu)) * s;
        out[3] = float(static_cast<int8_t>((r.q.x >> 24) & 0xFFu)) * s;
        out[4] = float(static_cast<int8_t>(r.q.y & 0xFFu)) * s;
        out[5] = float(static_cast<int8_t>((r.q.y >> 8) & 0xFFu)) * s;
        out[6] = float(static_cast<int8_t>((r.q.y >> 16) & 0xFFu)) * s;
        out[7] = float(static_cast<int8_t>((r.q.y >> 24) & 0xFFu)) * s;
    } else { // q4_0
        const float s = r.scale;
        const uint32_t q = r.q;
        out[0] = float(int(q & 0xFu) - 8) * s;
        out[1] = float(int((q >> 4) & 0xFu) - 8) * s;
        out[2] = float(int((q >> 8) & 0xFu) - 8) * s;
        out[3] = float(int((q >> 12) & 0xFu) - 8) * s;
        out[4] = float(int((q >> 16) & 0xFu) - 8) * s;
        out[5] = float(int((q >> 20) & 0xFu) - 8) * s;
        out[6] = float(int((q >> 24) & 0xFu) - 8) * s;
        out[7] = float(int((q >> 28) & 0xFu) - 8) * s;
    }
}

__device__ __forceinline__ uint32_t resolve_kv_slot(uint32_t pos, uint32_t capacity, bool ring,
                                                    const int32_t* __restrict__ page_table,
                                                    uint32_t page_table_stride, uint32_t session) {
    if (page_table) {
        const int32_t phys_page = page_table[size_t(session) * page_table_stride + (pos >> kKvPageShift)];
        return (uint32_t(phys_page) << kKvPageShift) | (pos & kKvPageMask);
    }
    return ring ? (pos % capacity) : pos;
}

// ============================================================================
// 1. QKV Norm + RoPE + KV Store Kernels (Local SWA, Global k_eq_v, MTP Q-only)
// ============================================================================

// Shared helper: 1 CTA (256 threads) transforms 1 head vector of length D (256 or 512):
//   RMSNorm (optional weight) -> NeoX RoPE (optional proportional factors) into s_tmp[D].
__device__ __forceinline__ void norm_and_rope_to_smem(const float* __restrict__ src,
                                                      const float* __restrict__ norm_w,
                                                      const float* __restrict__ rope_freqs,
                                                      float* __restrict__ s_buf,
                                                      int dim, uint32_t pos,
                                                      float eps, double rope_base,
                                                      bool apply_rope, bool prop_default_64) {
    const int tid = threadIdx.x;
    const int passes = dim >> 8; // 1 for 256, 2 for 512
    float sum_sq = 0.0f;
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        const float v = src[d];
        s_buf[d] = v;
        sum_sq = __builtin_fmaf(v, v, sum_sq);
    }
    const float inv = rsqrtf(block_sum_256(sum_sq) / float(dim) + eps);
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        const float n = s_buf[d] * inv;
        s_buf[d] = norm_w ? (n * norm_w[d]) : n;
    }
    __syncthreads();

    if (apply_rope) {
        const int half = dim >> 1; // 128 for D=256, 256 for D=512
        if (tid < half) {
            bool do_rot = true;
            double factor = 1.0;
            if (rope_freqs) {
                const float f = rope_freqs[tid];
                if (f >= 1e20f) {
                    do_rot = false;
                } else {
                    factor = double(f);
                }
            } else if (prop_default_64 && tid >= 64) {
                do_rot = false;
            }
            if (do_rot) {
                const double omega = pow(rope_base, -2.0 * double(tid) / double(dim)) / factor;
                float sn, cs;
                rope_sincos_exact(pos, omega * kInvTwoPi, sn, cs);
                const float x0 = s_buf[tid];
                const float x1 = s_buf[tid + half];
                s_buf[tid]        = x0 * cs - x1 * sn;
                s_buf[tid + half] = x0 * sn + x1 * cs;
            }
        }
        __syncthreads();
    }
}

// Local SWA fused Q/K/V norm + NeoX RoPE + KV store.
// Grid: (batch, query_heads + 2 * kv_heads) where:
//   head_idx < QH             -> Q head (in-place norm + RoPE)
//   QH <= head_idx < QH+KVH   -> K head (norm + RoPE -> store cache_k)
//   QH+KVH <= head_idx        -> V head (unweighted norm -> store cache_v)
__global__ __launch_bounds__(256)
void qkv_norm_rope_kvstore_local_kernel(float* __restrict__ q,
                                        const float* __restrict__ k_raw,
                                        const float* __restrict__ v_raw,
                                        const float* __restrict__ q_norm_w,
                                        const float* __restrict__ k_norm_w,
                                        unsigned char* __restrict__ cache_k,
                                        unsigned char* __restrict__ cache_v,
                                        const uint32_t* __restrict__ d_positions,
                                        uint32_t start_position,
                                        int qh, int kvh, int dim,
                                        uint32_t capacity, bool ring,
                                        bool separate_caches, bool stage_write,
                                        bool separate_kv_slot_pos, uint32_t kv_slot_base,
                                        KvFormat k_fmt, KvFormat v_fmt,
                                        float eps, double rope_base,
                                        Offsets8 k_offs, Offsets8 v_offs) {
    __shared__ float s_buf[512];
    const int row = blockIdx.x;
    const int hidx = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t pos = d_positions ? d_positions[row] : (start_position + uint32_t(row));
    const uint32_t kv_pos = separate_kv_slot_pos ? (kv_slot_base + uint32_t(row)) : pos;
    const int sess_slot = (separate_caches && row < kGemma4_31B_MaxBatch) ? row : 0;

    if (hidx < qh) {
        if (!q) return;
        float* qp = q + (size_t(row) * qh + hidx) * dim;
        norm_and_rope_to_smem(qp, q_norm_w, nullptr, s_buf, dim, pos, eps, rope_base, true, false);
        const int passes = dim >> 8;
        for (int p = 0; p < passes; ++p) {
            const int d = (p << 8) + tid;
            qp[d] = s_buf[d];
        }
    } else if (hidx < qh + kvh) {
        if (!stage_write && !ring && kv_pos >= capacity) return;
        if (stage_write && uint32_t(row) >= capacity) return;
        const int kh = hidx - qh;
        const float* kp = k_raw + (size_t(row) * kvh + kh) * dim;
        norm_and_rope_to_smem(kp, k_norm_w, nullptr, s_buf, dim, pos, eps, rope_base, true, false);
        const uint32_t slot = stage_write ? uint32_t(row) : (ring ? (kv_pos % capacity) : kv_pos);
        const size_t row_bytes = kv_head_row_bytes(k_fmt, uint32_t(dim));
        unsigned char* dst = cache_k + (stage_write ? 0 : k_offs.o[sess_slot])
                           + (size_t(slot) * kvh + kh) * row_bytes;
        store_kv_head_rt(s_buf, dst, dim, k_fmt);
    } else {
        if (!stage_write && !ring && kv_pos >= capacity) return;
        if (stage_write && uint32_t(row) >= capacity) return;
        const int kh = hidx - (qh + kvh);
        const float* vp = v_raw + (size_t(row) * kvh + kh) * dim;
        // V uses unweighted RMSNorm and NO RoPE!
        norm_and_rope_to_smem(vp, nullptr, nullptr, s_buf, dim, pos, eps, rope_base, false, false);
        const uint32_t slot = stage_write ? uint32_t(row) : (ring ? (kv_pos % capacity) : kv_pos);
        const size_t row_bytes = kv_head_row_bytes(v_fmt, uint32_t(dim));
        unsigned char* dst = cache_v + (stage_write ? 0 : v_offs.o[sess_slot])
                           + (size_t(slot) * kvh + kh) * row_bytes;
        store_kv_head_rt(s_buf, dst, dim, v_fmt);
    }
}

// Global Full-layer fused Q/K norm + proportional RoPE + single-tensor k_eq_v (or dual-KV) store.
// Grid: (batch, query_heads + kv_heads).
__global__ __launch_bounds__(256)
void qkv_norm_rope_kvstore_global_kernel(float* __restrict__ q,
                                         const float* __restrict__ k_raw,
                                         const float* __restrict__ q_norm_w,
                                         const float* __restrict__ k_norm_w,
                                         const float* __restrict__ rope_freqs,
                                         unsigned char* __restrict__ cache_s,
                                         unsigned char* __restrict__ cache_v_dual,
                                         const uint32_t* __restrict__ d_positions,
                                         uint32_t start_position,
                                         int qh, int kvh, int dim,
                                         uint32_t capacity, bool separate_caches,
                                         bool separate_kv_slot_pos, uint32_t kv_slot_base,
                                         bool keqv, KvFormat k_fmt, KvFormat v_fmt,
                                         float eps, double rope_base,
                                         Offsets8 k_offs, Offsets8 v_offs,
                                         const int32_t* __restrict__ page_table,
                                         uint32_t page_table_stride,
                                         Sessions8 sessions) {
    __shared__ float s_buf[512];
    const int row = blockIdx.x;
    const int hidx = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t pos = d_positions ? d_positions[row] : (start_position + uint32_t(row));
    const uint32_t kv_pos = separate_kv_slot_pos ? (kv_slot_base + uint32_t(row)) : pos;
    const int sess_slot = (separate_caches && row < kGemma4_31B_MaxBatch) ? row : 0;

    if (hidx < qh) {
        if (!q) return;
        float* qp = q + (size_t(row) * qh + hidx) * dim;
        norm_and_rope_to_smem(qp, q_norm_w, rope_freqs, s_buf, dim, pos, eps, rope_base, true, true);
        const int passes = dim >> 8;
        for (int p = 0; p < passes; ++p) {
            const int d = (p << 8) + tid;
            qp[d] = s_buf[d];
        }
    } else {
        if (!page_table && kv_pos >= capacity) return;
        const int kh = hidx - qh;
        const float* kp = k_raw + (size_t(row) * kvh + kh) * dim;
        const uint32_t slot = resolve_kv_slot(kv_pos, capacity, false, page_table, page_table_stride,
                                              sessions.s[sess_slot]);

        // Step 1: Compute unit-RMS S = rms_norm(k_raw, nullptr, eps) in s_buf[0..dim-1].
        norm_and_rope_to_smem(kp, nullptr, nullptr, s_buf, dim, pos, eps, rope_base, false, true);

        if (keqv) {
            // Single-tensor k_eq_v: store ONLY S into cache_s!
            const size_t s_row_bytes = kv_head_row_bytes(k_fmt, uint32_t(dim));
            unsigned char* dst_s = cache_s + (page_table ? 0 : k_offs.o[sess_slot])
                                 + (size_t(slot) * kvh + kh) * s_row_bytes;
            store_kv_head_rt(s_buf, dst_s, dim, k_fmt);
        } else {
            // Dual-KV A/B fallback: store S into cache_v_dual, then apply w_k_norm + RoPE -> cache_s!
            const size_t v_row_bytes = kv_head_row_bytes(v_fmt, uint32_t(dim));
            unsigned char* dst_v = cache_v_dual + (page_table ? 0 : v_offs.o[sess_slot])
                                 + (size_t(slot) * kvh + kh) * v_row_bytes;
            store_kv_head_rt(s_buf, dst_v, dim, v_fmt);
            __syncthreads();

            const int passes = dim >> 8;
            if (k_norm_w) {
                for (int p = 0; p < passes; ++p) {
                    const int d = (p << 8) + tid;
                    s_buf[d] *= k_norm_w[d];
                }
                __syncthreads();
            }
            const int half = dim >> 1;
            if (tid < half) {
                bool do_rot = true;
                double factor = 1.0;
                if (rope_freqs) {
                    const float f = rope_freqs[tid];
                    if (f >= 1e20f) do_rot = false;
                    else factor = double(f);
                } else if (tid >= 64) {
                    do_rot = false;
                }
                if (do_rot) {
                    const double omega = pow(rope_base, -2.0 * double(tid) / double(dim)) / factor;
                    float sn, cs;
                    rope_sincos_exact(pos, omega * kInvTwoPi, sn, cs);
                    const float x0 = s_buf[tid];
                    const float x1 = s_buf[tid + half];
                    s_buf[tid]        = x0 * cs - x1 * sn;
                    s_buf[tid + half] = x0 * sn + x1 * cs;
                }
            }
            __syncthreads();
            const size_t k_row_bytes = kv_head_row_bytes(k_fmt, uint32_t(dim));
            unsigned char* dst_k = cache_s + (page_table ? 0 : k_offs.o[sess_slot])
                                 + (size_t(slot) * kvh + kh) * k_row_bytes;
            store_kv_head_rt(s_buf, dst_k, dim, k_fmt);
        }
    }
}

__global__ __launch_bounds__(256)
void q_norm_rope_mtp_kernel(float* __restrict__ q,
                            const float* __restrict__ q_norm_w,
                            const float* __restrict__ rope_freqs,
                            const uint32_t* __restrict__ d_pos,
                            int qh, int dim, float eps, double rope_base) {
    __shared__ float s_buf[512];
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t pos = d_pos[row];

    float* qp = q + (size_t(row) * qh + h) * dim;
    norm_and_rope_to_smem(qp, q_norm_w, rope_freqs, s_buf, dim, pos, eps, rope_base, true, false);
    const int passes = dim >> 8;
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        qp[d] = s_buf[d];
    }
}

// ============================================================================
// 2. Decode / Verify / MTP Attention Kernels (Local SWA & Global k_eq_v)
// ============================================================================

// Computes [kv_start, kv_end) and validates bounds for query position `pos`.
// Returns false on invalid position (caller writes NAN).
__device__ __forceinline__ bool compute_kv_range(uint32_t pos, uint32_t kv_begin, uint32_t window,
                                                 uint32_t capacity, bool ring, bool has_page_table,
                                                 bool exclusive_kv_end,
                                                 uint32_t& out_start, uint32_t& out_end) {
    if (exclusive_kv_end) {
        // MTP: target KV holds [kv_begin, pos). pos itself is NOT in KV yet.
        // For local SWA, pos - p_k < window  <=>  p_k >= pos + 1 - window.
        if (!ring && !has_page_table && pos > capacity) return false;
        if (pos <= kv_begin) {
            out_start = pos;
            out_end = pos;
            return true;
        }
        uint32_t s = kv_begin;
        if (window > 0 && pos + 1 > window) {
            const uint32_t ws = pos + 1 - window;
            if (ws > s) s = ws;
        }
        out_start = s;
        out_end = pos;
        return true;
    } else {
        // Target decode / verify: attend [max(kv_begin, pos + 1 - window), pos + 1).
        if (pos < kv_begin) return false;
        if (!ring && !has_page_table && pos >= capacity) return false;
        uint32_t s = kv_begin;
        if (window > 0 && pos + 1 > window) {
            const uint32_t ws = pos + 1 - window;
            if (ws > s) s = ws;
        }
        out_start = s;
        out_end = pos + 1;
        return true;
    }
}

// Vectorized runtime-format 8-element loader (used only for rare mixed KFmt != VFmt pairs).
template<int Dim>
__device__ __forceinline__ void load_kv_vec8_rt(const unsigned char* __restrict__ row,
                                                int half_offset, int lane,
                                                KvFormat fmt, bool aligned16, float out[8]) {
    switch (fmt) {
        case KvFormat::f16: {
            const auto r = aligned16
                ? load_kv_raw8<KvFormat::f16, Dim, true>(row, half_offset, lane)
                : load_kv_raw8<KvFormat::f16, Dim, false>(row, half_offset, lane);
            unpack_kv_raw8<KvFormat::f16>(r, out);
            break;
        }
        case KvFormat::f32: {
            const auto r = aligned16
                ? load_kv_raw8<KvFormat::f32, Dim, true>(row, half_offset, lane)
                : load_kv_raw8<KvFormat::f32, Dim, false>(row, half_offset, lane);
            unpack_kv_raw8<KvFormat::f32>(r, out);
            break;
        }
        case KvFormat::q8_0: {
            const auto r = aligned16
                ? load_kv_raw8<KvFormat::q8_0, Dim, true>(row, half_offset, lane)
                : load_kv_raw8<KvFormat::q8_0, Dim, false>(row, half_offset, lane);
            unpack_kv_raw8<KvFormat::q8_0>(r, out);
            break;
        }
        case KvFormat::q4_0: {
            const auto r = aligned16
                ? load_kv_raw8<KvFormat::q4_0, Dim, true>(row, half_offset, lane)
                : load_kv_raw8<KvFormat::q4_0, Dim, false>(row, half_offset, lane);
            unpack_kv_raw8<KvFormat::q4_0>(r, out);
            break;
        }
    }
}

template<KvFormat Fmt>
__device__ __forceinline__ void fma_raw8(float w, const RawVec8<Fmt>& r, float acc[8]) {
    if constexpr (Fmt == KvFormat::f16) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 f = __half22float2(r.pk.h[c]);
            acc[2 * c]     = __builtin_fmaf(w, f.x, acc[2 * c]);
            acc[2 * c + 1] = __builtin_fmaf(w, f.y, acc[2 * c + 1]);
        }
    } else if constexpr (Fmt == KvFormat::f32) {
        acc[0] = __builtin_fmaf(w, r.lo.x, acc[0]);
        acc[1] = __builtin_fmaf(w, r.lo.y, acc[1]);
        acc[2] = __builtin_fmaf(w, r.lo.z, acc[2]);
        acc[3] = __builtin_fmaf(w, r.lo.w, acc[3]);
        acc[4] = __builtin_fmaf(w, r.hi.x, acc[4]);
        acc[5] = __builtin_fmaf(w, r.hi.y, acc[5]);
        acc[6] = __builtin_fmaf(w, r.hi.z, acc[6]);
        acc[7] = __builtin_fmaf(w, r.hi.w, acc[7]);
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const float ws = w * r.scale;
        acc[0] = __builtin_fmaf(ws, float(static_cast<int8_t>(r.q.x & 0xFFu)), acc[0]);
        acc[1] = __builtin_fmaf(ws, float(static_cast<int8_t>((r.q.x >> 8) & 0xFFu)), acc[1]);
        acc[2] = __builtin_fmaf(ws, float(static_cast<int8_t>((r.q.x >> 16) & 0xFFu)), acc[2]);
        acc[3] = __builtin_fmaf(ws, float(static_cast<int8_t>((r.q.x >> 24) & 0xFFu)), acc[3]);
        acc[4] = __builtin_fmaf(ws, float(static_cast<int8_t>(r.q.y & 0xFFu)), acc[4]);
        acc[5] = __builtin_fmaf(ws, float(static_cast<int8_t>((r.q.y >> 8) & 0xFFu)), acc[5]);
        acc[6] = __builtin_fmaf(ws, float(static_cast<int8_t>((r.q.y >> 16) & 0xFFu)), acc[6]);
        acc[7] = __builtin_fmaf(ws, float(static_cast<int8_t>((r.q.y >> 24) & 0xFFu)), acc[7]);
    } else { // q4_0
        const float ws = w * r.scale;
        const uint32_t q = r.q;
        acc[0] = __builtin_fmaf(ws, float(int(q & 0xFu) - 8), acc[0]);
        acc[1] = __builtin_fmaf(ws, float(int((q >> 4) & 0xFu) - 8), acc[1]);
        acc[2] = __builtin_fmaf(ws, float(int((q >> 8) & 0xFu) - 8), acc[2]);
        acc[3] = __builtin_fmaf(ws, float(int((q >> 12) & 0xFu) - 8), acc[3]);
        acc[4] = __builtin_fmaf(ws, float(int((q >> 16) & 0xFu) - 8), acc[4]);
        acc[5] = __builtin_fmaf(ws, float(int((q >> 20) & 0xFu) - 8), acc[5]);
        acc[6] = __builtin_fmaf(ws, float(int((q >> 24) & 0xFu) - 8), acc[6]);
        acc[7] = __builtin_fmaf(ws, float(int((q >> 28) & 0xFu) - 8), acc[7]);
    }
}

template<KvFormat Fmt>
__device__ __forceinline__ float dot_raw8(const float q[8], const RawVec8<Fmt>& r) {
    float d0 = 0.0f, d1 = 0.0f;
    if constexpr (Fmt == KvFormat::f16) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 f = __half22float2(r.pk.h[c]);
            d0 = __builtin_fmaf(q[2 * c],     f.x, d0);
            d1 = __builtin_fmaf(q[2 * c + 1], f.y, d1);
        }
        return d0 + d1;
    } else if constexpr (Fmt == KvFormat::f32) {
        d0 = __builtin_fmaf(q[0], r.lo.x, d0); d1 = __builtin_fmaf(q[1], r.lo.y, d1);
        d0 = __builtin_fmaf(q[2], r.lo.z, d0); d1 = __builtin_fmaf(q[3], r.lo.w, d1);
        d0 = __builtin_fmaf(q[4], r.hi.x, d0); d1 = __builtin_fmaf(q[5], r.hi.y, d1);
        d0 = __builtin_fmaf(q[6], r.hi.z, d0); d1 = __builtin_fmaf(q[7], r.hi.w, d1);
        return d0 + d1;
    } else if constexpr (Fmt == KvFormat::q8_0) {
        d0 = __builtin_fmaf(q[0], float(static_cast<int8_t>(r.q.x & 0xFFu)), d0);
        d1 = __builtin_fmaf(q[1], float(static_cast<int8_t>((r.q.x >> 8) & 0xFFu)), d1);
        d0 = __builtin_fmaf(q[2], float(static_cast<int8_t>((r.q.x >> 16) & 0xFFu)), d0);
        d1 = __builtin_fmaf(q[3], float(static_cast<int8_t>((r.q.x >> 24) & 0xFFu)), d1);
        d0 = __builtin_fmaf(q[4], float(static_cast<int8_t>(r.q.y & 0xFFu)), d0);
        d1 = __builtin_fmaf(q[5], float(static_cast<int8_t>((r.q.y >> 8) & 0xFFu)), d1);
        d0 = __builtin_fmaf(q[6], float(static_cast<int8_t>((r.q.y >> 16) & 0xFFu)), d0);
        d1 = __builtin_fmaf(q[7], float(static_cast<int8_t>((r.q.y >> 24) & 0xFFu)), d1);
        return (d0 + d1) * r.scale;
    } else { // q4_0
        const uint32_t v = r.q;
        d0 = __builtin_fmaf(q[0], float(int(v & 0xFu) - 8), d0);
        d1 = __builtin_fmaf(q[1], float(int((v >> 4) & 0xFu) - 8), d1);
        d0 = __builtin_fmaf(q[2], float(int((v >> 8) & 0xFu) - 8), d0);
        d1 = __builtin_fmaf(q[3], float(int((v >> 12) & 0xFu) - 8), d1);
        d0 = __builtin_fmaf(q[4], float(int((v >> 16) & 0xFu) - 8), d0);
        d1 = __builtin_fmaf(q[5], float(int((v >> 20) & 0xFu) - 8), d1);
        d0 = __builtin_fmaf(q[6], float(int((v >> 24) & 0xFu) - 8), d0);
        d1 = __builtin_fmaf(q[7], float(int((v >> 28) & 0xFu) - 8), d1);
        return (d0 + d1) * r.scale;
    }
}

__device__ __forceinline__ float dot_f8(const float a[8], const float b[8]) {
    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        d0 = __builtin_fmaf(a[2 * c],     b[2 * c],     d0);
        d1 = __builtin_fmaf(a[2 * c + 1], b[2 * c + 1], d1);
    }
    return d0 + d1;
}

__device__ __forceinline__ void write_out_256(float* __restrict__ out_or_partials,
                                              int b, int qh, int q_head, int splits, int sp,
                                              int lane, bool valid, float m, float l,
                                              const float acc[8]) {
    constexpr int D = 256;
    const int d0 = lane * 8;
    if (!valid) {
        if (splits == 1) {
            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D + d0;
            #pragma unroll
            for (int c = 0; c < 8; ++c) dst[c] = NAN;
        } else {
            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (lane == 0) { part[0] = NAN; part[1] = 0.0f; }
            float* dst = part + 2 + d0;
            #pragma unroll
            for (int c = 0; c < 8; ++c) dst[c] = NAN;
        }
        return;
    }
    if (splits == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* dst = out_or_partials + (size_t(b) * qh + q_head) * D + d0;
        #pragma unroll
        for (int c = 0; c < 8; ++c) dst[c] = acc[c] * inv_l;
    } else {
        float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
        if (lane == 0) {
            part[0] = (l > 0.0f) ? m : -INFINITY;
            part[1] = l;
        }
        float* dst = part + 2 + d0;
        #pragma unroll
        for (int c = 0; c < 8; ++c) dst[c] = acc[c];
    }
}

__device__ __forceinline__ void write_out_512(float* __restrict__ out_or_partials,
                                              int b, int qh, int q_head, int splits, int sp,
                                              int lane, bool valid, float m, float l,
                                              const float acc[16]) {
    constexpr int D = 512;
    const int d0 = lane * 8;
    if (!valid) {
        if (splits == 1) {
            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
            #pragma unroll
            for (int c = 0; c < 8; ++c) { dst[d0 + c] = NAN; dst[256 + d0 + c] = NAN; }
        } else {
            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (lane == 0) { part[0] = NAN; part[1] = 0.0f; }
            float* dst = part + 2;
            #pragma unroll
            for (int c = 0; c < 8; ++c) { dst[d0 + c] = NAN; dst[256 + d0 + c] = NAN; }
        }
        return;
    }
    if (splits == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst[d0 + c]       = acc[c] * inv_l;
            dst[256 + d0 + c] = acc[8 + c] * inv_l;
        }
    } else {
        float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
        if (lane == 0) {
            part[0] = (l > 0.0f) ? m : -INFINITY;
            part[1] = l;
        }
        float* dst = part + 2;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst[d0 + c]       = acc[c];
            dst[256 + d0 + c] = acc[8 + c];
        }
    }
}

// ============================================================================
// 2A. High-Bandwidth Local SWA Attention (D=256, dynamic G=QH/KVH, B=1..8)
// ============================================================================
// Single-KV-read multi-query sharing (QB=1 for B=1/separate_caches, QB=2/4 for B=2..8),
// coalesced uint4/float4/uint2/uint32 loads, ring-wrap chunking (0 modulo in inner loop),
// and zero-overhead optional 8-bit speculative tree mask.
template<KvFormat Fmt, int QB, bool UseTreeMask, bool MixedFmt>
__global__ __launch_bounds__(512)
void decode_attn_local_fast_kernel(const float* __restrict__ q,
                                   const unsigned char* __restrict__ ck,
                                   const unsigned char* __restrict__ cv,
                                   KvFormat kf_rt, KvFormat vf_rt,
                                   const uint32_t* __restrict__ d_pos,
                                   float* __restrict__ out_or_partials,
                                   int batch, int qh, int kvh, uint32_t capacity,
                                   uint32_t kv_begin, uint32_t window,
                                   bool ring, bool separate_caches, bool exclusive_kv_end,
                                   int splits, bool aligned16,
                                   Offsets8 k_offs, Offsets8 v_offs,
                                   Mask8 tree_mask, uint32_t tree_kv_base) {
    constexpr int D = 256;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = qh / kvh;

    int b_base = 0;
    int g_local = 0;
    if constexpr (QB == 1) {
        b_base = blockIdx.z;
        g_local = wave;
        if (g_local >= g) return;
    } else {
        const int b_grp = wave / g;
        g_local = wave - b_grp * g;
        b_base = b_grp * QB;
        if (b_base >= batch) return;
    }
    const int q_head = kh * g + g_local;

    const int sess_slot = (separate_caches && b_base < kGemma4_31B_MaxBatch) ? b_base : 0;
    const unsigned char* ck_base = ck + k_offs.o[sess_slot];
    const unsigned char* cv_base = cv + v_offs.o[sess_slot];
    const size_t k_row_bytes = kv_head_row_bytes(MixedFmt ? kf_rt : Fmt, D);
    const size_t v_row_bytes = kv_head_row_bytes(MixedFmt ? vf_rt : Fmt, D);
    const size_t k_stride_bytes = size_t(kvh) * k_row_bytes;
    const size_t v_stride_bytes = size_t(kvh) * v_row_bytes;

    // Load per-query ranges.
    uint32_t start_q[QB];
    uint32_t end_q[QB];
    bool valid_q[QB];
    bool active_q[QB];
    bool any_valid_wave = false;
    uint32_t union_start = 0xFFFFFFFFu;
    uint32_t union_end = 0u;
    uint32_t common_start = 0u;
    uint32_t common_end = 0xFFFFFFFFu;

    if constexpr (QB == 1) {
        const uint32_t pos = d_pos[b_base];
        if constexpr (UseTreeMask) {
            valid_q[0] = ring || (tree_kv_base + uint32_t(batch) <= capacity);
            uint32_t ps = kv_begin;
            if (window > 0 && pos + 1u > window) {
                const uint32_t ws = pos + 1u - window;
                if (ws > ps) ps = ws;
            }
            start_q[0] = min(ps, tree_kv_base);
            end_q[0] = tree_kv_base;
            union_start = start_q[0];
            union_end = tree_kv_base + uint32_t(batch);
        } else {
            valid_q[0] = compute_kv_range(pos, kv_begin, window, capacity, ring, false,
                                          exclusive_kv_end, start_q[0], end_q[0]);
            union_start = start_q[0];
            union_end = end_q[0];
        }
        active_q[0] = valid_q[0];
        any_valid_wave = valid_q[0];
        common_start = start_q[0];
        common_end = end_q[0];
    } else {
        // Compute CTA-wide union range over all batch queries so splits partition identically!
        bool any_valid_cta = false;
        for (int b = 0; b < batch; ++b) {
            const uint32_t pos = d_pos[b];
            uint32_t sb = 0, eb = 0;
            bool vb = false;
            if constexpr (UseTreeMask) {
                vb = ring || (tree_kv_base + uint32_t(batch) <= capacity);
                uint32_t ps = kv_begin;
                if (window > 0 && pos + 1u > window) {
                    const uint32_t ws = pos + 1u - window;
                    if (ws > ps) ps = ws;
                }
                sb = min(ps, tree_kv_base);
                eb = tree_kv_base;
            } else {
                vb = compute_kv_range(pos, kv_begin, window, capacity, ring, false,
                                      exclusive_kv_end, sb, eb);
            }
            if (vb) {
                any_valid_cta = true;
                union_start = min(union_start, sb);
                union_end = max(union_end, eb);
            }
            const int local_i = b - b_base;
            if (local_i >= 0 && local_i < QB) {
                valid_q[local_i] = vb;
                start_q[local_i] = sb;
                end_q[local_i] = eb;
            }
        }
        if constexpr (UseTreeMask) {
            if (any_valid_cta) union_end = tree_kv_base + uint32_t(batch);
        }
        if (!any_valid_cta) {
            union_start = 0u;
            union_end = 0u;
        }
        #pragma unroll
        for (int i = 0; i < QB; ++i) {
            const int b = b_base + i;
            if (b >= batch) {
                valid_q[i] = false;
                active_q[i] = false;
                start_q[i] = 0u;
                end_q[i] = 0u;
            } else {
                active_q[i] = valid_q[i];
                if (active_q[i]) {
                    any_valid_wave = true;
                    common_start = max(common_start, start_q[i]);
                    common_end = min(common_end, end_q[i]);
                }
            }
        }
        if (!any_valid_wave || common_start > common_end) {
            common_start = union_end;
            common_end = union_end;
        }
    }

    float m[QB];
    float l[QB];
    float acc[QB][8];
    #pragma unroll
    for (int i = 0; i < QB; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[i][c] = 0.0f;
    }

    const uint32_t total_keys = (union_end > union_start) ? (union_end - union_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = union_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < union_end) ? min(union_end, k0 + chunk_sz) : k0;

    if (!any_valid_wave || k0 >= k1) {
        #pragma unroll
        for (int i = 0; i < QB; ++i) {
            const int b = b_base + i;
            if (b < batch) {
                write_out_256(out_or_partials, b, qh, q_head, splits, sp, lane,
                              valid_q[i], m[i], l[i], acc[i]);
            }
        }
        return;
    }

    float q_reg[QB][8];
    #pragma unroll
    for (int i = 0; i < QB; ++i) {
        if (active_q[i]) {
            const float* qp = q + (size_t(b_base + i) * qh + q_head) * D + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) q_reg[i][c] = qp[c];
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) q_reg[i][c] = 0.0f;
        }
    }

    auto process_masked_token = [&](uint32_t pk) {
        const uint32_t slot = ring ? (pk % capacity) : pk;
        const size_t row_idx = size_t(slot) * kvh + kh;
        const unsigned char* k_row = ck_base + row_idx * k_row_bytes;
        const unsigned char* v_row = cv_base + row_idx * v_row_bytes;

        float kf[8], vf[8];
        if constexpr (MixedFmt) {
            load_kv_vec8_rt<D>(k_row, 0, lane, kf_rt, aligned16, kf);
            load_kv_vec8_rt<D>(v_row, 0, lane, vf_rt, aligned16, vf);
        } else {
            const auto rk = aligned16 ? load_kv_raw8<Fmt, D, true>(k_row, 0, lane)
                                      : load_kv_raw8<Fmt, D, false>(k_row, 0, lane);
            const auto rv = aligned16 ? load_kv_raw8<Fmt, D, true>(v_row, 0, lane)
                                      : load_kv_raw8<Fmt, D, false>(v_row, 0, lane);
            unpack_kv_raw8<Fmt>(rk, kf);
            unpack_kv_raw8<Fmt>(rv, vf);
        }

        #pragma unroll
        for (int i = 0; i < QB; ++i) {
            bool attend = false;
            if (active_q[i]) {
                if constexpr (UseTreeMask) {
                    if (pk >= tree_kv_base) {
                        const uint32_t j = pk - tree_kv_base;
                        attend = (j < uint32_t(batch)) && (((tree_mask.m[b_base + i] >> j) & 1u) != 0u);
                    } else {
                        attend = (pk >= start_q[i]);
                    }
                } else {
                    attend = (pk >= start_q[i]) && (pk < end_q[i]);
                }
            }
            if (attend) {
                const float score = wave_sum_32(dot_f8(q_reg[i], kf));
                const float m_new = fmaxf(m[i], score);
                const float alpha = (l[i] > 0.0f) ? expf(m[i] - m_new) : 0.0f;
                const float w = expf(score - m_new);
                l[i] = l[i] * alpha + w;
                m[i] = m_new;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    acc[i][c] = __builtin_fmaf(w, vf[c], acc[i][c] * alpha);
                }
            }
        }
    };

    // Phase 1: prefix-masked tokens [k0, min(k1, common_start))
    const uint32_t fast_start = max(k0, common_start);
    const uint32_t fast_end = min(k1, common_end);
    for (uint32_t pk = k0; pk < min(k1, fast_start); ++pk) {
        process_masked_token(pk);
    }

    // Phase 2: unmasked fast core [fast_start, fast_end) with ring-wrap chunking (0 modulo in inner loop!)
    uint32_t p = fast_start;
    while (p < fast_end) {
        const uint32_t slot0 = ring ? (p % capacity) : p;
        const uint32_t chunk_end = ring ? min(fast_end, p + (capacity - slot0)) : fast_end;
        const unsigned char* k_ptr = ck_base + (size_t(slot0) * kvh + kh) * k_row_bytes;
        const unsigned char* v_ptr = cv_base + (size_t(slot0) * kvh + kh) * v_row_bytes;

        if constexpr (!MixedFmt && QB == 1) {
            if (aligned16) {
                // 2-key software-pipelined unroll for B=1 / separate_caches!
                for (; p + 1u < chunk_end; p += 2u) {
                    const auto rk0 = load_kv_raw8<Fmt, D, true>(k_ptr, 0, lane);
                    const auto rk1 = load_kv_raw8<Fmt, D, true>(k_ptr + k_stride_bytes, 0, lane);
                    #if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
                    #endif
                    const float s0 = wave_sum_32(dot_raw8<Fmt>(q_reg[0], rk0));
                    const auto rv0 = load_kv_raw8<Fmt, D, true>(v_ptr, 0, lane);
                    const float s1 = wave_sum_32(dot_raw8<Fmt>(q_reg[0], rk1));
                    const auto rv1 = load_kv_raw8<Fmt, D, true>(v_ptr + v_stride_bytes, 0, lane);

                    const float m_new = fmaxf(m[0], fmaxf(s0, s1));
                    const float alpha = (l[0] > 0.0f) ? expf(m[0] - m_new) : 0.0f;
                    const float w0 = expf(s0 - m_new);
                    const float w1 = expf(s1 - m_new);
                    l[0] = l[0] * alpha + (w0 + w1);
                    m[0] = m_new;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) acc[0][c] *= alpha;
                    #if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
                    #endif
                    fma_raw8<Fmt>(w0, rv0, acc[0]);
                    fma_raw8<Fmt>(w1, rv1, acc[0]);
                    k_ptr += 2 * k_stride_bytes;
                    v_ptr += 2 * v_stride_bytes;
                }
            }
            for (; p < chunk_end; ++p) {
                const auto rk = aligned16 ? load_kv_raw8<Fmt, D, true>(k_ptr, 0, lane)
                                          : load_kv_raw8<Fmt, D, false>(k_ptr, 0, lane);
                const float score = wave_sum_32(dot_raw8<Fmt>(q_reg[0], rk));
                const auto rv = aligned16 ? load_kv_raw8<Fmt, D, true>(v_ptr, 0, lane)
                                          : load_kv_raw8<Fmt, D, false>(v_ptr, 0, lane);
                const float m_new = fmaxf(m[0], score);
                const float alpha = (l[0] > 0.0f) ? expf(m[0] - m_new) : 0.0f;
                const float w = expf(score - m_new);
                l[0] = l[0] * alpha + w;
                m[0] = m_new;
                #pragma unroll
                for (int c = 0; c < 8; ++c) acc[0][c] *= alpha;
                fma_raw8<Fmt>(w, rv, acc[0]);
                k_ptr += k_stride_bytes;
                v_ptr += v_stride_bytes;
            }
        } else {
            // Single-KV-read multi-query sharing across QB queries (and mixed-format fallback)!
            for (; p < chunk_end; ++p) {
                float kf[8], vf[8];
                if constexpr (MixedFmt) {
                    load_kv_vec8_rt<D>(k_ptr, 0, lane, kf_rt, aligned16, kf);
                    load_kv_vec8_rt<D>(v_ptr, 0, lane, vf_rt, aligned16, vf);
                } else {
                    const auto rk = aligned16 ? load_kv_raw8<Fmt, D, true>(k_ptr, 0, lane)
                                              : load_kv_raw8<Fmt, D, false>(k_ptr, 0, lane);
                    const auto rv = aligned16 ? load_kv_raw8<Fmt, D, true>(v_ptr, 0, lane)
                                              : load_kv_raw8<Fmt, D, false>(v_ptr, 0, lane);
                    unpack_kv_raw8<Fmt>(rk, kf);
                    unpack_kv_raw8<Fmt>(rv, vf);
                }
                #pragma unroll
                for (int i = 0; i < QB; ++i) {
                    const float score = wave_sum_32(dot_f8(q_reg[i], kf));
                    const float m_new = fmaxf(m[i], score);
                    const float alpha = (l[i] > 0.0f) ? expf(m[i] - m_new) : 0.0f;
                    const float w = expf(score - m_new);
                    l[i] = l[i] * alpha + w;
                    m[i] = m_new;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        acc[i][c] = __builtin_fmaf(w, vf[c], acc[i][c] * alpha);
                    }
                }
                k_ptr += k_stride_bytes;
                v_ptr += v_stride_bytes;
            }
        }
    }

    // Phase 3: tail-masked / tree-masked tokens [max(k0, fast_end), k1)
    for (uint32_t pk = max(k0, fast_end); pk < k1; ++pk) {
        process_masked_token(pk);
    }

    #pragma unroll
    for (int i = 0; i < QB; ++i) {
        const int b = b_base + i;
        if (b < batch) {
            write_out_256(out_or_partials, b, qh, q_head, splits, sp, lane,
                          valid_q[i], m[i], l[i], acc[i]);
        }
    }
}

// ============================================================================
// 2B. High-Bandwidth Cooperative LDS-Tiled Global k_eq_v Attention (D=512)
// ============================================================================
// - Block size is ALWAYS T*64 threads (256 for T=4, 512 for T=8):
//     * Step 1 (Cooperative DRAM Load): every thread issues 1 coalesced 8-elem
//       vector load (uint4 for FP16, float4x2 for F32, uint2 for Q8_0, uint32 for Q4_0)
//       and unpacks S[0..T-1] ONCE into LDS s_S[T][512].
//     * Step 2 (Cooperative 64-pair RoPE): every thread computes 1 (token, pair)
//       of RoPE_prop(S * w_k_norm) into s_Krot[T][128] using a 64-token page-aligned
//       refresh + FP32 step-T recurrence (0 FP64 in loop, 0.000e+00 paged==linear!).
//     * Step 3 (Zero-Conflict QK + Batched Online Softmax + PV): each active wave
//       owns QB queries of 1 query head in blk*32+lane layout (0 LDS bank conflicts,
//       0 is_rot_lane branches, T-token batched softmax rescale!).
// - Single KV read + single dequant + single RoPE shared across ALL B*G queries!
template<KvFormat SFmt, int T, int QB, bool UseTreeMask>
__global__ __launch_bounds__(T * 64)
void decode_attn_global_keqv_coop_kernel(const float* __restrict__ q,
                                         const unsigned char* __restrict__ c_s,
                                         const float* __restrict__ w_k_norm,
                                         const uint32_t* __restrict__ d_pos,
                                         float* __restrict__ out_or_partials,
                                         int batch, int qh, int kvh, uint32_t capacity,
                                         uint32_t kv_begin, bool separate_caches,
                                         bool exclusive_kv_end, int splits, bool aligned16,
                                         double rope_base, Offsets8 s_offs,
                                         const int32_t* __restrict__ page_table,
                                         uint32_t page_table_stride, Sessions8 sessions,
                                         Mask8 tree_mask, uint32_t tree_kv_base) {
    static_assert(T == 4 || T == 8, "T must be 4 or 8");
    static_assert(QB == 1 || QB == 2 || QB == 4, "QB must be 1, 2, or 4");
    constexpr int D = 512;
    constexpr int kMaxWaves = (T * 64) / 32; // 8 for T=4, 16 for T=8

    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = qh / kvh;

    const int b_groups = (QB == 1) ? 1 : ((batch + QB - 1) / QB);
    const int active_waves = b_groups * g;
    const bool is_compute_wave = (wave < active_waves);
    const int b_grp = (QB == 1) ? 0 : (wave / g);
    const int g_local = (QB == 1) ? wave : (wave - b_grp * g);
    const int b_base = (QB == 1) ? int(blockIdx.z) : (b_grp * QB);
    const int q_head = kh * g + g_local;

    // Shared memory (~12 KB for T=4, ~22 KB for T=8):
    __shared__ float s_S[T][D];          // Unit-RMS S (also V and unrotated K!)
    __shared__ float s_Krot[T][128];     // Rotated+scaled K: [0..63]=d0..63, [64..127]=d256..319
    __shared__ float s_w[kMaxWaves][QB][T]; // Softmax weights per (wave, query, tile_token)
    __shared__ double s_inv2pi_w[64];
    __shared__ uint32_t s_pos[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_start[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_end[kGemma4_31B_MaxBatch];
    __shared__ uint8_t s_valid[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_union[2];      // [0]=union_start, [1]=union_end

    // Initialize 64 proportional RoPE frequencies & per-thread RoPE constants.
    const int t_rot = tid >> 6; // 0..T-1
    const int j_rot = tid & 63; // 0..63
    if (tid < 64) {
        const double omega = pow(rope_base, -2.0 * double(tid) / 512.0);
        s_inv2pi_w[tid] = omega * kInvTwoPi;
    }

    // Initialize CTA-uniform query ranges in LDS (saves VGPRs & prevents scratch spills!).
    if (tid == 0) {
        uint32_t u_s = 0xFFFFFFFFu;
        uint32_t u_e = 0u;
        bool any_v = false;
        if constexpr (QB == 1) {
            const uint32_t pos = d_pos[b_base];
            s_pos[0] = pos;
            uint32_t sb = 0u, eb = 0u;
            bool vb = false;
            if constexpr (UseTreeMask) {
                vb = (page_table != nullptr) || (tree_kv_base + uint32_t(batch) <= capacity);
                sb = min(kv_begin, tree_kv_base);
                eb = tree_kv_base;
                for (int j = 0; j < batch; ++j) s_pos[j] = d_pos[j];
            } else {
                vb = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                      page_table != nullptr, exclusive_kv_end, sb, eb);
            }
            s_valid[0] = vb ? 1u : 0u;
            s_start[0] = sb;
            s_end[0] = eb;
            if (vb) {
                any_v = true;
                u_s = sb;
                u_e = UseTreeMask ? (tree_kv_base + uint32_t(batch)) : eb;
            }
        } else {
            for (int b = 0; b < batch; ++b) {
                const uint32_t pos = d_pos[b];
                s_pos[b] = pos;
                uint32_t sb = 0u, eb = 0u;
                bool vb = false;
                if constexpr (UseTreeMask) {
                    vb = (page_table != nullptr) || (tree_kv_base + uint32_t(batch) <= capacity);
                    sb = min(kv_begin, tree_kv_base);
                    eb = tree_kv_base;
                } else {
                    vb = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                          page_table != nullptr, exclusive_kv_end, sb, eb);
                }
                s_valid[b] = vb ? 1u : 0u;
                s_start[b] = sb;
                s_end[b] = eb;
                if (vb) {
                    any_v = true;
                    if (sb < u_s) u_s = sb;
                    if (eb > u_e) u_e = eb;
                }
            }
            if constexpr (UseTreeMask) {
                if (any_v) u_e = tree_kv_base + uint32_t(batch);
            }
        }
        s_union[0] = any_v ? u_s : 0u;
        s_union[1] = any_v ? u_e : 0u;
    }
    __syncthreads();

    const uint32_t union_start = s_union[0];
    const uint32_t union_end = s_union[1];
    const uint32_t total_keys = (union_end > union_start) ? (union_end - union_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = union_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < union_end) ? min(union_end, k0 + chunk_sz) : k0;

    // Early uniform CTA exit when this split has zero keys (or all queries invalid).
    if (k0 >= k1) {
        if (is_compute_wave) {
            const float z[16]{};
            #pragma unroll
            for (int i = 0; i < QB; ++i) {
                const int b = (QB == 1) ? b_base : (b_base + i);
                if (b < batch) {
                    const bool vb = (QB == 1) ? (s_valid[0] != 0u) : (s_valid[b] != 0u);
                    // Write in blk*32+lane layout? Output is always linear [0..511], so use write_out_512_blk!
                    const int d0 = lane;
                    if (!vb) {
                        if (splits == 1) {
                            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
                            #pragma unroll
                            for (int blk = 0; blk < 16; ++blk) dst[blk * 32 + d0] = NAN;
                        } else {
                            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                            if (lane == 0) { part[0] = NAN; part[1] = 0.0f; }
                            #pragma unroll
                            for (int blk = 0; blk < 16; ++blk) part[2 + blk * 32 + d0] = NAN;
                        }
                    } else {
                        if (splits == 1) {
                            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
                            #pragma unroll
                            for (int blk = 0; blk < 16; ++blk) dst[blk * 32 + d0] = z[blk];
                        } else {
                            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                            if (lane == 0) { part[0] = -INFINITY; part[1] = 0.0f; }
                            #pragma unroll
                            for (int blk = 0; blk < 16; ++blk) part[2 + blk * 32 + d0] = 0.0f;
                        }
                    }
                }
            }
        }
        return;
    }

    // Per-thread RoPE constants (ONLY 6 VGPRs total!).
    const double inv2pi_my = s_inv2pi_w[j_rot];
    const double omega_T = inv2pi_my * kTwoPi * double(T);
    const float stepT_cs = float(cos(omega_T));
    const float stepT_sn = float(sin(omega_T));
    const float wk_lo_my = w_k_norm ? w_k_norm[j_rot] : 1.0f;
    const float wk_hi_my = w_k_norm ? w_k_norm[256 + j_rot] : 1.0f;

    // Load Q[QB][16] in blk*32+lane layout (0 LDS bank conflicts during QK/PV!).
    // Pre-multiply w_k_norm into all 12 unrotated blocks (blk 2..7, 10..15) ONCE!
    float q_reg[QB][16];
    float acc[QB][16];
    float m[QB];
    float l[QB];
    uint32_t common_start = 0u;
    uint32_t common_end = 0xFFFFFFFFu;
    #pragma unroll
    for (int i = 0; i < QB; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            q_reg[i][blk] = 0.0f;
            acc[i][blk] = 0.0f;
        }
    }
    if (is_compute_wave) {
        bool any_w = false;
        #pragma unroll
        for (int i = 0; i < QB; ++i) {
            const int b = (QB == 1) ? b_base : (b_base + i);
            const int slot_m = (QB == 1) ? 0 : b;
            const bool active = (b < batch) && (s_valid[slot_m] != 0u);
            if (active) {
                any_w = true;
                const uint32_t sb = s_start[slot_m];
                const uint32_t eb = s_end[slot_m];
                if (sb > common_start) common_start = sb;
                if (eb < common_end) common_end = eb;
                const float* qp = q + (size_t(b) * qh + q_head) * D;
                #pragma unroll
                for (int blk = 0; blk < 16; ++blk) {
                    const int d = blk * 32 + lane;
                    float qv = qp[d];
                    const bool is_rot = (blk == 0 || blk == 1 || blk == 8 || blk == 9);
                    if (!is_rot && w_k_norm) qv *= w_k_norm[d];
                    q_reg[i][blk] = qv;
                }
            }
        }
        if (!any_w || common_start > common_end) {
            common_start = union_end;
            common_end = union_end;
        }
    }

    const int sess_slot = (separate_caches && b_base < kGemma4_31B_MaxBatch) ? b_base : 0;
    const unsigned char* cs_base = page_table ? c_s : (c_s + s_offs.o[sess_slot]);
    const int32_t* __restrict__ pt = page_table
        ? (page_table + size_t(sessions.s[sess_slot]) * page_table_stride)
        : nullptr;
    const size_t s_row_bytes = kv_head_row_bytes(SFmt, D);
    const size_t kv_stride_bytes = size_t(kvh) * s_row_bytes;

    // Cooperative load geometry: 1 coalesced 8-elem vector load per thread!
    const int t_load = tid >> 6;           // 0..T-1
    const int half_load = ((tid >> 5) & 1) * 256; // 0 or 256
    const int lane_load = tid & 31;        // 0..31

    // Outer 64-token page-aligned chunk loop:
    // - Resolves 1 page ID per 64 tokens (0 page lookups in inner loop).
    // - Refreshes exact RoPE once per 64 tokens (max recurrence <= 64/T - 1 <= 15 steps!).
    // - Identical chunk boundaries for paged and linear -> 0.000e+00 bitwise parity!
    uint32_t p = k0;
    while (p < k1) {
        uint32_t chunk_end = min(k1, (p & ~63u) + 64u);
        bool is_tree_chunk = false;
        if constexpr (UseTreeMask) {
            if (p < tree_kv_base && chunk_end > tree_kv_base) {
                chunk_end = tree_kv_base;
            } else if (p >= tree_kv_base) {
                is_tree_chunk = true;
            }
        }

        const uint32_t phys_start = pt
            ? ((uint32_t(pt[p >> kKvPageShift]) << kKvPageShift) | (p & kKvPageMask))
            : p;
        const unsigned char* s_chunk_ptr = cs_base + (size_t(phys_start) * kvh + kh) * s_row_bytes;

        float cur_cs = 1.0f, cur_sn = 0.0f;
        if (!is_tree_chunk) {
            rope_sincos_exact(p + uint32_t(t_rot), inv2pi_my, cur_sn, cur_cs);
        }

        for (uint32_t ptile = p; ptile < chunk_end; ptile += uint32_t(T)) {
            const int tile_n = int(min(uint32_t(T), chunk_end - ptile));

            // Step 1: Cooperative coalesced DRAM load of tile_n tokens into s_S[0..tile_n-1][512].
            if (t_load < tile_n) {
                const unsigned char* row_ptr = s_chunk_ptr + size_t(ptile - p + uint32_t(t_load)) * kv_stride_bytes;
                const auto raw = aligned16
                    ? load_kv_raw8<SFmt, D, true>(row_ptr, half_load, lane_load)
                    : load_kv_raw8<SFmt, D, false>(row_ptr, half_load, lane_load);
                float vals[8];
                unpack_kv_raw8<SFmt>(raw, vals);
                float* dst_s = &s_S[t_load][half_load + lane_load * 8];
                *reinterpret_cast<float4*>(dst_s)     = make_float4(vals[0], vals[1], vals[2], vals[3]);
                *reinterpret_cast<float4*>(dst_s + 4) = make_float4(vals[4], vals[5], vals[6], vals[7]);
            }
            __syncthreads();

            // Step 2: Cooperative 64-pair proportional RoPE (1 pair/thread, 100% uniform!).
            if (t_rot < tile_n) {
                float cs = cur_cs;
                float sn = cur_sn;
                if constexpr (UseTreeMask) {
                    if (is_tree_chunk) {
                        const uint32_t j_node = (ptile + uint32_t(t_rot)) - tree_kv_base;
                        const uint32_t rpos = (j_node < uint32_t(batch)) ? s_pos[j_node] : (ptile + uint32_t(t_rot));
                        rope_sincos_exact(rpos, inv2pi_my, sn, cs);
                    }
                }
                const float a = s_S[t_rot][j_rot] * wk_lo_my;
                const float bv = s_S[t_rot][256 + j_rot] * wk_hi_my;
                s_Krot[t_rot][j_rot]      = __builtin_fmaf(a, cs, -bv * sn);
                s_Krot[t_rot][64 + j_rot] = __builtin_fmaf(a, sn,  bv * cs);
                if (!is_tree_chunk && (ptile + uint32_t(T) < chunk_end)) {
                    cur_cs = __builtin_fmaf(cs, stepT_cs, -sn * stepT_sn);
                    cur_sn = __builtin_fmaf(sn, stepT_cs,  cs * stepT_sn);
                }
            }
            __syncthreads();

            // Step 3: Zero-conflict QK dot + T-token batched online softmax + PV accumulation!
            if (is_compute_wave) {
                const bool fully_unmasked = (!is_tree_chunk) &&
                                            (ptile >= common_start) &&
                                            (ptile + uint32_t(tile_n) <= common_end);
                float scores[QB][T];
                #pragma unroll
                for (int i = 0; i < QB; ++i) {
                    #pragma unroll
                    for (int t = 0; t < T; ++t) scores[i][t] = -INFINITY;
                }

                // QK scores over tile_n tokens (0 bank conflicts, 0 divergence!).
                for (int t = 0; t < tile_n; ++t) {
                    const float* kr = s_Krot[t];
                    const float* sr = s_S[t];
                    float d_acc[QB]{};

                    // Rotating blocks 0, 1, 8, 9 (from s_Krot)
                    const float k0_v = kr[lane];
                    const float k1_v = kr[32 + lane];
                    const float k8_v = kr[64 + lane];
                    const float k9_v = kr[96 + lane];
                    #pragma unroll
                    for (int i = 0; i < QB; ++i) {
                        float d0 = __builtin_fmaf(q_reg[i][0], k0_v, 0.0f);
                        float d1 = __builtin_fmaf(q_reg[i][1], k1_v, 0.0f);
                        d0 = __builtin_fmaf(q_reg[i][8], k8_v, d0);
                        d1 = __builtin_fmaf(q_reg[i][9], k9_v, d1);
                        d_acc[i] = d0 + d1;
                    }
                    // Unrotated blocks 2..7, 10..15 (from s_S; w_k_norm already in q_reg!)
                    #pragma unroll
                    for (int blk = 2; blk <= 7; blk += 2) {
                        const float v0 = sr[blk * 32 + lane];
                        const float v1 = sr[(blk + 1) * 32 + lane];
                        #pragma unroll
                        for (int i = 0; i < QB; ++i) {
                            d_acc[i] = __builtin_fmaf(q_reg[i][blk], v0, d_acc[i]);
                            d_acc[i] = __builtin_fmaf(q_reg[i][blk + 1], v1, d_acc[i]);
                        }
                    }
                    #pragma unroll
                    for (int blk = 10; blk <= 15; blk += 2) {
                        const float v0 = sr[blk * 32 + lane];
                        const float v1 = sr[(blk + 1) * 32 + lane];
                        #pragma unroll
                        for (int i = 0; i < QB; ++i) {
                            d_acc[i] = __builtin_fmaf(q_reg[i][blk], v0, d_acc[i]);
                            d_acc[i] = __builtin_fmaf(q_reg[i][blk + 1], v1, d_acc[i]);
                        }
                    }

                    const uint32_t pk_t = ptile + uint32_t(t);
                    #pragma unroll
                    for (int i = 0; i < QB; ++i) {
                        const float sc = wave_sum_32(d_acc[i]);
                        if (fully_unmasked) {
                            scores[i][t] = sc;
                        } else {
                            const int b = (QB == 1) ? b_base : (b_base + i);
                            const int sm = (QB == 1) ? 0 : b;
                            bool attend = (b < batch) && (s_valid[sm] != 0u);
                            if (attend) {
                                if constexpr (UseTreeMask) {
                                    if (is_tree_chunk) {
                                        const uint32_t j_node = pk_t - tree_kv_base;
                                        attend = (j_node < uint32_t(batch)) &&
                                                 (((tree_mask.m[b] >> j_node) & 1u) != 0u);
                                    } else {
                                        attend = (pk_t >= s_start[sm]) && (pk_t < s_end[sm]);
                                    }
                                } else {
                                    attend = (pk_t >= s_start[sm]) && (pk_t < s_end[sm]);
                                }
                            }
                            scores[i][t] = attend ? sc : -INFINITY;
                        }
                    }
                }

                // T-token batched online softmax (1 acc rescale per T tokens!).
                #pragma unroll
                for (int i = 0; i < QB; ++i) {
                    float m_tile = -INFINITY;
                    #pragma unroll
                    for (int t = 0; t < T; ++t) m_tile = fmaxf(m_tile, scores[i][t]);

                    if (m_tile > -INFINITY) {
                        const float m_new = fmaxf(m[i], m_tile);
                        const float alpha = (l[i] > 0.0f) ? expf(m[i] - m_new) : 0.0f;
                        float l_tile = 0.0f;
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const float wt = (scores[i][t] > -INFINITY) ? expf(scores[i][t] - m_new) : 0.0f;
                            if (lane == 0) s_w[wave][i][t] = wt;
                            l_tile += wt;
                        }
                        l[i] = l[i] * alpha + l_tile;
                        m[i] = m_new;
                        #pragma unroll
                        for (int blk = 0; blk < 16; ++blk) acc[i][blk] *= alpha;
                    } else {
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            if (lane == 0) s_w[wave][i][t] = 0.0f;
                        }
                    }
                }

                // PV accumulation over tile_n tokens (V == S directly in s_S, 0 bank conflicts!).
                for (int t = 0; t < tile_n; ++t) {
                    const float* sr = s_S[t];
                    float wt[QB];
                    #pragma unroll
                    for (int i = 0; i < QB; ++i) wt[i] = s_w[wave][i][t];
                    #pragma unroll
                    for (int blk = 0; blk < 16; blk += 2) {
                        const float v0 = sr[blk * 32 + lane];
                        const float v1 = sr[(blk + 1) * 32 + lane];
                        #pragma unroll
                        for (int i = 0; i < QB; ++i) {
                            acc[i][blk]     = __builtin_fmaf(wt[i], v0, acc[i][blk]);
                            acc[i][blk + 1] = __builtin_fmaf(wt[i], v1, acc[i][blk + 1]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        p = chunk_end;
    }

    // Write final output / split partial in blk*32+lane layout (coalesced float stores!).
    if (is_compute_wave) {
        #pragma unroll
        for (int i = 0; i < QB; ++i) {
            const int b = (QB == 1) ? b_base : (b_base + i);
            if (b >= batch) continue;
            const int sm = (QB == 1) ? 0 : b;
            const bool vb = (s_valid[sm] != 0u);
            if (!vb) {
                if (splits == 1) {
                    float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
                    #pragma unroll
                    for (int blk = 0; blk < 16; ++blk) dst[blk * 32 + lane] = NAN;
                } else {
                    float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                    if (lane == 0) { part[0] = NAN; part[1] = 0.0f; }
                    #pragma unroll
                    for (int blk = 0; blk < 16; ++blk) part[2 + blk * 32 + lane] = NAN;
                }
            } else if (splits == 1) {
                const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
                float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
                #pragma unroll
                for (int blk = 0; blk < 16; ++blk) dst[blk * 32 + lane] = acc[i][blk] * inv_l;
            } else {
                float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
                if (lane == 0) {
                    part[0] = (l[i] > 0.0f) ? m[i] : -INFINITY;
                    part[1] = l[i];
                }
                #pragma unroll
                for (int blk = 0; blk < 16; ++blk) part[2 + blk * 32 + lane] = acc[i][blk];
            }
        }
    }
}

// ============================================================================
// 2B-1. Ultra-Fast Zero-LDS-Panel Streaming B=1 / Multi-Session k_eq_v Kernel
// ============================================================================
// Follows src/decode_gqa.hip gqa_wave_partial pattern:
// - 0 LDS panel staging for S, ONLY 1 __syncthreads() per 64-token page chunk
//   (to compute all 64 initial exact RoPE sin/cos in parallel across tid < 64!).
// - 2-key software-pipelined uint4/float4/uint2/uint32 loads with 1 rescale per 2 keys.
// - Identical 64-token page boundaries for paged & linear -> 0.000e+00 parity!
template<KvFormat SFmt, bool UseTreeMask>
__global__ __launch_bounds__(256)
void decode_attn_global_keqv_b1_stream_kernel(const float* __restrict__ q,
                                              const unsigned char* __restrict__ c_s,
                                              const float* __restrict__ w_k_norm,
                                              const uint32_t* __restrict__ d_pos,
                                              float* __restrict__ out_or_partials,
                                              int batch, int qh, int kvh, uint32_t capacity,
                                              uint32_t kv_begin, bool separate_caches,
                                              bool exclusive_kv_end, int splits, bool aligned16,
                                              double rope_base, Offsets8 s_offs,
                                              const int32_t* __restrict__ page_table,
                                              uint32_t page_table_stride, Sessions8 sessions,
                                              Mask8 tree_mask, uint32_t tree_kv_base) {
    constexpr int D = 512;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int b  = blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = qh / kvh;
    const bool is_compute_wave = (wave < g);
    const int q_head = kh * g + (is_compute_wave ? wave : 0);

    // Transposed [c][lane] layout (j = lane*8 + c) -> 100% bank-conflict-free LDS for lane 0..7!
    __shared__ double s_inv2pi_w[64];
    __shared__ float s_cs0[8][8];
    __shared__ float s_sn0[8][8];
    __shared__ float s_step_cs[8][8];
    __shared__ float s_step_sn[8][8];
    __shared__ float s_wk_lo[8][8];
    __shared__ float s_wk_hi[8][8];

    for (int j = tid; j < 64; j += blockDim.x) {
        const int l_idx = j >> 3;
        const int c_idx = j & 7;
        const double omega = pow(rope_base, -2.0 * double(j) / 512.0);
        s_inv2pi_w[j] = omega * kInvTwoPi;
        s_step_cs[c_idx][l_idx] = float(cos(omega));
        s_step_sn[c_idx][l_idx] = float(sin(omega));
        s_wk_lo[c_idx][l_idx] = w_k_norm ? w_k_norm[j] : 1.0f;
        s_wk_hi[c_idx][l_idx] = w_k_norm ? w_k_norm[256 + j] : 1.0f;
    }
    __syncthreads();

    const uint32_t pos = d_pos[b];
    uint32_t range_start = 0u, range_end = 0u;
    bool valid = false;
    if constexpr (UseTreeMask) {
        valid = (page_table != nullptr) || (tree_kv_base + uint32_t(batch) <= capacity);
        range_start = min(kv_begin, tree_kv_base);
        range_end = tree_kv_base + uint32_t(batch);
    } else {
        valid = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                 page_table != nullptr, exclusive_kv_end,
                                 range_start, range_end);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float acc[16]{};

    if (!valid) {
        if (is_compute_wave) {
            write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, false, m, l, acc);
        }
        return;
    }

    const uint32_t total_keys = (range_end > range_start) ? (range_end - range_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = range_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < range_end) ? min(range_end, k0 + chunk_sz) : k0;

    if (k0 >= k1) {
        if (is_compute_wave) {
            write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
        }
        return;
    }

    // Load Q[16] in contiguous lane*8 layout; fold w_k_norm into unrotated lanes (lane >= 8) ONCE!
    float q_reg[16]{};
    const bool is_rot_lane = (lane < 8);
    if (is_compute_wave) {
        const float* qp = q + (size_t(b) * qh + q_head) * D;
        const int d_lo0 = lane * 8;
        const int d_hi0 = 256 + d_lo0;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float ql = qp[d_lo0 + c];
            float qh_v = qp[d_hi0 + c];
            if (!is_rot_lane && w_k_norm) {
                ql *= w_k_norm[d_lo0 + c];
                qh_v *= w_k_norm[d_hi0 + c];
            }
            q_reg[c]     = ql;
            q_reg[8 + c] = qh_v;
        }
    }

    const int sess_slot = (separate_caches && b < kGemma4_31B_MaxBatch) ? b : 0;
    const unsigned char* cs_base = page_table ? c_s : (c_s + s_offs.o[sess_slot]);
    const int32_t* __restrict__ pt = page_table
        ? (page_table + size_t(sessions.s[sess_slot]) * page_table_stride)
        : nullptr;
    const size_t s_row_bytes = kv_head_row_bytes(SFmt, D);
    const size_t kv_stride_bytes = size_t(kvh) * s_row_bytes;

    float cur_cs[8], cur_sn[8];

    auto score_raw_pair = [&](const RawVec8<SFmt>& r_lo, const RawVec8<SFmt>& r_hi, bool do_step) -> float {
        float local_dot = 0.0f;
        if (is_rot_lane) {
            float sf_lo[8], sf_hi[8];
            unpack_kv_raw8<SFmt>(r_lo, sf_lo);
            unpack_kv_raw8<SFmt>(r_hi, sf_hi);
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float a = sf_lo[c] * s_wk_lo[c][lane];
                const float bv = sf_hi[c] * s_wk_hi[c][lane];
                const float cs = cur_cs[c];
                const float sn = cur_sn[c];
                const float k_lo = __builtin_fmaf(a, cs, -bv * sn);
                const float k_hi = __builtin_fmaf(a, sn,  bv * cs);
                if (c & 1) {
                    d1 = __builtin_fmaf(q_reg[c], k_lo, d1);
                    d1 = __builtin_fmaf(q_reg[8 + c], k_hi, d1);
                } else {
                    d0 = __builtin_fmaf(q_reg[c], k_lo, d0);
                    d0 = __builtin_fmaf(q_reg[8 + c], k_hi, d0);
                }
                if (do_step) {
                    const float sc = s_step_cs[c][lane];
                    const float ss = s_step_sn[c][lane];
                    cur_cs[c] = __builtin_fmaf(cs, sc, -sn * ss);
                    cur_sn[c] = __builtin_fmaf(sn, sc,  cs * ss);
                }
            }
            local_dot = d0 + d1;
        } else {
            local_dot = dot_raw8<SFmt>(q_reg, r_lo) + dot_raw8<SFmt>(q_reg + 8, r_hi);
        }
        return wave_sum_32(local_dot);
    };

    const uint32_t prefix_end = UseTreeMask ? min(k1, tree_kv_base) : k1;
    uint32_t p = k0;

    // 64-token page-aligned outer loop: ONLY 1 parallel FP64 RoPE init & 1 __syncthreads() per 64 tokens!
    while (p < prefix_end) {
        const uint32_t chunk_end = min(prefix_end, (p & ~63u) + 64u);

        // Parallel 64-thread exact RoPE refresh (1 FP64 call per 64 tokens across the entire CTA!)
        for (int j = tid; j < 64; j += blockDim.x) {
            float sn, cs;
            rope_sincos_exact(p, s_inv2pi_w[j], sn, cs);
            s_cs0[j & 7][j >> 3] = cs;
            s_sn0[j & 7][j >> 3] = sn;
        }
        __syncthreads();

        if (is_compute_wave) {
            if (is_rot_lane) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    cur_cs[c] = s_cs0[c][lane];
                    cur_sn[c] = s_sn0[c][lane];
                }
            }

            const uint32_t phys_start = pt
                ? ((uint32_t(pt[p >> kKvPageShift]) << kKvPageShift) | (p & kKvPageMask))
                : p;
            const unsigned char* s_ptr = cs_base + (size_t(phys_start) * kvh + kh) * s_row_bytes;

            uint32_t pk = p;
            if (aligned16) {
                // Zero-barrier 2-key software-pipelined streaming loop!
                for (; pk + 1u < chunk_end; pk += 2u) {
                    const auto r0_lo = load_kv_raw8<SFmt, D, true>(s_ptr, 0, lane);
                    const auto r0_hi = load_kv_raw8<SFmt, D, true>(s_ptr, 256, lane);
                    const auto r1_lo = load_kv_raw8<SFmt, D, true>(s_ptr + kv_stride_bytes, 0, lane);
                    const auto r1_hi = load_kv_raw8<SFmt, D, true>(s_ptr + kv_stride_bytes, 256, lane);
                    #if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
                    #endif
                    const float s0 = score_raw_pair(r0_lo, r0_hi, true);
                    const float s1 = score_raw_pair(r1_lo, r1_hi, (pk + 2u < chunk_end));

                    const float m_new = fmaxf(m, fmaxf(s0, s1));
                    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    const float w0 = expf(s0 - m_new);
                    const float w1 = expf(s1 - m_new);
                    l = l * alpha + (w0 + w1);
                    m = m_new;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) acc[c] *= alpha;
                    fma_raw8<SFmt>(w0, r0_lo, acc);
                    fma_raw8<SFmt>(w0, r0_hi, acc + 8);
                    fma_raw8<SFmt>(w1, r1_lo, acc);
                    fma_raw8<SFmt>(w1, r1_hi, acc + 8);
                    s_ptr += 2 * kv_stride_bytes;
                }
            }
            for (; pk < chunk_end; ++pk) {
                const auto r_lo = aligned16 ? load_kv_raw8<SFmt, D, true>(s_ptr, 0, lane)
                                            : load_kv_raw8<SFmt, D, false>(s_ptr, 0, lane);
                const auto r_hi = aligned16 ? load_kv_raw8<SFmt, D, true>(s_ptr, 256, lane)
                                            : load_kv_raw8<SFmt, D, false>(s_ptr, 256, lane);
                const float sc = score_raw_pair(r_lo, r_hi, (pk + 1u < chunk_end));
                const float m_new = fmaxf(m, sc);
                const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                const float w = expf(sc - m_new);
                l = l * alpha + w;
                m = m_new;
                #pragma unroll
                for (int c = 0; c < 16; ++c) acc[c] *= alpha;
                fma_raw8<SFmt>(w, r_lo, acc);
                fma_raw8<SFmt>(w, r_hi, acc + 8);
                s_ptr += kv_stride_bytes;
            }
        }
        p = chunk_end;
        if (p < prefix_end) __syncthreads();
    }

    if constexpr (UseTreeMask) {
        if (is_compute_wave) {
            for (uint32_t pk = max(k0, tree_kv_base); pk < k1; ++pk) {
                const uint32_t j = pk - tree_kv_base;
                if (j < uint32_t(batch) && (((tree_mask.m[b] >> j) & 1u) != 0u)) {
                    const uint32_t phys = pt
                        ? ((uint32_t(pt[pk >> kKvPageShift]) << kKvPageShift) | (pk & kKvPageMask))
                        : pk;
                    const unsigned char* s_row = cs_base + (size_t(phys) * kvh + kh) * s_row_bytes;
                    const auto r_lo = aligned16 ? load_kv_raw8<SFmt, D, true>(s_row, 0, lane)
                                                : load_kv_raw8<SFmt, D, false>(s_row, 0, lane);
                    const auto r_hi = aligned16 ? load_kv_raw8<SFmt, D, true>(s_row, 256, lane)
                                                : load_kv_raw8<SFmt, D, false>(s_row, 256, lane);
                    if (is_rot_lane) {
                        const uint32_t rope_pos = d_pos[j];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            rope_sincos_exact(rope_pos, s_inv2pi_w[lane * 8 + c], cur_sn[c], cur_cs[c]);
                        }
                    }
                    const float sc = score_raw_pair(r_lo, r_hi, false);
                    const float m_new = fmaxf(m, sc);
                    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    const float w = expf(sc - m_new);
                    l = l * alpha + w;
                    m = m_new;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) acc[c] *= alpha;
                    fma_raw8<SFmt>(w, r_lo, acc);
                    fma_raw8<SFmt>(w, r_hi, acc + 8);
                }
            }
        }
    }

    if (is_compute_wave) {
        write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
    }
}

// ============================================================================
// 2B-2. High-Bandwidth CTA-Cooperative 8-Token B=1 / Multi-Session k_eq_v Kernel
// ============================================================================
// - All 8 waves cooperate to read 8 tokens once from DRAM (2x uint4/thread for FP16!)
//   into 8 KB LDS s_v[8][512], cutting DRAM/L2 requests per KV head by 8x!
// - Shared 1x balanced 2-pair/lane proportional RoPE into 2 KB LDS s_krot[8][128]
//   (using compile-time __constant__ tables & fast exact range reduction, 0 pow/floor!).
// - Software-pipelined prefetch of the next 8-token tile overlaps DRAM with LDS QK+PV.
// - Native fdot2 (v_dot2_f32_f16) on RDNA3 (gfx11) & RDNA4 (gfx12), <= 99 VGPRs, 0 spills!
// - Supports f16, q8_0, q4_0, dynamic 1 <= G <= 8, paged == linear (0.000e+00),
//   separate_caches, exclusive_kv_end, and 8-bit speculative tree masks.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define G4_31B_ATTN_WMMA_GFX12 1
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
#define G4_31B_ATTN_WMMA_GFX11 1
#endif

template<KvFormat SFmt>
__device__ __forceinline__ uint4 pack_raw8_to_half8(const RawVec8<SFmt>& r) {
    if constexpr (SFmt == KvFormat::f16) {
        return r.pk.u;
    } else {
        float vals[8];
        unpack_kv_raw8<SFmt>(r, vals);
        union { uint4 u; __half2 h[4]; } out;
        out.h[0] = __floats2half2_rn(vals[0], vals[1]);
        out.h[1] = __floats2half2_rn(vals[2], vals[3]);
        out.h[2] = __floats2half2_rn(vals[4], vals[5]);
        out.h[3] = __floats2half2_rn(vals[6], vals[7]);
        return out.u;
    }
}

template<KvFormat SFmt, bool UseTreeMask>
__global__ __launch_bounds__(256)
void decode_attn_global_keqv_b1_cta8_kernel(const float* __restrict__ q,
                                            const unsigned char* __restrict__ c_s,
                                            const float* __restrict__ w_k_norm,
                                            const uint32_t* __restrict__ d_pos,
                                            float* __restrict__ out_or_partials,
                                            int batch, int qh, int kvh, uint32_t capacity,
                                            uint32_t kv_begin, bool separate_caches,
                                            bool exclusive_kv_end, int splits, bool aligned16,
                                            Offsets8 s_offs,
                                            const int32_t* __restrict__ page_table,
                                            uint32_t page_table_stride, Sessions8 sessions,
                                            Mask8 tree_mask, uint32_t tree_kv_base) {
    constexpr int D = 512;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int b  = blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = qh / kvh;
    const bool is_compute_wave = (wave < g);
    const int q_head = kh * g + (is_compute_wave ? wave : 0);

    const uint32_t pos = d_pos[b];
    uint32_t range_start = 0u, range_end = 0u;
    bool valid = false;
    if constexpr (UseTreeMask) {
        valid = (page_table != nullptr) || (tree_kv_base + uint32_t(batch) <= capacity);
        range_start = min(kv_begin, tree_kv_base);
        range_end = tree_kv_base + uint32_t(batch);
    } else {
        valid = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                 page_table != nullptr, exclusive_kv_end,
                                 range_start, range_end);
    }

    float acc[16]{};
    float m = -INFINITY;
    float l = 0.0f;

    if (!valid) {
        if (is_compute_wave) {
            write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, false, m, l, acc);
        }
        return;
    }

    const uint32_t total_keys = (range_end > range_start) ? (range_end - range_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = range_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < range_end) ? min(range_end, k0 + chunk_sz) : k0;

    if (k0 >= k1) {
        if (is_compute_wave) {
            write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
        }
        return;
    }

    // 10.5 KB total LDS -> up to 6 CTAs/CU on RDNA3/RDNA4!
    alignas(16) __shared__ __half s_v[8][512];
    alignas(16) __shared__ __half s_krot[8][128];
    __shared__ float s_wkl[64];
    __shared__ float s_wkh[64];
    if (tid < 64) {
        s_wkl[tid] = w_k_norm ? w_k_norm[tid] : 1.0f;
        s_wkh[tid] = w_k_norm ? w_k_norm[256 + tid] : 1.0f;
    }
    __syncthreads();

    const int d0 = lane * 8;
    const bool is_rot = (lane < 8);
    using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
    Half2Vec qlo[4]{}, qhi[4]{};
    if (is_compute_wave) {
        const float* qp = q + (size_t(b) * qh + q_head) * D;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float wl0 = w_k_norm ? w_k_norm[d0 + 2 * c] : 1.0f;
            const float wl1 = w_k_norm ? w_k_norm[d0 + 2 * c + 1] : 1.0f;
            const float wh0 = w_k_norm ? w_k_norm[256 + d0 + 2 * c] : 1.0f;
            const float wh1 = w_k_norm ? w_k_norm[256 + d0 + 2 * c + 1] : 1.0f;
            qlo[c] = Half2Vec{
                static_cast<_Float16>(is_rot ? qp[d0 + 2 * c] : (qp[d0 + 2 * c] * wl0)),
                static_cast<_Float16>(is_rot ? qp[d0 + 2 * c + 1] : (qp[d0 + 2 * c + 1] * wl1))
            };
            qhi[c] = Half2Vec{
                static_cast<_Float16>(is_rot ? qp[256 + d0 + 2 * c] : (qp[256 + d0 + 2 * c] * wh0)),
                static_cast<_Float16>(is_rot ? qp[256 + d0 + 2 * c + 1] : (qp[256 + d0 + 2 * c + 1] * wh1))
            };
        }
    }

    const int sess_slot = (separate_caches && b < kGemma4_31B_MaxBatch) ? b : 0;
    const unsigned char* cs_base = page_table ? c_s : (c_s + s_offs.o[sess_slot]);
    const int32_t* __restrict__ pt = page_table
        ? (page_table + size_t(sessions.s[sess_slot]) * page_table_stride)
        : nullptr;
    const size_t s_row_bytes = kv_head_row_bytes(SFmt, D);
    const size_t kv_stride_bytes = size_t(kvh) * s_row_bytes;

    const int rj0 = 2 * lane;
    const int rj1 = 2 * lane + 1;
    union P8 { uint4 u; __half2 h[4]; };

    auto load_row_pair = [&](const unsigned char* row, RawVec8<SFmt>& out_lo, RawVec8<SFmt>& out_hi) {
        if constexpr (SFmt == KvFormat::f16) {
            if (aligned16) {
                const auto* hrow = reinterpret_cast<const __half*>(row);
                out_lo.pk.u = reinterpret_cast<const uint4*>(hrow)[lane];
                out_hi.pk.u = reinterpret_cast<const uint4*>(hrow + 256)[lane];
            } else {
                out_lo = load_kv_raw8<KvFormat::f16, D, false>(row, 0, lane);
                out_hi = load_kv_raw8<KvFormat::f16, D, false>(row, 256, lane);
            }
        } else {
            out_lo = aligned16 ? load_kv_raw8<SFmt, D, true>(row, 0, lane)
                               : load_kv_raw8<SFmt, D, false>(row, 0, lane);
            out_hi = aligned16 ? load_kv_raw8<SFmt, D, true>(row, 256, lane)
                               : load_kv_raw8<SFmt, D, false>(row, 256, lane);
        }
    };

    uint32_t p = k0;
    while (p < k1) {
        uint32_t chunk_end = min(k1, (p & ~63u) + 64u);
        bool is_tree_chunk = false;
        if constexpr (UseTreeMask) {
            if (p < tree_kv_base && chunk_end > tree_kv_base) {
                chunk_end = tree_kv_base;
            } else if (p >= tree_kv_base) {
                is_tree_chunk = true;
            }
        }

        const uint32_t phys_start = pt
            ? ((uint32_t(pt[p >> kKvPageShift]) << kKvPageShift) | (p & kKvPageMask))
            : p;
        const unsigned char* s_chunk_ptr = cs_base + (size_t(phys_start) * kvh + kh) * s_row_bytes;

        float cs0 = 1.0f, sn0 = 0.0f, cs1 = 1.0f, sn1 = 0.0f;
        if (!is_tree_chunk) {
            rope_sincos_fast_exact(p + uint32_t(wave), kPropInv2PiOmega[rj0], sn0, cs0);
            rope_sincos_fast_exact(p + uint32_t(wave), kPropInv2PiOmega[rj1], sn1, cs1);
        }

        uint32_t pk = p;
        uint32_t ntok = min(8u, chunk_end - pk);
        RawVec8<SFmt> v_lo{}, v_hi{};
        if (uint32_t(wave) < ntok) {
            const unsigned char* row = s_chunk_ptr + size_t((pk - p) + uint32_t(wave)) * kv_stride_bytes;
            load_row_pair(row, v_lo, v_hi);
        }

        while (pk < chunk_end) {
            if (uint32_t(wave) < ntok) {
                reinterpret_cast<uint4*>(s_v[wave])[lane] = pack_raw8_to_half8<SFmt>(v_lo);
                reinterpret_cast<uint4*>(s_v[wave] + 256)[lane] = pack_raw8_to_half8<SFmt>(v_hi);
            }
            __syncthreads();

            if (uint32_t(wave) < ntok) {
                float rcs0 = cs0, rsn0 = sn0, rcs1 = cs1, rsn1 = sn1;
                if constexpr (UseTreeMask) {
                    if (is_tree_chunk) {
                        const uint32_t j_node = (pk + uint32_t(wave)) - tree_kv_base;
                        const uint32_t rpos = (j_node < uint32_t(batch)) ? d_pos[j_node] : (pk + uint32_t(wave));
                        rope_sincos_fast_exact(rpos, kPropInv2PiOmega[rj0], rsn0, rcs0);
                        rope_sincos_fast_exact(rpos, kPropInv2PiOmega[rj1], rsn1, rcs1);
                    }
                }
                const float2 rl = __half22float2(reinterpret_cast<const __half2*>(s_v[wave])[lane]);
                const float2 rh = __half22float2(reinterpret_cast<const __half2*>(s_v[wave] + 256)[lane]);
                const float a0 = rl.x * s_wkl[rj0], b0 = rh.x * s_wkh[rj0];
                const float a1 = rl.y * s_wkl[rj1], b1 = rh.y * s_wkh[rj1];
                reinterpret_cast<__half2*>(s_krot[wave])[lane] = __floats2half2_rn(
                    fmaf(a0, rcs0, -b0 * rsn0), fmaf(a1, rcs1, -b1 * rsn1));
                reinterpret_cast<__half2*>(s_krot[wave] + 64)[lane] = __floats2half2_rn(
                    fmaf(a0, rsn0,  b0 * rcs0), fmaf(a1, rsn1,  b1 * rcs1));
                if (!is_tree_chunk && (pk + ntok < chunk_end)) {
                    const float sc0 = kPropStep8Cs[rj0], ss0 = kPropStep8Sn[rj0];
                    const float sc1 = kPropStep8Cs[rj1], ss1 = kPropStep8Sn[rj1];
                    const float ncs0 = fmaf(cs0, sc0, -sn0 * ss0), nsn0 = fmaf(sn0, sc0, cs0 * ss0);
                    const float ncs1 = fmaf(cs1, sc1, -sn1 * ss1), nsn1 = fmaf(sn1, sc1, cs1 * ss1);
                    cs0 = ncs0; sn0 = nsn0; cs1 = ncs1; sn1 = nsn1;
                }
            }
            __syncthreads();

            const uint32_t next_pk = pk + ntok;
            const uint32_t next_ntok = (next_pk < chunk_end) ? min(8u, chunk_end - next_pk) : 0u;
            if (uint32_t(wave) < next_ntok) {
                const unsigned char* row = s_chunk_ptr + size_t((next_pk - p) + uint32_t(wave)) * kv_stride_bytes;
                load_row_pair(row, v_lo, v_hi);
            }

            if (is_compute_wave) {
                float scores[8];
                #pragma unroll
                for (uint32_t t = 0; t < 8u; ++t) {
                    bool attend = (t < ntok);
                    if constexpr (UseTreeMask) {
                        if (attend && is_tree_chunk) {
                            const uint32_t j_node = (pk + t) - tree_kv_base;
                            attend = (j_node < uint32_t(batch)) &&
                                     (((tree_mask.m[b] >> j_node) & 1u) != 0u);
                        }
                    }
                    if (attend) {
                        P8 klo, khi;
                        if (is_rot) {
                            klo.u = reinterpret_cast<const uint4*>(s_krot[t])[lane];
                            khi.u = reinterpret_cast<const uint4*>(s_krot[t] + 64)[lane];
                        } else {
                            klo.u = reinterpret_cast<const uint4*>(s_v[t])[lane];
                            khi.u = reinterpret_cast<const uint4*>(s_v[t] + 256)[lane];
                        }
                        float da = 0.0f, db = 0.0f;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
#if defined(G4_31B_ATTN_WMMA_GFX11) || defined(G4_31B_ATTN_WMMA_GFX12)
                            da = __builtin_amdgcn_fdot2(__builtin_bit_cast(Half2Vec, klo.h[c]), qlo[c], da, false);
                            db = __builtin_amdgcn_fdot2(__builtin_bit_cast(Half2Vec, khi.h[c]), qhi[c], db, false);
#else
                            const float2 fl = __half22float2(klo.h[c]), fh = __half22float2(khi.h[c]);
                            da = fmaf(float(qlo[c][0]), fl.x, da);
                            db = fmaf(float(qlo[c][1]), fl.y, db);
                            da = fmaf(float(qhi[c][0]), fh.x, da);
                            db = fmaf(float(qhi[c][1]), fh.y, db);
#endif
                        }
                        scores[t] = wave_sum_32(da + db);
                    } else {
                        scores[t] = -INFINITY;
                    }
                }

                float tmax = m;
                #pragma unroll
                for (uint32_t t = 0; t < 8u; ++t) tmax = fmaxf(tmax, scores[t]);

                if (tmax > -INFINITY) {
                    const float al = (l > 0.0f) ? expf(m - tmax) : 0.0f;
                    float ws = 0.0f;
                    #pragma unroll
                    for (uint32_t t = 0; t < 8u; ++t) {
                        const float wt = (scores[t] > -INFINITY) ? expf(scores[t] - tmax) : 0.0f;
                        scores[t] = wt;
                        ws += wt;
                    }
                    l = l * al + ws;
                    m = tmax;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) acc[c] *= al;

                    #pragma unroll
                    for (uint32_t t = 0; t < 8u; ++t) {
                        const float w = scores[t];
                        if (w != 0.0f) {
                            P8 vlo, vhi;
                            vlo.u = reinterpret_cast<const uint4*>(s_v[t])[lane];
                            vhi.u = reinterpret_cast<const uint4*>(s_v[t] + 256)[lane];
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const float2 fl = __half22float2(vlo.h[c]), fh = __half22float2(vhi.h[c]);
                                acc[2 * c]     = fmaf(w, fl.x, acc[2 * c]);
                                acc[2 * c + 1] = fmaf(w, fl.y, acc[2 * c + 1]);
                                acc[8 + 2 * c]     = fmaf(w, fh.x, acc[8 + 2 * c]);
                                acc[8 + 2 * c + 1] = fmaf(w, fh.y, acc[8 + 2 * c + 1]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            pk = next_pk;
            ntok = next_ntok;
        }
        p = chunk_end;
    }

    if (is_compute_wave) {
        write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
    }
}

// ============================================================================
// 2B-3. Native RDNA3 (gfx11) & RDNA4 (gfx12) N_k=32 Reused-Q WMMA Multi-Query Kernel
// ============================================================================
// Packs Q_eff = _Float16[KVH, B*G, 512] with w_k_norm folded into unrotated dims ONCE
// (into the idle `out` buffer when splits > 1 && q != out — zero extra workspace!).
// Then each 256-thread CTA (8 waves = 4 M-tiles x 2 D-halves) processes NK = 32 KV tokens/tile:
// - Burst 4+4 coalesced uint4 loads/thread -> s_S[32][520] (33.3 KB)
// - Shared 1x 64-pair proportional RoPE -> s_krot[32][136] (8.7 KB)
// - Reused-Q QK WMMA: loads each Q_eff 16-elem fragment ONCE across BOTH t=0..15 & t=16..31!
// - Separate s_scores0/s_scores1 (16.4 KB) eliminates Barrier 3 (total LDS 63.3 KB <= 64 KB).
// - Full 32-lane wave-parallel Softmax over all B*G <= 64 rows x 32 tokens.
// - Interleaved v0/wmma0/v1/wmma1 PV WMMA directly into FP32 accumulators (0 scratch spills!).
__global__ __launch_bounds__(256)
void pack_q_eff_kvh_fp16_kernel(const float* __restrict__ q,
                                const float* __restrict__ w_k_norm,
                                _Float16* __restrict__ q_eff,
                                int batch, int qh, int kvh) {
    constexpr int D = 512;
    const int g = qh / kvh;
    const int total_q = batch * g;
    const int q_row = blockIdx.x;
    const int kh = blockIdx.y;
    if (q_row >= total_q) return;

    const int b = q_row / g;
    const int gl = q_row - b * g;
    const float* src = q + (size_t(b) * qh + kh * g + gl) * D;
    _Float16* dst = q_eff + (size_t(kh) * total_q + q_row) * D;

    const int tid = threadIdx.x;
    #pragma unroll
    for (int d = tid; d < D; d += 256) {
        const bool is_rot = (d < 64) || (d >= 256 && d < 320);
        const float w = (is_rot || !w_k_norm) ? 1.0f : w_k_norm[d];
        dst[d] = static_cast<_Float16>(src[d] * w);
    }
}

template<KvFormat SFmt, bool UseTreeMask>
__global__ __launch_bounds__(256)
void decode_attn_global_keqv_wmma_nk32_kernel(const _Float16* __restrict__ q_eff,
                                              const unsigned char* __restrict__ c_s,
                                              const float* __restrict__ w_k_norm,
                                              const uint32_t* __restrict__ d_pos,
                                              float* __restrict__ partials,
                                              int batch, int qh, int kvh, uint32_t capacity,
                                              uint32_t kv_begin, bool exclusive_kv_end,
                                              int splits, bool aligned16,
                                              Offsets8 s_offs,
                                              const int32_t* __restrict__ page_table,
                                              uint32_t page_table_stride, Sessions8 sessions,
                                              Mask8 tree_mask, uint32_t tree_kv_base) {
#if defined(G4_31B_ATTN_WMMA_GFX11) || defined(G4_31B_ATTN_WMMA_GFX12)
    using Float8 = float __attribute__((ext_vector_type(8)));
#if defined(G4_31B_ATTN_WMMA_GFX12)
    using HalfFrag = _Float16 __attribute__((ext_vector_type(8)));
#else
    using HalfFrag = _Float16 __attribute__((ext_vector_type(16)));
#endif

    constexpr int D = 512;
    constexpr int NK = 32;
    constexpr int MAX_Q = 64;

    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int l16 = lane & 15;   // 0..15
    const int half_w = lane >> 4;// 0 or 1
    const int g = qh / kvh;
    const int total_q = batch * g; // <= 64
    const int m_tile = wave >> 1;  // 0..3 (16 queries each)
    const int d_half = wave & 1;   // 0 or 1 (256 dims each)
    const int m_base = m_tile * 16;
    const bool wave_has_q = (m_base < total_q);

    // 63,344 B LDS <= 65,536 B (separate s_krot & s_scores eliminates Barrier 3!).
    alignas(16) __shared__ _Float16 s_S[NK][D + 8];       // 33,280 B
    alignas(16) __shared__ _Float16 s_krot[NK][128 + 8];  //  8,704 B
    alignas(16) __shared__ float s_scores0[MAX_Q][NK];    //  8,192 B
    alignas(16) __shared__ float s_scores1[MAX_Q][NK];    //  8,192 B
    alignas(16) __shared__ _Float16 s_P[MAX_Q][NK];       //  4,096 B
    __shared__ float s_m[MAX_Q];                          //    256 B
    __shared__ float s_l[MAX_Q];                          //    256 B
    __shared__ float s_alpha[MAX_Q];                      //    256 B
    __shared__ uint32_t s_pos[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_start[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_end[kGemma4_31B_MaxBatch];
    __shared__ uint8_t s_valid[kGemma4_31B_MaxBatch];
    __shared__ uint32_t s_union[2];

    if (tid < MAX_Q) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    if (tid == 0) {
        uint32_t u_s = 0xFFFFFFFFu, u_e = 0u;
        bool any_v = false;
        for (int b = 0; b < batch; ++b) {
            const uint32_t pos = d_pos[b];
            s_pos[b] = pos;
            uint32_t sb = 0u, eb = 0u;
            bool vb = false;
            if constexpr (UseTreeMask) {
                vb = (page_table != nullptr) || (tree_kv_base + uint32_t(batch) <= capacity);
                sb = min(kv_begin, tree_kv_base);
                eb = tree_kv_base;
            } else {
                vb = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                      page_table != nullptr, exclusive_kv_end, sb, eb);
            }
            s_valid[b] = vb ? 1u : 0u;
            s_start[b] = sb;
            s_end[b] = eb;
            if (vb) {
                any_v = true;
                if (sb < u_s) u_s = sb;
                if (eb > u_e) u_e = eb;
            }
        }
        if constexpr (UseTreeMask) {
            if (any_v) u_e = tree_kv_base + uint32_t(batch);
        }
        s_union[0] = any_v ? u_s : 0u;
        s_union[1] = any_v ? u_e : 0u;
    }
    __syncthreads();

    const uint32_t union_start = s_union[0];
    const uint32_t union_end = s_union[1];
    const uint32_t total_keys = (union_end > union_start) ? (union_end - union_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = union_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < union_end) ? min(union_end, k0 + chunk_sz) : k0;

    if (k0 >= k1) {
        for (int q_idx = wave; q_idx < total_q; q_idx += 8) {
            const int b = q_idx / g;
            const int q_head = kh * g + (q_idx - b * g);
            const bool vb = (s_valid[b] != 0u);
            const float fill = vb ? 0.0f : NAN;
            float* part = partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (lane == 0) { part[0] = vb ? -INFINITY : NAN; part[1] = 0.0f; }
            for (int d = lane; d < D; d += 32) part[2 + d] = fill;
        }
        return;
    }

    const int j_rot = tid & 63;
    const int t_rot0 = tid >> 6; // 0..3
    const double inv2pi_my = kPropInv2PiOmega[j_rot];
    const float step4_cs = kPropStep4Cs[j_rot];
    const float step4_sn = kPropStep4Sn[j_rot];
    const float wk_lo_my = w_k_norm ? w_k_norm[j_rot] : 1.0f;
    const float wk_hi_my = w_k_norm ? w_k_norm[256 + j_rot] : 1.0f;

    const int q_row_my = m_base + l16;
    const bool q_row_valid = (q_row_my < total_q) && (s_valid[q_row_my / g] != 0u);
    const _Float16* q_eff_row = q_row_valid
        ? (q_eff + (size_t(kh) * total_q + q_row_my) * D)
        : nullptr;

    const unsigned char* cs_base = page_table ? c_s : (c_s + s_offs.o[0]);
    const int32_t* __restrict__ pt = page_table
        ? (page_table + size_t(sessions.s[0]) * page_table_stride)
        : nullptr;
    const size_t s_row_bytes = kv_head_row_bytes(SFmt, D);
    const size_t kv_stride_bytes = size_t(kvh) * s_row_bytes;

    uint32_t common_start = 0u, common_end = 0xFFFFFFFFu;
    bool any_v_c = false;
    for (int b = 0; b < batch; ++b) {
        if (s_valid[b]) {
            any_v_c = true;
            if (s_start[b] > common_start) common_start = s_start[b];
            if (s_end[b] < common_end) common_end = s_end[b];
        }
    }
    if (!any_v_c) { common_start = union_end; common_end = union_end; }

    Float8 out_acc[16]{};

    const int t_ld_base = tid >> 6;            // 0..3
    const int half_ld = ((tid >> 5) & 1) * 256;// 0 or 256
    const int lane_ld = tid & 31;              // 0..31

    uint32_t p = k0;
    while (p < k1) {
        uint32_t chunk_end = min(k1, (p & ~63u) + 64u);
        bool is_tree_chunk = false;
        if constexpr (UseTreeMask) {
            if (p < tree_kv_base && chunk_end > tree_kv_base) {
                chunk_end = tree_kv_base;
            } else if (p >= tree_kv_base) {
                is_tree_chunk = true;
            }
        }

        const uint32_t phys_start = pt
            ? ((uint32_t(pt[p >> kKvPageShift]) << kKvPageShift) | (p & kKvPageMask))
            : p;
        const unsigned char* s_chunk_ptr = cs_base + (size_t(phys_start) * kvh + kh) * s_row_bytes;

        float cur_cs = 1.0f, cur_sn = 0.0f;
        if (!is_tree_chunk) {
            rope_sincos_fast_exact(p + uint32_t(t_rot0), inv2pi_my, cur_sn, cur_cs);
        }

        for (uint32_t ptile = p; ptile < chunk_end; ptile += uint32_t(NK)) {
            const int tile_n = int(min(uint32_t(NK), chunk_end - ptile));

            // Step 1: Burst 4+4 coalesced loads of tile_n (<= 32) tokens into s_S[0..31][512].
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                RawVec8<SFmt> buf[4]{};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = (grp * 4 + u) * 4 + t_ld_base;
                    if (t < tile_n) {
                        const unsigned char* row_ptr = s_chunk_ptr + size_t((ptile - p) + uint32_t(t)) * kv_stride_bytes;
                        if constexpr (SFmt == KvFormat::f16) {
                            if (aligned16) {
                                buf[u].pk.u = reinterpret_cast<const uint4*>(
                                    reinterpret_cast<const __half*>(row_ptr) + half_ld)[lane_ld];
                            } else {
                                buf[u] = load_kv_raw8<KvFormat::f16, D, false>(row_ptr, half_ld, lane_ld);
                            }
                        } else {
                            buf[u] = aligned16 ? load_kv_raw8<SFmt, D, true>(row_ptr, half_ld, lane_ld)
                                               : load_kv_raw8<SFmt, D, false>(row_ptr, half_ld, lane_ld);
                        }
                    }
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int t = (grp * 4 + u) * 4 + t_ld_base;
                    _Float16* dst = &s_S[t][half_ld + lane_ld * 8];
                    if (t < tile_n) {
                        *reinterpret_cast<uint4*>(dst) = pack_raw8_to_half8<SFmt>(buf[u]);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();

            // Step 2: Cooperative 64-pair proportional RoPE (8 passes x 4 tokens) into s_krot[0..31][128].
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int t = u * 4 + t_rot0;
                if (t < tile_n) {
                    float cs = cur_cs;
                    float sn = cur_sn;
                    if constexpr (UseTreeMask) {
                        if (is_tree_chunk) {
                            const uint32_t j_node = (ptile + uint32_t(t)) - tree_kv_base;
                            const uint32_t rpos = (j_node < uint32_t(batch)) ? s_pos[j_node] : (ptile + uint32_t(t));
                            rope_sincos_fast_exact(rpos, inv2pi_my, sn, cs);
                        }
                    }
                    const float a = float(s_S[t][j_rot]) * wk_lo_my;
                    const float bv = float(s_S[t][256 + j_rot]) * wk_hi_my;
                    s_krot[t][j_rot]      = static_cast<_Float16>(fmaf(a, cs, -bv * sn));
                    s_krot[t][64 + j_rot] = static_cast<_Float16>(fmaf(a, sn,  bv * cs));
                    if (!is_tree_chunk) {
                        cur_cs = fmaf(cs, step4_cs, -sn * step4_sn);
                        cur_sn = fmaf(sn, step4_cs,  cs * step4_sn);
                    }
                } else {
                    s_krot[t][j_rot] = static_cast<_Float16>(0.0f);
                    s_krot[t][64 + j_rot] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

            // Step 3: Reused-Q QK WMMA GEMM across BOTH t=0..15 (qk0) & t=16..31 (qk1)!
            Float8 qk0{}, qk1{};
            if (wave_has_q) {
                const int k_base = d_half * 256;
                const int krot_off = d_half * 64;
                #pragma unroll 4
                for (int kk = 0; kk < 256; kk += 16) {
                    const int d_abs = k_base + kk;
                    HalfFrag a_frag{}, b0_frag{}, b1_frag{};
#if defined(G4_31B_ATTN_WMMA_GFX12)
                    const int k_sub = half_w * 8;
                    if (q_eff_row) {
                        const uint4 qa = *reinterpret_cast<const uint4*>(q_eff_row + d_abs + k_sub);
                        __builtin_memcpy(&a_frag, &qa, 16);
                    }
                    const _Float16* k0s = (kk < 64) ? (&s_krot[l16][krot_off + kk + k_sub])
                                                    : (&s_S[l16][d_abs + k_sub]);
                    const _Float16* k1s = (kk < 64) ? (&s_krot[16 + l16][krot_off + kk + k_sub])
                                                    : (&s_S[16 + l16][d_abs + k_sub]);
                    const uint4 kb0 = *reinterpret_cast<const uint4*>(k0s);
                    const uint4 kb1 = *reinterpret_cast<const uint4*>(k1s);
                    __builtin_memcpy(&b0_frag, &kb0, 16);
                    __builtin_memcpy(&b1_frag, &kb1, 16);
                    qk0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b0_frag, qk0);
                    qk1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b1_frag, qk1);
#else
                    if (q_eff_row) {
                        const uint4 qa0 = *reinterpret_cast<const uint4*>(q_eff_row + d_abs);
                        const uint4 qa1 = *reinterpret_cast<const uint4*>(q_eff_row + d_abs + 8);
                        __builtin_memcpy(&a_frag, &qa0, 16);
                        __builtin_memcpy(reinterpret_cast<char*>(&a_frag) + 16, &qa1, 16);
                    }
                    const _Float16* k0s = (kk < 64) ? (&s_krot[l16][krot_off + kk])
                                                    : (&s_S[l16][d_abs]);
                    const _Float16* k1s = (kk < 64) ? (&s_krot[16 + l16][krot_off + kk])
                                                    : (&s_S[16 + l16][d_abs]);
                    const uint4 kb00 = *reinterpret_cast<const uint4*>(k0s);
                    const uint4 kb01 = *reinterpret_cast<const uint4*>(k0s + 8);
                    const uint4 kb10 = *reinterpret_cast<const uint4*>(k1s);
                    const uint4 kb11 = *reinterpret_cast<const uint4*>(k1s + 8);
                    __builtin_memcpy(&b0_frag, &kb00, 16);
                    __builtin_memcpy(reinterpret_cast<char*>(&b0_frag) + 16, &kb01, 16);
                    __builtin_memcpy(&b1_frag, &kb10, 16);
                    __builtin_memcpy(reinterpret_cast<char*>(&b1_frag) + 16, &kb11, 16);
                    qk0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0_frag, qk0);
                    qk1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1_frag, qk1);
#endif
                }
                // Direct write to separate s_scores0 / s_scores1 (0 extra barrier!).
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(G4_31B_ATTN_WMMA_GFX12)
                    const int row = m_base + half_w * 8 + i;
#else
                    const int row = m_base + 2 * i + half_w;
#endif
                    if (d_half == 0) {
                        s_scores0[row][l16]      = qk0[i];
                        s_scores0[row][16 + l16] = qk1[i];
                    } else {
                        s_scores1[row][l16]      = qk0[i];
                        s_scores1[row][16 + l16] = qk1[i];
                    }
                }
            }
            __syncthreads();

            // Step 4: Full 32-lane wave-parallel Softmax over total_q <= 64 rows x 32 tokens!
            const bool fully_unmasked = (!is_tree_chunk) &&
                                        (ptile >= common_start) &&
                                        (ptile + uint32_t(tile_n) <= common_end) &&
                                        (tile_n == NK);
            for (int row = wave; row < total_q; row += 8) {
                const int b = row / g;
                float sc = -INFINITY;
                if (lane < tile_n && s_valid[b]) {
                    bool attend = true;
                    if (!fully_unmasked) {
                        const uint32_t pk_t = ptile + uint32_t(lane);
                        if constexpr (UseTreeMask) {
                            if (is_tree_chunk) {
                                const uint32_t j_node = pk_t - tree_kv_base;
                                attend = (j_node < uint32_t(batch)) &&
                                         (((tree_mask.m[b] >> j_node) & 1u) != 0u);
                            } else {
                                attend = (pk_t >= s_start[b]) && (pk_t < s_end[b]);
                            }
                        } else {
                            attend = (pk_t >= s_start[b]) && (pk_t < s_end[b]);
                        }
                    }
                    if (attend) {
                        sc = s_scores0[row][lane] + s_scores1[row][lane];
                    }
                }
                const float m_tile = wave_max_32(sc);
                const float m_old = s_m[row];
                const float l_old = s_l[row];
                if (m_tile > -INFINITY) {
                    const float m_new = fmaxf(m_old, m_tile);
                    const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                    const float prob = (sc > -INFINITY) ? expf(sc - m_new) : 0.0f;
                    s_P[row][lane] = static_cast<_Float16>(prob);
                    const float l_tile = wave_sum_32(prob);
                    if (lane == 0) {
                        s_m[row] = m_new;
                        s_l[row] = l_old * alpha + l_tile;
                        s_alpha[row] = alpha;
                    }
                } else {
                    s_P[row][lane] = static_cast<_Float16>(0.0f);
                    if (lane == 0) s_alpha[row] = 1.0f;
                }
            }
            for (int row = total_q + wave; row < ((total_q + 15) & ~15); row += 8) {
                s_P[row][lane] = static_cast<_Float16>(0.0f);
            }
            __syncthreads();

            // Step 5: Interleaved PV WMMA GEMM — 1 acc rescale per 32 tokens, 0 spills!
            if (wave_has_q) {
                float al[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(G4_31B_ATTN_WMMA_GFX12)
                    const int row = m_base + half_w * 8 + i;
#else
                    const int row = m_base + 2 * i + half_w;
#endif
                    al[i] = (row < total_q) ? s_alpha[row] : 1.0f;
                }
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) out_acc[dt][i] *= al[i];
                }

                HalfFrag p0_frag{}, p1_frag{};
#if defined(G4_31B_ATTN_WMMA_GFX12)
                const int k_sub = half_w * 8;
                const uint4 qp0 = *reinterpret_cast<const uint4*>(&s_P[m_base + l16][k_sub]);
                const uint4 qp1 = *reinterpret_cast<const uint4*>(&s_P[m_base + l16][16 + k_sub]);
                __builtin_memcpy(&p0_frag, &qp0, 16);
                __builtin_memcpy(&p1_frag, &qp1, 16);
#else
                const uint4 qp00 = *reinterpret_cast<const uint4*>(&s_P[m_base + l16][0]);
                const uint4 qp01 = *reinterpret_cast<const uint4*>(&s_P[m_base + l16][8]);
                const uint4 qp10 = *reinterpret_cast<const uint4*>(&s_P[m_base + l16][16]);
                const uint4 qp11 = *reinterpret_cast<const uint4*>(&s_P[m_base + l16][24]);
                __builtin_memcpy(&p0_frag, &qp00, 16);
                __builtin_memcpy(reinterpret_cast<char*>(&p0_frag) + 16, &qp01, 16);
                __builtin_memcpy(&p1_frag, &qp10, 16);
                __builtin_memcpy(reinterpret_cast<char*>(&p1_frag) + 16, &qp11, 16);
#endif

                const int d_base = d_half * 256;
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int col = d_base + dt * 16 + l16;
                    HalfFrag v0_frag{}, v1_frag{};
#if defined(G4_31B_ATTN_WMMA_GFX12)
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) v0_frag[k] = s_S[k_sub + k][col];
                    out_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p0_frag, v0_frag, out_acc[dt]);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) v1_frag[k] = s_S[16 + k_sub + k][col];
                    out_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p1_frag, v1_frag, out_acc[dt]);
#else
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) v0_frag[k] = s_S[k][col];
                    out_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_frag, v0_frag, out_acc[dt]);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) v1_frag[k] = s_S[16 + k][col];
                    out_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_frag, v1_frag, out_acc[dt]);
#endif
                }
            }
            __syncthreads();
        }
        p = chunk_end;
    }

    // Write split partials (splits > 1 guaranteed by caller).
    if (wave_has_q) {
        const int d_base = d_half * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(G4_31B_ATTN_WMMA_GFX12)
            const int row = m_base + half_w * 8 + i;
#else
            const int row = m_base + 2 * i + half_w;
#endif
            if (row >= total_q) continue;
            const int b = row / g;
            const int q_head = kh * g + (row - b * g);
            const bool vb = (s_valid[b] != 0u);
            const float mr = s_m[row];
            const float lr = s_l[row];
            float* part = partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (d_half == 0 && l16 == 0) {
                part[0] = vb ? ((lr > 0.0f) ? mr : -INFINITY) : NAN;
                part[1] = vb ? lr : 0.0f;
            }
            float* dst = part + 2 + d_base + l16;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                dst[dt * 16] = vb ? out_acc[dt][i] : NAN;
            }
        }
    }
#else
    (void)q_eff; (void)c_s; (void)w_k_norm; (void)d_pos; (void)partials;
    (void)batch; (void)qh; (void)kvh; (void)capacity; (void)kv_begin;
    (void)exclusive_kv_end; (void)splits; (void)aligned16;
    (void)s_offs; (void)page_table; (void)page_table_stride; (void)sessions;
    (void)tree_mask; (void)tree_kv_base;
#endif
}

// ============================================================================
// 2C. Global Dual-KV A/B Fallback Kernel (!p.keqv) — Vectorized + Tree Mask
// ============================================================================
template<KvFormat Fmt, bool UseTreeMask, bool MixedFmt>
__global__ __launch_bounds__(256)
void decode_attn_global_dual_split_kernel(const float* __restrict__ q,
                                          const unsigned char* __restrict__ ck,
                                          const unsigned char* __restrict__ cv,
                                          KvFormat kf_rt, KvFormat vf_rt,
                                          const uint32_t* __restrict__ d_pos,
                                          float* __restrict__ out_or_partials,
                                          int batch, int qh, int kvh, uint32_t capacity,
                                          uint32_t kv_begin, bool separate_caches,
                                          bool exclusive_kv_end, int splits, bool aligned16,
                                          Offsets8 k_offs, Offsets8 v_offs,
                                          const int32_t* __restrict__ page_table,
                                          uint32_t page_table_stride, Sessions8 sessions,
                                          Mask8 tree_mask, uint32_t tree_kv_base) {
    constexpr int D = 512;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int b  = blockIdx.z;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = qh / kvh;
    if (wave >= g) return;
    const int q_head = kh * g + wave;

    const uint32_t pos = d_pos[b];
    uint32_t range_start = 0u, range_end = 0u;
    bool valid = false;
    if constexpr (UseTreeMask) {
        valid = (page_table != nullptr) || (tree_kv_base + uint32_t(batch) <= capacity);
        range_start = min(kv_begin, tree_kv_base);
        range_end = tree_kv_base + uint32_t(batch);
    } else {
        valid = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                 page_table != nullptr, exclusive_kv_end,
                                 range_start, range_end);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float acc[16]{};

    if (!valid) {
        write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, false, m, l, acc);
        return;
    }

    const uint32_t total_keys = (range_end > range_start) ? (range_end - range_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = range_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < range_end) ? min(range_end, k0 + chunk_sz) : k0;

    if (k0 >= k1) {
        write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
        return;
    }

    const float* qp = q + (size_t(b) * qh + q_head) * D;
    float q_reg[16];
    const int d_lo0 = lane * 8;
    const int d_hi0 = 256 + d_lo0;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        q_reg[c]     = qp[d_lo0 + c];
        q_reg[8 + c] = qp[d_hi0 + c];
    }

    const int sess_slot = (separate_caches && b < kGemma4_31B_MaxBatch) ? b : 0;
    const unsigned char* ck_base = page_table ? ck : (ck + k_offs.o[sess_slot]);
    const unsigned char* cv_base = page_table ? cv : (cv + v_offs.o[sess_slot]);
    const int32_t* __restrict__ pt = page_table
        ? (page_table + size_t(sessions.s[sess_slot]) * page_table_stride)
        : nullptr;
    const size_t k_row_bytes = kv_head_row_bytes(MixedFmt ? kf_rt : Fmt, D);
    const size_t v_row_bytes = kv_head_row_bytes(MixedFmt ? vf_rt : Fmt, D);

    for (uint32_t pk = k0; pk < k1; ++pk) {
        if constexpr (UseTreeMask) {
            if (pk >= tree_kv_base) {
                const uint32_t j = pk - tree_kv_base;
                if (j >= uint32_t(batch) || (((tree_mask.m[b] >> j) & 1u) == 0u)) continue;
            }
        }
        const uint32_t slot = pt
            ? ((uint32_t(pt[pk >> kKvPageShift]) << kKvPageShift) | (pk & kKvPageMask))
            : pk;
        const size_t row_idx = size_t(slot) * kvh + kh;
        const unsigned char* k_row = ck_base + row_idx * k_row_bytes;
        const unsigned char* v_row = cv_base + row_idx * v_row_bytes;

        float score = 0.0f;
        if constexpr (MixedFmt) {
            float kl[8], khv[8], vl[8], vhv[8];
            load_kv_vec8_rt<D>(k_row, 0, lane, kf_rt, aligned16, kl);
            load_kv_vec8_rt<D>(k_row, 256, lane, kf_rt, aligned16, khv);
            score = wave_sum_32(dot_f8(q_reg, kl) + dot_f8(q_reg + 8, khv));
            const float m_new = fmaxf(m, score);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float w = expf(score - m_new);
            l = l * alpha + w;
            m = m_new;
            load_kv_vec8_rt<D>(v_row, 0, lane, vf_rt, aligned16, vl);
            load_kv_vec8_rt<D>(v_row, 256, lane, vf_rt, aligned16, vhv);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                acc[c]     = __builtin_fmaf(w, vl[c], acc[c] * alpha);
                acc[8 + c] = __builtin_fmaf(w, vhv[c], acc[8 + c] * alpha);
            }
        } else {
            const auto rk_lo = aligned16 ? load_kv_raw8<Fmt, D, true>(k_row, 0, lane)
                                         : load_kv_raw8<Fmt, D, false>(k_row, 0, lane);
            const auto rk_hi = aligned16 ? load_kv_raw8<Fmt, D, true>(k_row, 256, lane)
                                         : load_kv_raw8<Fmt, D, false>(k_row, 256, lane);
            score = wave_sum_32(dot_raw8<Fmt>(q_reg, rk_lo) + dot_raw8<Fmt>(q_reg + 8, rk_hi));
            const auto rv_lo = aligned16 ? load_kv_raw8<Fmt, D, true>(v_row, 0, lane)
                                         : load_kv_raw8<Fmt, D, false>(v_row, 0, lane);
            const auto rv_hi = aligned16 ? load_kv_raw8<Fmt, D, true>(v_row, 256, lane)
                                         : load_kv_raw8<Fmt, D, false>(v_row, 256, lane);
            const float m_new = fmaxf(m, score);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float w = expf(score - m_new);
            l = l * alpha + w;
            m = m_new;
            #pragma unroll
            for (int c = 0; c < 16; ++c) acc[c] *= alpha;
            fma_raw8<Fmt>(w, rv_lo, acc);
            fma_raw8<Fmt>(w, rv_hi, acc + 8);
        }
    }

    write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
}

// ============================================================================
// 2D. High-CU 4-CTA/Head Wave-Cooperative Split Merge (splits 1..128)
// ============================================================================
// Launches dim3(4, qh, batch) with 64 threads (2 waves):
//   - 4x higher CU saturation than 1 CTA/head (128 CTAs at B=1, 1024 CTAs at B=8)
//   - Parallel 2-wave max/den reduction supporting up to 128 splits in 1 pass
//   - Coalesced float2 loads/stores for D=512 (float for D=256) with 4-split unroll!
template<int Dim>
__global__ __launch_bounds__(64)
void merge_attn_splits_kernel(const float* __restrict__ partials,
                              float* __restrict__ out,
                              int qh, int splits) {
    __shared__ float s_w[128];
    __shared__ float s_wmax[2];
    __shared__ float s_wden[2];
    __shared__ float s_wnan[2];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int chunk = blockIdx.x; // 0..3
    const int h = blockIdx.y;
    const int b = blockIdx.z;

    const size_t stride = size_t(Dim + 2);
    const float* __restrict__ base = partials + (size_t(b) * qh + h) * size_t(splits) * stride;

    // Each thread loads up to 2 splits (covers splits <= 128 in 1 pass).
    const int s0 = tid;
    const int s1 = tid + 64;
    const float sm0 = (s0 < splits) ? base[size_t(s0) * stride + 0] : -INFINITY;
    const float sd0 = (s0 < splits) ? base[size_t(s0) * stride + 1] : 0.0f;
    const float sm1 = (s1 < splits) ? base[size_t(s1) * stride + 0] : -INFINITY;
    const float sd1 = (s1 < splits) ? base[size_t(s1) * stride + 1] : 0.0f;

    const float nan_flag = (((s0 < splits) && __builtin_isnan(sm0)) ||
                            ((s1 < splits) && __builtin_isnan(sm1))) ? 1.0f : 0.0f;
    const float w_nan = wave_max_32(nan_flag);
    const float m0 = (sd0 > 0.0f) ? sm0 : -INFINITY;
    const float m1 = (sd1 > 0.0f) ? sm1 : -INFINITY;
    const float w_mx = wave_max_32(fmaxf(m0, m1));
    if (lane == 0) {
        s_wmax[wave] = w_mx;
        s_wnan[wave] = w_nan;
    }
    __syncthreads();

    const bool has_nan = (s_wnan[0] > 0.0f) || (s_wnan[1] > 0.0f);
    const float cm = fmaxf(s_wmax[0], s_wmax[1]);
    const float w0 = (!has_nan && s0 < splits && sd0 > 0.0f) ? expf(sm0 - cm) : 0.0f;
    const float w1 = (!has_nan && s1 < splits && sd1 > 0.0f) ? expf(sm1 - cm) : 0.0f;
    if (s0 < splits) s_w[s0] = w0;
    if (s1 < splits) s_w[s1] = w1;
    const float w_dn = wave_sum_32(__builtin_fmaf(w0, sd0, __builtin_fmaf(w1, sd1, 0.0f)));
    if (lane == 0) s_wden[wave] = w_dn;
    __syncthreads();

    const float cd = s_wden[0] + s_wden[1];
    const float inv_l = (cd > 0.0f) ? (1.0f / cd) : 0.0f;
    float* __restrict__ dst = out + (size_t(b) * qh + h) * Dim;

    if constexpr (Dim == 512) {
        const int col2 = chunk * 128 + tid * 2;
        if (has_nan) {
            dst[col2] = NAN;
            dst[col2 + 1] = NAN;
            return;
        }
        if (cd == 0.0f) {
            dst[col2] = 0.0f;
            dst[col2 + 1] = 0.0f;
            return;
        }
        float a0 = 0.0f, a1 = 0.0f;
        int s = 0;
        for (; s + 3 < splits; s += 4) {
            const float wt0 = s_w[s], wt1 = s_w[s + 1], wt2 = s_w[s + 2], wt3 = s_w[s + 3];
            const float* __restrict__ r0 = base + size_t(s) * stride + 2 + col2;
            const float* __restrict__ r1 = r0 + stride;
            const float* __restrict__ r2 = r1 + stride;
            const float* __restrict__ r3 = r2 + stride;
            if (wt0 != 0.0f) { a0 = __builtin_fmaf(wt0, r0[0], a0); a1 = __builtin_fmaf(wt0, r0[1], a1); }
            if (wt1 != 0.0f) { a0 = __builtin_fmaf(wt1, r1[0], a0); a1 = __builtin_fmaf(wt1, r1[1], a1); }
            if (wt2 != 0.0f) { a0 = __builtin_fmaf(wt2, r2[0], a0); a1 = __builtin_fmaf(wt2, r2[1], a1); }
            if (wt3 != 0.0f) { a0 = __builtin_fmaf(wt3, r3[0], a0); a1 = __builtin_fmaf(wt3, r3[1], a1); }
        }
        for (; s < splits; ++s) {
            const float wt = s_w[s];
            if (wt != 0.0f) {
                const float* __restrict__ r = base + size_t(s) * stride + 2 + col2;
                a0 = __builtin_fmaf(wt, r[0], a0);
                a1 = __builtin_fmaf(wt, r[1], a1);
            }
        }
        dst[col2]     = a0 * inv_l;
        dst[col2 + 1] = a1 * inv_l;
    } else {
        const int col = chunk * 64 + tid;
        if (has_nan) {
            dst[col] = NAN;
            return;
        }
        if (cd == 0.0f) {
            dst[col] = 0.0f;
            return;
        }
        float a = 0.0f;
        int s = 0;
        for (; s + 3 < splits; s += 4) {
            const float wt0 = s_w[s], wt1 = s_w[s + 1], wt2 = s_w[s + 2], wt3 = s_w[s + 3];
            const float* __restrict__ r0 = base + size_t(s) * stride + 2 + col;
            if (wt0 != 0.0f) a = __builtin_fmaf(wt0, r0[0], a);
            if (wt1 != 0.0f) a = __builtin_fmaf(wt1, r0[stride], a);
            if (wt2 != 0.0f) a = __builtin_fmaf(wt2, r0[2 * stride], a);
            if (wt3 != 0.0f) a = __builtin_fmaf(wt3, r0[3 * stride], a);
        }
        for (; s < splits; ++s) {
            const float wt = s_w[s];
            if (wt != 0.0f) a = __builtin_fmaf(wt, base[size_t(s) * stride + 2 + col], a);
        }
        dst[col] = a * inv_l;
    }
}

// Dispatch helpers
template<int QB, bool UseTreeMask>
void launch_local_fmt_dispatch(KvFormat kf, KvFormat vf, dim3 grid, dim3 block,
                               const float* q, const unsigned char* ck, const unsigned char* cv,
                               const uint32_t* d_pos, float* dst, const Attn31BParams& p,
                               int splits, bool aligned16, Offsets8 ko, Offsets8 vo,
                               Mask8 tm, hipStream_t stream) {
    if (kf == vf) {
        switch (kf) {
            case KvFormat::f16:
                hipLaunchKernelGGL((decode_attn_local_fast_kernel<KvFormat::f16, QB, UseTreeMask, false>),
                                   grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                                   p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin, p.window,
                                   p.ring, p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                                   ko, vo, tm, p.tree_kv_base);
                break;
            case KvFormat::f32:
                hipLaunchKernelGGL((decode_attn_local_fast_kernel<KvFormat::f32, QB, UseTreeMask, false>),
                                   grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                                   p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin, p.window,
                                   p.ring, p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                                   ko, vo, tm, p.tree_kv_base);
                break;
            case KvFormat::q8_0:
                hipLaunchKernelGGL((decode_attn_local_fast_kernel<KvFormat::q8_0, QB, UseTreeMask, false>),
                                   grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                                   p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin, p.window,
                                   p.ring, p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                                   ko, vo, tm, p.tree_kv_base);
                break;
            case KvFormat::q4_0:
                hipLaunchKernelGGL((decode_attn_local_fast_kernel<KvFormat::q4_0, QB, UseTreeMask, false>),
                                   grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                                   p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin, p.window,
                                   p.ring, p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                                   ko, vo, tm, p.tree_kv_base);
                break;
        }
    } else {
        hipLaunchKernelGGL((decode_attn_local_fast_kernel<KvFormat::f16, QB, UseTreeMask, true>),
                           grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                           p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin, p.window,
                           p.ring, p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                           ko, vo, tm, p.tree_kv_base);
    }
}

template<KvFormat SFmt, bool UseTreeMask>
void launch_global_keqv_dispatch(const float* q, const unsigned char* csb, const float* w_k_norm,
                                 const uint32_t* d_pos, float* dst, float* out, const Attn31BParams& p,
                                 int splits, bool aligned16, Offsets8 ko, Sessions8 sess,
                                 Mask8 tm, hipStream_t stream) {
    const bool default_rope = (std::abs(p.rope_base - 1000000.0) < 1e-6);
    const bool use_mq = (!p.separate_caches) && (p.batch >= 2) && (p.batch <= kGemma4_31B_MaxBatch);
    if (!use_mq) {
        const dim3 grid(static_cast<unsigned>(splits),
                        static_cast<unsigned>(p.kv_heads),
                        static_cast<unsigned>(p.batch));
        if constexpr (SFmt != KvFormat::f32) {
            if (default_rope) {
                hipLaunchKernelGGL((decode_attn_global_keqv_b1_cta8_kernel<SFmt, UseTreeMask>),
                                   grid, dim3(256), 0, stream, q, csb, w_k_norm, d_pos, dst,
                                   p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                                   p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                                   ko, p.page_table, p.page_table_stride, sess,
                                   tm, p.tree_kv_base);
                return;
            }
        }
        hipLaunchKernelGGL((decode_attn_global_keqv_b1_stream_kernel<SFmt, UseTreeMask>),
                           grid, dim3(256), 0, stream, q, csb, w_k_norm, d_pos, dst,
                           p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                           p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                           p.rope_base, ko, p.page_table, p.page_table_stride, sess,
                           tm, p.tree_kv_base);
        return;
    }

    if constexpr (SFmt != KvFormat::f32) {
        if (default_rope && splits > 1 && q != out) {
            // Pack Q_eff (_Float16[KVH, B*G, 512]) into the idle `out` buffer (half the byte size of `out`;
            // merge_attn_splits_kernel overwrites `out` immediately after). Zero extra workspace required!
            auto* q_eff = reinterpret_cast<_Float16*>(out);
            const int total_q = p.batch * (p.query_heads / p.kv_heads);
            hipLaunchKernelGGL(pack_q_eff_kvh_fp16_kernel,
                               dim3(static_cast<unsigned>(total_q), static_cast<unsigned>(p.kv_heads)),
                               dim3(256), 0, stream, q, w_k_norm, q_eff,
                               p.batch, p.query_heads, p.kv_heads);
            const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), 1u);
            hipLaunchKernelGGL((decode_attn_global_keqv_wmma_nk32_kernel<SFmt, UseTreeMask>),
                               grid, dim3(256), 0, stream, q_eff, csb, w_k_norm, d_pos, dst,
                               p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                               p.exclusive_kv_end, splits, aligned16, ko,
                               p.page_table, p.page_table_stride, sess, tm, p.tree_kv_base);
            return;
        }
    }

    // Pure-FP32 (SFmt == f32), splits == 1, custom rope_base, or q == out fallback.
    if (p.batch == 2) {
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), 1u);
        hipLaunchKernelGGL((decode_attn_global_keqv_coop_kernel<SFmt, 4, 2, UseTreeMask>),
                           grid, dim3(256), 0, stream, q, csb, w_k_norm, d_pos, dst,
                           p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                           false, p.exclusive_kv_end, splits, aligned16,
                           p.rope_base, ko, p.page_table, p.page_table_stride, sess,
                           tm, p.tree_kv_base);
    } else if (p.batch <= 4) {
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), 1u);
        hipLaunchKernelGGL((decode_attn_global_keqv_coop_kernel<SFmt, 4, 4, UseTreeMask>),
                           grid, dim3(256), 0, stream, q, csb, w_k_norm, d_pos, dst,
                           p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                           false, p.exclusive_kv_end, splits, aligned16,
                           p.rope_base, ko, p.page_table, p.page_table_stride, sess,
                           tm, p.tree_kv_base);
    } else {
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), 1u);
        hipLaunchKernelGGL((decode_attn_global_keqv_coop_kernel<SFmt, 8, 4, UseTreeMask>),
                           grid, dim3(512), 0, stream, q, csb, w_k_norm, d_pos, dst,
                           p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                           false, p.exclusive_kv_end, splits, aligned16,
                           p.rope_base, ko, p.page_table, p.page_table_stride, sess,
                           tm, p.tree_kv_base);
    }
}

template<bool UseTreeMask>
void launch_global_dual_dispatch(KvFormat kf, KvFormat vf, dim3 grid, dim3 block,
                                 const float* q, const unsigned char* ck, const unsigned char* cv,
                                 const uint32_t* d_pos, float* dst, const Attn31BParams& p,
                                 int splits, bool aligned16, Offsets8 ko, Offsets8 vo,
                                 Sessions8 sess, Mask8 tm, hipStream_t stream) {
    if (kf == vf) {
        switch (kf) {
            case KvFormat::f16:
                hipLaunchKernelGGL((decode_attn_global_dual_split_kernel<KvFormat::f16, UseTreeMask, false>),
                                   grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                                   p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                                   p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                                   ko, vo, p.page_table, p.page_table_stride, sess, tm, p.tree_kv_base);
                break;
            case KvFormat::f32:
                hipLaunchKernelGGL((decode_attn_global_dual_split_kernel<KvFormat::f32, UseTreeMask, false>),
                                   grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                                   p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                                   p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                                   ko, vo, p.page_table, p.page_table_stride, sess, tm, p.tree_kv_base);
                break;
            case KvFormat::q8_0:
                hipLaunchKernelGGL((decode_attn_global_dual_split_kernel<KvFormat::q8_0, UseTreeMask, false>),
                                   grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                                   p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                                   p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                                   ko, vo, p.page_table, p.page_table_stride, sess, tm, p.tree_kv_base);
                break;
            case KvFormat::q4_0:
                hipLaunchKernelGGL((decode_attn_global_dual_split_kernel<KvFormat::q4_0, UseTreeMask, false>),
                                   grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                                   p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                                   p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                                   ko, vo, p.page_table, p.page_table_stride, sess, tm, p.tree_kv_base);
                break;
        }
    } else {
        hipLaunchKernelGGL((decode_attn_global_dual_split_kernel<KvFormat::f16, UseTreeMask, true>),
                           grid, block, 0, stream, q, ck, cv, kf, vf, d_pos, dst,
                           p.batch, p.query_heads, p.kv_heads, p.capacity, p.kv_begin,
                           p.separate_caches, p.exclusive_kv_end, splits, aligned16,
                           ko, vo, p.page_table, p.page_table_stride, sess, tm, p.tree_kv_base);
    }
}

// ============================================================================
// 3. Prefill-Attention Helper Kernels (for gemma4_31b_blas.cpp)
// ============================================================================

__global__ __launch_bounds__(256)
void pack_prefill_q_half_kernel(const float* __restrict__ q, __half* __restrict__ q_h,
                                int N, int kv_heads, int group_size, int head_dim) {
    const int n = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / group_size;
    const int g = qh % group_size;
    const int qh_total = kv_heads * group_size;
    const float* src = q + (size_t(n) * qh_total + qh) * head_dim;
    // Row within kvh batch = n * group_size + g
    const size_t dst_row = size_t(kvh) * size_t(N * group_size) + size_t(n * group_size + g);
    __half* dst = q_h + dst_row * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        dst[d] = __float2half_rn(src[d]);
    }
}

__global__ __launch_bounds__(256)
void unpack_prefill_local_kv_tile_kernel(const unsigned char* __restrict__ ck,
                                         const unsigned char* __restrict__ cv,
                                         const unsigned char* __restrict__ sk,
                                         const unsigned char* __restrict__ sv,
                                         uint32_t stage_begin, uint32_t stage_count,
                                         __half* __restrict__ k_h, __half* __restrict__ v_h,
                                         uint32_t t0, int T, uint32_t capacity, bool ring,
                                         KvFormat k_fmt, KvFormat v_fmt,
                                         int kv_heads, int head_dim) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const uint32_t pos = t0 + uint32_t(t);

    const bool use_stage = (sk != nullptr && sv != nullptr &&
                            pos >= stage_begin && pos < stage_begin + stage_count);
    const uint32_t slot = use_stage ? (pos - stage_begin) : (ring ? (pos % capacity) : pos);
    const unsigned char* k_src_base = use_stage ? sk : ck;
    const unsigned char* v_src_base = use_stage ? sv : cv;
    const size_t k_rb = kv_head_row_bytes(k_fmt, uint32_t(head_dim));
    const size_t v_rb = kv_head_row_bytes(v_fmt, uint32_t(head_dim));
    const unsigned char* k_row = k_src_base + (size_t(slot) * kv_heads + kh) * k_rb;
    const unsigned char* v_row = v_src_base + (size_t(slot) * kv_heads + kh) * v_rb;

    __half* k_dst = k_h + (size_t(kh) * T + t) * head_dim;
    __half* v_dst = v_h + (size_t(kh) * T + t) * head_dim;

    for (int d = threadIdx.x; d < head_dim; d += 256) {
        k_dst[d] = __float2half_rn(load_kv_elem_rt(k_row, head_dim, d, k_fmt));
        v_dst[d] = __float2half_rn(load_kv_elem_rt(v_row, head_dim, d, v_fmt));
    }
}

__global__ __launch_bounds__(256)
void unpack_prefill_global_kv_tile_kernel(const unsigned char* __restrict__ cache_s,
                                          const unsigned char* __restrict__ cache_v_dual,
                                          const float* __restrict__ w_k_norm,
                                          const float* __restrict__ rope_freqs,
                                          const int32_t* __restrict__ page_table,
                                          __half* __restrict__ k_h, __half* __restrict__ v_h,
                                          uint32_t t0, int T,
                                          KvFormat k_fmt, KvFormat v_fmt,
                                          bool keqv, double rope_base,
                                          int kv_heads, int head_dim) {
    __shared__ float s_val[512];
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t pos = t0 + uint32_t(t);
    const uint32_t slot = page_table
        ? ((uint32_t(page_table[pos >> kKvPageShift]) << kKvPageShift) | (pos & kKvPageMask))
        : pos;

    __half* k_dst = k_h + (size_t(kh) * T + t) * head_dim;
    __half* v_dst = v_h + (size_t(kh) * T + t) * head_dim;

    if (!keqv) {
        const size_t k_rb = kv_head_row_bytes(k_fmt, uint32_t(head_dim));
        const size_t v_rb = kv_head_row_bytes(v_fmt, uint32_t(head_dim));
        const unsigned char* k_row = cache_s + (size_t(slot) * kv_heads + kh) * k_rb;
        const unsigned char* v_row = cache_v_dual + (size_t(slot) * kv_heads + kh) * v_rb;
        for (int d = tid; d < head_dim; d += 256) {
            k_dst[d] = __float2half_rn(load_kv_elem_rt(k_row, head_dim, d, k_fmt));
            v_dst[d] = __float2half_rn(load_kv_elem_rt(v_row, head_dim, d, v_fmt));
        }
        return;
    }

    // Native k_eq_v unpack: V_h = half(S), K_h = half(RoPE_prop(S * w_k_norm, pos)).
    const size_t s_rb = kv_head_row_bytes(k_fmt, uint32_t(head_dim));
    const unsigned char* s_row = cache_s + (size_t(slot) * kv_heads + kh) * s_rb;
    const int passes = head_dim >> 8;
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        const float sv = load_kv_elem_rt(s_row, head_dim, d, k_fmt);
        v_dst[d] = __float2half_rn(sv);
        s_val[d] = w_k_norm ? (sv * w_k_norm[d]) : sv;
    }
    __syncthreads();

    const int half = head_dim >> 1; // 256 for D=512
    if (tid < half) {
        bool do_rot = true;
        double factor = 1.0;
        if (rope_freqs) {
            const float f = rope_freqs[tid];
            if (f >= 1e20f) do_rot = false;
            else factor = double(f);
        } else if (tid >= 64) {
            do_rot = false;
        }
        const float x0 = s_val[tid];
        const float x1 = s_val[tid + half];
        if (do_rot) {
            const double omega = pow(rope_base, -2.0 * double(tid) / double(head_dim)) / factor;
            float sn, cs;
            rope_sincos_exact(pos, omega * kInvTwoPi, sn, cs);
            k_dst[tid]        = __float2half_rn(x0 * cs - x1 * sn);
            k_dst[tid + half] = __float2half_rn(x0 * sn + x1 * cs);
        } else {
            k_dst[tid]        = __float2half_rn(x0);
            k_dst[tid + half] = __float2half_rn(x1);
        }
    }
}

struct BidirTable31B {
    int count = 0;
    uint32_t begin[kMaxBidirSpans]{};
    uint32_t end[kMaxBidirSpans]{};
};

__device__ __forceinline__ uint64_t bidir_end_31b(const BidirTable31B& bm, uint64_t q_pos) {
    uint64_t end = q_pos + 1;
    #pragma unroll
    for (int i = 0; i < kMaxBidirSpans; ++i) {
        if (i >= bm.count) break;
        if (q_pos >= uint64_t(bm.begin[i]) && q_pos < uint64_t(bm.end[i])) {
            if (uint64_t(bm.end[i]) > end) end = uint64_t(bm.end[i]);
            break;
        }
    }
    return end;
}

__global__ __launch_bounds__(256)
void prefill_online_softmax_rescale_kernel(const float* __restrict__ scores_f32,
                                           __half* __restrict__ p_h,
                                           float* __restrict__ acc_f32,
                                           float* __restrict__ stats_ml,
                                           int N, int group_size, int head_dim,
                                           uint32_t start_position, uint32_t t0, int T,
                                           uint32_t window, BidirTable31B bm,
                                           bool first_tile) {
    const int n = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / group_size;
    const int g = qh % group_size;
    const int tid = threadIdx.x;

    const size_t row_idx = size_t(kvh) * size_t(N * group_size) + size_t(n * group_size + g);
    const float* s_row = scores_f32 + row_idx * T;
    __half* p_row = p_h + row_idx * T;
    float* acc_row = acc_f32 + row_idx * head_dim;
    float* ml_ptr = stats_ml + row_idx * 2;

    const uint64_t q_pos = uint64_t(start_position) + uint64_t(n);
    const uint64_t allow_end = (bm.count > 0) ? bidir_end_31b(bm, q_pos) : (q_pos + 1);
    const uint64_t allow_begin = (window > 0 && q_pos + 1 > uint64_t(window))
                               ? (q_pos + 1 - uint64_t(window)) : 0ull;

    float local_max = -INFINITY;
    for (int t = tid; t < T; t += 256) {
        const uint64_t k_pos = uint64_t(t0) + uint64_t(t);
        if (k_pos >= allow_begin && k_pos < allow_end) {
            local_max = fmaxf(local_max, s_row[t]);
        }
    }
    const float m_tile = block_max_256(local_max);

    const float m_old = first_tile ? -INFINITY : ml_ptr[0];
    const float l_old = first_tile ? 0.0f : ml_ptr[1];

    if (!__builtin_isfinite(m_tile)) {
        // No allowed keys in this tile: write P_h = 0, leave acc_row & stats untouched (init on first_tile).
        for (int t = tid; t < T; t += 256) {
            p_row[t] = __float2half_rn(0.0f);
        }
        if (first_tile && tid == 0) {
            ml_ptr[0] = -INFINITY;
            ml_ptr[1] = 0.0f;
        }
        return;
    }

    const float m_new = fmaxf(m_old, m_tile);
    const float alpha = (!first_tile && __builtin_isfinite(m_old)) ? expf(m_old - m_new) : 0.0f;

    float local_sum = 0.0f;
    for (int t = tid; t < T; t += 256) {
        const uint64_t k_pos = uint64_t(t0) + uint64_t(t);
        float w = 0.0f;
        if (k_pos >= allow_begin && k_pos < allow_end) {
            w = expf(s_row[t] - m_new);
            local_sum += w;
        }
        p_row[t] = __float2half_rn(w);
    }
    const float sum_tile = block_sum_256(local_sum);

    if (!first_tile && alpha != 1.0f) {
        for (int d = tid; d < head_dim; d += 256) {
            acc_row[d] *= alpha;
        }
    }

    if (tid == 0) {
        ml_ptr[0] = m_new;
        ml_ptr[1] = l_old * alpha + sum_tile;
    }
}

__global__ __launch_bounds__(256)
void prefill_finalize_out_kernel(const float* __restrict__ acc_f32,
                                 const float* __restrict__ stats_ml,
                                 float* __restrict__ out,
                                 int N, int kv_heads, int group_size, int head_dim) {
    const int n = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / group_size;
    const int g = qh % group_size;
    const int qh_total = kv_heads * group_size;

    const size_t row_idx = size_t(kvh) * size_t(N * group_size) + size_t(n * group_size + g);
    const float* acc_row = acc_f32 + row_idx * head_dim;
    const float l = stats_ml[row_idx * 2 + 1];
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;

    float* dst = out + (size_t(n) * qh_total + qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        dst[d] = acc_row[d] * inv_l;
    }
}

} // namespace

// ============================================================================
// Public Entry Points
// ============================================================================

void qkv_norm_rope_kvstore_local_31b(float* q, const float* k_raw, const float* v_raw,
                                     const float* q_norm_w, const float* k_norm_w,
                                     void* cache_k, void* cache_v,
                                     const uint32_t* d_positions,
                                     const KvStore31BParams& p, hipStream_t stream) {
    require(k_raw && v_raw && cache_k && cache_v, "qkv_norm_rope_kvstore_local_31b: null pointer");
    require(p.batch >= 1, "qkv_norm_rope_kvstore_local_31b: batch must be >= 1");
    require(p.head_dim == 256 || p.head_dim == 512, "qkv_norm_rope_kvstore_local_31b: head_dim must be 256 or 512");
    require(p.capacity > 0, "qkv_norm_rope_kvstore_local_31b: capacity must be > 0");
    require(!p.separate_caches || p.batch <= kGemma4_31B_MaxBatch,
            "qkv_norm_rope_kvstore_local_31b: separate_caches requires batch <= 8");

    const dim3 grid(static_cast<unsigned>(p.batch),
                    static_cast<unsigned>(p.query_heads + 2 * p.kv_heads));
    hipLaunchKernelGGL(qkv_norm_rope_kvstore_local_kernel, grid, dim3(256), 0, stream,
                       q, k_raw, v_raw, q_norm_w, k_norm_w,
                       static_cast<unsigned char*>(cache_k),
                       static_cast<unsigned char*>(cache_v),
                       d_positions, p.start_position,
                       p.query_heads, p.kv_heads, p.head_dim,
                       p.capacity, p.ring, p.separate_caches, p.stage_write,
                       p.separate_kv_slot_pos, p.kv_slot_base,
                       p.k_fmt, p.v_fmt, p.eps, p.rope_base,
                       pack_offsets(p.cache_k_byte_offsets),
                       pack_offsets(p.cache_v_byte_offsets));
    check_hip(hipGetLastError());
}

void qkv_norm_rope_kvstore_global_keqv_31b(float* q, const float* k_raw,
                                           const float* q_norm_w, const float* k_norm_w,
                                           const float* rope_freqs,
                                           void* cache_s, void* cache_v_dual,
                                           const uint32_t* d_positions,
                                           const KvStore31BParams& p, hipStream_t stream) {
    require(k_raw && cache_s, "qkv_norm_rope_kvstore_global_keqv_31b: null pointer");
    require(p.keqv || cache_v_dual != nullptr,
            "qkv_norm_rope_kvstore_global_keqv_31b: dual-KV mode requires cache_v_dual");
    require(p.batch >= 1, "qkv_norm_rope_kvstore_global_keqv_31b: batch must be >= 1");
    require(p.head_dim == 512, "qkv_norm_rope_kvstore_global_keqv_31b: head_dim must be 512");
    require(p.page_table != nullptr || p.capacity > 0,
            "qkv_norm_rope_kvstore_global_keqv_31b: linear mode requires capacity > 0");
    require(!p.separate_caches || p.batch <= kGemma4_31B_MaxBatch,
            "qkv_norm_rope_kvstore_global_keqv_31b: separate_caches requires batch <= 8");

    const dim3 grid(static_cast<unsigned>(p.batch),
                    static_cast<unsigned>(p.query_heads + p.kv_heads));
    hipLaunchKernelGGL(qkv_norm_rope_kvstore_global_kernel, grid, dim3(256), 0, stream,
                       q, k_raw, q_norm_w, k_norm_w, rope_freqs,
                       static_cast<unsigned char*>(cache_s),
                       static_cast<unsigned char*>(cache_v_dual),
                       d_positions, p.start_position,
                       p.query_heads, p.kv_heads, p.head_dim,
                       p.capacity, p.separate_caches,
                       p.separate_kv_slot_pos, p.kv_slot_base, p.keqv,
                       p.k_fmt, p.v_fmt, p.eps, p.rope_base,
                       pack_offsets(p.cache_k_byte_offsets),
                       pack_offsets(p.cache_v_byte_offsets),
                       p.page_table, p.page_table_stride,
                       pack_sessions(p.sessions));
    check_hip(hipGetLastError());
}

void q_norm_rope_mtp_31b(float* q, const float* q_norm_w, const float* rope_freqs,
                         const uint32_t* d_pos, int batch, int query_heads, int head_dim,
                         float eps, double rope_base, hipStream_t stream) {
    require(q && d_pos, "q_norm_rope_mtp_31b: null pointer");
    require(batch >= 1 && query_heads >= 1, "q_norm_rope_mtp_31b: non-positive batch/heads");
    require(head_dim == 256 || head_dim == 512, "q_norm_rope_mtp_31b: head_dim must be 256 or 512");
    const dim3 grid(static_cast<unsigned>(batch), static_cast<unsigned>(query_heads));
    hipLaunchKernelGGL(q_norm_rope_mtp_kernel, grid, dim3(256), 0, stream,
                       q, q_norm_w, rope_freqs, d_pos, query_heads, head_dim, eps, rope_base);
    check_hip(hipGetLastError());
}

int decode_attn_31b_splits(const Attn31BParams& p) {
    if (p.splits > 0) {
        require(p.splits <= 128, "decode_attn_31b_splits: splits must be in 1..128");
        return p.splits;
    }
    const uint32_t bound = (p.window > 0)
        ? p.window
        : ((p.position_upper_bound > 0) ? p.position_upper_bound : p.capacity);
    if (p.window > 0) {
        if (bound <= 128) return 1;
        return std::min(16, std::max(1, int((bound + 63u) / 64u)));
    }
    if (bound <= 128) return 1;
    // Scale splits for exact RX 7900 XTX (96 CU) wave balance while keeping
    // batch * splits <= 512 so pre-allocated B=8 / splits=64 model workspaces always fit.
    if (p.batch <= 1 || p.separate_caches) {
        // CTA-coop 8-token kernel: 10.5 KB LDS -> 3 CTAs/CU = 288 CTAs (S=72 for KVH=4).
        const int max_sp = (p.kv_heads <= 1) ? 128
                         : (p.kv_heads <= 2) ? 96
                         : 72;
        const int capped = std::min(max_sp, std::max(1, 512 / std::max(1, p.batch)));
        return std::min(capped, std::max(1, int((bound + 127u) / 128u)));
    }
    // N_k=32 WMMA multi-query kernel: 63.3 KB LDS -> 1 CTA/CU = 96 CTAs (S=24 for KVH=4, S=48 for TP=2, S=64 for TP=4).
    const int max_sp = (p.kv_heads <= 1) ? 64
                     : (p.kv_heads <= 2) ? 48
                     : 24;
    const int capped = std::min(max_sp, std::max(1, 512 / std::max(1, p.batch)));
    return std::min(capped, std::max(1, int((bound + 127u) / 128u)));
}

size_t decode_attn_31b_workspace_bytes(const Attn31BParams& p) {
    const int splits = decode_attn_31b_splits(p);
    if (splits <= 1) return 0;
    return size_t(p.batch) * size_t(p.query_heads) * size_t(splits) * size_t(p.head_dim + 2) * sizeof(float);
}

void decode_attn_local_31b(const float* q, const void* ck, const void* cv,
                           KvFormat kf, KvFormat vf, const uint32_t* d_pos,
                           float* out, void* ws, size_t ws_b,
                           const Attn31BParams& p, hipStream_t stream) {
    require(q && ck && cv && d_pos && out, "decode_attn_local_31b: null pointer");
    require(p.batch >= 1, "decode_attn_local_31b: batch must be >= 1");
    require(!p.separate_caches || p.batch <= kGemma4_31B_MaxBatch,
            "decode_attn_local_31b: separate_caches requires batch <= 8");
    require(p.head_dim == 256, "decode_attn_local_31b: head_dim must be 256");
    require(p.kv_heads > 0 && p.query_heads > 0 && (p.query_heads % p.kv_heads) == 0 &&
            (p.query_heads / p.kv_heads) <= 8,
            "decode_attn_local_31b: invalid head geometry (expected 1 <= G <= 8)");
    require(p.capacity > 0, "decode_attn_local_31b: capacity must be > 0");
    if (p.use_tree_mask) {
        require(p.batch >= 1 && p.batch <= kGemma4_31B_MaxBatch,
                "decode_attn_local_31b: use_tree_mask requires batch in 1..8");
        require(!p.separate_caches && !p.exclusive_kv_end,
                "decode_attn_local_31b: use_tree_mask requires !separate_caches and !exclusive_kv_end");
    }

    const int splits = decode_attn_31b_splits(p);
    const size_t need = decode_attn_31b_workspace_bytes(p);
    if (splits > 1) {
        require(ws != nullptr && ws_b >= need, "decode_attn_local_31b: workspace too small");
    }

    float* dst = (splits == 1) ? out : static_cast<float*>(ws);
    const auto* ckb = static_cast<const unsigned char*>(ck);
    const auto* cvb = static_cast<const unsigned char*>(cv);
    const Offsets8 ko = pack_offsets(p.cache_k_byte_offsets);
    const Offsets8 vo = pack_offsets(p.cache_v_byte_offsets);
    const Mask8 tm = pack_masks(p.tree_mask);
    const bool aligned16 =
        ptr_and_offsets_aligned16(ck, p.cache_k_byte_offsets, p.separate_caches, p.batch) &&
        ptr_and_offsets_aligned16(cv, p.cache_v_byte_offsets, p.separate_caches, p.batch);

    const int g = p.query_heads / p.kv_heads;
    const bool use_mq = (!p.separate_caches) && (p.batch >= 2) && (p.batch <= kGemma4_31B_MaxBatch);

    if (!use_mq) {
        const dim3 grid(static_cast<unsigned>(splits),
                        static_cast<unsigned>(p.kv_heads),
                        static_cast<unsigned>(p.batch));
        const dim3 block(static_cast<unsigned>(g * 32));
        if (p.use_tree_mask) {
            launch_local_fmt_dispatch<1, true>(kf, vf, grid, block, q, ckb, cvb, d_pos, dst, p, splits, aligned16, ko, vo, tm, stream);
        } else {
            launch_local_fmt_dispatch<1, false>(kf, vf, grid, block, q, ckb, cvb, d_pos, dst, p, splits, aligned16, ko, vo, tm, stream);
        }
    } else if (p.batch == 2) {
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), 1u);
        const dim3 block(static_cast<unsigned>(g * 32));
        if (p.use_tree_mask) {
            launch_local_fmt_dispatch<2, true>(kf, vf, grid, block, q, ckb, cvb, d_pos, dst, p, splits, aligned16, ko, vo, tm, stream);
        } else {
            launch_local_fmt_dispatch<2, false>(kf, vf, grid, block, q, ckb, cvb, d_pos, dst, p, splits, aligned16, ko, vo, tm, stream);
        }
    } else {
        const int b_groups = (p.batch + 3) / 4;
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), 1u);
        const dim3 block(static_cast<unsigned>(b_groups * g * 32));
        if (p.use_tree_mask) {
            launch_local_fmt_dispatch<4, true>(kf, vf, grid, block, q, ckb, cvb, d_pos, dst, p, splits, aligned16, ko, vo, tm, stream);
        } else {
            launch_local_fmt_dispatch<4, false>(kf, vf, grid, block, q, ckb, cvb, d_pos, dst, p, splits, aligned16, ko, vo, tm, stream);
        }
    }

    if (splits > 1) {
        hipLaunchKernelGGL(merge_attn_splits_kernel<256>,
                           dim3(4u, static_cast<unsigned>(p.query_heads), static_cast<unsigned>(p.batch)),
                           dim3(64), 0, stream, dst, out, p.query_heads, splits);
    }
    check_hip(hipGetLastError());
}

void decode_attn_global_keqv_31b(const float* q, const void* c_s,
                                 const float* w_k_norm, KvFormat sf,
                                 const uint32_t* d_pos, float* out,
                                 void* ws, size_t ws_b,
                                 const Attn31BParams& p, hipStream_t stream,
                                 const void* c_v_dual, KvFormat vf_dual) {
    require(q && c_s && d_pos && out, "decode_attn_global_keqv_31b: null pointer");
    require(p.keqv || c_v_dual != nullptr,
            "decode_attn_global_keqv_31b: dual-KV fallback requires c_v_dual");
    require(p.batch >= 1, "decode_attn_global_keqv_31b: batch must be >= 1");
    require(!p.separate_caches || p.batch <= kGemma4_31B_MaxBatch,
            "decode_attn_global_keqv_31b: separate_caches requires batch <= 8");
    require(p.head_dim == 512, "decode_attn_global_keqv_31b: head_dim must be 512");
    require(p.kv_heads > 0 && p.query_heads > 0 && (p.query_heads % p.kv_heads) == 0 &&
            (p.query_heads / p.kv_heads) <= 8,
            "decode_attn_global_keqv_31b: invalid head geometry (expected 1 <= G <= 8)");
    require(p.page_table != nullptr || p.capacity > 0,
            "decode_attn_global_keqv_31b: linear mode requires capacity > 0");
    if (p.use_tree_mask) {
        require(p.batch >= 1 && p.batch <= kGemma4_31B_MaxBatch,
                "decode_attn_global_keqv_31b: use_tree_mask requires batch in 1..8");
        require(!p.separate_caches && !p.exclusive_kv_end,
                "decode_attn_global_keqv_31b: use_tree_mask requires !separate_caches and !exclusive_kv_end");
    }

    const int splits = decode_attn_31b_splits(p);
    const size_t need = decode_attn_31b_workspace_bytes(p);
    if (splits > 1) {
        require(ws != nullptr && ws_b >= need, "decode_attn_global_keqv_31b: workspace too small");
    }

    float* dst = (splits == 1) ? out : static_cast<float*>(ws);
    const auto* csb = static_cast<const unsigned char*>(c_s);
    const Offsets8 ko = pack_offsets(p.cache_k_byte_offsets);
    const Offsets8 vo = pack_offsets(p.cache_v_byte_offsets);
    const Sessions8 sess = pack_sessions(p.sessions);
    const Mask8 tm = pack_masks(p.tree_mask);

    if (p.keqv) {
        const bool aligned16 = p.page_table
            ? ((reinterpret_cast<uintptr_t>(c_s) & 15u) == 0)
            : ptr_and_offsets_aligned16(c_s, p.cache_k_byte_offsets, p.separate_caches, p.batch);
        if (p.use_tree_mask) {
            switch (sf) {
                case KvFormat::f16:  launch_global_keqv_dispatch<KvFormat::f16,  true>(q, csb, w_k_norm, d_pos, dst, out, p, splits, aligned16, ko, sess, tm, stream); break;
                case KvFormat::f32:  launch_global_keqv_dispatch<KvFormat::f32,  true>(q, csb, w_k_norm, d_pos, dst, out, p, splits, aligned16, ko, sess, tm, stream); break;
                case KvFormat::q8_0: launch_global_keqv_dispatch<KvFormat::q8_0, true>(q, csb, w_k_norm, d_pos, dst, out, p, splits, aligned16, ko, sess, tm, stream); break;
                case KvFormat::q4_0: launch_global_keqv_dispatch<KvFormat::q4_0, true>(q, csb, w_k_norm, d_pos, dst, out, p, splits, aligned16, ko, sess, tm, stream); break;
            }
        } else {
            switch (sf) {
                case KvFormat::f16:  launch_global_keqv_dispatch<KvFormat::f16,  false>(q, csb, w_k_norm, d_pos, dst, out, p, splits, aligned16, ko, sess, tm, stream); break;
                case KvFormat::f32:  launch_global_keqv_dispatch<KvFormat::f32,  false>(q, csb, w_k_norm, d_pos, dst, out, p, splits, aligned16, ko, sess, tm, stream); break;
                case KvFormat::q8_0: launch_global_keqv_dispatch<KvFormat::q8_0, false>(q, csb, w_k_norm, d_pos, dst, out, p, splits, aligned16, ko, sess, tm, stream); break;
                case KvFormat::q4_0: launch_global_keqv_dispatch<KvFormat::q4_0, false>(q, csb, w_k_norm, d_pos, dst, out, p, splits, aligned16, ko, sess, tm, stream); break;
            }
        }
    } else {
        const auto* cvb = static_cast<const unsigned char*>(c_v_dual);
        const bool aligned16 = p.page_table
            ? (((reinterpret_cast<uintptr_t>(c_s) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(c_v_dual) & 15u) == 0))
            : (ptr_and_offsets_aligned16(c_s, p.cache_k_byte_offsets, p.separate_caches, p.batch) &&
               ptr_and_offsets_aligned16(c_v_dual, p.cache_v_byte_offsets, p.separate_caches, p.batch));
        const int g = p.query_heads / p.kv_heads;
        const dim3 grid(static_cast<unsigned>(splits),
                        static_cast<unsigned>(p.kv_heads),
                        static_cast<unsigned>(p.batch));
        const dim3 block(static_cast<unsigned>(g * 32));
        if (p.use_tree_mask) {
            launch_global_dual_dispatch<true>(sf, vf_dual, grid, block, q, csb, cvb, d_pos, dst, p, splits, aligned16, ko, vo, sess, tm, stream);
        } else {
            launch_global_dual_dispatch<false>(sf, vf_dual, grid, block, q, csb, cvb, d_pos, dst, p, splits, aligned16, ko, vo, sess, tm, stream);
        }
    }

    if (splits > 1) {
        hipLaunchKernelGGL(merge_attn_splits_kernel<512>,
                           dim3(4u, static_cast<unsigned>(p.query_heads), static_cast<unsigned>(p.batch)),
                           dim3(64), 0, stream, dst, out, p.query_heads, splits);
    }
    check_hip(hipGetLastError());
}

// ============================================================================
// Internal detail31b Launchers (called by gemma4_31b_blas.cpp)
// ============================================================================
namespace detail31b {

void pack_prefill_q_half_31b(const float* q, __half* q_h,
                             int N, int kv_heads, int group_size, int head_dim,
                             hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(kv_heads * group_size));
    hipLaunchKernelGGL(pack_prefill_q_half_kernel, grid, dim3(256), 0, stream,
                       q, q_h, N, kv_heads, group_size, head_dim);
    check_hip(hipGetLastError());
}

void unpack_prefill_local_kv_tile_31b(const void* cache_k, const void* cache_v,
                                      const void* stage_k, const void* stage_v,
                                      uint32_t stage_begin, uint32_t stage_count,
                                      __half* k_h, __half* v_h,
                                      uint32_t t0, int T, uint32_t capacity, bool ring,
                                      KvFormat k_fmt, KvFormat v_fmt,
                                      int kv_heads, int head_dim, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(kv_heads));
    hipLaunchKernelGGL(unpack_prefill_local_kv_tile_kernel, grid, dim3(256), 0, stream,
                       static_cast<const unsigned char*>(cache_k),
                       static_cast<const unsigned char*>(cache_v),
                       static_cast<const unsigned char*>(stage_k),
                       static_cast<const unsigned char*>(stage_v),
                       stage_begin, stage_count, k_h, v_h,
                       t0, T, capacity, ring, k_fmt, v_fmt, kv_heads, head_dim);
    check_hip(hipGetLastError());
}

void unpack_prefill_global_kv_tile_31b(const void* cache_s, const void* cache_v_dual,
                                       const float* w_k_norm, const float* rope_freqs,
                                       const int32_t* page_table,
                                       __half* k_h, __half* v_h,
                                       uint32_t t0, int T,
                                       KvFormat k_fmt, KvFormat v_fmt,
                                       bool keqv, double rope_base,
                                       int kv_heads, int head_dim, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(kv_heads));
    hipLaunchKernelGGL(unpack_prefill_global_kv_tile_kernel, grid, dim3(256), 0, stream,
                       static_cast<const unsigned char*>(cache_s),
                       static_cast<const unsigned char*>(cache_v_dual),
                       w_k_norm, rope_freqs, page_table, k_h, v_h,
                       t0, T, k_fmt, v_fmt, keqv, rope_base, kv_heads, head_dim);
    check_hip(hipGetLastError());
}

void prefill_online_softmax_rescale_31b(const float* scores_f32, __half* p_h,
                                        float* acc_f32, float* stats_ml,
                                        int N, int kv_heads, int group_size, int head_dim,
                                        uint32_t start_position, uint32_t t0, int T,
                                        uint32_t window,
                                        uint32_t bidir_span_count, const BidirSpan* bidir_spans_host,
                                        bool first_tile, hipStream_t stream) {
    BidirTable31B bm{};
    if (bidir_span_count > 0 && bidir_spans_host != nullptr) {
        require(bidir_span_count <= uint32_t(kMaxBidirSpans), "prefill_online_softmax_rescale_31b: too many bidir spans");
        bm.count = int(bidir_span_count);
        for (uint32_t i = 0; i < bidir_span_count; ++i) {
            bm.begin[i] = bidir_spans_host[i].begin;
            bm.end[i] = bidir_spans_host[i].end;
        }
    }
    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(kv_heads * group_size));
    hipLaunchKernelGGL(prefill_online_softmax_rescale_kernel, grid, dim3(256), 0, stream,
                       scores_f32, p_h, acc_f32, stats_ml,
                       N, group_size, head_dim, start_position, t0, T, window, bm, first_tile);
    check_hip(hipGetLastError());
}

void prefill_finalize_out_31b(const float* acc_f32, const float* stats_ml,
                              float* out, int N, int kv_heads, int group_size, int head_dim,
                              hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(kv_heads * group_size));
    hipLaunchKernelGGL(prefill_finalize_out_kernel, grid, dim3(256), 0, stream,
                       acc_f32, stats_ml, out, N, kv_heads, group_size, head_dim);
    check_hip(hipGetLastError());
}

} // namespace detail31b
} // namespace g4::gpu
