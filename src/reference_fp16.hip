#include "reference_fp16.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace g4::gpu {
void ordered_q4_gemm(const void* w, const float* x, float* y,
                     int tokens, int rows, int cols, uint32_t* status, hipStream_t s);
size_t ordered_q4_route_workspace_bytes(int tokens, int experts, int top_k);
void ordered_q4_build_routes(const int32_t* ids, void* workspace, size_t bytes,
                             int tokens, int experts, int top_k, uint32_t* status, hipStream_t s);
void ordered_q4_grouped_gemm(const void* w, const float* x, float* y,
                             int tokens, int rows, int cols, int experts, int top_k,
                             bool per_slot, void* workspace, size_t bytes,
                             uint32_t* status, hipStream_t s);
} // namespace g4::gpu

namespace g4::gpu::reference_fp16 {
namespace {
void checked() {
    const auto err = hipGetLastError();
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

// The pinned gfx1100 FP32 GEMM traverses K in cyclic 16-column panels for
// its wide output tiles. The small router/global-K matrices start at column 0.
// Keep FP32 FMA order while reading the original GGUF Q4_0 blocks.
template<bool Packed>
__global__ void projection(const void* weights, const float* x, float* out,
                           int rows, int cols, const int32_t* ids, int group) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int item = blockIdx.y;
    const int expert = ids ? ids[item] : 0;
    if (expert < 0 || expert >= 128) {
        out[size_t(item) * rows + row] = NAN;
        return;
    }
    const size_t weight_row = size_t(expert) * rows + row;
    const float* input = x + size_t(item / group) * cols;
    int panels = 32;
    while (panels * 16 > cols) panels /= 2;
    const int first = rows <= 1024 ? 0 : (row / 64 % panels) * 16;
    float sum = 0.f;
    for (int pass = 0; pass < 2; ++pass) {
        const int begin = pass ? 0 : first;
        const int end = pass ? first : cols;
        for (int col = begin; col < end; col += 16) {
            if constexpr (Packed) {
                const auto* block = static_cast<const unsigned char*>(weights)
                                  + (weight_row * (cols / 32) + col / 32) * 18;
                const float scale = __half2float(__ushort_as_half(block[0] | (unsigned(block[1]) << 8)));
                const int shift = (col & 16) ? 4 : 0;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int nibble = (block[2 + j] >> shift) & 15;
                    sum = fmaf(input[col + j], scale * float(nibble - 8), sum);
                }
            } else {
                const auto* w = static_cast<const float*>(weights) + weight_row * cols + col;
                for (int j = 0; j < 16; ++j) sum = fmaf(input[col + j], w[j], sum);
            }
        }
    }
    out[size_t(item) * rows + row] = sum;
}

__global__ void normalize(const float* x, const float* weights, float* out, int width) {
    #pragma clang fp contract(off)
    __shared__ float partial[256];
    const int t = threadIdx.x;
    x += size_t(blockIdx.x) * width;
    out += size_t(blockIdx.x) * width;
    float sum[4]{};
    for (int col = 4 * t; col < width; col += 4 * blockDim.x) {
        for (int j = 0; j < 4; ++j) sum[j] += x[col+j] * x[col+j];
    }
    float total = ((sum[0] + sum[1]) + sum[2]) + sum[3];
    partial[t] = total;
    for (int step = blockDim.x / 2; step >= 32; step /= 2) {
        __syncthreads();
        if (t < step) {
            total += partial[t + step];
            partial[t] = total;
        }
    }
    if (t < 32) {
        for (int step = 1; step < 32; step *= 2) total += __shfl_down(total, step, 32);
        // Keep the stored mean, epsilon addition, and rounded FP32 inverse RMS
        // separate. The gfx1100 rsqrt estimate alone can miss by one FP32 ULP.
        if (t == 0) partial[0] = float(1.0 / sqrt(double(total * (1.f / width) + 1e-6f)));
    }
    __syncthreads();
    for (int col = t; col < width; col += blockDim.x) {
        out[col] = (x[col] * partial[0]) * (weights ? weights[col] : 1.f);
    }
}

__global__ void rotate(float* x, int heads, int width, uint32_t host_position,
                       const uint32_t* positions, const float* factors) {
    #pragma clang fp contract(off)
    const int j = threadIdx.x;
    const uint32_t pos = positions ? positions[blockIdx.y] : host_position;
    const float base = width == 512 ? 1000000.f : 10000.f;
    const float inverse = powf(base, -2.f * j / width) / (factors ? factors[j] : 1.f);
    const float angle = float(pos) * inverse;
    const float sn = sinf(angle), cs = cosf(angle);
    float* head = x + (size_t(blockIdx.y) * heads + blockIdx.x) * width;
    const float a = head[j], b = head[j + width / 2];
    head[j] = a * cs - b * sn;
    head[j + width / 2] = a * sn + b * cs;
}

__global__ void gelu(const float* gate, const float* up, float* out, int width, int stride) {
    #pragma clang fp contract(off)
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const size_t i = size_t(blockIdx.y) * stride + col;
    const float a = gate[i], cube = (a*a)*a;
    out[size_t(blockIdx.y)*width+col] =
        (.5f*a) * (1.f + tanhf(0.7978845608028654f * (a + .044715f*cube))) * up[i];
}

__global__ void combine(const float* scaled, const float* probabilities, float* out, int width) {
    #pragma clang fp contract(off)
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const size_t base = size_t(blockIdx.y) * 8;
    float sum = 0;
    for (int slot = 0; slot < 8; ++slot)
        sum += scaled[(base + slot)*width + col] * probabilities[base + slot];
    out[size_t(blockIdx.y)*width + col] = sum;
}

__global__ void scale_combine(const float* raw, const int32_t* ids, const float* scales,
                              const float* probabilities, float* out, int width) {
    #pragma clang fp contract(off)
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const size_t base = size_t(blockIdx.y) * 8;
    float sum = 0.f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const size_t a = base + slot;
        const int id = ids[a];
        const float scaled = (id >= 0 && id < 128) ? (raw[a * width + col] * scales[id]) : NAN;
        sum += scaled * probabilities[a];
    }
    out[size_t(blockIdx.y) * width + col] = sum;
}

__global__ void scale_mul_rows_kernel(float* x, float scalar, const float* row_scale, int width) {
    #pragma clang fp contract(off)
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const size_t i = size_t(blockIdx.y) * width + col;
    x[i] = (x[i] * scalar) * row_scale[col];
}

// Keep the full-router softmax and selected-probability renormalization as
// distinct FP32 operations. Cancelling their denominators changes rounded KV.
__global__ void routes(const float* logits, int32_t* ids, float* weights) {
    const int lane = threadIdx.x;
    const size_t row = blockIdx.x;
    logits += row * 128; ids += row * 8; weights += row * 8;
    float values[4];
    bool valid = true;
    for (int j=0;j<4;++j) {
        values[j] = logits[lane+j*32];
        valid &= isfinite(values[j]);
    }
    if (!__all(valid)) {
        if (lane < 8) { ids[lane] = -1; weights[lane] = NAN; }
        return;
    }
    float selected = 0, maximum = 0;
    for (int slot = 0; slot < 8; ++slot) {
        int best = lane;
        float value = values[0];
        for (int j=1;j<4;++j) if (values[j] > value) {
            value = values[j]; best = lane+j*32;
        }
        for (int step=16;step;step/=2) {
            const float other = __shfl_down(value,step,32);
            const int id = __shfl_down(best,step,32);
            if (other > value || (other == value && id < best)) { value = other; best = id; }
        }
        best = __shfl(best,0,32);
        value = __shfl(value,0,32);
        if (slot == 0) maximum = value;
        if (lane == slot) { selected = value; ids[slot] = best; }
        if (lane == best % 32) values[best / 32] = -INFINITY;
    }
    float sum = 0;
    for (int j=0;j<4;++j) sum += expf(logits[lane+j*32] - maximum);
    for (int step=16;step;step/=2) sum += __shfl_down(sum,step,32);
    sum = __shfl(sum,0,32);
    float p = lane < 8 ? __fdiv_rn(expf(selected - maximum),sum) : 0.f;
    float den = p;
    for (int step=1;step<8;step*=2) den += __shfl_down(den,step,32);
    den = __shfl(den,0,32);
    if (lane < 8) weights[lane] = __fdiv_rn(p,den);
}

__device__ uint32_t range(const Attention& a, uint32_t& begin) {
    const uint32_t pos = a.device_position ? *a.device_position : a.query_position;
    const uint32_t end = pos + 1;
    begin = a.window && end > a.window ? end-a.window : 0;
    return end-begin;
}

__global__ void scores(const float* query, const __half* keys, float* out, Attention a, int stride) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, h = blockIdx.y;
    if (i >= stride) return;
    uint32_t begin;
    const uint32_t count = range(a,begin);
    float sum = -INFINITY;
    if (uint32_t(i) < count) {
        const uint32_t slot = a.ring ? (begin+i)%a.capacity : begin+i;
        const int kh = h / (a.query_heads/a.kv_heads);
        const __half* k = keys + (size_t(slot)*a.kv_heads+kh)*a.key_dim;
        const float* q = query + size_t(h)*a.key_dim;
        sum = 0;
        for (int col=0;col<a.key_dim;++col) sum = fmaf(q[col],float(k[col]),sum);
    }
    out[size_t(h)*stride+i] = sum;
}
__global__ void softmax(float* scores, Attention a, int stride) {
    uint32_t begin;
    const uint32_t count = range(a,begin);
    __shared__ float partial[256];
    const int t = threadIdx.x;
    float* s = scores + size_t(blockIdx.x)*stride;
    float maximum = -INFINITY;
    for (uint32_t i=t;i<count;i+=256) maximum=fmaxf(maximum,s[i]);
    partial[t]=maximum;
    __syncthreads();
    for(int step=128;step;step/=2){
        if(t<step) partial[t]=fmaxf(partial[t],partial[t+step]);
        __syncthreads();
    }
    maximum=partial[0];
    float sum=0;
    for(uint32_t i=t;i<count;i+=256){s[i]=expf(s[i]-maximum);sum+=s[i];}
    __syncthreads();
    partial[t]=sum;
    __syncthreads();
    for(int step=128;step;step/=2){
        if(t<step) partial[t]+=partial[t+step];
        __syncthreads();
    }
    const float den=partial[0];
    for(uint32_t i=t;i<count;i+=256)s[i]=__fdiv_rn(s[i],den);
}
__global__ void weighted_values(const float* probabilities, const __half* values,
                                float* output, Attention a, int stride) {
    const int h=blockIdx.x, kh=h/(a.query_heads/a.kv_heads);
    uint32_t begin;
    const uint32_t count=range(a,begin);
    for(int col=threadIdx.x;col<a.value_dim;col+=blockDim.x){
        float sum=0;
        for(uint32_t i=0;i<count;++i){
            const uint32_t slot=a.ring?(begin+i)%a.capacity:begin+i;
            const float v=float(values[(size_t(slot)*a.kv_heads+kh)*a.value_dim+col]);
            sum=fmaf(probabilities[size_t(h)*stride+i],v,sum);
        }
        output[size_t(h)*a.value_dim+col]=sum;
    }
}
} // namespace

void project(const void* w,const float* x,float* y,int rows,int cols,int tokens,hipStream_t s){
    if (tokens >= 2 && cols > 0 && (cols % 32) == 0) {
        g4::gpu::ordered_q4_gemm(w, x, y, tokens, rows, cols, nullptr, s);
        return;
    }
    projection<true><<<dim3((rows+63)/64,tokens),64,0,s>>>(w,x,y,rows,cols,nullptr,1);
    checked();
}
void experts(const void* w,const float* x,const int32_t* ids,float* y,int rows,int cols,
             int tokens,bool per_slot,hipStream_t s){
    projection<true><<<dim3((rows+63)/64,tokens*8),64,0,s>>>(w,x,y,rows,cols,ids,per_slot?1:8);
    checked();
}
size_t experts_route_workspace_bytes(int tokens, int experts, int top_k) {
    return g4::gpu::ordered_q4_route_workspace_bytes(tokens, experts, top_k);
}
void experts_build_routes(const int32_t* ids, void* workspace, size_t bytes,
                          int tokens, uint32_t* status, hipStream_t s) {
    g4::gpu::ordered_q4_build_routes(ids, workspace, bytes, tokens, 128, 8, status, s);
}
void experts_grouped(const void* w, const float* x, float* y,
                     int rows, int cols, int tokens, bool per_slot,
                     void* workspace, size_t bytes, uint32_t* status, hipStream_t s) {
    g4::gpu::ordered_q4_grouped_gemm(w, x, y, tokens, rows, cols, 128, 8, per_slot,
                                     workspace, bytes, status, s);
}
void router(const float* w,const float* x,float* logits,int32_t* ids,float* probabilities,
            int tokens,hipStream_t s){
    projection<false><<<dim3(2,tokens),64,0,s>>>(w,x,logits,128,2816,nullptr,1);
    checked();
    routes<<<tokens,32,0,s>>>(logits,ids,probabilities);
    checked();
}
void rms(const float* x,const float* w,float* y,int tokens,int heads,int width,hipStream_t s){
    // Keep each session's arithmetic independent of its peers and scheduler.
    const int threads=width==2816?256:(heads>=8?32:width/4);
    normalize<<<tokens*heads,threads,0,s>>>(x,w,y,width);
    checked();
}
void rope(float* x,int heads,int width,int tokens,uint32_t pos,const uint32_t* positions,
          const float* factors,hipStream_t s){
    rotate<<<dim3(heads,tokens),width/2,0,s>>>(x,heads,width,pos,positions,factors);
    checked();
}
void activation(const float* gate,const float* up,float* out,int rows,int width,int stride,hipStream_t s){
    gelu<<<dim3((width+255)/256,rows),256,0,s>>>(gate,up,out,width,stride);
    checked();
}
void reduce(const float* scaled,const float* p,float* out,int tokens,int width,hipStream_t s){
    combine<<<dim3((width+255)/256,tokens),256,0,s>>>(scaled,p,out,width);
    checked();
}
void scale_reduce(const float* raw,const int32_t* ids,const float* scales,const float* p,
                  float* out,int tokens,int width,hipStream_t s){
    scale_combine<<<dim3((width+255)/256,tokens),256,0,s>>>(raw,ids,scales,p,out,width);
    checked();
}
void scale_mul_rows(float* x,float scalar,const float* row_scale,int tokens,int width,hipStream_t s){
    scale_mul_rows_kernel<<<dim3((width+255)/256,tokens),256,0,s>>>(x,scalar,row_scale,width);
    checked();
}
void attention(const float* q,const __half* k,const __half* v,float* out,const Attention& a,
               float* scratch,size_t bytes,hipStream_t s){
    const uint32_t stride=a.window?std::min(a.kv_end,a.window):a.kv_end;
    if (!stride || size_t(stride)*a.query_heads > bytes/sizeof(float))
        throw std::logic_error("insufficient reference attention scratch");
    scores<<<dim3((stride+255)/256,a.query_heads),256,0,s>>>(q,k,scratch,a,stride);
    checked();
    softmax<<<a.query_heads,256,0,s>>>(scratch,a,stride);
    checked();
    weighted_values<<<a.query_heads,256,0,s>>>(scratch,v,out,a,stride);
    checked();
}
} // namespace g4::gpu::reference_fp16
