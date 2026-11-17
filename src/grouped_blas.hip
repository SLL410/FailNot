#include "g4/grouped_blas.hpp"
#include <hip/hip_fp16.h>
#include <stdexcept>
#include <string>

namespace g4::gpu::detail {
namespace {
void launch_check() {
    const auto e = hipGetLastError();
    if (e != hipSuccess)
        throw std::runtime_error(std::string("Q4GroupedBlas kernel: ") + hipGetErrorString(e));
}
__global__ void reset_routes(GroupedBlasDeviceView v, int experts) {
    const int e = threadIdx.x;
    if (e < experts) { v.counts[e] = 0; v.cursors[e] = 0; }
}
__global__ void histogram(const int32_t* ids, GroupedBlasDeviceView v,
                          int assignments, int experts) {
    const int a = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (a >= assignments) return;
    const int e = ids[a];
    if (e < 0 || e >= experts) { atomicOr(v.status, uint32_t(q4_grouped_blas_invalid_id)); return; }
    atomicAdd(v.counts + e, 1);
}
__global__ void prefix_tasks(GroupedBlasDeviceView v, int experts, int tile, int tasks) {
    __shared__ int counts[256], tiles[256];
    const int e = threadIdx.x;
    const int n = e < experts ? v.counts[e] : 0;
    counts[e] = n;
    tiles[e] = (n + tile - 1) / tile;
    __syncthreads();
    for (int d = 1; d < 256; d *= 2) {
        const int a = e >= d ? counts[e - d] : 0;
        const int b = e >= d ? tiles[e - d] : 0;
        __syncthreads();
        counts[e] += a;
        tiles[e] += b;
        __syncthreads();
    }
    if (e < experts) {
        const int base = counts[e] - n;
        const int first = tiles[e] - (n + tile - 1) / tile;
        v.offsets[e] = base;
        v.task_offsets[e] = first;
        for (int t = first; t < tiles[e]; ++t) {
            v.task_expert[t] = e;
            v.task_first[t] = base + (t - first) * tile;
        }
    }
    if (e == 0) {
        v.offsets[experts] = counts[255];
        v.task_offsets[experts] = tiles[255];
    }
    for (int t = tiles[255] + e; t < tasks; t += 256) {
        v.task_expert[t] = -1;
        v.task_first[t] = 0;
    }
}
__global__ void group_assignments(const int32_t* ids, GroupedBlasDeviceView v,
                                  int assignments, int experts) {
    const int a = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (a >= assignments) return;
    const int e = ids[a];
    if (e >= 0 && e < experts) {
        const int i = atomicAdd(v.cursors + e, 1);
        v.assignments[v.offsets[e] + i] = a;
    }
}
__global__ void dequant_weights(const unsigned char* w, GroupedBlasDeviceView v, size_t pairs) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const size_t block = i / 16;
    const unsigned lane = i % 16;
    const auto* p = w + block * 18;
    const unsigned bits = unsigned(p[0]) | (unsigned(p[1]) << 8);
    const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    const unsigned q = p[2 + lane];
    const float a = scale * float(int(q & 15) - 8);
    const float b = scale * float(int(q >> 4) - 8);
    const __half ah = __float2half_rn(a), bh = __float2half_rn(b);
    uint32_t flags = 0;
    if (!isfinite(a) || !isfinite(b)) flags |= q4_grouped_blas_nonfinite;
    if (__half2float(ah) != a || __half2float(bh) != b)
        flags |= q4_grouped_blas_weight_reconstruction;
    if (flags) atomicOr(v.status, flags);
    static_cast<__half*>(v.weights)[block * 32 + lane] = ah;
    static_cast<__half*>(v.weights)[block * 32 + lane + 16] = bh;
}
__global__ void prepare_pointers(GroupedBlasDeviceView v, int tasks, int tile, int rows, int cols) {
    const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= tasks) return;
    const int e = v.task_expert[t];
    // Empty fixed-capacity tasks have private zero input and private output.
    // A valid expert-zero weight pointer avoids null/OOB library accesses.
    v.a[t] = static_cast<__half*>(v.weights) + size_t(e < 0 ? 0 : e) * rows * cols;
    v.b_hi[t] = static_cast<__half*>(v.hi) + size_t(t) * tile * cols;
    v.b_lo[t] = static_cast<__half*>(v.lo) + size_t(t) * tile * cols;
    v.c[t] = v.output + size_t(t) * tile * rows;
}
__global__ void gather_split(const float* x, GroupedBlasDeviceView v, size_t values,
                             int tile, int cols, int top_k, bool routed) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= values) return;
    const int t = int(i / (size_t(tile) * cols));
    const int slot = int((i / cols) % tile);
    const int col = int(i % cols);
    const int e = v.task_expert[t];
    const int grouped = v.task_first[t] + slot;
    float value = 0.f;
    if (e >= 0 && grouped < v.offsets[e + 1]) {
        const int assignment = v.assignments[grouped];
        value = x[size_t(routed ? assignment : assignment / top_k) * cols + col];
    }
    const __half hi = __float2half_rn(value);
    const __half lo = __float2half_rn((value - __half2float(hi)) * 256.f);
    uint32_t flags = 0;
    if (!isfinite(value)) flags |= q4_grouped_blas_nonfinite;
    if (isfinite(value) && fabsf(value) > 65504.f) flags |= q4_grouped_blas_half_overflow;
    if (flags) atomicOr(v.status, flags);
    static_cast<__half*>(v.hi)[i] = hi;
    static_cast<__half*>(v.lo)[i] = lo;
}
__global__ void scatter_output(float* y, GroupedBlasDeviceView v, size_t values, int tile, int rows) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= values) return;
    const int t = int(i / (size_t(tile) * rows));
    const int slot = int((i / rows) % tile);
    const int row = int(i % rows);
    const int e = v.task_expert[t];
    const int grouped = v.task_first[t] + slot;
    if (e >= 0 && grouped < v.offsets[e + 1]) {
        const float value = v.output[i];
        if (!isfinite(value)) atomicOr(v.status, uint32_t(q4_grouped_blas_nonfinite));
        y[size_t(v.assignments[grouped]) * rows + row] = value;
    }
}
} // namespace

void grouped_blas_build(const int32_t* ids, GroupedBlasDeviceView v, int tokens,
                        int experts, int top_k, int tile, int tasks, hipStream_t stream) {
    reset_routes<<<1, 256, 0, stream>>>(v, experts);
    launch_check();
    const int assignments = tokens * top_k;
    histogram<<<(assignments + 255) / 256, 256, 0, stream>>>(ids, v, assignments, experts);
    launch_check();
    prefix_tasks<<<1, 256, 0, stream>>>(v, experts, tile, tasks);
    launch_check();
    group_assignments<<<(assignments + 255) / 256, 256, 0, stream>>>(ids, v, assignments, experts);
    launch_check();
}
void grouped_blas_prepare(const void* w, const float* x, GroupedBlasDeviceView v,
                          int experts, int top_k, int tile, int tasks, int rows, int cols,
                          bool routed, hipStream_t stream) {
    const size_t pairs = size_t(experts) * rows * cols / 2;
    dequant_weights<<<(pairs + 255) / 256, 256, 0, stream>>>(static_cast<const unsigned char*>(w), v, pairs);
    launch_check();
    prepare_pointers<<<(tasks + 255) / 256, 256, 0, stream>>>(v, tasks, tile, rows, cols);
    launch_check();
    const size_t values = size_t(tasks) * tile * cols;
    gather_split<<<(values + 255) / 256, 256, 0, stream>>>(x, v, values, tile, cols, top_k, routed);
    launch_check();
}
void grouped_blas_scatter(float* y, GroupedBlasDeviceView v, int tasks, int tile, int rows,
                          hipStream_t stream) {
    const size_t values = size_t(tasks) * tile * rows;
    scatter_output<<<(values + 255) / 256, 256, 0, stream>>>(y, v, values, tile, rows);
    launch_check();
}
} // namespace g4::gpu::detail
