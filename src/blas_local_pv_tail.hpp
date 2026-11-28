// The last 128 query rows can see the final seven logical keys after
// the last full 8-key panel. Continue the same FP32 FMA sequence.
__global__ void local_pv_tail(const float* p, const float* v, float* output) {
    constexpr int keys = 1535, rows = 1024, d = 256;
    const int head = blockIdx.y, row = 896 + blockIdx.x, dim = threadIdx.x;
    const float* prob = p + (size_t(head) * rows + row) * keys;
    const float* values = v + size_t(head) * keys * d + dim;
    float* dst = output + (size_t(head) * rows + row) * d + dim;
    float sum = *dst;
    #pragma unroll
    for (int key = 1528; key < keys; ++key)
        sum = fmaf(values[size_t(key)*d], prob[key], sum);
    *dst = sum;
}
