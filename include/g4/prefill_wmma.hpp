#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace g4::gpu {
// Experimental gfx1100 wave32 kernels. Both modes accumulate in FP32. Neither
// mode has passed model-level validation merely by compiling this translation unit.
// Both modes use high+low halves for weights. fp16 uses one activation half;
// dual_half uses high+low activation halves and all four cross products.
// Both low halves hold a residual scaled by 256 to reduce underflow.
// exact_weight_half uses a single weight half and dual activation halves. Every
// decoded weight is checked for an exact FP32 -> FP16 -> FP32 round trip;
// mismatches set q4_wmma_weight_reconstruction and invalidate the result.
enum class Q4WmmaPrecision { fp16, dual_half, exact_weight_half };
enum class Q4WmmaExpertTile { validated32, rows64_k128, square64_k64, register64_k32 };
enum Q4WmmaStatus : uint32_t {
    q4_wmma_ok = 0,
    q4_wmma_invalid_id = 1,
    q4_wmma_nonfinite = 2,
    q4_wmma_half_overflow = 4,
    q4_wmma_weight_reconstruction = 8
};
struct Q4WmmaOptions {
    Q4WmmaPrecision precision = Q4WmmaPrecision::dual_half;
    // Optional device word, ORed by kernels, never cleared by dense/grouped GEMM.
    // Clear before a sequence and check after completion before accepting output.
    uint32_t* status = nullptr;
    // Nondefault tiles currently require exact_weight_half. Rebuild all callers
    // when changing this header; options are passed by value.
    Q4WmmaExpertTile tile = Q4WmmaExpertTile::validated32;
};
struct Q4WmmaRouteShape {
    int tokens = 0;  // 1..512
    int experts = 0; // 1..256
    int top_k = 8;   // 1..8; duplicate IDs are supported.
};
// All arrays are device-resident and disjoint, including workspace and status.
// Q4_0 is GGUF row-major: 18 bytes per 32 values; little-endian FP16 scale,
// low nibbles are K[0:16], high nibbles K[16:32], each offset by -8.
// cols must be positive and divisible by 32; rows may have a partial tile.
// No allocation, host readback, synchronization, persistent expanded weights,
// or hidden stream state. Caller owns lifetime and orders streams explicitly.
// FP16 decomposition requires finite X with |X|<=65504 and finite Q4 scales.
// Weight = 8*(weight_hi+weight_lo/256), with the low residual scaled up
// before conversion. This represents all finite Q4_0 values exactly, including
// half subnormal scales and the largest half scales, without weight rounding.
// The kernel checks that 8*(weight_hi+weight_lo/256) equals the exact FP32 Q4
// dequantization. A mismatch flags q4_wmma_weight_reconstruction; never accept
// such output. Activation residuals can underflow, so dual_half remains an
// experiment requiring numerical validation, not an exact FP32 computation.
// Invalid arguments throw before submission; HIP errors throw after partial
// submission. Allocation extents and device architecture remain caller contracts.
void q4_wmma_dense(const void* weights, const float* x, float* y,
                   int tokens, int rows, int cols,
                   Q4WmmaOptions options = {}, hipStream_t stream = nullptr);

// Workspace is 256-byte aligned; includes a device status word and compact
// routing tables, O(tokens*top_k + experts), independent of model weight size.
size_t q4_wmma_route_workspace_bytes(Q4WmmaRouteShape shape);
uint32_t* q4_wmma_route_status(void* workspace);
// Clears route status, histograms GPU ids[tokens,top_k], prefix sums on GPU,
// and scatters assignments into contiguous expert groups. Reuse this plan for
// gate/up and down with the same IDs. Contents are opaque; shape must match.
// Invalid IDs are skipped and flagged; their output slots are unspecified.
void q4_wmma_build_routes(const int32_t* ids, void* workspace, size_t bytes,
                          Q4WmmaRouteShape shape, hipStream_t stream = nullptr);
// weights[experts,rows,cols], y[tokens,top_k,rows]. If routed_input is false,
// x[tokens,cols]; otherwise x[tokens,top_k,cols]. Output stays in original
// token/selection order; no routing probabilities or reductions are applied.
// Uses the prepared route workspace, ORing numerical flags into its status
// and options.status (if supplied). Route validation flags are also propagated
// into options.status before any early return; that external word stays sticky
// across subsequent route rebuilds. Serialize uses of one workspace.
void q4_wmma_grouped(const void* weights, const float* x, float* y,
                     int rows, int cols, bool routed_input,
                     void* workspace, size_t bytes, Q4WmmaRouteShape shape,
                     Q4WmmaOptions options = {}, hipStream_t stream = nullptr);

// Explicit exact-weight grouped candidates; the original entry points keep
// their validated 32x32 tile. Both candidates use two activation terms and
// bound FP32 WMMA accumulation to 32 K values before an ordinary FP32 sum.
size_t q4_wmma_f16_weight_bytes(int experts, int rows, int cols);
// Caller-owned, bounded expansion of one tensor. Checks every Q4 value for an
// exact half round trip and ORs errors into required device status; no clearing.
void q4_wmma_unpack_exact_f16(const void* packed, void* half_weights,
                              int experts, int rows, int cols, uint32_t* status,
                              hipStream_t stream = nullptr);
// Same routes/output layout as q4_wmma_grouped. half_weights=false reads packed
// Q4 and checks exactness during staging. true reads row-major FP16 weights
// previously validated by unpack_exact_f16 or an independent full proof.
// No allocation; prepack cost is separate and must be included in timing.
void q4_wmma_grouped_exact_tiled(const void* weights, const float* x, float* y,
                                int rows, int cols, bool routed_input,
                                bool half_weights, void* workspace, size_t bytes,
                                Q4WmmaRouteShape shape, Q4WmmaExpertTile choice,
                                uint32_t* status = nullptr, hipStream_t stream = nullptr);

} // namespace g4::gpu
