#include "extensa/models/qwen4_moe/lora.hpp"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace extensa::models::qwen4_moe {
namespace {

constexpr uint32_t kTileM = 32u;
constexpr uint32_t kTileN = 64u;
constexpr uint32_t kTileK = 32u;
constexpr uint32_t kThreads = 256u;

inline int encode_lora_dtype(DType dt) {
    if (dt == DType::F32) return 0;
    if (dt == DType::BF16) return 1;
    if (dt == DType::F16) return 2;
    return -1;
}

__device__ __forceinline__ float load_lora_elem_f32(const void* ptr, uint64_t idx, int dt_code) {
    if (dt_code == 0) return static_cast<const float*>(ptr)[idx];
    if (dt_code == 1) return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
    return __half2float(static_cast<const __half*>(ptr)[idx]);
}

// 2D shared-memory tiled in-place BF16 LoRA merge:
//   W[i, j] = __float2bfloat16_rn(bf16_to_f32(W[i, j]) + scale * sum_{k=0..rank-1} B[i, k] * A[k, j])
// Grid: x = ceil(rows / 32), y = ceil(cols / 64). Block: 256 threads (8x32; 4 rows x 2 cols per thread).
__global__ void lora_merge_bf16_inplace_kernel(__nv_bfloat16* __restrict__ d_W,
                                               const void* __restrict__ d_A,
                                               int dt_a,
                                               const void* __restrict__ d_B,
                                               int dt_b,
                                               uint32_t rows,
                                               uint32_t cols,
                                               uint32_t rank,
                                               float scale) {
    const uint32_t row0 = blockIdx.x * kTileM;
    const uint32_t col0 = blockIdx.y * kTileN;
    const uint32_t tid = threadIdx.x;
    const uint32_t ty = tid >> 5;   // 0..7
    const uint32_t tx = tid & 31u;  // 0..31

    __shared__ float s_B[kTileM][kTileK + 1];  // +1 pad eliminates shared-memory bank conflicts
    __shared__ float s_A[kTileK][kTileN];

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0; k0 < rank; k0 += kTileK) {
        const uint32_t k_lim = (rank - k0 < kTileK) ? (rank - k0) : kTileK;

        // Cooperatively load B tile [kTileM, k_lim] into shared memory as FP32.
        for (uint32_t idx = tid; idx < kTileM * kTileK; idx += kThreads) {
            const uint32_t br = idx >> 5;   // 0..31
            const uint32_t bk = idx & 31u;  // 0..31
            const uint32_t gr = row0 + br;
            const uint32_t gk = k0 + bk;
            s_B[br][bk] = (gr < rows && bk < k_lim)
                ? load_lora_elem_f32(d_B, static_cast<uint64_t>(gr) * rank + gk, dt_b)
                : 0.0f;
        }

        // Cooperatively load A tile [k_lim, kTileN] into shared memory as FP32 (coalesced along cols).
        for (uint32_t idx = tid; idx < kTileK * kTileN; idx += kThreads) {
            const uint32_t ak = idx >> 6;   // 0..31
            const uint32_t ac = idx & 63u;  // 0..63
            const uint32_t gk = k0 + ak;
            const uint32_t gc = col0 + ac;
            s_A[ak][ac] = (ak < k_lim && gc < cols)
                ? load_lora_elem_f32(d_A, static_cast<uint64_t>(gk) * cols + gc, dt_a)
                : 0.0f;
        }

        __syncthreads();

#pragma unroll 8
        for (uint32_t k = 0; k < k_lim; ++k) {
            const float a0 = s_A[k][tx];
            const float a1 = s_A[k][tx + 32u];
#pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                const float bv = s_B[ty + m * 8u][k];
                acc0[m] = fmaf(bv, a0, acc0[m]);
                acc1[m] = fmaf(bv, a1, acc1[m]);
            }
        }

        __syncthreads();
    }

    const uint32_t gc0 = col0 + tx;
    const uint32_t gc1 = col0 + tx + 32u;
#pragma unroll
    for (uint32_t m = 0; m < 4u; ++m) {
        const uint32_t gr = row0 + ty + m * 8u;
        if (gr < rows) {
            __nv_bfloat16* w_row = d_W + static_cast<uint64_t>(gr) * cols;
            if (gc0 < cols) {
                const float w = __bfloat162float(w_row[gc0]);
                w_row[gc0] = __float2bfloat16_rn(fmaf(scale, acc0[m], w));
            }
            if (gc1 < cols) {
                const float w = __bfloat162float(w_row[gc1]);
                w_row[gc1] = __float2bfloat16_rn(fmaf(scale, acc1[m], w));
            }
        }
    }
}

}  // namespace

bool lora_merge_bf16_inplace(uint16_t* d_W,
                             const void* d_A,
                             DType dtype_A,
                             const void* d_B,
                             DType dtype_B,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t rank,
                             float scale,
                             void* stream,
                             std::string& err) {
    const int dt_a = encode_lora_dtype(dtype_A);
    const int dt_b = encode_lora_dtype(dtype_B);
    if (dt_a < 0 || dt_b < 0) {
        err = std::string("lora_merge_bf16_inplace unsupported dtype: A=") + dtype_name(dtype_A) +
              ", B=" + dtype_name(dtype_B);
        return false;
    }
    if (!std::isfinite(scale)) {
        err = "lora_merge_bf16_inplace requires finite scale";
        return false;
    }
    if (rows == 0 || cols == 0 || rank == 0 || scale == 0.0f) return true;
    if (d_W == nullptr || d_A == nullptr || d_B == nullptr) {
        err = "lora_merge_bf16_inplace received null device pointer";
        return false;
    }

    const dim3 grid((rows + kTileM - 1u) / kTileM, (cols + kTileN - 1u) / kTileN, 1u);
    lora_merge_bf16_inplace_kernel<<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(d_W), d_A, dt_a, d_B, dt_b, rows, cols, rank, scale);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("lora_merge_bf16_inplace_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe
