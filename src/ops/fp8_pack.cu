#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/fp8_pack.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace extensa::ops {
namespace {

constexpr float kFp8E4M3Max = 448.0f;

__global__ void bf16_to_fp8_rowwise_kernel(const __nv_bfloat16* __restrict__ src,
                                           uint8_t* __restrict__ dst,
                                           float* __restrict__ row_scales,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    uint8_t* row_out = dst + static_cast<uint64_t>(row) * cols;

    float max_abs = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }

    // Warp + block reduction for row max_abs.
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, max_abs, offset);
        if (other > max_abs) max_abs = other;
    }
    __shared__ float warp_max[8];
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31;
    if (lane_id == 0) warp_max[warp_id] = max_abs;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < (blockDim.x >> 5)) ? warp_max[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
            if (other > v) v = other;
        }
        if (lane_id == 0) warp_max[0] = v;
    }
    __syncthreads();

    const float row_max = warp_max[0];
    const float scale = (row_max > 0.0f) ? fmaxf(row_max / kFp8E4M3Max, 1e-30f) : 1.0f;
    const float inv_scale = (row_max > 0.0f) ? (1.0f / scale) : 0.0f;
    if (threadIdx.x == 0) row_scales[row] = scale;

    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(row_in[c]) * inv_scale;
        const __nv_fp8_e4m3 q(v);
        row_out[c] = q.__x;
    }
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Block-32 OCP MXFP8 quantization: 1 warp (32 lanes) per 32-element block along K.
// Uses ceil power-of-two UE8M0 scale so |v * inv_sc| <= 448.0f with zero overflow clipping.
__global__ void bf16_to_mxfp8_block32_kernel(const __nv_bfloat16* __restrict__ src,
                                             uint8_t* __restrict__ dst_fp8,
                                             uint8_t* __restrict__ dst_scales,
                                             uint64_t total_blocks) {
    const uint64_t blk = (static_cast<uint64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t idx = (blk << 5) + lane;

    const float v = __bfloat162float(src[idx]);
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    uint8_t e_byte = 127u;  // 2^0 = 1.0f for all-zero blocks
    uint8_t q = 0u;
    if (amax > 0.0f) {
        const float ratio = fmaxf(amax * (1.0f / kFp8E4M3Max), 1e-30f);
        const int e_i = max(1, min(253, static_cast<int>((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        e_byte = static_cast<uint8_t>(e_i);
        const float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
        q = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
    }

    dst_fp8[idx] = q;
    if (lane == 0u) {
        dst_scales[blk] = e_byte;
    }
}

}  // namespace

bool quantize_bf16_to_fp8_rowwise(const void* src_bf16_dev,
                                  uint8_t* dst_fp8_dev,
                                  float* dst_scales_dev,
                                  uint32_t rows,
                                  uint32_t cols,
                                  std::string& err) {
    if (rows == 0 || cols == 0) return true;
    constexpr uint32_t kThreads = 256;
    bf16_to_fp8_rowwise_kernel<<<rows, kThreads>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_fp8_dev, dst_scales_dev, rows, cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_fp8_rowwise_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

bool quantize_bf16_to_mxfp8_block32(const void* src_bf16_dev,
                                    uint8_t* dst_fp8_dev,
                                    uint8_t* dst_scales_dev,
                                    uint32_t rows,
                                    uint32_t cols,
                                    std::string& err) {
    if (rows == 0 || cols == 0) return true;
    if ((cols & 31u) != 0) {
        err = "quantize_bf16_to_mxfp8_block32 requires cols % 32 == 0";
        return false;
    }
    constexpr uint32_t kThreads = 256u;  // 8 warps = 8 blocks of 32 elements per CTA
    const uint64_t total_blocks = static_cast<uint64_t>(rows) * (cols >> 5);
    const uint32_t grid = static_cast<uint32_t>((total_blocks + 7ull) >> 3);
    bf16_to_mxfp8_block32_kernel<<<grid, kThreads>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_fp8_dev, dst_scales_dev, total_blocks);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_mxfp8_block32_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

namespace {

// Quantize one scalar x to nearest FP4 E2M1 nibble (sign bit 3, magnitude index 0..7 -> {0,0.5,1,1.5,2,3,4,6}).
__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float x, float& q_val) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t mag = 0u;
    float mval = 0.0f;
    if (ax < 0.25f) { mag = 0u; mval = 0.0f; }
    else if (ax < 0.75f) { mag = 1u; mval = 0.5f; }
    else if (ax < 1.25f) { mag = 2u; mval = 1.0f; }
    else if (ax < 1.75f) { mag = 3u; mval = 1.5f; }
    else if (ax < 2.50f) { mag = 4u; mval = 2.0f; }
    else if (ax < 3.50f) { mag = 5u; mval = 3.0f; }
    else if (ax < 5.00f) { mag = 6u; mval = 4.0f; }
    else { mag = 7u; mval = 6.0f; }
    q_val = sign ? -mval : mval;
    return sign | mag;
}

__global__ void bf16_to_nvfp4_46_kernel(const __nv_bfloat16* __restrict__ src,
                                        uint8_t* __restrict__ dst_data,
                                        uint8_t* __restrict__ dst_gscales,
                                        float* __restrict__ dst_rscales,
                                        uint32_t rows,
                                        uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    uint8_t* row_data = dst_data + static_cast<uint64_t>(row) * (cols >> 1);
    uint8_t* row_gs = dst_gscales + static_cast<uint64_t>(row) * (cols >> 4);

    float max_abs = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, offset));
    }
    __shared__ float warp_max[8];
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    if (lane_id == 0) warp_max[warp_id] = max_abs;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane_id < (blockDim.x >> 5)) ? warp_max[lane_id] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
        }
        if (lane_id == 0) warp_max[0] = v;
    }
    __syncthreads();

    // Scale row so max_abs maps to 6.0 * 240.0 = 1440.0 -> group FP8 scales sit cleanly in [0, 360] (no subnormals!).
    const float rmax = warp_max[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(rmax / (6.0f * 240.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? (1.0f / rscale) : 0.0f;
    if (threadIdx.x == 0) dst_rscales[row] = rscale;

    const uint32_t num_groups = cols >> 4;
    for (uint32_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
        float v[16];
        float gamax = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            const float x = __bfloat162float(row_in[g * 16u + j]) * inv_rscale;
            v[j] = x;
            gamax = fmaxf(gamax, fabsf(x));
        }

        if (gamax == 0.0f) {
            row_gs[g] = 0u;
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) row_data[g * 8u + j] = 0u;
            continue;
        }

        // Four-over-Six scale search: compare FP8(amax / 6.0) vs FP8(amax / 4.0) by exact L2 MSE!
        const __nv_fp8_e4m3 s6_q(fminf(gamax / 6.0f, kFp8E4M3Max));
        const __nv_fp8_e4m3 s4_q(fminf(gamax / 4.0f, kFp8E4M3Max));
        const float s6 = static_cast<float>(s6_q);
        const float s4 = static_cast<float>(s4_q);
        const float inv6 = (s6 > 0.0f) ? (1.0f / s6) : 0.0f;
        const float inv4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;

        uint8_t nib6[16], nib4[16];
        float mse6 = 0.0f, mse4 = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            float qv6 = 0.0f, qv4 = 0.0f;
            nib6[j] = f32_to_e2m1_nibble(v[j] * inv6, qv6);
            nib4[j] = f32_to_e2m1_nibble(v[j] * inv4, qv4);
            const float e6 = qv6 * s6 - v[j];
            const float e4 = qv4 * s4 - v[j];
            mse6 = fmaf(e6, e6, mse6);
            mse4 = fmaf(e4, e4, mse4);
        }

        const bool use4 = (s4 > 0.0f) && (mse4 < mse6);
        row_gs[g] = use4 ? s4_q.__x : s6_q.__x;
        const uint8_t* win = use4 ? nib4 : nib6;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            row_data[g * 8u + j] = static_cast<uint8_t>(win[2u * j] | (win[2u * j + 1u] << 4));
        }
    }
}

// Pack [rows, cols] FP8-E4M3 matrix into 2-bit Lloyd-Max stride-4 __dp4a codes.
// Grid: rows, Block: 128 threads (each thread packs 16 weights/iter -> 1 uint32).
__global__ void fp8_to_screen2bit_kernel(const uint8_t* __restrict__ src_fp8,
                                         const float* __restrict__ src_scales,
                                         uint32_t* __restrict__ dst_data,
                                         float* __restrict__ dst_scales,
                                         uint32_t rows,
                                         uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint8_t* row_in = src_fp8 + static_cast<uint64_t>(row) * cols;
    const uint32_t nwords = cols >> 4;
    uint32_t* row_out = dst_data + static_cast<uint64_t>(row) * nwords;

    // 1. Compute row RMS of FP8 values
    float sq = 0.0f;
    for (uint32_t c = tid; c < cols; c += 128u) {
        const float v = __half2float(fp8_e4m3_to_halfraw(row_in[c]));
        sq = fmaf(v, v, sq);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
    }
    __shared__ float s_sq[4];
    if ((tid & 31u) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    const float rms = sqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / static_cast<float>(cols));
    const float thr = 0.9816f * rms;  // Optimal Gaussian Lloyd-Max 2-bit threshold
    if (tid == 0) {
        dst_scales[row] = 0.5f * rms * src_scales[row];
    }

    // 2. Quantize 16 weights -> stride-4 bit-interleaved uint32_t for single-instruction __dp4a unpack:
    //    byte b (0..3) = q[b] | (q[b+4]<<2) | (q[b+8]<<4) | (q[b+12]<<6).
    for (uint32_t w = tid; w < nwords; w += 128u) {
        const uint32_t base = w * 16u;
        uint8_t q[16];
#pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) {
            const float v = __half2float(fp8_e4m3_to_halfraw(row_in[base + j]));
            uint8_t code;
            if (v < -thr) code = 0u;
            else if (v < 0.0f) code = 1u;
            else if (v < thr) code = 2u;
            else code = 3u;
            q[j] = code;
        }
        uint32_t packed = 0u;
#pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) {
            const uint32_t byte_val = static_cast<uint32_t>(q[b])
                                    | (static_cast<uint32_t>(q[b + 4u]) << 2)
                                    | (static_cast<uint32_t>(q[b + 8u]) << 4)
                                    | (static_cast<uint32_t>(q[b + 12u]) << 6);
            packed |= (byte_val << (8u * b));
        }
        row_out[w] = packed;
    }
}

struct Q6Block1024 {
    uint2 lo[64];      // 512 B (16 x 32B sectors)
    uint2 hi_pair[32]; // 256 B (8 x 32B sectors): hi_pair[p*4 + c] = {hi(p*8+c), hi(p*8+4+c)}
    uint8_t gs[32];    //  32 B (1 x 32B sector)
};
static_assert(sizeof(Q6Block1024) == 800);

__global__ void bf16_to_q6_32_kernel(const __nv_bfloat16* __restrict__ src,
                                     uint8_t* __restrict__ dst_blocks,
                                     float* __restrict__ dst_rscales,
                                     uint32_t rows,
                                     uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* row_in = src + static_cast<uint64_t>(row) * cols;
    const uint32_t nblk = cols >> 10;
    auto* row_blks = reinterpret_cast<Q6Block1024*>(dst_blocks + static_cast<uint64_t>(row) * nblk * 800ull);

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;   // 0..7
    const uint32_t lane = tid & 31u; // 0..31

    float max_abs = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        const float v = fabsf(__bfloat162float(row_in[c]));
        if (v > max_abs) max_abs = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, off));
    }
    __shared__ float warp_max[8];
    if (lane == 0) warp_max[wid] = max_abs;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8u) ? warp_max[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0) warp_max[0] = v;
    }
    __syncthreads();

    const float rmax = warp_max[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(rmax / (31.0f * 256.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? (1.0f / rscale) : 0.0f;
    if (tid == 0) dst_rscales[row] = rscale;

    __shared__ uint32_t s_hi[64];

    for (uint32_t b = 0; b < nblk; ++b) {
        // 4 passes of 256 weights = 1024 weights (8 warps x 32 weights per pass)
        for (uint32_t q = 0; q < 4u; ++q) {
            const float val = __bfloat162float(row_in[b * 1024u + q * 256u + tid]) * inv_rscale;
            float gamax = fabsf(val);
            for (int off = 16; off > 0; off >>= 1) {
                gamax = fmaxf(gamax, __shfl_xor_sync(0xFFFFFFFFu, gamax, off));
            }
            uint8_t gs_fp8 = 0u;
            uint32_t u = 32u;
            if (gamax > 0.0f) {
                const float gs_raw = fminf(gamax / 31.0f, 448.0f);
                gs_fp8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(gs_raw, __NV_SATFINITE, __NV_E4M3));
                const float gs_exact = __half2float(fp8_e4m3_to_halfraw(gs_fp8));
                if (gs_exact > 0.0f) {
                    const int qi = max(-31, min(31, __float2int_rn(val / gs_exact)));
                    u = static_cast<uint32_t>(qi + 32);
                }
            }
            const uint32_t half_id = lane >> 4;
            const uint32_t sub = lane & 15u;
            const uint32_t base_lane = half_id * 16u;
            uint32_t lox = 0u, loy = 0u, hiw = 0u;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t ue0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 2u * j);
                const uint32_t uo0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 2u * j + 1u);
                const uint32_t ue1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8u + 2u * j);
                const uint32_t uo1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8u + 2u * j + 1u);
                if (sub == 0u) {
                    lox |= ((ue0 & 0xFu) << (j * 4u)) | ((uo0 & 0xFu) << (16u + j * 4u));
                    hiw |= (((ue0 >> 4) & 3u) << (j * 2u)) | (((uo0 >> 4) & 3u) << (16u + j * 2u));
                    loy |= ((ue1 & 0xFu) << (j * 4u)) | ((uo1 & 0xFu) << (16u + j * 4u));
                    hiw |= (((ue1 >> 4) & 3u) << (8u + j * 2u)) | (((uo1 >> 4) & 3u) << (24u + j * 2u));
                }
            }
            if (sub == 0u) {
                const uint32_t chk = q * 16u + wid * 2u + half_id;
                row_blks[b].lo[chk] = make_uint2(lox, loy);
                s_hi[chk] = hiw;
            }
            if (lane == 0u) {
                row_blks[b].gs[q * 8u + wid] = gs_fp8;
            }
        }
        __syncthreads();
        if (tid < 32u) {
            const uint32_t p = tid >> 2;
            const uint32_t c = tid & 3u;
            row_blks[b].hi_pair[tid] = make_uint2(s_hi[p * 8u + c], s_hi[p * 8u + 4u + c]);
        }
        __syncthreads();
    }
}

}  // namespace

bool quantize_bf16_to_nvfp4_46(const void* src_bf16_dev,
                               uint8_t* dst_data_dev,
                               uint8_t* dst_group_scales_dev,
                               float* dst_row_scales_dev,
                               uint32_t rows,
                               uint32_t cols,
                               std::string& err) {
    if (rows == 0 || cols == 0) return true;
    if ((cols & 15u) != 0) {
        err = "quantize_bf16_to_nvfp4_46 requires cols % 16 == 0";
        return false;
    }
    bf16_to_nvfp4_46_kernel<<<rows, 256u>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_data_dev, dst_group_scales_dev, dst_row_scales_dev,
        rows, cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_nvfp4_46_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

bool pack_fp8_to_screen2bit(const Fp8Matrix& src,
                            uint32_t* dst_data_dev,
                            float* dst_row_scales_dev,
                            std::string& err) {
    if (src.rows == 0 || src.cols == 0) return true;
    if ((src.cols & 15u) != 0) {
        err = "pack_fp8_to_screen2bit requires cols % 16 == 0";
        return false;
    }
    fp8_to_screen2bit_kernel<<<src.rows, 128u>>>(
        src.data, src.row_scales, dst_data_dev, dst_row_scales_dev, src.rows, src.cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("fp8_to_screen2bit_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

bool quantize_bf16_to_q6_32(const void* src_bf16_dev,
                            uint8_t* dst_blocks_dev,
                            float* dst_row_scales_dev,
                            uint32_t rows,
                            uint32_t cols,
                            std::string& err) {
    if (rows == 0 || cols == 0) return true;
    if ((cols & 1023u) != 0) {
        err = "quantize_bf16_to_q6_32 requires cols % 1024 == 0";
        return false;
    }
    bf16_to_q6_32_kernel<<<rows, 256u>>>(
        static_cast<const __nv_bfloat16*>(src_bf16_dev), dst_blocks_dev, dst_row_scales_dev, rows, cols);
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string("bf16_to_q6_32_kernel launch failed: ") + cudaGetErrorString(st);
        return false;
    }
    return true;
}

}  // namespace extensa::ops
