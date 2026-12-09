#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/gemv.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace extensa::ops {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // GP104: branchless exact decode (see fp_unpack.cuh; NaN codes 0x7F/0xFF never occur in
    // this engine's quantized weights/scales).
    return fp8_e4m3_to_f32_fast(static_cast<uint32_t>(b));
#else
    return __half2float(fp8_e4m3_to_halfraw(b));
#endif
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return make_float2(fp8_e4m3_to_f32(static_cast<uint8_t>(pair & 0xFFu)),
                       fp8_e4m3_to_f32(static_cast<uint8_t>(pair >> 8)));
#else
    const __half2 h2 = __half2(fp8x2_e4m3_to_halfraw2(pair));
    return __half22float2(h2);
#endif
}

// Native Blackwell sm_120a hardware cvt.rn.f16x2.e2m1x2 (>= sm_100) or branchless SWAR unpack (< sm_100).
// Low nibble -> .x (even index), high nibble -> .y (odd index).
__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // GP104: construct fp32 bits directly; E2M1 magnitudes are exact in fp32.
    const uint32_t u = static_cast<uint32_t>(byte);
    const uint32_t lo = u & 0xFu;
    const uint32_t hi = (u >> 4) & 0xFu;
    const uint32_t e0 = (lo >> 1) & 3u, m0 = lo & 1u;
    const uint32_t e1 = (hi >> 1) & 3u, m1 = hi & 1u;
    const uint32_t exp0 = e0 ? (126u + e0) : (m0 ? 126u : 0u);
    const uint32_t exp1 = e1 ? (126u + e1) : (m1 ? 126u : 0u);
    const uint32_t bits0 = ((lo & 8u) << 28) | (exp0 << 23) | (e0 ? (m0 << 22) : 0u);
    const uint32_t bits1 = ((hi & 8u) << 28) | (exp1 << 23) | (e1 ? (m1 << 22) : 0u);
    return make_float2(__uint_as_float(bits0), __uint_as_float(bits1));
#else
    const __half2 h2 = __half2(fp4x2_e2m1_to_halfraw2(byte));
    return __half22float2(h2);
#endif
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t pair) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&pair);
    return __bfloat1622float2(b2);
}

// Fast FP8 GEMV: 1 warp per output row, 4 warps/block, hardware fp8x2 vector unpack.
__global__ void gemv_fp8_warp_kernel(const uint8_t* __restrict__ w_data,
                                     const float* __restrict__ row_scales,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            acc = fmaf(f01.x, xv.x, acc);
            acc = fmaf(f01.y, xv.y, acc);
            acc = fmaf(f23.x, xv.z, acc);
            acc = fmaf(f23.y, xv.w, acc);
        }
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc * row_scales[row];
    }
}

// Multi-warp-per-row FP8 GEMV for small-row / wide-col matrices (e.g. hc.down [256, 8192], qsa_k/v [512, 2048]).
// 1 block of 128 threads (4 warps) per output row -> saturates all 26 SMs!
__global__ void gemv_fp8_block_kernel(const uint8_t* __restrict__ w_data,
                                      const float* __restrict__ row_scales,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            acc = fmaf(f01.x, xv.x, acc);
            acc = fmaf(f01.y, xv.y, acc);
            acc = fmaf(f23.x, xv.z, acc);
            acc = fmaf(f23.y, xv.w, acc);
        }
    }

    __shared__ float smem[4];
    acc = warp_sum(acc);
    if ((tid & 31u) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        float total = (tid < 4u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        if (tid == 0) y[row] = total * row_scales[row];
    }
}

// Fast BF16 GEMV: 1 warp per output row, 4 warps/block, bf16x2 vector unpack.
__global__ void gemv_bf16_warp_kernel(const uint16_t* __restrict__ w_bf16,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 3;  // cols / 8

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const float4 x0 = x_vec[v * 2u];
        const float4 x1 = x_vec[v * 2u + 1u];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        acc = fmaf(a0.x, x0.x, acc);
        acc = fmaf(a0.y, x0.y, acc);
        acc = fmaf(a1.x, x0.z, acc);
        acc = fmaf(a1.y, x0.w, acc);
        acc = fmaf(a2.x, x1.x, acc);
        acc = fmaf(a2.y, x1.y, acc);
        acc = fmaf(a3.x, x1.z, acc);
        acc = fmaf(a3.y, x1.w, acc);
    }

    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Block-wide BF16 GEMV for tiny-row matrices (block_inject [4, 8192], gdn_in_a/b [32, 2048], shared_expert_gate [1, 2048]).
// 1 block of 256 threads (8 warps) per output row.
__global__ void gemv_bf16_block_kernel(const uint16_t* __restrict__ w_bf16,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 3;  // cols / 8

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t v = tid; v < nvec; v += 256u) {
        const uint4 wb = w_vec[v];
        const float4 x0 = x_vec[v * 2u];
        const float4 x1 = x_vec[v * 2u + 1u];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        acc = fmaf(a0.x, x0.x, acc);
        acc = fmaf(a0.y, x0.y, acc);
        acc = fmaf(a1.x, x0.z, acc);
        acc = fmaf(a1.y, x0.w, acc);
        acc = fmaf(a2.x, x1.x, acc);
        acc = fmaf(a2.y, x1.y, acc);
        acc = fmaf(a3.x, x1.z, acc);
        acc = fmaf(a3.y, x1.w, acc);
    }

    __shared__ float smem[8];
    acc = warp_sum(acc);
    if ((tid & 31u) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32u) {
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        if (tid == 0) y[row] = total;
    }
}

// Compute dot product of one NVFP4 group of 16 values (8 packed bytes + 1 FP8-E4M3 scale) with x[16]
// using Blackwell sm_120a native hardware cvt.rn.f16x2.e2m1x2 (zero LUT, zero bank conflicts!).
__device__ __forceinline__ float nvfp4_group16_dot_hw(const uint2 u, uint8_t scale_fp8, const float4* x4) {
    float s = 0.0f;

    const float4 a0 = x4[0];
    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
    s = fmaf(p0.x, a0.x, s);
    s = fmaf(p0.y, a0.y, s);
    s = fmaf(p1.x, a0.z, s);
    s = fmaf(p1.y, a0.w, s);

    const float4 a1 = x4[1];
    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 24) & 0xFFu));
    s = fmaf(p2.x, a1.x, s);
    s = fmaf(p2.y, a1.y, s);
    s = fmaf(p3.x, a1.z, s);
    s = fmaf(p3.y, a1.w, s);

    const float4 a2 = x4[2];
    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
    s = fmaf(p4.x, a2.x, s);
    s = fmaf(p4.y, a2.y, s);
    s = fmaf(p5.x, a2.z, s);
    s = fmaf(p5.y, a2.w, s);

    const float4 a3 = x4[3];
    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 24) & 0xFFu));
    s = fmaf(p6.x, a3.x, s);
    s = fmaf(p6.y, a3.y, s);
    s = fmaf(p7.x, a3.z, s);
    s = fmaf(p7.y, a3.w, s);

    return s * fp8_e4m3_to_f32(scale_fp8);
}

struct ExpertMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
};

__device__ __forceinline__ float gated_swiglu_act(float gv, float uv, float gate_softcap, float up_softcap) {
    const float sig = 1.0f / (1.0f + expf(-gv));
    const float g_eff = (gate_softcap > 0.0f) ? (tanhf(gv / gate_softcap) * gate_softcap) : gv;
    const float u_eff = (up_softcap > 0.0f) ? (tanhf(uv / up_softcap) * up_softcap) : uv;
    return (g_eff * sig) * u_eff;
}

// Grid: (ceil(inter_size / 8), topk), Block: (32, 8) = 256 threads (8 rows per block).
// Caches x[hidden_size] in shared memory ONCE per block, loads 16B (2 groups = 32 FP4 weights) via uint4!
template <bool HasSoftcap>
__global__ void nvfp4_gate_up_swiglu_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                            const float* __restrict__ x,
                                            float* __restrict__ inter,
                                            uint32_t hidden_size,
                                            uint32_t inter_size,
                                            uint64_t gate_data_off,
                                            uint64_t gate_scale_off,
                                            uint64_t up_data_off,
                                            uint64_t up_scale_off,
                                            uint64_t meta_off,
                                            float gate_softcap = 0.0f,
                                            float up_softcap = 0.0f) {
    extern __shared__ float s_x[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const float4* x_g4 = reinterpret_cast<const float4*>(x);
    float4* x_s4 = reinterpret_cast<float4*>(s_x);
    const uint32_t n_f4 = hidden_size >> 2;
    for (uint32_t i = tid; i < n_f4; i += 256u) {
        x_s4[i] = x_g4[i];
    }
    __syncthreads();

    const uint32_t k_idx = blockIdx.y;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= inter_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = slot_ptrs[k_idx];
    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * num_groups;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * num_groups;
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if ((num_groups & 1u) == 0 && (num_groups >= 64u)) {
        // Coalesced 16-byte (uint4 = 2 groups = 32 weights) vector loads!
        const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
        const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
        const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
        const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
        const uint32_t num_pairs = num_groups >> 1;
        for (uint32_t p = lane; p < num_pairs; p += 32u) {
            const uint4 gv = g_v4[p];
            const uint4 uv = u_v4[p];
            const uint16_t gs = g_s2[p];
            const uint16_t us = u_s2[p];
            const float4* xp0 = x_s4 + p * 8u;
            const float4* xp1 = xp0 + 4u;
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.x, gv.y), static_cast<uint8_t>(gs & 0xFFu), xp0);
            g_acc += nvfp4_group16_dot_hw(make_uint2(gv.z, gv.w), static_cast<uint8_t>(gs >> 8), xp1);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.x, uv.y), static_cast<uint8_t>(us & 0xFFu), xp0);
            u_acc += nvfp4_group16_dot_hw(make_uint2(uv.z, uv.w), static_cast<uint8_t>(us >> 8), xp1);
        }
    } else {
        const uint2* g_v2 = reinterpret_cast<const uint2*>(g_data);
        const uint2* u_v2 = reinterpret_cast<const uint2*>(u_data);
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            const float4* xg = x_s4 + g * 4u;
            g_acc += nvfp4_group16_dot_hw(g_v2[g], g_scale[g], xg);
            u_acc += nvfp4_group16_dot_hw(u_v2[g], u_scale[g], xg);
        }
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);
    if (lane == 0) {
        const float gv = g_acc * meta->gate_weight_scale2;
        const float uv = u_acc * meta->up_weight_scale2;
        if constexpr (HasSoftcap) {
            inter[static_cast<size_t>(k_idx) * inter_size + row] = gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
        } else {
            const float silu_g = gv / (1.0f + expf(-gv));
            inter[static_cast<size_t>(k_idx) * inter_size + row] = silu_g * uv;
        }
    }
}

// Grid: (ceil(hidden_size / 8), 1), Block: (32, 8) = 256 threads (8 output rows per block).
// Caches ALL topk * inter_size floats in shared memory ONCE per block (16 KB for topk=8, inter=512)!
__global__ void nvfp4_down_reduce_kernel(const uint8_t* const* __restrict__ slot_ptrs,
                                         const float* __restrict__ weights,
                                         const float* __restrict__ inter,
                                         float* __restrict__ out,
                                         uint32_t topk,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t down_data_off,
                                         uint64_t down_scale_off,
                                         uint64_t meta_off) {
    extern __shared__ float s_inter[];
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t total_f4 = (topk * inter_size) >> 2;
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);
    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    for (uint32_t i = tid; i < total_f4; i += 256u) {
        sh_f4[i] = in_f4[i];
    }
    __shared__ const uint8_t* s_ptrs[16];
    __shared__ float s_wscale[16];
    if (tid < topk) {
        const uint8_t* sp = slot_ptrs[tid];
        s_ptrs[tid] = sp;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(sp + meta_off);
        s_wscale[tid] = meta->down_weight_scale2 * weights[tid];
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= hidden_size) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = inter_size >> 4;  // 512 / 16 = 32 -> 1 group per lane!
    const uint32_t row_data_bytes = inter_size >> 1;

    float total = 0.0f;
    for (uint32_t k_idx = 0; k_idx < topk; ++k_idx) {
        const uint8_t* slot = s_ptrs[k_idx];
        const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
        const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * num_groups;
        const float4* h4 = sh_f4 + (static_cast<size_t>(k_idx) * inter_size >> 2);

        float acc = 0.0f;
        for (uint32_t g = lane; g < num_groups; g += 32u) {
            acc += nvfp4_group16_dot_hw(d_v2[g], d_scale[g], h4 + g * 4u);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            total = fmaf(acc, s_wscale[k_idx], total);
        }
    }
    if (lane == 0) {
        out[row] = total;
    }
}

// Hardware FP8-E4M3x2 -> packed FP16x2 (sm_89+ / sm_120a) or branchless SWAR unpack (sm_86) for mma.sync.m16n8k16.f16.
__device__ __forceinline__ uint32_t fp8x2_to_f16x2_u32(uint16_t pair) {
    const __half2_raw h2 = fp8x2_e4m3_to_halfraw2(pair);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float h16_lane_to_f32(uint32_t bits, int hi) {
    const uint16_t u = static_cast<uint16_t>(hi ? (bits >> 16) : (bits & 0xffffu));
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4],
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    constexpr uint32_t mask = 0xffffffffu;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    // Each lane owns only 12 halves: convert once, then shuffle floats in the k-loop.
    const float fa0[2] = {h16_lane_to_f32(a0, 0), h16_lane_to_f32(a0, 1)};
    const float fa1[2] = {h16_lane_to_f32(a1, 0), h16_lane_to_f32(a1, 1)};
    const float fa2[2] = {h16_lane_to_f32(a2, 0), h16_lane_to_f32(a2, 1)};
    const float fa3[2] = {h16_lane_to_f32(a3, 0), h16_lane_to_f32(a3, 1)};
    const float fb0[2] = {h16_lane_to_f32(b0, 0), h16_lane_to_f32(b0, 1)};
    const float fb1[2] = {h16_lane_to_f32(b1, 0), h16_lane_to_f32(b1, 1)};
    float d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int hi = k & 1;
        const int tig = (k & 7) >> 1;
        const float av = __shfl_sync(mask, (k < 8 ? fa0 : fa2)[hi], 4 * g + tig);
        const float av8 = __shfl_sync(mask, (k < 8 ? fa1 : fa3)[hi], 4 * g + tig);
        const float bv0 = __shfl_sync(mask, (k < 8 ? fb0 : fb1)[hi], 4 * (2 * t) + tig);
        const float bv1 = __shfl_sync(mask, (k < 8 ? fb0 : fb1)[hi], 4 * (2 * t + 1) + tig);
        d0 = fmaf(av, bv0, d0);
        d1 = fmaf(av, bv1, d1);
        d2 = fmaf(av8, bv0, d2);
        d3 = fmaf(av8, bv1, d3);
    }
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
#endif
}

__device__ __forceinline__ uint16_t f32_to_f16_clamped(float v) {
    const float vc = fmaxf(-65504.0f, fminf(65504.0f, v));
    const __half h = __float2half_rn(vc);
    return *reinterpret_cast<const uint16_t*>(&h);
}

// Blackwell FP16 Tensor Core batched FP8 GEMM for 2 <= B <= 8 (large rows >= 1024: 64 rows/block, 4 warps/block).
// 1-instruction FP8x2->FP16x2 unpack + double-buffered 2.3 KB SMEM (1 barrier/K-tile!).
__global__ void __launch_bounds__(128)
gemv_fp8_tc_batch8_large_kernel(const uint8_t* __restrict__ w_data,
                                const float* __restrict__ row_scales,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t warp_row0 = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = warp_row0 + g;
    const uint32_t r1 = warp_row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_safe = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_safe = r1_ok ? r1 : (rows - 1u);

    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_safe) * cols;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_safe) * cols;

    __shared__ uint16_t s_x[2][8][72];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t stage = 0;

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
            const uint32_t b = idx >> 6;
            const uint32_t j = idx & 63u;
            s_x[stage][b][j] = (b < batch) ? f32_to_f16_clamped(x[static_cast<size_t>(b) * cols + k0 + j]) : 0u;
        }
        __syncthreads();

        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];

        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
        stage ^= 1u;
    }

    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    if (r0_ok) {
        const float sc0 = row_scales[r0];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r0] = d[0] * sc0;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r0] = d[1] * sc0;
    }
    if (r1_ok) {
        const float sc1 = row_scales[r1];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r1] = d[2] * sc1;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r1] = d[3] * sc1;
    }
}

// Zero-smem direct-L1 float4 -> clamped FP16 half2 -> uint4 loader for TC MMA (16 floats -> 2 x uint4).
__device__ __forceinline__ void load_x_f16_16_clamped(const float* __restrict__ x_ptr, uint4& xv0, uint4& xv1) {
    const float4* xp = reinterpret_cast<const float4*>(x_ptr);
    const float4 f0 = xp[0], f1 = xp[1], f2 = xp[2], f3 = xp[3];
    auto cl = [](float v) -> float { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
    const __half2 h0 = __floats2half2_rn(cl(f0.x), cl(f0.y));
    const __half2 h1 = __floats2half2_rn(cl(f0.z), cl(f0.w));
    const __half2 h2 = __floats2half2_rn(cl(f1.x), cl(f1.y));
    const __half2 h3 = __floats2half2_rn(cl(f1.z), cl(f1.w));
    const __half2 h4 = __floats2half2_rn(cl(f2.x), cl(f2.y));
    const __half2 h5 = __floats2half2_rn(cl(f2.z), cl(f2.w));
    const __half2 h6 = __floats2half2_rn(cl(f3.x), cl(f3.y));
    const __half2 h7 = __floats2half2_rn(cl(f3.z), cl(f3.w));
    xv0 = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                     *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    xv1 = make_uint4(*reinterpret_cast<const uint32_t*>(&h4), *reinterpret_cast<const uint32_t*>(&h5),
                     *reinterpret_cast<const uint32_t*>(&h6), *reinterpret_cast<const uint32_t*>(&h7));
}

// Split-K 4-warp FP16 Tensor Core batched FP8 GEMM for small-row matrices (ZERO smem for x, ZERO barrier in K-loop!).
__global__ void __launch_bounds__(128)
gemv_fp8_tc_batch8_small_kernel(const uint8_t* __restrict__ w_data,
                                const float* __restrict__ row_scales,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_safe = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_safe = r1_ok ? r1 : (rows - 1u);

    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_safe) * cols;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_safe) * cols;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = row_scales[r0];
            if (col0 < batch) {
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            }
            if (col1 < batch) {
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            }
        }
        if (r1_ok) {
            const float sc1 = row_scales[r1];
            if (col0 < batch) {
                y[static_cast<size_t>(col0) * rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            }
            if (col1 < batch) {
                y[static_cast<size_t>(col1) * rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
            }
        }
    }
}

// Batched weight-reuse FP8 GEMV: reads W_fp8 ONCE across all B vectors (1 <= B <= 8)!
// 1 warp per output row, 4 warps/block. Ideal for lm_head (B=7/8) & dense B<=8 verify/draft!
template <int B>
__global__ void gemv_fp8_batch_warp_kernel(const uint8_t* __restrict__ w_data,
                                           const float* __restrict__ row_scales,
                                           const float* __restrict__ x,
                                           float* __restrict__ y,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nvec = cols >> 4;  // cols / 16
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const float2 w00 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
        const float2 w01 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
        const float2 w10 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
        const float2 w11 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
        const float2 w20 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
        const float2 w21 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
        const float2 w30 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
        const float2 w31 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));

        const uint32_t xoff = v * 4u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 a0 = xb[0];
            const float4 a1 = xb[1];
            const float4 a2 = xb[2];
            const float4 a3 = xb[3];
            float s = acc[b];
            s = fmaf(w00.x, a0.x, s);
            s = fmaf(w00.y, a0.y, s);
            s = fmaf(w01.x, a0.z, s);
            s = fmaf(w01.y, a0.w, s);
            s = fmaf(w10.x, a1.x, s);
            s = fmaf(w10.y, a1.y, s);
            s = fmaf(w11.x, a1.z, s);
            s = fmaf(w11.y, a1.w, s);
            s = fmaf(w20.x, a2.x, s);
            s = fmaf(w20.y, a2.y, s);
            s = fmaf(w21.x, a2.z, s);
            s = fmaf(w21.y, a2.w, s);
            s = fmaf(w30.x, a3.x, s);
            s = fmaf(w30.y, a3.y, s);
            s = fmaf(w31.x, a3.z, s);
            s = fmaf(w31.y, a3.w, s);
            acc[b] = s;
        }
    }

    const float sc = row_scales[row];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0) {
            y[static_cast<size_t>(b) * rows + row] = sum * sc;
        }
    }
}

// Multi-warp-per-row batched FP8 GEMV for small-row / wide-col matrices (e.g., [256, 8192], [512, 2048]).
template <int B>
__global__ void gemv_fp8_batch_block_kernel(const uint8_t* __restrict__ w_data,
                                            const float* __restrict__ row_scales,
                                            const float* __restrict__ x,
                                            float* __restrict__ y,
                                            uint32_t rows,
                                            uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 4;
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 w00 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
        const float2 w01 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
        const float2 w10 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
        const float2 w11 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
        const float2 w20 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
        const float2 w21 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
        const float2 w30 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
        const float2 w31 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));

        const uint32_t xoff = v * 4u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 a0 = xb[0];
            const float4 a1 = xb[1];
            const float4 a2 = xb[2];
            const float4 a3 = xb[3];
            float s = acc[b];
            s = fmaf(w00.x, a0.x, s);
            s = fmaf(w00.y, a0.y, s);
            s = fmaf(w01.x, a0.z, s);
            s = fmaf(w01.y, a0.w, s);
            s = fmaf(w10.x, a1.x, s);
            s = fmaf(w10.y, a1.y, s);
            s = fmaf(w11.x, a1.z, s);
            s = fmaf(w11.y, a1.w, s);
            s = fmaf(w20.x, a2.x, s);
            s = fmaf(w20.y, a2.y, s);
            s = fmaf(w21.x, a2.z, s);
            s = fmaf(w21.y, a2.w, s);
            s = fmaf(w30.x, a3.x, s);
            s = fmaf(w30.y, a3.y, s);
            s = fmaf(w31.x, a3.z, s);
            s = fmaf(w31.y, a3.w, s);
            acc[b] = s;
        }
    }

    __shared__ float smem[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_sum(acc[b]);
        if ((tid & 31u) == 0) smem[b][tid >> 5] = s;
    }
    __syncthreads();
    if (tid < 32u) {
        const float sc = row_scales[row];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float total = (tid < 4u) ? smem[b][tid] : 0.0f;
            total = warp_sum(total);
            if (tid == 0) y[static_cast<size_t>(b) * rows + row] = total * sc;
        }
    }
}

// Batched weight-reuse BF16 GEMV (1 <= B <= 8) for small BF16 matrices (router, gdn_in_a/b, block_inject).
template <int B>
__global__ void gemv_bf16_batch_block_kernel(const uint16_t* __restrict__ w_bf16,
                                             const float* __restrict__ x,
                                             float* __restrict__ y,
                                             uint32_t rows,
                                             uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 3;
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        const uint32_t xoff = v * 2u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 x0 = xb[0];
            const float4 x1 = xb[1];
            float s = acc[b];
            s = fmaf(a0.x, x0.x, s);
            s = fmaf(a0.y, x0.y, s);
            s = fmaf(a1.x, x0.z, s);
            s = fmaf(a1.y, x0.w, s);
            s = fmaf(a2.x, x1.x, s);
            s = fmaf(a2.y, x1.y, s);
            s = fmaf(a3.x, x1.z, s);
            s = fmaf(a3.y, x1.w, s);
            acc[b] = s;
        }
    }

    __shared__ float smem[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_sum(acc[b]);
        if ((tid & 31u) == 0) smem[b][tid >> 5] = s;
    }
    __syncthreads();
    if (tid < 32u) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float total = (tid < 4u) ? smem[b][tid] : 0.0f;
            total = warp_sum(total);
            if (tid == 0) y[static_cast<size_t>(b) * rows + row] = total;
        }
    }
}

// Non-atomic paired BF16 GEMV for dual small-row matrices (e.g. gdn_in_a + gdn_in_b [32, 2048] -> 64 CTAs).
// blockIdx.x in [0, rows) computes w_a -> y_a; blockIdx.x in [rows, 2*rows) computes w_b -> y_b.
template <int B>
__global__ void gemv_bf16_pair_batch_kernel(const uint16_t* __restrict__ w_a,
                                            const uint16_t* __restrict__ w_b,
                                            const float* __restrict__ x,
                                            float* __restrict__ y_a,
                                            float* __restrict__ y_b,
                                            uint32_t rows,
                                            uint32_t cols) {
    const bool is_b = (blockIdx.x >= rows);
    const uint32_t row = is_b ? (blockIdx.x - rows) : blockIdx.x;
    if (row >= rows) return;
    const uint16_t* w_bf16 = is_b ? w_b : w_a;
    float* y = is_b ? y_b : y_a;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 3;
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = tid; v < nvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        const uint32_t xoff = v * 2u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 x0 = xb[0];
            const float4 x1 = xb[1];
            float s = acc[b];
            s = fmaf(a0.x, x0.x, s);
            s = fmaf(a0.y, x0.y, s);
            s = fmaf(a1.x, x0.z, s);
            s = fmaf(a1.y, x0.w, s);
            s = fmaf(a2.x, x1.x, s);
            s = fmaf(a2.y, x1.y, s);
            s = fmaf(a3.x, x1.z, s);
            s = fmaf(a3.y, x1.w, s);
            acc[b] = s;
        }
    }

    __shared__ float smem[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_sum(acc[b]);
        if ((tid & 31u) == 0) smem[b][tid >> 5] = s;
    }
    __syncthreads();
    if (tid < 32u) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float total = (tid < 4u) ? smem[b][tid] : 0.0f;
            total = warp_sum(total);
            if (tid == 0) y[static_cast<size_t>(b) * rows + row] = total;
        }
    }
}

// Split-K Batched weight-reuse BF16 GEMV for tiny-row/wide-col matrices
// (block_inject [4, 8192] -> 64 blocks, gdn_in_a/b [32, 2048] -> 128 blocks, shared_expert_gate [1, 2048] -> 16 blocks!).
template <int B>
__global__ void gemv_bf16_batch_splitk_kernel(const uint16_t* __restrict__ w_bf16,
                                              const float* __restrict__ x,
                                              float* __restrict__ y,
                                              uint32_t rows,
                                              uint32_t cols,
                                              uint32_t split_k) {
    const uint32_t row = blockIdx.x;
    const uint32_t sk = blockIdx.y;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nvec = cols >> 3;  // cols / 8
    const uint32_t chunk = (nvec + split_k - 1u) / split_k;
    const uint32_t v0 = sk * chunk;
    const uint32_t v1 = (v0 + chunk < nvec) ? (v0 + chunk) : nvec;
    const uint32_t x_stride4 = cols >> 2;

    const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols);
    const float4* x_base4 = reinterpret_cast<const float4*>(x);

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (uint32_t v = v0 + tid; v < v1; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 a0 = bf16x2_to_f32x2(wb.x);
        const float2 a1 = bf16x2_to_f32x2(wb.y);
        const float2 a2 = bf16x2_to_f32x2(wb.z);
        const float2 a3 = bf16x2_to_f32x2(wb.w);
        const uint32_t xoff = v * 2u;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4* xb = x_base4 + static_cast<size_t>(b) * x_stride4 + xoff;
            const float4 x0 = xb[0];
            const float4 x1 = xb[1];
            float s = acc[b];
            s = fmaf(a0.x, x0.x, s);
            s = fmaf(a0.y, x0.y, s);
            s = fmaf(a1.x, x0.z, s);
            s = fmaf(a1.y, x0.w, s);
            s = fmaf(a2.x, x1.x, s);
            s = fmaf(a2.y, x1.y, s);
            s = fmaf(a3.x, x1.z, s);
            s = fmaf(a3.y, x1.w, s);
            acc[b] = s;
        }
    }

    __shared__ float smem[B][4];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float s = warp_sum(acc[b]);
        if ((tid & 31u) == 0) smem[b][tid >> 5] = s;
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float total = smem[b][0] + smem[b][1] + smem[b][2] + smem[b][3];
            atomicAdd(&y[static_cast<size_t>(b) * rows + row], total);
        }
    }
}

// =============================================================================
// Fused Split-K Hyper-Connection Read (2 kernels total: 128 blocks saturating 26 SMs!)
// =============================================================================
// Kernel 1: 8-way Split-K FP8 TC GEMM for hc.down [256, 8192] @ xn[B, 8192] -> partial[8, B, 256].
// Grid: (16, 8) = 128 blocks, Block: 128 (4 warps split each 1024-K slice -> 0 barriers in K-loop!).
__global__ void __launch_bounds__(128)
hc_down_splitk_fp8_tc_kernel(const uint8_t* __restrict__ w_data,
                             const float* __restrict__ row_scales,
                             const float* __restrict__ xn,
                             float* __restrict__ partial,
                             uint32_t batch,
                             const uint16_t* __restrict__ block_inject_bf16,
                             float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kSlice = 1024u;  // 8192 / 8

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Fused tail blocks 128..131 compute block_inject [4, 8192] BF16 dot xn [B, 8192] (eliminates 80 launches/round!)
    if (blockIdx.x >= 128u) {
        const uint32_t r = blockIdx.x - 128u;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = (blockIdx.x & 15u) * 16u;
    const uint32_t sk = blockIdx.x >> 4;  // 0..7
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0) * kCols;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1) * kCols;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t k_start = sk * kSlice + warp * 64u;
    const uint32_t k_end = (sk + 1u) * kSlice;
    for (uint32_t k0 = k_start; k0 < k_end; k0 += 256u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(xn + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);

        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        const float sc0 = row_scales[r0];
        const float sc1 = row_scales[r1];
        const size_t sk_base = static_cast<size_t>(sk) * batch * kRows;
        if (col0 < batch) {
            partial[sk_base + static_cast<size_t>(col0) * kRows + r0] =
                (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            partial[sk_base + static_cast<size_t>(col0) * kRows + r1] =
                (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
        }
        if (col1 < batch) {
            partial[sk_base + static_cast<size_t>(col1) * kRows + r0] =
                (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            partial[sk_base + static_cast<size_t>(col1) * kRows + r1] =
                (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// Kernel 2: Fuses Split-K reduce + silu(x/4) + hc.up [8192, 256] + gr_pre_gated_mix -> mixed[B, 2048]!
// Grid: 128 blocks (2048 / 16), Block: 128 threads (warp 0..3 = the 4 HC streams!).
// Eliminates gr_down_silu, gr_pre_gated_mix, and 100% of d_b_hc_gate_ global traffic!
__global__ void __launch_bounds__(128)
hc_up_silu_mix_fp8_tc_kernel(const uint8_t* __restrict__ up_data,
                             const float* __restrict__ up_scales,
                             const float* __restrict__ partial,
                             const float* __restrict__ xn,
                             float* __restrict__ mixed,
                             uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c!
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    // 1. Reduce 8 Split-K slices + apply silu(x / 4) -> FP16 in shared memory (4.2 KiB, fits ALL 256 cols!)
    __shared__ uint16_t s_lo[8][264];
    for (uint32_t idx = tid; idx < 8u * kLo; idx += 128u) {
        const uint32_t b = idx >> 8;
        const uint32_t k = idx & 255u;
        if (b < batch) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t sk = 0; sk < 8u; ++sk) {
                sum += partial[(static_cast<size_t>(sk) * batch + b) * kLo + k];
            }
            const float v = sum * 0.25f;
            const float sv = v / (1.0f + expf(-v));
            s_lo[b][k] = f32_to_f16_clamped(sv);
        } else {
            s_lo[b][k] = 0u;
        }
    }
    __syncthreads();

    // 2. Warp `warp` (= stream 0..3) computes its 16 hidden dims [d_tile .. d_tile+15] of hc.up!
    const uint32_t d_tile = blockIdx.x * 16u;
    const uint32_t d0 = d_tile + g;
    const uint32_t d1 = d_tile + g + 8u;
    const uint32_t r0 = warp * kHidden + d0;
    const uint32_t r1 = warp * kHidden + d1;

    const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo;
    const uint8_t* w_r1 = up_data + static_cast<size_t>(r1) * kLo;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t k0 = 0; k0 < kLo; k0 += 64u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][k0 + c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];

        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    // 3. Fused pre_gated_mix: each stream warp computes xn[b, warp, d] * sigmoid(gate) -> sum across 4 streams!
    __shared__ float s_mix[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const float sc0 = up_scales[r0];
    const float sc1 = up_scales[r1];
    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };

    if (col0 < batch) {
        const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
        s_mix[warp][g][col0] = xn[xbase + d0] * sig(d[0] * sc0);
        s_mix[warp][g + 8u][col0] = xn[xbase + d1] * sig(d[2] * sc1);
    }
    if (col1 < batch) {
        const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
        s_mix[warp][g][col1] = xn[xbase + d0] * sig(d[1] * sc0);
        s_mix[warp][g + 8u][col1] = xn[xbase + d1] * sig(d[3] * sc1);
    }
    __syncthreads();

    if (warp == 0) {
        if (col0 < batch) {
            mixed[static_cast<size_t>(col0) * kHidden + d0] =
                0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
            mixed[static_cast<size_t>(col0) * kHidden + d1] =
                0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
        }
        if (col1 < batch) {
            mixed[static_cast<size_t>(col1) * kHidden + d0] =
                0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
            mixed[static_cast<size_t>(col1) * kHidden + d1] =
                0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
        }
    }
}

// Fast FP4x2 -> scaled FP16x2 (uint32_t) for mma.sync.m16n8k16.f16 (native sm_120a / SWAR sm_86 & sm_89).
__device__ __forceinline__ uint32_t fp4x2_scaled_to_f16x2_u32(uint8_t byte, __half2 sc2) {
    const __half2 h2 = __hmul2(__half2(fp4x2_e2m1_to_halfraw2(byte)), sc2);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__global__ void f32_to_f16_vec_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, uint32_t n) {
    const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (idx + 3u < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + idx);
        uint16_t out[4];
        out[0] = f32_to_f16_clamped(v.x);
        out[1] = f32_to_f16_clamped(v.y);
        out[2] = f32_to_f16_clamped(v.z);
        out[3] = f32_to_f16_clamped(v.w);
        *reinterpret_cast<uint2*>(dst + idx) = *reinterpret_cast<const uint2*>(out);
    } else {
        for (uint32_t i = idx; i < n; ++i) dst[i] = f32_to_f16_clamped(src[i]);
    }
}

// Fused Shared Expert Gate + Up + SwiGLU (+ shared_expert_gate BF16 scalar in the tail block)!
// Grid: ((inter_size + 15) / 16) + 1 blocks, Block: 256 threads (8 warps).
// Blocks 0..G-1: warps 0..3 do 4-way Split-K gate, warps 4..7 do 4-way Split-K up, reading pre-converted
// FP16 x directly from L1/L2 with ZERO __syncthreads() inside the K loop! Writes FP16 inter_f16 [B, inter].
// Block G: computes shared_expert_gate [1, hidden] BF16 dot x [B, hidden] -> gate_scalar [B].
__global__ void __launch_bounds__(256)
shared_gate_up_swiglu_gate_fp8_tc_kernel(const uint8_t* __restrict__ gate_w,
                                         const float* __restrict__ gate_sc,
                                         const uint8_t* __restrict__ up_w,
                                         const float* __restrict__ up_sc,
                                         const uint16_t* __restrict__ exp_gate_bf16,
                                         const float* __restrict__ x_f32,
                                         const uint16_t* __restrict__ x_f16,
                                         uint16_t* __restrict__ inter_f16,
                                         float* __restrict__ gate_scalar,
                                         uint32_t batch,
                                         uint32_t inter_size,
                                         uint32_t hidden_size,
                                         uint32_t n_gu_blocks) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x == n_gu_blocks) {
        // Compute shared_expert_gate [1, hidden_size] BF16 dot x_f32 [0..batch-1, hidden_size]
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < hidden_size; k += 256u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_g[8][8];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0) s_g[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 8u; ++w) sum += s_g[tid][w];
            gate_scalar[tid] = sum;
        }
        return;
    }

    const bool is_up = (warp >= 4u);
    const uint32_t sw = warp & 3u;  // 0..3 split-K warp
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint8_t* w_base = is_up ? up_w : gate_w;
    const uint8_t* w_r0 = w_base + static_cast<size_t>(r0_s) * hidden_size;
    const uint8_t* w_r1 = w_base + static_cast<size_t>(r1_s) * hidden_size;
    const uint16_t* x_g = (g < batch) ? (x_f16 + static_cast<size_t>(g) * hidden_size) : nullptr;

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t k0 = sw * 64u; k0 < hidden_size; k0 += 256u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (x_g) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_red[8][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        auto swiglu_f16 = [](float gv, float uv) -> uint16_t {
            return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
        };
        if (r0_ok) {
            const float gsc = gate_sc[r0], usc = up_sc[r0];
            if (col0 < batch) {
                const float gv = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * gsc;
                const float uv = (s_red[4][g][col0] + s_red[5][g][col0] + s_red[6][g][col0] + s_red[7][g][col0]) * usc;
                inter_f16[static_cast<size_t>(col0) * inter_size + r0] = swiglu_f16(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * gsc;
                const float uv = (s_red[4][g][col1] + s_red[5][g][col1] + s_red[6][g][col1] + s_red[7][g][col1]) * usc;
                inter_f16[static_cast<size_t>(col1) * inter_size + r0] = swiglu_f16(gv, uv);
            }
        }
        if (r1_ok) {
            const float gsc = gate_sc[r1], usc = up_sc[r1];
            if (col0 < batch) {
                const float gv = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * gsc;
                const float uv = (s_red[4][g + 8u][col0] + s_red[5][g + 8u][col0] + s_red[6][g + 8u][col0] + s_red[7][g + 8u][col0]) * usc;
                inter_f16[static_cast<size_t>(col0) * inter_size + r1] = swiglu_f16(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * gsc;
                const float uv = (s_red[4][g + 8u][col1] + s_red[5][g + 8u][col1] + s_red[6][g + 8u][col1] + s_red[7][g + 8u][col1]) * usc;
                inter_f16[static_cast<size_t>(col1) * inter_size + r1] = swiglu_f16(gv, uv);
            }
        }
    }
}

// Zero-barrier 4-way Split-K FP8 GEMM reading pre-converted FP16 activations directly from L1/L2!
__global__ void __launch_bounds__(128)
gemv_fp8_f16in_tc_batch8_small_kernel(const uint8_t* __restrict__ w_data,
                                      const float* __restrict__ row_scales,
                                      const uint16_t* __restrict__ x_f16,
                                      float* __restrict__ y,
                                      uint32_t batch,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * cols;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * cols;
    const uint16_t* x_g = (g < batch) ? (x_f16 + static_cast<size_t>(g) * cols) : nullptr;

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
        const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (x_g) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
            fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
            xv1.z, xv1.w);
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = row_scales[r0];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = row_scales[r1];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// Zero-barrier Direct-FP16 Grouped NVFP4 Gate + Up + SwiGLU kernel (reads pre-converted x_f16 from L1/L2,
// writes FP16 inter_f16 directly -> ZERO __syncthreads() in K loop, 275+ GB/s on GDDR7!).
template <bool HasSoftcap>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                    const uint32_t* __restrict__ unique_off,
                                    const uint32_t* __restrict__ unique_cnt,
                                    const uint32_t* __restrict__ pair_tok,
                                    const uint16_t* __restrict__ x_f16,
                                    uint16_t* __restrict__ inter_f16,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t meta_off,
                                    const uint32_t* __restrict__ num_unique_dev = nullptr,
                                    float gate_softcap = 0.0f,
                                    float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (x_f16 + static_cast<size_t>(s_tok[g]) * hidden_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (321 GB/s on GDDR7!).
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                       const uint32_t* __restrict__ unique_off,
                                       const uint32_t* __restrict__ unique_cnt,
                                       const uint32_t* __restrict__ pair_tok,
                                       const float* __restrict__ pair_w,
                                       const uint16_t* __restrict__ inter_f16,
                                       float* __restrict__ out,
                                       uint32_t hidden_size,
                                       uint32_t inter_size,
                                       uint64_t down_data_off,
                                       uint64_t down_scale_off,
                                       uint64_t meta_off,
                                       const uint32_t* __restrict__ num_unique_dev = nullptr) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* x_g = (g < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + g) * inter_size) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
            if (x_g) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_g + k0 + c * 16u);
                xv0 = xp[0];
                xv1 = xp[1];
            }

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }

        const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Runtime arch probe: Pascal (sm_61) needs the scalar grouped kernels below.
inline bool sm61_device() {
    static const bool is_sm61 = [] {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, dev);
        return p.major < 7;
    }();
    return is_sm61;
}

// ---------------------------------------------------------------------------
// sm_61 B2: grouped NVFP4 MoE prefill via __dp4a on int8-unpacked E2M1 weights.
// Every E2M1 magnitude is a half-integer, so int8 code = 2x value in {0,1,2,3,4,6,8,12}
// (two's-complement sign); the 0.5 folds into the scale and both dot sides are signed,
// giving a ZERO-bias dp4a. x is quantized once per layer (per-32 amax) into the reused
// d_m_mixed_f16 borrow; gate_up fuses the per-16 q8 quantization of the SwiGLU inter
// (CTA = exactly one 16-row quantize group) so down reads 640 B/pair instead of 1 KB FP16.
// ---------------------------------------------------------------------------

// 8 packed NVFP4 nibbles (uint32; nibble k = weight k) -> 2 int8 dp4a words in natural
// column order. Dual byte_perm LUT (pos/neg pools) + PRMT sign-mask select; 7 ops / 8 weights.
// __byte_perm treats bit 3 of each selector nibble as sign-extension, hence the 0x7777 masks.
__device__ __forceinline__ void fp4x8_to_i8x2(uint32_t w, int (&out)[2]) {
    const uint32_t mag = w & 0x77777777u;
    const uint32_t sel = (w >> 3) & 0x11111111u;
    const uint32_t pos0 = __byte_perm(0x03020100u, 0x0C080604u, mag & 0xFFFFu);
    const uint32_t neg0 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, mag & 0xFFFFu);
    const uint32_t m0 = __byte_perm(0x0000FF00u, 0u, sel & 0xFFFFu);
    out[0] = static_cast<int>((pos0 & ~m0) | (neg0 & m0));
    const uint32_t pos1 = __byte_perm(0x03020100u, 0x0C080604u, mag >> 16);
    const uint32_t neg1 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, mag >> 16);
    const uint32_t m1 = __byte_perm(0x0000FF00u, 0u, sel >> 16);
    out[1] = static_cast<int>((pos1 & ~m1) | (neg1 & m1));
}

// 16 packed NVFP4 nibbles (uint2 row bytes; byte j = weights 2j/2j+1) -> 4 int8 dp4a words,
// word byte k = weight k = x q8 byte k (natural order — zero permutation needed).
__device__ __forceinline__ void fp4x16_to_i8x4(uint2 u, int (&w4)[4]) {
    int a[2], b[2];
    fp4x8_to_i8x2(u.x, a);
    fp4x8_to_i8x2(u.y, b);
    w4[0] = a[0];
    w4[1] = a[1];
    w4[2] = b[0];
    w4[3] = b[1];
}

// Per-layer x quantization for the B2 path: natural byte order (byte k = col k), per-32 amax scale.
__global__ void quantize_mixed_q8_per32_sm61_kernel(const float* __restrict__ x,
                                                    uint8_t* __restrict__ x_q8,
                                                    float* __restrict__ x_sc,
                                                    uint32_t cols) {
    const uint32_t g = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const uint32_t e = g * 32u + t;
    const float v = x[static_cast<size_t>(b) * cols + e];
    float am = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    const bool nz = (am > 1e-30f);  // 1e-30f floor: subnormal am would turn 0*x into NaN via 127/am=inf
    int q = __float2int_rn(v * (nz ? (127.0f / am) : 0.0f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    x_q8[static_cast<size_t>(b) * cols + e] = static_cast<uint8_t>(q);
    if (t == 0u) x_sc[static_cast<size_t>(b) * (cols >> 5) + g] = nz ? (am / 127.0f) : 1.0f;
}

// sm_61 dp4a batched NVFP4 GEMV (4 warps = 4 rows/CTA) for the DFlash2 draft linears: weight
// nibbles unpacked ONCE per (row, 16-col group) and shared across all B q8 tokens.
template <int B>
__global__ void __launch_bounds__(128)
gemv_nvfp4_sm61_batch_dp4a_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ w_gscales,
                                  const float* __restrict__ w_row_scales,
                                  const uint8_t* __restrict__ x_q8,
                                  const float* __restrict__ x_sc32,
                                  float* __restrict__ y,
                                  uint32_t rows,
                                  uint32_t cols) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;
    const uint32_t ng = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint8_t* w_row = w_data + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* s_row = w_gscales + static_cast<size_t>(row) * ng;
    const float rsc_h = 0.5f * w_row_scales[row];  // 0.5 = the E2M1 code x2 fold

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.f;

    for (uint32_t g = lane; g < ng; g += 32u) {
        const uint2 u = reinterpret_cast<const uint2*>(w_row)[g];
        int w4[4];
        fp4x16_to_i8x4(u, w4);
        const float wsc = rsc_h * ue4m3_to_f32_fast(s_row[g] & 0x7Fu);
        const uint32_t sc_idx = g >> 1;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4 xw = reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(b) * cols)[g];
            const float xsc = x_sc32[static_cast<size_t>(b) * nsc + sc_idx];
            int32_t d = __dp4a(w4[0], static_cast<int>(xw.x), 0);
            d = __dp4a(w4[1], static_cast<int>(xw.y), d);
            d = __dp4a(w4[2], static_cast<int>(xw.z), d);
            d = __dp4a(w4[3], static_cast<int>(xw.w), d);
            acc[b] = fmaf(static_cast<float>(d), wsc * xsc, acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum;
    }
}

// sm_61 dp4a fused NVFP4 Gate+Up+SwiGLU (4 warps = 4 rows/CTA): both weight matrices unpacked once
// per (row, group), B q8 tokens inner, SiLU(gate)*up at the end.
template <int B>
__global__ void __launch_bounds__(128)
gemv_nvfp4_sm61_gate_up_swiglu_dp4a_kernel(const uint8_t* __restrict__ g_data,
                                           const uint8_t* __restrict__ g_gscales,
                                           const float* __restrict__ g_row_scales,
                                           const uint8_t* __restrict__ u_data,
                                           const uint8_t* __restrict__ u_gscales,
                                           const float* __restrict__ u_row_scales,
                                           const uint8_t* __restrict__ x_q8,
                                           const float* __restrict__ x_sc32,
                                           float* __restrict__ out,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;
    const uint32_t ng = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint8_t* g_row = g_data + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* gs_row = g_gscales + static_cast<size_t>(row) * ng;
    const uint8_t* u_row = u_data + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* us_row = u_gscales + static_cast<size_t>(row) * ng;
    const float grsc_h = 0.5f * g_row_scales[row];
    const float ursc_h = 0.5f * u_row_scales[row];

    float g_acc[B];
    float u_acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        g_acc[b] = 0.f;
        u_acc[b] = 0.f;
    }

    for (uint32_t g = lane; g < ng; g += 32u) {
        const uint2 gu = reinterpret_cast<const uint2*>(g_row)[g];
        const uint2 uu = reinterpret_cast<const uint2*>(u_row)[g];
        int gw4[4], uw4[4];
        fp4x16_to_i8x4(gu, gw4);
        fp4x16_to_i8x4(uu, uw4);
        const float gsc = grsc_h * ue4m3_to_f32_fast(gs_row[g] & 0x7Fu);
        const float usc = ursc_h * ue4m3_to_f32_fast(us_row[g] & 0x7Fu);
        const uint32_t sc_idx = g >> 1;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4 xw = reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(b) * cols)[g];
            const float xsc = x_sc32[static_cast<size_t>(b) * nsc + sc_idx];
            int32_t dg = __dp4a(gw4[0], static_cast<int>(xw.x), 0);
            dg = __dp4a(gw4[1], static_cast<int>(xw.y), dg);
            dg = __dp4a(gw4[2], static_cast<int>(xw.z), dg);
            dg = __dp4a(gw4[3], static_cast<int>(xw.w), dg);
            g_acc[b] = fmaf(static_cast<float>(dg), gsc * xsc, g_acc[b]);
            int32_t du = __dp4a(uw4[0], static_cast<int>(xw.x), 0);
            du = __dp4a(uw4[1], static_cast<int>(xw.y), du);
            du = __dp4a(uw4[2], static_cast<int>(xw.z), du);
            du = __dp4a(uw4[3], static_cast<int>(xw.w), du);
            u_acc[b] = fmaf(static_cast<float>(du), usc * xsc, u_acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float gv = warp_sum(g_acc[b]);
        const float uv = warp_sum(u_acc[b]);
        if (lane == 0u) {
            out[static_cast<size_t>(b) * rows + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

// sm_61 B2 grouped Gate+Up+SwiGLU: 16 inter rows/CTA (= one per-16 quantize group), 8 warps x 2 rows,
// TC_MAX-token sub-batches (weight unpack shared across TC_MAX tokens), x q8 staged per 512-col
// tile into smem, fused per-16 q8 quantization of the SwiGLU output for the down kernel.
// TC_MAX=16 for prefill waves, TC_MAX=8 for decode (halves acc registers -> higher occupancy).
template <bool HasSoftcap, uint32_t TC_MAX>
__global__ void __launch_bounds__(256, 2)
nvfp4_grouped_gate_up_q8_dp4a_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                          const uint32_t* __restrict__ unique_off,
                                          const uint32_t* __restrict__ unique_cnt,
                                          const uint32_t* __restrict__ pair_tok,
                                          const uint8_t* __restrict__ x_q8,
                                          const float* __restrict__ x_sc,
                                          uint8_t* __restrict__ inter_q8,
                                          float* __restrict__ inter_sc,
                                          uint32_t hidden_size,
                                          uint32_t inter_size,
                                          uint64_t gate_data_off,
                                          uint64_t gate_scale_off,
                                          uint64_t up_data_off,
                                          uint64_t up_scale_off,
                                          uint64_t meta_off,
                                          const uint32_t* __restrict__ num_unique_dev,
                                          float gate_softcap = 0.0f,
                                          float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * 16u + warp * 2u;
    const uint32_t row1 = row0 + 1u;
    const bool ok = (row1 < inter_size);  // inter_size % 16 == 0

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float g_sc2h = 0.5f * meta->gate_weight_scale2;  // 0.5 = the E2M1 code x2 fold
    const float u_sc2h = 0.5f * meta->up_weight_scale2;
    const uint8_t* g0_row = ok ? (slot + gate_data_off + static_cast<size_t>(row0) * row_bytes) : nullptr;
    const uint8_t* g1_row = ok ? (slot + gate_data_off + static_cast<size_t>(row1) * row_bytes) : nullptr;
    const uint8_t* u0_row = ok ? (slot + up_data_off + static_cast<size_t>(row0) * row_bytes) : nullptr;
    const uint8_t* u1_row = ok ? (slot + up_data_off + static_cast<size_t>(row1) * row_bytes) : nullptr;
    const uint8_t* gs0_row = ok ? (slot + gate_scale_off + static_cast<size_t>(row0) * num_groups) : nullptr;
    const uint8_t* gs1_row = ok ? (slot + gate_scale_off + static_cast<size_t>(row1) * num_groups) : nullptr;
    const uint8_t* us0_row = ok ? (slot + up_scale_off + static_cast<size_t>(row0) * num_groups) : nullptr;
    const uint8_t* us1_row = ok ? (slot + up_scale_off + static_cast<size_t>(row1) * num_groups) : nullptr;

    __shared__ uint32_t s_tok[TC_MAX];
    alignas(16) __shared__ uint8_t s_xq8[TC_MAX][512];
    __shared__ float s_xsc[TC_MAX][16];
    __shared__ float s_sw[TC_MAX][16];

    for (uint32_t t0 = 0; t0 < cnt; t0 += TC_MAX) {
        const uint32_t tc = (cnt - t0 < TC_MAX) ? (cnt - t0) : TC_MAX;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float g_acc[2][TC_MAX];
        float u_acc[2][TC_MAX];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int t = 0; t < static_cast<int>(TC_MAX); ++t) {
                g_acc[r][t] = 0.f;
                u_acc[r][t] = 0.f;
            }
        }

        for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
            const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
            const uint32_t total_v4 = tc * g_tile;
            for (uint32_t idx = tid; idx < total_v4; idx += 256u) {
                const uint32_t t = idx / g_tile;
                const uint32_t q4 = idx - t * g_tile;
                reinterpret_cast<uint4*>(s_xq8[t])[q4] =
                    reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(s_tok[t]) * hidden_size + g0 * 16u)[q4];
            }
            const uint32_t total_sc = tc * (g_tile >> 1);
            for (uint32_t idx = tid; idx < total_sc; idx += 256u) {
                const uint32_t t = idx / (g_tile >> 1);
                const uint32_t gs = idx - t * (g_tile >> 1);
                s_xsc[t][gs] = x_sc[static_cast<size_t>(s_tok[t]) * (hidden_size >> 5) + (g0 >> 1) + gs];
            }
            __syncthreads();

            if (ok && lane < g_tile) {
                const uint32_t kg = g0 + lane;
                int wg0[4], wg1[4], wu0[4], wu1[4];
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(g0_row)[kg], wg0);
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(g1_row)[kg], wg1);
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(u0_row)[kg], wu0);
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(u1_row)[kg], wu1);
                const float gsc0 = ue4m3_to_f32_fast(gs0_row[kg] & 0x7Fu) * g_sc2h;
                const float gsc1 = ue4m3_to_f32_fast(gs1_row[kg] & 0x7Fu) * g_sc2h;
                const float usc0 = ue4m3_to_f32_fast(us0_row[kg] & 0x7Fu) * u_sc2h;
                const float usc1 = ue4m3_to_f32_fast(us1_row[kg] & 0x7Fu) * u_sc2h;
                for (uint32_t t = 0; t < tc; ++t) {
                    const uint4 xw = reinterpret_cast<const uint4*>(s_xq8[t])[lane];
                    const float xsc = s_xsc[t][lane >> 1];
                    int32_t dg0 = __dp4a(wg0[0], static_cast<int>(xw.x), 0);
                    dg0 = __dp4a(wg0[1], static_cast<int>(xw.y), dg0);
                    dg0 = __dp4a(wg0[2], static_cast<int>(xw.z), dg0);
                    dg0 = __dp4a(wg0[3], static_cast<int>(xw.w), dg0);
                    int32_t du0 = __dp4a(wu0[0], static_cast<int>(xw.x), 0);
                    du0 = __dp4a(wu0[1], static_cast<int>(xw.y), du0);
                    du0 = __dp4a(wu0[2], static_cast<int>(xw.z), du0);
                    du0 = __dp4a(wu0[3], static_cast<int>(xw.w), du0);
                    int32_t dg1 = __dp4a(wg1[0], static_cast<int>(xw.x), 0);
                    dg1 = __dp4a(wg1[1], static_cast<int>(xw.y), dg1);
                    dg1 = __dp4a(wg1[2], static_cast<int>(xw.z), dg1);
                    dg1 = __dp4a(wg1[3], static_cast<int>(xw.w), dg1);
                    int32_t du1 = __dp4a(wu1[0], static_cast<int>(xw.x), 0);
                    du1 = __dp4a(wu1[1], static_cast<int>(xw.y), du1);
                    du1 = __dp4a(wu1[2], static_cast<int>(xw.z), du1);
                    du1 = __dp4a(wu1[3], static_cast<int>(xw.w), du1);
                    g_acc[0][t] = fmaf(static_cast<float>(dg0), gsc0 * xsc, g_acc[0][t]);
                    u_acc[0][t] = fmaf(static_cast<float>(du0), usc0 * xsc, u_acc[0][t]);
                    g_acc[1][t] = fmaf(static_cast<float>(dg1), gsc1 * xsc, g_acc[1][t]);
                    u_acc[1][t] = fmaf(static_cast<float>(du1), usc1 * xsc, u_acc[1][t]);
                }
            }
            if (g0 + 32u < num_groups) __syncthreads();
        }

        if (ok) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                for (uint32_t t = 0; t < tc; ++t) {
                    const float gv = warp_sum(g_acc[r][t]);
                    const float uv = warp_sum(u_acc[r][t]);
                    if (lane == 0u) {
                        const float val = HasSoftcap
                            ? gated_swiglu_act(gv, uv, gate_softcap, up_softcap)
                            : (gv / (1.0f + expf(-gv))) * uv;
                        s_sw[t][warp * 2u + r] = val;
                    }
                }
            }
        }
        __syncthreads();

        // Fused per-16 q8 quantize of THIS CTA's 16 rows (blockIdx.x = inter group) for all tc tokens.
        for (uint32_t t = warp; t < tc; t += 8u) {
            float am = 0.f;
            if (lane < 16u) am = fabsf(s_sw[t][lane]);
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2, 16));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1, 16));
            const bool nz = (am > 1e-30f);  // 1e-30f floor: subnormal am would turn 0*x into NaN via 127/am=inf
            const float inv = nz ? (127.0f / am) : 0.0f;
            if (lane < 16u) {
                int q = __float2int_rn(s_sw[t][lane] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                inter_q8[static_cast<size_t>(off + t0 + t) * inter_size + blockIdx.x * 16u + lane] =
                    static_cast<uint8_t>(q);
            }
            if (lane == 0u) {
                inter_sc[static_cast<size_t>(off + t0 + t) * (inter_size >> 4) + blockIdx.x] =
                    nz ? (am / 127.0f) : 1.0f;
            }
        }
        if (t0 + TC_MAX < cnt) __syncthreads();
    }
}

// sm_61 B2 grouped Down + weighted atomic accumulate: 16 hidden rows/CTA, inter q8 staged per tile,
// 4 __dp4a per (row, token, 16-col group) instead of 16 FP32 fmaf + FP4 unpack. TC_MAX=8 decode/16 prefill.
template <uint32_t TC_MAX>
__global__ void __launch_bounds__(256, 2)
nvfp4_grouped_down_q8_dp4a_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const float* __restrict__ pair_w,
                                        const uint8_t* __restrict__ inter_q8,
                                        const float* __restrict__ inter_sc,
                                        float* __restrict__ out,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t down_data_off,
                                        uint64_t down_scale_off,
                                        uint64_t meta_off,
                                        const uint32_t* __restrict__ num_unique_dev) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = blockIdx.x * 16u + warp * 2u;
    const uint32_t row1 = row0 + 1u;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint8_t* w0_row = slot + down_data_off + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* s0_row = slot + down_scale_off + static_cast<size_t>(row0) * num_groups;
    const uint8_t* w1_row = slot + down_data_off + static_cast<size_t>(row1) * row_bytes;
    const uint8_t* s1_row = slot + down_scale_off + static_cast<size_t>(row1) * num_groups;

    __shared__ uint32_t s_tok[TC_MAX];
    __shared__ float s_w[TC_MAX];
    alignas(16) __shared__ uint8_t s_iq8[TC_MAX][512];
    __shared__ float s_isc[TC_MAX][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += TC_MAX) {
        const uint32_t tc = (cnt - t0 < TC_MAX) ? (cnt - t0) : TC_MAX;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        float acc0[TC_MAX];
        float acc1[TC_MAX];
#pragma unroll
        for (int t = 0; t < static_cast<int>(TC_MAX); ++t) {
            acc0[t] = 0.f;
            acc1[t] = 0.f;
        }

        for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
            const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
            const uint32_t total_v4 = tc * g_tile;
            for (uint32_t idx = tid; idx < total_v4; idx += 256u) {
                const uint32_t t = idx / g_tile;
                const uint32_t q4 = idx - t * g_tile;
                reinterpret_cast<uint4*>(s_iq8[t])[q4] =
                    reinterpret_cast<const uint4*>(inter_q8 + static_cast<size_t>(off + t0 + t) * inter_size + g0 * 16u)[q4];
            }
            const uint32_t total_sc = tc * g_tile;
            for (uint32_t idx = tid; idx < total_sc; idx += 256u) {
                const uint32_t t = idx / g_tile;
                const uint32_t gs = idx - t * g_tile;
                s_isc[t][gs] = inter_sc[static_cast<size_t>(off + t0 + t) * num_groups + g0 + gs];
            }
            __syncthreads();

            if (lane < g_tile) {
                const uint32_t kg = g0 + lane;
                int wd0[4], wd1[4];
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(w0_row)[kg], wd0);
                fp4x16_to_i8x4(reinterpret_cast<const uint2*>(w1_row)[kg], wd1);
                const float dsc0 = ue4m3_to_f32_fast(s0_row[kg] & 0x7Fu) * 0.5f;
                const float dsc1 = ue4m3_to_f32_fast(s1_row[kg] & 0x7Fu) * 0.5f;
                for (uint32_t t = 0; t < tc; ++t) {
                    const uint4 xw = reinterpret_cast<const uint4*>(s_iq8[t])[lane];
                    const float isc = s_isc[t][lane];
                int32_t d0 = __dp4a(wd0[0], static_cast<int>(xw.x), 0);
                d0 = __dp4a(wd0[1], static_cast<int>(xw.y), d0);
                d0 = __dp4a(wd0[2], static_cast<int>(xw.z), d0);
                d0 = __dp4a(wd0[3], static_cast<int>(xw.w), d0);
                int32_t d1 = __dp4a(wd1[0], static_cast<int>(xw.x), 0);
                d1 = __dp4a(wd1[1], static_cast<int>(xw.y), d1);
                d1 = __dp4a(wd1[2], static_cast<int>(xw.z), d1);
                d1 = __dp4a(wd1[3], static_cast<int>(xw.w), d1);
                acc0[t] = fmaf(static_cast<float>(d0), dsc0 * isc, acc0[t]);
                acc1[t] = fmaf(static_cast<float>(d1), dsc1 * isc, acc1[t]);
                }
            }
            if (g0 + 32u < num_groups) __syncthreads();
        }

        for (uint32_t t = 0; t < tc; ++t) {
            const float red0 = warp_sum(acc0[t]) * s_w[t];
            const float red1 = warp_sum(acc1[t]) * s_w[t];
            if (lane == 0u) {
                atomicAdd(&out[static_cast<size_t>(s_tok[t]) * hidden_size + row0], red0);
                atomicAdd(&out[static_cast<size_t>(s_tok[t]) * hidden_size + row1], red1);
            }
        }
        if (t0 + TC_MAX < cnt) __syncthreads();
    }
}

// sm_61 conflict-free shared-memory FP32-staged grouped NVFP4 Gate + Up + SwiGLU kernel:
// Stages tc <= 8 FP16 input vectors into bank-conflict-free float s_x[8][16][32] ONCE per 8-row CTA,
// computing both gate and up in registers per warp (zero s_up_out, zero per-row barriers, zero mma).
template <bool HasSoftcap>
__global__ void __launch_bounds__(256, 4)
nvfp4_grouped_gate_up_f16_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                      const uint32_t* __restrict__ unique_off,
                                      const uint32_t* __restrict__ unique_cnt,
                                      const uint32_t* __restrict__ pair_tok,
                                      const uint16_t* __restrict__ x_f16,
                                      uint16_t* __restrict__ inter_f16,
                                      uint32_t hidden_size,
                                      uint32_t inter_size,
                                      uint64_t gate_data_off,
                                      uint64_t gate_scale_off,
                                      uint64_t up_data_off,
                                      uint64_t up_scale_off,
                                      uint64_t meta_off,
                                      const uint32_t* __restrict__ num_unique_dev,
                                      float gate_softcap,
                                      float up_softcap) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < inter_size);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;
    const uint8_t* g_w_row = ok ? (slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes) : nullptr;
    const uint8_t* g_s_row = ok ? (slot + gate_scale_off + static_cast<size_t>(row) * num_groups) : nullptr;
    const uint8_t* u_w_row = ok ? (slot + up_data_off + static_cast<size_t>(row) * row_data_bytes) : nullptr;
    const uint8_t* u_s_row = ok ? (slot + up_scale_off + static_cast<size_t>(row) * num_groups) : nullptr;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_x[8][16][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float g_acc[8];
        float u_acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            g_acc[t] = 0.0f;
            u_acc[t] = 0.0f;
        }

        for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
            const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
            const uint32_t half_per_tok = g_tile << 1;
            const uint32_t n_hgrp = tc * half_per_tok;
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t t = idx >> 6;
                    const uint32_t rem = idx & 63u;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(s_tok[t]) * hidden_size + (g0 + g_loc) * 16u + h_off);
                    s_x[t][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[t][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[t][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[t][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[t][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[t][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[t][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[t][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            } else {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t t = idx / half_per_tok;
                    const uint32_t rem = idx - t * half_per_tok;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(s_tok[t]) * hidden_size + (g0 + g_loc) * 16u + h_off);
                    s_x[t][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[t][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[t][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[t][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[t][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[t][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[t][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[t][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            }
            __syncthreads();

            if (ok && lane < g_tile) {
                const uint32_t kg = g0 + lane;
                {
                    const uint2 u = reinterpret_cast<const uint2*>(g_w_row)[kg];
                    const float gsc = fp8_e4m3_to_f32(g_s_row[kg]);
                    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                    const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                          p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
                    for (uint32_t t = 0; t < tc; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[t][j][lane], dot);
                        g_acc[t] = fmaf(gsc, dot, g_acc[t]);
                    }
                }
                {
                    const uint2 u = reinterpret_cast<const uint2*>(u_w_row)[kg];
                    const float usc = fp8_e4m3_to_f32(u_s_row[kg]);
                    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                    const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                          p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
                    for (uint32_t t = 0; t < tc; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[t][j][lane], dot);
                        u_acc[t] = fmaf(usc, dot, u_acc[t]);
                    }
                }
            }
            if (g0 + 32u < num_groups) __syncthreads();
        }

        if (ok) {
            for (uint32_t t = 0; t < tc; ++t) {
                const float gv = warp_sum(g_acc[t]) * g_sc2;
                const float uv = warp_sum(u_acc[t]) * u_sc2;
                if (lane == 0u) {
                    const uint16_t r = HasSoftcap
                        ? f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap))
                        : f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                    inter_f16[static_cast<size_t>(off + t0 + t) * inter_size + row] = r;
                }
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// sm_61 conflict-free shared-memory FP32-staged grouped NVFP4 Down + Atomic Accumulate:
// 256 threads (8 warps) x 2 rows/warp = 16 rows/CTA; stages inter_f16 ONCE into s_x[8][16][32]!
__global__ void __launch_bounds__(256, 4)
nvfp4_grouped_down_accum_f16_sm61_kernel(const uint8_t* const* __restrict__ unique_slots,
                                         const uint32_t* __restrict__ unique_off,
                                         const uint32_t* __restrict__ unique_cnt,
                                         const uint32_t* __restrict__ pair_tok,
                                         const float* __restrict__ pair_w,
                                         const uint16_t* __restrict__ inter_f16,
                                         float* __restrict__ out,
                                         uint32_t hidden_size,
                                         uint32_t inter_size,
                                         uint64_t down_data_off,
                                         uint64_t down_scale_off,
                                         uint64_t meta_off,
                                         const uint32_t* __restrict__ num_unique_dev) {
    const uint32_t u_idx = blockIdx.y;
    if (num_unique_dev && u_idx >= *num_unique_dev) return;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = (blockIdx.x * 8u + warp) * 2u;
    const uint32_t row1 = row0 + 1u;
    const bool ok0 = (row0 < hidden_size);
    const bool ok1 = (row1 < hidden_size);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint8_t* w0_row = ok0 ? (slot + down_data_off + static_cast<size_t>(row0) * row_data_bytes) : nullptr;
    const uint8_t* s0_row = ok0 ? (slot + down_scale_off + static_cast<size_t>(row0) * num_groups) : nullptr;
    const uint8_t* w1_row = ok1 ? (slot + down_data_off + static_cast<size_t>(row1) * row_data_bytes) : nullptr;
    const uint8_t* s1_row = ok1 ? (slot + down_scale_off + static_cast<size_t>(row1) * num_groups) : nullptr;

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];
    __shared__ float s_x[8][16][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        float acc0[8];
        float acc1[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc0[t] = 0.0f;
            acc1[t] = 0.0f;
        }

        for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
            const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
            const uint32_t half_per_tok = g_tile << 1;
            const uint32_t n_hgrp = tc * half_per_tok;
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t t = idx >> 6;
                    const uint32_t rem = idx & 63u;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        inter_f16 + static_cast<size_t>(off + t0 + t) * inter_size + (g0 + g_loc) * 16u + h_off);
                    s_x[t][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[t][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[t][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[t][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[t][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[t][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[t][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[t][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            } else {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t t = idx / half_per_tok;
                    const uint32_t rem = idx - t * half_per_tok;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        inter_f16 + static_cast<size_t>(off + t0 + t) * inter_size + (g0 + g_loc) * 16u + h_off);
                    s_x[t][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[t][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[t][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[t][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[t][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[t][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[t][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[t][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            }
            __syncthreads();

            if (lane < g_tile) {
                const uint32_t kg = g0 + lane;
                if (ok0) {
                    const uint2 u = reinterpret_cast<const uint2*>(w0_row)[kg];
                    const float gsc = ue4m3_to_f32_fast(s0_row[kg] & 0x7Fu);
                    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                    const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                          p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
                    for (uint32_t t = 0; t < tc; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[t][j][lane], dot);
                        acc0[t] = fmaf(gsc, dot, acc0[t]);
                    }
                }
                if (ok1) {
                    const uint2 u = reinterpret_cast<const uint2*>(w1_row)[kg];
                    const float gsc = ue4m3_to_f32_fast(s1_row[kg] & 0x7Fu);
                    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                    const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                          p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
                    for (uint32_t t = 0; t < tc; ++t) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[t][j][lane], dot);
                        acc1[t] = fmaf(gsc, dot, acc1[t]);
                    }
                }
            }
            if (g0 + 32u < num_groups) __syncthreads();
        }

        if (ok0) {
            for (uint32_t t = 0; t < tc; ++t) {
                const float red = warp_sum(acc0[t]) * s_w[t];
                if (lane == 0u) atomicAdd(&out[static_cast<size_t>(s_tok[t]) * hidden_size + row0], red);
            }
        }
        if (ok1) {
            for (uint32_t t = 0; t < tc; ++t) {
                const float red = warp_sum(acc1[t]) * s_w[t];
                if (lane == 0u) atomicAdd(&out[static_cast<size_t>(s_tok[t]) * hidden_size + row1], red);
            }
        }
        if (t0 + 8u < cnt) __syncthreads();
    }
}

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Gate + Up + SwiGLU kernel:
// Reuses every NVFP4 weight load + FP4->FP16 unpack across 4 x 8 = 32 tokens (4x less GDDR7 traffic & unpack!)
template <bool HasSoftcap>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                        const uint32_t* __restrict__ unique_off,
                                        const uint32_t* __restrict__ unique_cnt,
                                        const uint32_t* __restrict__ pair_tok,
                                        const uint16_t* __restrict__ x_f16,
                                        uint16_t* __restrict__ inter_f16,
                                        uint32_t hidden_size,
                                        uint32_t inter_size,
                                        uint64_t gate_data_off,
                                        uint64_t gate_scale_off,
                                        uint64_t up_data_off,
                                        uint64_t up_scale_off,
                                        uint64_t meta_off,
                                        float gate_softcap = 0.0f,
                                        float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_up_out[32][32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (x_f16 + static_cast<size_t>(s_tok[tg]) * hidden_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            // Unpack all 4 K=16 weight fragments ONCE and reuse across all 4 x 8-token slices!
            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

        const uint32_t lr0 = sub_w * 16u + g, lr1 = lr0 + 8u;
        if (is_up) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                s_up_out[lr0][col0] = d[s][0] * sc2;
                s_up_out[lr0][col1] = d[s][1] * sc2;
                s_up_out[lr1][col0] = d[s][2] * sc2;
                s_up_out[lr1][col1] = d[s][3] * sc2;
            }
        }
        __syncthreads();
        if (!is_up) {
            auto sw_f16 = [&](float gv, float uv) -> uint16_t {
                if constexpr (HasSoftcap) {
                    return f32_to_f16_clamped(gated_swiglu_act(gv, uv, gate_softcap, up_softcap));
                } else {
                    return f32_to_f16_clamped((gv / (1.0f + expf(-gv))) * uv);
                }
            };
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
                if (r0_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = sw_f16(d[s][0] * sc2, s_up_out[lr0][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = sw_f16(d[s][1] * sc2, s_up_out[lr0][col1]);
                }
                if (r1_ok) {
                    if (col0 < tc) inter_f16[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = sw_f16(d[s][2] * sc2, s_up_out[lr1][col0]);
                    if (col1 < tc) inter_f16[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = sw_f16(d[s][3] * sc2, s_up_out[lr1][col1]);
                }
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// Prefill N=32 Zero-barrier Direct-FP16 Grouped NVFP4 Down + Atomic Accumulate kernel (4x less weight reads!).
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_f16_tc_n32_kernel(const uint8_t* const* __restrict__ unique_slots,
                                           const uint32_t* __restrict__ unique_off,
                                           const uint32_t* __restrict__ unique_cnt,
                                           const uint32_t* __restrict__ pair_tok,
                                           const float* __restrict__ pair_w,
                                           const uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ out,
                                           uint32_t hidden_size,
                                           uint32_t inter_size,
                                           uint64_t down_data_off,
                                           uint64_t down_scale_off,
                                           uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint32_t s_tok[32];
    __shared__ float s_w[32];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 32u) {
        const uint32_t tc = (cnt - t0 < 32u) ? (cnt - t0) : 32u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        const uint16_t* xg[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t tg = s * 8u + g;
            xg[s] = (tg < tc) ? (inter_f16 + static_cast<size_t>(off + t0 + tg) * inter_size) : nullptr;
        }

        float d[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu))));

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];

            const uint32_t a00 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0);
            const uint32_t a01 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1);
            const uint32_t a02 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0);
            const uint32_t a03 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1);
            const uint32_t a10 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0);
            const uint32_t a11 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1);
            const uint32_t a12 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0);
            const uint32_t a13 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1);
            const uint32_t a20 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0);
            const uint32_t a21 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1);
            const uint32_t a22 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0);
            const uint32_t a23 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1);
            const uint32_t a30 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0);
            const uint32_t a31 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1);
            const uint32_t a32 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0);
            const uint32_t a33 = fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1);

#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (s * 8u >= tc) break;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (xg[s]) {
                    const uint4* xp = reinterpret_cast<const uint4*>(xg[s] + k0 + c * 16u);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }
                mma_m16n8k16_f16(d[s], a00, a01, a02, a03, xv0.x, xv0.y);
                mma_m16n8k16_f16(d[s], a10, a11, a12, a13, xv0.z, xv0.w);
                mma_m16n8k16_f16(d[s], a20, a21, a22, a23, xv1.x, xv1.y);
                mma_m16n8k16_f16(d[s], a30, a31, a32, a33, xv1.z, xv1.w);
            }
        }

#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t col0 = s * 8u + 2u * c, col1 = col0 + 1u;
            if (r0_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[s][0] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[s][1] * s_w[col1]);
            }
            if (r1_ok) {
                if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[s][2] * s_w[col0]);
                if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[s][3] * s_w[col1]);
            }
        }
        if (t0 + 32u < cnt) __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Gate + Up + SwiGLU kernel!
template <bool HasSoftcap>
__global__ void __launch_bounds__(128)
nvfp4_grouped_gate_up_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                const uint32_t* __restrict__ unique_off,
                                const uint32_t* __restrict__ unique_cnt,
                                const uint32_t* __restrict__ pair_tok,
                                const float* __restrict__ x,
                                float* __restrict__ inter,
                                uint32_t hidden_size,
                                uint32_t inter_size,
                                uint64_t gate_data_off,
                                uint64_t gate_scale_off,
                                uint64_t up_data_off,
                                uint64_t up_scale_off,
                                uint64_t meta_off,
                                float gate_softcap = 0.0f,
                                float up_softcap = 0.0f) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t row_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < inter_size);
    const bool r1_ok = (r1 < inter_size);
    const uint32_t r0_s = r0_ok ? r0 : (inter_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (inter_size - 1u);

    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float sc2 = is_up ? meta->up_weight_scale2 : meta->gate_weight_scale2;
    const uint64_t d_off = is_up ? up_data_off : gate_data_off;
    const uint64_t s_off = is_up ? up_scale_off : gate_scale_off;

    const uint8_t* w_r0 = slot + d_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + s_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + d_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + s_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_up_out[32][8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) s_tok[tid] = pair_tok[off + t0 + tid];
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < hidden_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(x[static_cast<size_t>(s_tok[b]) * hidden_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        const uint32_t lr0 = sub_w * 16u + g;
        const uint32_t lr1 = lr0 + 8u;
        if (is_up) {
            s_up_out[lr0][col0] = d[0] * sc2;
            s_up_out[lr0][col1] = d[1] * sc2;
            s_up_out[lr1][col0] = d[2] * sc2;
            s_up_out[lr1][col1] = d[3] * sc2;
        }
        __syncthreads();
        if (!is_up) {
            auto swiglu_val = [&](float gv, float uv) -> float {
                if constexpr (HasSoftcap) {
                    return gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                } else {
                    return (gv / (1.0f + expf(-gv))) * uv;
                }
            };
            if (r0_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r0] = swiglu_val(d[0] * sc2, s_up_out[lr0][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r0] = swiglu_val(d[1] * sc2, s_up_out[lr0][col1]);
            }
            if (r1_ok) {
                if (col0 < tc) inter[static_cast<size_t>(off + t0 + col0) * inter_size + r1] = swiglu_val(d[2] * sc2, s_up_out[lr1][col0]);
                if (col1 < tc) inter[static_cast<size_t>(off + t0 + col1) * inter_size + r1] = swiglu_val(d[3] * sc2, s_up_out[lr1][col1]);
            }
        }
        __syncthreads();
    }
}

// Blackwell FP16 Tensor Core grouped NVFP4 Down + Atomic Accumulate kernel!
__global__ void __launch_bounds__(128)
nvfp4_grouped_down_accum_tc_kernel(const uint8_t* const* __restrict__ unique_slots,
                                   const uint32_t* __restrict__ unique_off,
                                   const uint32_t* __restrict__ unique_cnt,
                                   const uint32_t* __restrict__ pair_tok,
                                   const float* __restrict__ pair_w,
                                   const float* __restrict__ inter,
                                   float* __restrict__ out,
                                   uint32_t hidden_size,
                                   uint32_t inter_size,
                                   uint64_t down_data_off,
                                   uint64_t down_scale_off,
                                   uint64_t meta_off) {
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < hidden_size);
    const bool r1_ok = (r1 < hidden_size);
    const uint32_t r0_s = r0_ok ? r0 : (hidden_size - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (hidden_size - 1u);

    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;
    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;

    const uint8_t* w_r0 = slot + down_data_off + static_cast<size_t>(r0_s) * row_data_bytes;
    const uint8_t* s_r0 = slot + down_scale_off + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* w_r1 = slot + down_data_off + static_cast<size_t>(r1_s) * row_data_bytes;
    const uint8_t* s_r1 = slot + down_scale_off + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint16_t s_x[2][8][72];
    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t stage = 0;
        uint32_t sc0_pack = 0u, sc1_pack = 0u;
        for (uint32_t k0 = 0; k0 < inter_size; k0 += 64u) {
            const uint32_t sub = (k0 >> 6) & 3u;
            if (sub == 0u) {
                const uint32_t gbase = k0 >> 4;
                const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
                sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
                sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
            }
            for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
                const uint32_t b = idx >> 6;
                const uint32_t j = idx & 63u;
                s_x[stage][b][j] = (b < tc) ? f32_to_f16_clamped(inter[static_cast<size_t>(off + t0 + b) * inter_size + k0 + j]) : 0u;
            }
            __syncthreads();

            const uint32_t src_lane = (g << 2) | sub;
            const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
            const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
            const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
            const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

            const uint32_t grp = (k0 >> 4) + c;
            const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
            stage ^= 1u;
        }

        const uint32_t col0 = 2u * c;
        const uint32_t col1 = 2u * c + 1u;
        if (r0_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r0], d[0] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r0], d[1] * s_w[col1]);
        }
        if (r1_ok) {
            if (col0 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col0]) * hidden_size + r1], d[2] * s_w[col0]);
            if (col1 < tc) atomicAdd(&out[static_cast<size_t>(s_tok[col1]) * hidden_size + r1], d[3] * s_w[col1]);
        }
        __syncthreads();
    }
}

// Grouped NVFP4 gate/up + SwiGLU kernel:
// Grid: (ceil(inter_size / 8), num_unique), Block: (32, 8).
// Reads gate+up NVFP4 weights ONCE per tile of up to 4 tokens routed to the same expert!
template <bool HasSoftcap>
__global__ void nvfp4_grouped_gate_up_kernel(const uint8_t* const* __restrict__ unique_slots,
                                             const uint32_t* __restrict__ unique_off,
                                             const uint32_t* __restrict__ unique_cnt,
                                             const uint32_t* __restrict__ pair_tok,
                                             const float* __restrict__ x,
                                             float* __restrict__ inter,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t meta_off,
                                             float gate_softcap = 0.0f,
                                             float up_softcap = 0.0f) {
    extern __shared__ float s_x[];  // 4 * hidden_size floats (32 KB for H=2048)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = hidden_size >> 2;
    const uint32_t num_groups = hidden_size >> 4;
    const uint32_t row_data_bytes = hidden_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float g_sc2 = meta->gate_weight_scale2;
    const float u_sc2 = meta->up_weight_scale2;

    const uint8_t* g_data = slot + gate_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* g_scale = slot + gate_scale_off + static_cast<size_t>(row) * num_groups;
    const uint8_t* u_data = slot + up_data_off + static_cast<size_t>(row) * row_data_bytes;
    const uint8_t* u_scale = slot + up_scale_off + static_cast<size_t>(row) * num_groups;

    const uint4* g_v4 = reinterpret_cast<const uint4*>(g_data);
    const uint4* u_v4 = reinterpret_cast<const uint4*>(u_data);
    const uint16_t* g_s2 = reinterpret_cast<const uint16_t*>(g_scale);
    const uint16_t* u_s2 = reinterpret_cast<const uint16_t*>(u_scale);
    const uint32_t num_pairs = num_groups >> 1;

    float4* s_x4 = reinterpret_cast<float4*>(s_x);
    const float4* x_g4 = reinterpret_cast<const float4*>(x);

    for (uint32_t t0 = 0; t0 < cnt; t0 += 4u) {
        const uint32_t tc = (cnt - t0 < 4u) ? (cnt - t0) : 4u;
        for (uint32_t j = 0; j < tc; ++j) {
            const uint32_t tok = pair_tok[off + t0 + j];
            const float4* src = x_g4 + static_cast<size_t>(tok) * n_f4;
            float4* dst = s_x4 + static_cast<size_t>(j) * n_f4;
            for (uint32_t i = tid; i < n_f4; i += 256u) {
                dst[i] = src[i];
            }
        }
        __syncthreads();

        if (row < inter_size) {
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (uint32_t p = lane; p < num_pairs; p += 32u) {
                const uint4 gv = g_v4[p];
                const uint4 uv = u_v4[p];
                const uint16_t gs = g_s2[p];
                const uint16_t us = u_s2[p];
                const uint2 g0 = make_uint2(gv.x, gv.y);
                const uint2 g1 = make_uint2(gv.z, gv.w);
                const uint2 u0 = make_uint2(uv.x, uv.y);
                const uint2 u1 = make_uint2(uv.z, uv.w);
                const uint8_t gs0 = static_cast<uint8_t>(gs & 0xFFu);
                const uint8_t gs1 = static_cast<uint8_t>(gs >> 8);
                const uint8_t us0 = static_cast<uint8_t>(us & 0xFFu);
                const uint8_t us1 = static_cast<uint8_t>(us >> 8);

                for (uint32_t j = 0; j < tc; ++j) {
                    const float4* xp0 = s_x4 + static_cast<size_t>(j) * n_f4 + p * 8u;
                    const float4* xp1 = xp0 + 4u;
                    g_acc[j] += nvfp4_group16_dot_hw(g0, gs0, xp0);
                    g_acc[j] += nvfp4_group16_dot_hw(g1, gs1, xp1);
                    u_acc[j] += nvfp4_group16_dot_hw(u0, us0, xp0);
                    u_acc[j] += nvfp4_group16_dot_hw(u1, us1, xp1);
                }
            }

            for (uint32_t j = 0; j < tc; ++j) {
                const float gsum = warp_sum(g_acc[j]);
                const float usum = warp_sum(u_acc[j]);
                if (lane == 0) {
                    const float gv = gsum * g_sc2;
                    const float uv = usum * u_sc2;
                    if constexpr (HasSoftcap) {
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] =
                            gated_swiglu_act(gv, uv, gate_softcap, up_softcap);
                    } else {
                        const float silu_g = gv / (1.0f + expf(-gv));
                        inter[static_cast<size_t>(off + t0 + j) * inter_size + row] = silu_g * uv;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Grouped NVFP4 down projection + atomic accumulate into out[tok, row]:
// Grid: (ceil(hidden_size / 8), num_unique), Block: (32, 8).
// Reads down NVFP4 weights ONCE per tile of up to 8 tokens routed to the same expert!
__global__ void nvfp4_grouped_down_accum_kernel(const uint8_t* const* __restrict__ unique_slots,
                                                const uint32_t* __restrict__ unique_off,
                                                const uint32_t* __restrict__ unique_cnt,
                                                const uint32_t* __restrict__ pair_tok,
                                                const float* __restrict__ pair_w,
                                                const float* __restrict__ inter,
                                                float* __restrict__ out,
                                                uint32_t hidden_size,
                                                uint32_t inter_size,
                                                uint64_t down_data_off,
                                                uint64_t down_scale_off,
                                                uint64_t meta_off) {
    extern __shared__ float s_inter[];  // 8 * inter_size floats (16 KB for inter=512)
    const uint32_t u_idx = blockIdx.y;
    const uint32_t off = unique_off[u_idx];
    const uint32_t cnt = unique_cnt[u_idx];
    if (cnt == 0) return;

    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_f4 = inter_size >> 2;
    const uint32_t num_groups = inter_size >> 4;
    const uint32_t row_data_bytes = inter_size >> 1;

    const uint8_t* slot = unique_slots[u_idx];
    const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + meta_off);
    const float d_sc2 = meta->down_weight_scale2;
    const uint2* d_v2 = reinterpret_cast<const uint2*>(slot + down_data_off + static_cast<size_t>(row) * row_data_bytes);
    const uint8_t* d_scale = slot + down_scale_off + static_cast<size_t>(row) * num_groups;

    float4* sh_f4 = reinterpret_cast<float4*>(s_inter);
    const float4* in_f4 = reinterpret_cast<const float4*>(inter);

    __shared__ uint32_t s_tok[8];
    __shared__ float s_w[8];

    for (uint32_t t0 = 0; t0 < cnt; t0 += 8u) {
        const uint32_t tc = (cnt - t0 < 8u) ? (cnt - t0) : 8u;
        if (tid < tc) {
            s_tok[tid] = pair_tok[off + t0 + tid];
            s_w[tid] = pair_w[off + t0 + tid] * d_sc2;
        }
        const uint32_t total_f4 = tc * n_f4;
        const float4* src_base = in_f4 + static_cast<size_t>(off + t0) * n_f4;
        for (uint32_t i = tid; i < total_f4; i += 256u) {
            sh_f4[i] = src_base[i];
        }
        __syncthreads();

        if (row < hidden_size) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t g = lane; g < num_groups; g += 32u) {
                const uint2 dv = d_v2[g];
                const uint8_t ds = d_scale[g];
                for (uint32_t j = 0; j < tc; ++j) {
                    acc[j] += nvfp4_group16_dot_hw(dv, ds, sh_f4 + static_cast<size_t>(j) * n_f4 + g * 4u);
                }
            }
            for (uint32_t j = 0; j < tc; ++j) {
                const float sum = warp_sum(acc[j]);
                if (lane == 0) {
                    atomicAdd(&out[static_cast<size_t>(s_tok[j]) * hidden_size + row], sum * s_w[j]);
                }
            }
        }
        __syncthreads();
    }
}

// sm_61 pure-FP32 HC down (FP8) + fused block_inject (256 + 4 blocks, 128 threads):
// Writes silu(sum * row_scale * 0.25f) directly as FP32 into partial[b * 256 + r].
__global__ void __launch_bounds__(128)
hc_down_fp8_sm61_kernel(const uint8_t* __restrict__ w_data,
                        const float* __restrict__ row_scales,
                        const float* __restrict__ xn,
                        float* __restrict__ partial,
                        uint32_t batch,
                        const uint16_t* __restrict__ block_inject_bf16,
                        float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNvec = kCols >> 4;  // 512

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x >= kRows) {
        const uint32_t r = blockIdx.x - kRows;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0u) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t r = blockIdx.x;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(r) * kCols);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t v = tid; v < kNvec; v += 128u) {
        const uint4 wb = w_vec[v];
        const float2 f0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
        const float2 f1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
        const float2 f2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
        const float2 f3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
        const float2 f4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
        const float2 f5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
        const float2 f6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
        const float2 f7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* x4 = reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols) + v * 4u;
            const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
            float d = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, f1.y * x0.w)));
            d = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, d))));
            d = fmaf(f4.x, x2.x, fmaf(f4.y, x2.y, fmaf(f5.x, x2.z, fmaf(f5.y, x2.w, d))));
            d = fmaf(f6.x, x3.x, fmaf(f6.y, x3.y, fmaf(f7.x, x3.z, fmaf(f7.y, x3.w, d))));
            acc[b] += d;
        }
    }
    __shared__ float s_red[4][8];
    for (uint32_t b = 0; b < batch; ++b) {
        const float ws = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = ws;
    }
    __syncthreads();
    if (tid < batch) {
        const float v = (s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]) * row_scales[r] * 0.25f;
        partial[static_cast<size_t>(tid) * kRows + r] = v / (1.0f + expf(-v));
    }
}

// sm_61 pure-FP32 HC up (FP8) + pre_gated_mix (128 blocks x 16 hidden dims = 2048, 4 warps = 4 HC streams).
// Reads pre-activated FP32 partial[B, 256] once into s_lo[8][256]; half-warp 16-lane coalesced uint4 loads!
__global__ void __launch_bounds__(128)
hc_up_mix_fp8_sm61_kernel(const uint8_t* __restrict__ up_data,
                          const float* __restrict__ up_scales,
                          const float* __restrict__ partial,
                          const float* __restrict__ xn,
                          float* __restrict__ mixed,
                          uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;       // 0..3 = HC stream
    const uint32_t lane = tid & 31u;
    const uint32_t sub_row = lane >> 4;   // 0 or 1
    const uint32_t sub_lane = lane & 15u; // 0..15 -> 16 FP8 weights per thread = 256 cols

    __shared__ float s_lo[8][256];
    const uint32_t total_f4 = (batch * kLo) >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(partial);
    float4* dst4 = reinterpret_cast<float4*>(s_lo);
    for (uint32_t idx = tid; idx < total_f4; idx += 128u) {
        dst4[idx] = src4[idx];
    }
    __syncthreads();

    __shared__ float s_mix[4][16][8];
    const uint32_t d_tile = blockIdx.x * 16u;
    for (uint32_t rr = 0u; rr < 16u; rr += 2u) {
        const uint32_t loc_d = rr + sub_row;
        const uint32_t d = d_tile + loc_d;
        const uint32_t r = warp * kHidden + d;
        const uint4 wb = reinterpret_cast<const uint4*>(up_data + static_cast<size_t>(r) * kLo)[sub_lane];
        const float2 f0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
        const float2 f1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
        const float2 f2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
        const float2 f3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
        const float2 f4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
        const float2 f5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
        const float2 f6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
        const float2 f7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
        const float rsc = up_scales[r];
        const uint32_t k_off = sub_lane * 16u;
        for (uint32_t b = 0; b < batch; ++b) {
            const float4* x4 = reinterpret_cast<const float4*>(&s_lo[b][k_off]);
            const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
            float dot = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x0.z, f1.y * x0.w)));
            dot = fmaf(f2.x, x1.x, fmaf(f2.y, x1.y, fmaf(f3.x, x1.z, fmaf(f3.y, x1.w, dot))));
            dot = fmaf(f4.x, x2.x, fmaf(f4.y, x2.y, fmaf(f5.x, x2.z, fmaf(f5.y, x2.w, dot))));
            dot = fmaf(f6.x, x3.x, fmaf(f6.y, x3.y, fmaf(f7.x, x3.z, fmaf(f7.y, x3.w, dot))));
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off, 16);
            }
            if (sub_lane == 0u) {
                const float gate = dot * rsc;
                const float sig = 1.0f / (1.0f + expf(-gate));
                const size_t xbase = (static_cast<size_t>(b) * kHc + warp) * kHidden;
                s_mix[warp][loc_d][b] = xn[xbase + d] * sig;
            }
        }
    }
    __syncthreads();

    const uint32_t total_out = batch * 16u;
    if (tid < total_out) {
        const uint32_t b = tid >> 4;
        const uint32_t loc_d = tid & 15u;
        mixed[static_cast<size_t>(b) * kHidden + d_tile + loc_d] =
            0.25f * (s_mix[0][loc_d][b] + s_mix[1][loc_d][b] + s_mix[2][loc_d][b] + s_mix[3][loc_d][b]);
    }
}

// sm_61 pure-FP32 fused Shared Expert Gate + Up + SwiGLU (+ BF16 shared_expert_gate tail block).
// Grid: (inter_size + 7) / 8 + 1 blocks, Block: 256 (8 warps = 8 rows/CTA).
// Stages x_f32 into conflict-free s_x[8][16][32] in 512-col K-tiles.
// When inter_f32 != nullptr, writes full FP32 SwiGLU directly (zero FP16 truncation!).
template <int B>
__global__ void __launch_bounds__(256, (B <= 2) ? 4 : ((B <= 4) ? 2 : 1))
shared_gate_up_swiglu_gate_fp8_sm61_kernel(const uint8_t* __restrict__ gate_w,
                                           const float* __restrict__ gate_sc,
                                           const uint8_t* __restrict__ up_w,
                                           const float* __restrict__ up_sc,
                                           const uint16_t* __restrict__ exp_gate_bf16,
                                           const float* __restrict__ x_f32,
                                           uint16_t* __restrict__ inter_f16,
                                           float* __restrict__ inter_f32,
                                           float* __restrict__ gate_scalar,
                                           uint32_t inter_size,
                                           uint32_t hidden_size,
                                           uint32_t n_gu_blocks) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x == n_gu_blocks) {
        float acc[B];
#pragma unroll
        for (int i = 0; i < B; ++i) acc[i] = 0.f;
        for (uint32_t k = tid * 4u; k < hidden_size; k += 256u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(exp_gate_bf16 + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(b) * hidden_size + k);
                acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
            }
        }
        __shared__ float s_g[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float ws = warp_sum(acc[b]);
            if (lane == 0u) s_g[b][warp] = ws;
        }
        __syncthreads();
        if (tid < B) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 8u; ++w) sum += s_g[tid][w];
            gate_scalar[tid] = sum;
        }
        return;
    }

    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < inter_size);
    const uint4* gw_vec = ok ? reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(row) * hidden_size) : nullptr;
    const uint4* uw_vec = ok ? reinterpret_cast<const uint4*>(up_w + static_cast<size_t>(row) * hidden_size) : nullptr;
    const uint32_t num_groups = hidden_size >> 4;

    __shared__ float s_x[8][16][32];
    float g_acc[B];
    float u_acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) {
        g_acc[i] = 0.f;
        u_acc[i] = 0.f;
    }

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        const uint32_t n_f4 = static_cast<uint32_t>(B) * (g_tile << 2);
        if (g_tile == 32u) {
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx >> 7;
                const uint32_t rem = idx & 127u;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b) * hidden_size + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        } else {
            const uint32_t f4_per_tok = g_tile << 2;
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx / f4_per_tok;
                const uint32_t rem = idx - b * f4_per_tok;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b) * hidden_size + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint32_t kg = g0 + lane;
            {
                const uint4 wb = gw_vec[kg];
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
                const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
                const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
                const float2 p4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
                const float2 p5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
                const float2 p6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
                const float2 p7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float d = g_acc[b];
#pragma unroll
                    for (int j = 0; j < 16; ++j) d = fmaf(wv[j], s_x[b][j][lane], d);
                    g_acc[b] = d;
                }
            }
            {
                const uint4 wb = uw_vec[kg];
                const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
                const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
                const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
                const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
                const float2 p4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
                const float2 p5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
                const float2 p6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
                const float2 p7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float d = u_acc[b];
#pragma unroll
                    for (int j = 0; j < 16; ++j) d = fmaf(wv[j], s_x[b][j][lane], d);
                    u_acc[b] = d;
                }
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
        const float gsc = gate_sc[row];
        const float usc = up_sc[row];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float gv = warp_sum(g_acc[b]) * gsc;
            const float uv = warp_sum(u_acc[b]) * usc;
            if (lane == 0u) {
                const float val = (gv / (1.0f + expf(-gv))) * uv;
                if (inter_f32 != nullptr) {
                    inter_f32[static_cast<size_t>(b) * inter_size + row] = val;
                } else {
                    inter_f16[static_cast<size_t>(b) * inter_size + row] = f32_to_f16_clamped(val);
                }
            }
        }
    }
}

// sm_61 pure-FP32 FP8 GEMV reading FP32 or FP16 activations into conflict-free s_x[8][16][32].
// Grid: (rows + 7) / 8, Block: 256 (8 warps = 8 rows/CTA).
template <bool InputIsF32>
__global__ void __launch_bounds__(256, 4)
gemv_fp8_staged_sm61_kernel(const uint8_t* __restrict__ w_data,
                            const float* __restrict__ row_scales,
                            const float* __restrict__ x_f32,
                            const uint16_t* __restrict__ x_f16,
                            float* __restrict__ y,
                            uint32_t batch,
                            uint32_t rows,
                            uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < rows);
    const uint4* w_vec = ok ? reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(row) * cols) : nullptr;
    const uint32_t num_groups = cols >> 4;

    __shared__ float s_x[8][16][32];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        if constexpr (InputIsF32) {
            const uint32_t n_f4 = batch * (g_tile << 2);
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                    const uint32_t b = idx >> 7;
                    const uint32_t rem = idx & 127u;
                    const uint32_t g_loc = rem >> 2;
                    const uint32_t j0 = (rem & 3u) << 2;
                    const float4 xv = *reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                    s_x[b][j0 + 0u][g_loc] = xv.x;
                    s_x[b][j0 + 1u][g_loc] = xv.y;
                    s_x[b][j0 + 2u][g_loc] = xv.z;
                    s_x[b][j0 + 3u][g_loc] = xv.w;
                }
            } else {
                const uint32_t f4_per_tok = g_tile << 2;
                for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                    const uint32_t b = idx / f4_per_tok;
                    const uint32_t rem = idx - b * f4_per_tok;
                    const uint32_t g_loc = rem >> 2;
                    const uint32_t j0 = (rem & 3u) << 2;
                    const float4 xv = *reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                    s_x[b][j0 + 0u][g_loc] = xv.x;
                    s_x[b][j0 + 1u][g_loc] = xv.y;
                    s_x[b][j0 + 2u][g_loc] = xv.z;
                    s_x[b][j0 + 3u][g_loc] = xv.w;
                }
            }
        } else {
            const uint32_t half_per_tok = g_tile << 1;
            const uint32_t n_hgrp = batch * half_per_tok;
            if (g_tile == 32u) {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t b = idx >> 6;
                    const uint32_t rem = idx & 63u;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + h_off);
                    s_x[b][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[b][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[b][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[b][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[b][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[b][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[b][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[b][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            } else {
                for (uint32_t idx = tid; idx < n_hgrp; idx += 256u) {
                    const uint32_t b = idx / half_per_tok;
                    const uint32_t rem = idx - b * half_per_tok;
                    const uint32_t g_loc = rem >> 1;
                    const uint32_t h_off = (rem & 1u) << 3;
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + h_off);
                    s_x[b][h_off + 0u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x & 0xFFFFu)));
                    s_x[b][h_off + 1u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.x >> 16)));
                    s_x[b][h_off + 2u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y & 0xFFFFu)));
                    s_x[b][h_off + 3u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.y >> 16)));
                    s_x[b][h_off + 4u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z & 0xFFFFu)));
                    s_x[b][h_off + 5u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.z >> 16)));
                    s_x[b][h_off + 6u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w & 0xFFFFu)));
                    s_x[b][h_off + 7u][g_loc] = __half2float(__ushort_as_half(static_cast<uint16_t>(raw.w >> 16)));
                }
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint4 wb = w_vec[g0 + lane];
            const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x & 0xFFFFu));
            const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.x >> 16));
            const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y & 0xFFFFu));
            const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.y >> 16));
            const float2 p4 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z & 0xFFFFu));
            const float2 p5 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.z >> 16));
            const float2 p6 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w & 0xFFFFu));
            const float2 p7 = fp8x2_to_f32x2(static_cast<uint16_t>(wb.w >> 16));
            const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                  p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
            for (uint32_t b = 0; b < batch; ++b) {
                float d = acc[b];
#pragma unroll
                for (int j = 0; j < 16; ++j) d = fmaf(wv[j], s_x[b][j][lane], d);
                acc[b] = d;
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
        const float sc = row_scales[row];
        for (uint32_t b = 0; b < batch; ++b) {
            const float sum = warp_sum(acc[b]);
            if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum * sc;
        }
    }
}

}  // namespace

bool gemv_fp8(const Fp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemv_bf16(w.bf16_ref, x_dev, y_dev, w.rows, w.cols, stream, err);
    }
    if ((w.cols & 15u) != 0) {
        err = "gemv_fp8 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.rows <= 512u && w.cols >= 2048u) {
        gemv_fp8_block_kernel<<<w.rows, 128u, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    } else {
        const dim3 block(32u, 4u);
        const dim3 grid((w.rows + 3u) / 4u);
        gemv_fp8_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_fp8 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

template <int B>
static void launch_gemv_fp8_batch(const Fp8Matrix& w, const float* x_dev, float* y_dev, cudaStream_t cs) {
    if (w.rows <= 512u && w.cols >= 2048u) {
        gemv_fp8_batch_block_kernel<B><<<w.rows, 128u, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    } else {
        const dim3 block(32u, 4u);
        const dim3 grid((w.rows + 3u) / 4u);
        gemv_fp8_batch_warp_kernel<B><<<grid, block, 0, cs>>>(w.data, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    }
}

bool gemv_fp8_batch(const Fp8Matrix& w,
                    const float* x_dev,
                    float* y_dev,
                    uint32_t batch,
                    void* stream,
                    std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_fp8(w, x_dev, y_dev, stream, err);
    if ((w.cols & 15u) != 0) {
        err = "gemv_fp8_batch requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool can_tc = !sm61_device() && ((w.cols & 63u) == 0) && (w.rows >= 64u);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_fp8(w, xb, yb, stream, err)) return false;
        } else if (can_tc && b >= 2u) {
            if (w.rows <= 8192u && w.cols >= 256u) {
                const uint32_t grid = (w.rows + 15u) / 16u;
                gemv_fp8_tc_batch8_small_kernel<<<grid, 128u, 0, cs>>>(w.data, w.row_scales, xb, yb, b, w.rows, w.cols);
            } else {
                const uint32_t grid = (w.rows + 63u) / 64u;
                gemv_fp8_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(w.data, w.row_scales, xb, yb, b, w.rows, w.cols);
            }
        } else {
            switch (b) {
                case 2: launch_gemv_fp8_batch<2>(w, xb, yb, cs); break;
                case 3: launch_gemv_fp8_batch<3>(w, xb, yb, cs); break;
                case 4: launch_gemv_fp8_batch<4>(w, xb, yb, cs); break;
                case 5: launch_gemv_fp8_batch<5>(w, xb, yb, cs); break;
                case 6: launch_gemv_fp8_batch<6>(w, xb, yb, cs); break;
                case 7: launch_gemv_fp8_batch<7>(w, xb, yb, cs); break;
                case 8: launch_gemv_fp8_batch<8>(w, xb, yb, cs); break;
                default: break;
            }
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_fp8_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool hc_read_fused_fp8_batch(const Fp8Matrix& down,
                             const Fp8Matrix& up,
                             const float* xn_dev,
                             float* partial_dev,
                             float* mixed_dev,
                             uint32_t batch,
                             void* stream,
                             std::string& err,
                             const uint16_t* block_inject_bf16,
                             float* inject_out_dev) {
    if (batch == 0 || batch > 8u || down.rows != 256u || down.cols != 8192u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_read_fused_fp8_batch: invalid dimensions or batch";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (sm61_device()) {
        const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 260u : 256u;
        hc_down_fp8_sm61_kernel<<<grid_down, 128u, 0, cs>>>(
            down.data, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("hc_down_fp8_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        hc_up_mix_fp8_sm61_kernel<<<128u, 128u, 0, cs>>>(
            up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, batch);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("hc_up_mix_fp8_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 132u : 128u;
    hc_down_splitk_fp8_tc_kernel<<<grid_down, 128u, 0, cs>>>(
        down.data, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_down_splitk launch: ") + cudaGetErrorString(e);
        return false;
    }
    hc_up_silu_mix_fp8_tc_kernel<<<128u, 128u, 0, cs>>>(
        up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, batch);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_bf16(const uint16_t* w_bf16_dev,
               const float* x_dev,
               float* y_dev,
               uint32_t rows,
               uint32_t cols,
               void* stream,
               std::string& err) {
    if ((cols & 7u) != 0) {
        err = "gemv_bf16 requires cols % 8 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (rows <= 64u && cols >= 2048u) {
        gemv_bf16_block_kernel<<<rows, 256u, 0, cs>>>(w_bf16_dev, x_dev, y_dev, rows, cols);
    } else {
        const dim3 block(32u, 4u);
        const dim3 grid((rows + 3u) / 4u);
        gemv_bf16_warp_kernel<<<grid, block, 0, cs>>>(w_bf16_dev, x_dev, y_dev, rows, cols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_bf16 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_bf16_batch(const uint16_t* w_bf16_dev,
                     const float* x_dev,
                     float* y_dev,
                     uint32_t batch,
                     uint32_t rows,
                     uint32_t cols,
                     void* stream,
                     std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_bf16(w_bf16_dev, x_dev, y_dev, rows, cols, stream, err);
    if ((cols & 7u) != 0) {
        err = "gemv_bf16_batch requires cols % 8 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_splitk = (rows <= 32u && cols >= 2048u);
    const uint32_t split_k = (rows <= 4u) ? 16u : 4u;
    if (use_splitk) {
        cudaError_t ze = cudaMemsetAsync(y_dev, 0, static_cast<size_t>(batch) * rows * sizeof(float), cs);
        if (ze != cudaSuccess) {
            err = std::string("gemv_bf16_batch splitk memset: ") + cudaGetErrorString(ze);
            return false;
        }
    }
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        float* yb = y_dev + static_cast<size_t>(off) * rows;
        if (use_splitk) {
            const dim3 grid(rows, split_k);
            switch (b) {
                case 1: gemv_bf16_batch_splitk_kernel<1><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 2: gemv_bf16_batch_splitk_kernel<2><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 3: gemv_bf16_batch_splitk_kernel<3><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 4: gemv_bf16_batch_splitk_kernel<4><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 5: gemv_bf16_batch_splitk_kernel<5><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 6: gemv_bf16_batch_splitk_kernel<6><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 7: gemv_bf16_batch_splitk_kernel<7><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                case 8: gemv_bf16_batch_splitk_kernel<8><<<grid, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols, split_k); break;
                default: break;
            }
        } else {
            switch (b) {
                case 1:
                    if (!gemv_bf16(w_bf16_dev, xb, yb, rows, cols, stream, err)) return false;
                    break;
                case 2: gemv_bf16_batch_block_kernel<2><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 3: gemv_bf16_batch_block_kernel<3><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 4: gemv_bf16_batch_block_kernel<4><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 5: gemv_bf16_batch_block_kernel<5><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 6: gemv_bf16_batch_block_kernel<6><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 7: gemv_bf16_batch_block_kernel<7><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                case 8: gemv_bf16_batch_block_kernel<8><<<rows, 128u, 0, cs>>>(w_bf16_dev, xb, yb, rows, cols); break;
                default: break;
            }
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_bf16_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_bf16_pair_batch(const uint16_t* w_a_bf16_dev,
                          const uint16_t* w_b_bf16_dev,
                          const float* x_dev,
                          float* y_a_dev,
                          float* y_b_dev,
                          uint32_t batch,
                          uint32_t rows,
                          uint32_t cols,
                          void* stream,
                          std::string& err) {
    if (batch == 0 || rows == 0) return true;
    if ((cols & 7u) != 0) {
        err = "gemv_bf16_pair_batch requires cols % 8 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t grid = rows * 2u;
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * cols;
        float* ya = y_a_dev + static_cast<size_t>(off) * rows;
        float* yb = y_b_dev + static_cast<size_t>(off) * rows;
        switch (b) {
            case 1: gemv_bf16_pair_batch_kernel<1><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 2: gemv_bf16_pair_batch_kernel<2><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 3: gemv_bf16_pair_batch_kernel<3><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 4: gemv_bf16_pair_batch_kernel<4><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 5: gemv_bf16_pair_batch_kernel<5><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 6: gemv_bf16_pair_batch_kernel<6><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 7: gemv_bf16_pair_batch_kernel<7><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            case 8: gemv_bf16_pair_batch_kernel<8><<<grid, 128u, 0, cs>>>(w_a_bf16_dev, w_b_bf16_dev, xb, ya, yb, rows, cols); break;
            default: break;
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_bf16_pair_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
                        uint32_t hidden_size,
                        uint32_t inter_size,
                        uint64_t gate_data_off,
                        uint64_t gate_scale_off,
                        uint64_t up_data_off,
                        uint64_t up_scale_off,
                        uint64_t down_data_off,
                        uint64_t down_scale_off,
                        uint64_t meta_off,
                        void* stream,
                        std::string& err,
                        float gate_softcap,
                        float up_softcap) {
    if (topk == 0) return true;
    if ((hidden_size & 15u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_topk requires hidden/inter % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 8u);
    const dim3 grid_gu((inter_size + 7u) / 8u, topk);
    const size_t smem_gu = static_cast<size_t>(hidden_size) * sizeof(float);
    if (gate_softcap > 0.0f || up_softcap > 0.0f) {
        nvfp4_gate_up_swiglu_kernel<true><<<grid_gu, block, smem_gu, cs>>>(
            slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            gate_softcap, up_softcap);
    } else {
        nvfp4_gate_up_swiglu_kernel<false><<<grid_gu, block, smem_gu, cs>>>(
            slot_ptrs_dev, x_dev, inter_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_gate_up_swiglu launch: ") + cudaGetErrorString(e);
        return false;
    }
    const dim3 grid_d((hidden_size + 7u) / 8u);
    const size_t smem_d = static_cast<size_t>(topk) * inter_size * sizeof(float);
    nvfp4_down_reduce_kernel<<<grid_d, block, smem_d, cs>>>(
        slot_ptrs_dev, weights_dev, inter_dev, out_dev, topk, hidden_size, inter_size,
        down_data_off, down_scale_off, meta_off);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_down_reduce launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool shared_expert_fused_fp8_batch(const Fp8Matrix& gate_w,
                                   const Fp8Matrix& up_w,
                                   const Fp8Matrix& down_w,
                                   const uint16_t* expert_gate_bf16,
                                   const float* x_dev,
                                   uint16_t* x_f16_dev,
                                   uint16_t* inter_f16_dev,
                                   float* out_dev,
                                   float* gate_scalar_dev,
                                   uint32_t batch,
                                   void* stream,
                                   std::string& err) {
    if (batch == 0) return true;
    if (batch > 8u || (gate_w.cols & 63u) != 0 || (gate_w.rows & 63u) != 0 || down_w.rows != gate_w.cols || down_w.cols != gate_w.rows) {
        err = "shared_expert_fused_fp8_batch: invalid shape or batch > 8";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t total_x = batch * gate_w.cols;
    if (sm61_device()) {
        const uint32_t n_gu_blocks = (gate_w.rows + 7u) / 8u;
        const uint32_t n_dn_blocks = (down_w.rows + 7u) / 8u;
        const bool use_f32_inter = (2u * gate_w.rows <= gate_w.cols);
        if (use_f32_inter) {
            // Temporarily hold pure FP32 SwiGLU intermediate inside x_f16_dev (size B*cols*2 >= B*rows*4),
            // then populate x_f16_dev with FP16 x_dev right after for downstream nvfp4_experts_batch_grouped!
            auto* inter_f32 = reinterpret_cast<float*>(x_f16_dev);
            auto launch_gu = [&](auto Bc, float* f32_out) {
                constexpr int BT = decltype(Bc)::value;
                shared_gate_up_swiglu_gate_fp8_sm61_kernel<BT><<<n_gu_blocks + 1u, 256u, 0, cs>>>(
                    gate_w.data, gate_w.row_scales, up_w.data, up_w.row_scales, expert_gate_bf16,
                    x_dev, inter_f16_dev, f32_out, gate_scalar_dev, gate_w.rows, gate_w.cols, n_gu_blocks);
            };
            switch (batch) {
                case 1: launch_gu(std::integral_constant<int, 1>{}, inter_f32); break;
                case 2: launch_gu(std::integral_constant<int, 2>{}, inter_f32); break;
                case 3: launch_gu(std::integral_constant<int, 3>{}, inter_f32); break;
                case 4: launch_gu(std::integral_constant<int, 4>{}, inter_f32); break;
                case 5: launch_gu(std::integral_constant<int, 5>{}, inter_f32); break;
                case 6: launch_gu(std::integral_constant<int, 6>{}, inter_f32); break;
                case 7: launch_gu(std::integral_constant<int, 7>{}, inter_f32); break;
                default: launch_gu(std::integral_constant<int, 8>{}, inter_f32); break;
            }
            gemv_fp8_staged_sm61_kernel<true><<<n_dn_blocks, 256u, 0, cs>>>(
                down_w.data, down_w.row_scales, inter_f32, nullptr, out_dev, batch, down_w.rows, down_w.cols);
            f32_to_f16_vec_kernel<<<(total_x + 1023u) / 1024u, 256u, 0, cs>>>(x_dev, x_f16_dev, total_x);
        } else {
            f32_to_f16_vec_kernel<<<(total_x + 1023u) / 1024u, 256u, 0, cs>>>(x_dev, x_f16_dev, total_x);
            auto launch_gu = [&](auto Bc, float* f32_out) {
                constexpr int BT = decltype(Bc)::value;
                shared_gate_up_swiglu_gate_fp8_sm61_kernel<BT><<<n_gu_blocks + 1u, 256u, 0, cs>>>(
                    gate_w.data, gate_w.row_scales, up_w.data, up_w.row_scales, expert_gate_bf16,
                    x_dev, inter_f16_dev, f32_out, gate_scalar_dev, gate_w.rows, gate_w.cols, n_gu_blocks);
            };
            switch (batch) {
                case 1: launch_gu(std::integral_constant<int, 1>{}, static_cast<float*>(nullptr)); break;
                case 2: launch_gu(std::integral_constant<int, 2>{}, static_cast<float*>(nullptr)); break;
                case 3: launch_gu(std::integral_constant<int, 3>{}, static_cast<float*>(nullptr)); break;
                case 4: launch_gu(std::integral_constant<int, 4>{}, static_cast<float*>(nullptr)); break;
                case 5: launch_gu(std::integral_constant<int, 5>{}, static_cast<float*>(nullptr)); break;
                case 6: launch_gu(std::integral_constant<int, 6>{}, static_cast<float*>(nullptr)); break;
                case 7: launch_gu(std::integral_constant<int, 7>{}, static_cast<float*>(nullptr)); break;
                default: launch_gu(std::integral_constant<int, 8>{}, static_cast<float*>(nullptr)); break;
            }
            gemv_fp8_staged_sm61_kernel<false><<<n_dn_blocks, 256u, 0, cs>>>(
                down_w.data, down_w.row_scales, nullptr, inter_f16_dev, out_dev, batch, down_w.rows, down_w.cols);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("shared_expert_fused_fp8_batch_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    f32_to_f16_vec_kernel<<<(total_x + 1023u) / 1024u, 256u, 0, cs>>>(x_dev, x_f16_dev, total_x);
    const uint32_t n_gu_blocks = (gate_w.rows + 15u) / 16u;
    shared_gate_up_swiglu_gate_fp8_tc_kernel<<<n_gu_blocks + 1u, 256u, 0, cs>>>(
        gate_w.data, gate_w.row_scales, up_w.data, up_w.row_scales, expert_gate_bf16,
        x_dev, x_f16_dev, inter_f16_dev, gate_scalar_dev, batch, gate_w.rows, gate_w.cols, n_gu_blocks);
    const uint32_t n_dn_blocks = (down_w.rows + 15u) / 16u;
    gemv_fp8_f16in_tc_batch8_small_kernel<<<n_dn_blocks, 128u, 0, cs>>>(
        down_w.data, down_w.row_scales, inter_f16_dev, out_dev, batch, down_w.rows, down_w.cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("shared_expert_fused_fp8_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool nvfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
                                 const uint32_t* unique_off_dev,
                                 const uint32_t* unique_cnt_dev,
                                 uint32_t num_unique,
                                 const uint32_t* pair_tok_dev,
                                 const float* pair_w_dev,
                                 const float* x_dev,
                                 float* inter_dev,
                                 float* out_dev,
                                 uint32_t batch,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 uint64_t gate_data_off,
                                 uint64_t gate_scale_off,
                                 uint64_t up_data_off,
                                 uint64_t up_scale_off,
                                 uint64_t down_data_off,
                                 uint64_t down_scale_off,
                                 uint64_t meta_off,
                                 void* stream,
                                 std::string& err,
                                 bool zero_out,
                                 uint16_t* x_f16_dev,
                                 bool x_f16_ready,
                                 const uint32_t* num_unique_dev,
                                 float gate_softcap,
                                 float up_softcap) {
    auto cs = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaSuccess;
    if (zero_out) {
        e = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped memset: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (num_unique == 0 || batch == 0) return true;
    if ((hidden_size & 31u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_batch_grouped requires hidden % 32 == 0 and inter % 16 == 0";
        return false;
    }
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);

    if (sm61_device() && x_f16_dev != nullptr && (hidden_size & 15u) == 0 && (inter_size & 15u) == 0) {
        if (!x_f16_ready) {
            const uint32_t total_x = batch * hidden_size;
            f32_to_f16_vec_kernel<<<(total_x + 1023u) / 1024u, 256u, 0, cs>>>(x_dev, x_f16_dev, total_x);
        }
        auto* inter_f16 = reinterpret_cast<uint16_t*>(inter_dev);
        const dim3 grid_gu_61((inter_size + 7u) / 8u, num_unique);
        const dim3 grid_d_61((hidden_size + 15u) / 16u, num_unique);
        if (has_softcap) {
            nvfp4_grouped_gate_up_f16_sm61_kernel<true><<<grid_gu_61, 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_f16_dev, inter_f16, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                gate_softcap, up_softcap);
        } else {
            nvfp4_grouped_gate_up_f16_sm61_kernel<false><<<grid_gu_61, 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_f16_dev, inter_f16, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                0.0f, 0.0f);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_gate_up_f16_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        nvfp4_grouped_down_accum_f16_sm61_kernel<<<grid_d_61, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_f16, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off, num_unique_dev);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_down_accum_f16_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    if ((hidden_size & 63u) == 0 && (inter_size & 63u) == 0) {
        const dim3 grid_gu((inter_size + 31u) / 32u, num_unique);
        const dim3 grid_d((hidden_size + 63u) / 64u, num_unique);
        if (x_f16_dev != nullptr) {
            // Zero-barrier Direct-FP16 Blackwell TC path (~275+ GB/s, 87% GDDR7 roof!)
            if (!x_f16_ready) {
                const uint32_t total_x = batch * hidden_size;
                f32_to_f16_vec_kernel<<<(total_x + 1023u) / 1024u, 256u, 0, cs>>>(x_dev, x_f16_dev, total_x);
            }
            auto* inter_f16 = reinterpret_cast<uint16_t*>(inter_dev);
            if (batch >= 64u) {
                // Prefill N=32 path: 4x fewer GDDR7 weight reads & FP4 unpacks per expert!
                if (has_softcap) {
                    nvfp4_grouped_gate_up_f16_tc_n32_kernel<true><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                        gate_softcap, up_softcap);
                } else {
                    nvfp4_grouped_gate_up_f16_tc_n32_kernel<false><<<grid_gu, 128u, 0, cs>>>(
                        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                        x_f16_dev, inter_f16, hidden_size, inter_size,
                        gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
                }
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_gate_up_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                    return false;
                }
                nvfp4_grouped_down_accum_f16_tc_n32_kernel<<<grid_d, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                    inter_f16, out_dev, hidden_size, inter_size,
                    down_data_off, down_scale_off, meta_off);
                e = cudaGetLastError();
                if (e != cudaSuccess) {
                    err = std::string("nvfp4_grouped_down_accum_f16_tc_n32 launch: ") + cudaGetErrorString(e);
                    return false;
                }
                return true;
            }
            if (has_softcap) {
                nvfp4_grouped_gate_up_f16_tc_kernel<true><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_f16_dev, inter_f16, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                    gate_softcap, up_softcap);
            } else {
                nvfp4_grouped_gate_up_f16_tc_kernel<false><<<grid_gu, 128u, 0, cs>>>(
                    unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                    x_f16_dev, inter_f16, hidden_size, inter_size,
                    gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev);
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_gate_up_f16_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            nvfp4_grouped_down_accum_f16_tc_kernel<<<grid_d, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
                inter_f16, out_dev, hidden_size, inter_size,
                down_data_off, down_scale_off, meta_off, num_unique_dev);
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                err = std::string("nvfp4_grouped_down_accum_f16_tc launch: ") + cudaGetErrorString(e);
                return false;
            }
            return true;
        }
        // Fallback TC path (when no x_f16 scratch is provided)
        if (has_softcap) {
            nvfp4_grouped_gate_up_tc_kernel<true><<<grid_gu, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
                gate_softcap, up_softcap);
        } else {
            nvfp4_grouped_gate_up_tc_kernel<false><<<grid_gu, 128u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_dev, inter_dev, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
        }
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_gate_up_tc launch: ") + cudaGetErrorString(e);
            return false;
        }
        nvfp4_grouped_down_accum_tc_kernel<<<grid_d, 128u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_dev, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("nvfp4_grouped_down_accum_tc launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    const dim3 block(32u, 8u);
    const dim3 grid_gu((inter_size + 7u) / 8u, num_unique);
    const size_t smem_gu = 4ull * hidden_size * sizeof(float);  // 32 KB for H=2048
    if (has_softcap) {
        nvfp4_grouped_gate_up_kernel<true><<<grid_gu, block, smem_gu, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
            x_dev, inter_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off,
            gate_softcap, up_softcap);
    } else {
        nvfp4_grouped_gate_up_kernel<false><<<grid_gu, block, smem_gu, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
            x_dev, inter_dev, hidden_size, inter_size,
            gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_gate_up launch: ") + cudaGetErrorString(e);
        return false;
    }

    const dim3 grid_d((hidden_size + 7u) / 8u, num_unique);
    const size_t smem_d = 8ull * inter_size * sizeof(float);  // 16 KB for inter=512
    nvfp4_grouped_down_accum_kernel<<<grid_d, block, smem_d, cs>>>(
        unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
        inter_dev, out_dev, hidden_size, inter_size,
        down_data_off, down_scale_off, meta_off);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_down_accum launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// B2 sm_61 prefill entry: int8-unpacked E2M1 dp4a grouped MoE. Separate function so the FP16/TC
// parity contract of nvfp4_experts_batch_grouped stays untouched. Scratch layout: x_q8_scratch
// holds batch*hidden q8 bytes + batch*(hidden/32) scale floats (the engine's reused f16 borrow);
// inter_q8 holds pairs*inter q8 bytes with inter_sc holding pairs*(inter/16) scale floats.
bool nvfp4_experts_batch_grouped_q8(const uint8_t* const* unique_slots_dev,
                                    const uint32_t* unique_off_dev,
                                    const uint32_t* unique_cnt_dev,
                                    uint32_t num_unique,
                                    const uint32_t* pair_tok_dev,
                                    const float* pair_w_dev,
                                    const float* x_dev,
                                    uint8_t* x_q8_scratch,
                                    float* x_sc_scratch,
                                    uint8_t* inter_q8,
                                    float* inter_sc,
                                    float* out_dev,
                                    uint32_t batch,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off,
                                    void* stream,
                                    std::string& err,
                                    bool zero_out,
                                    bool x_q8_ready,
                                    const uint32_t* num_unique_dev,
                                    float gate_softcap,
                                    float up_softcap) {
    auto cs = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaSuccess;
    if (zero_out) {
        e = cudaMemsetAsync(out_dev, 0, static_cast<size_t>(batch) * hidden_size * sizeof(float), cs);
        if (e != cudaSuccess) {
            err = std::string("nvfp4_experts_batch_grouped_q8 memset: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (num_unique == 0 || batch == 0) return true;
    if ((hidden_size & 31u) != 0 || (inter_size & 15u) != 0) {
        err = "nvfp4_experts_batch_grouped_q8 requires hidden % 32 == 0 and inter % 16 == 0";
        return false;
    }
    const bool has_softcap = (gate_softcap > 0.0f || up_softcap > 0.0f);
    if (!x_q8_ready) {
        quantize_mixed_q8_per32_sm61_kernel<<<dim3(hidden_size >> 5, batch), 32u, 0, cs>>>(
            x_dev, x_q8_scratch, x_sc_scratch, hidden_size);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("quantize_mixed_q8_per32_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
    }
    const dim3 grid_gu(inter_size / 16u, num_unique);
    // Decode (batch <= 8): TC_MAX=8 halves acc registers (higher occupancy); prefill keeps 16.
    if (has_softcap) {
        if (batch <= 8u) {
            nvfp4_grouped_gate_up_q8_dp4a_sm61_kernel<true, 8u><<<grid_gu, 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_q8_scratch, x_sc_scratch, inter_q8, inter_sc, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                gate_softcap, up_softcap);
        } else {
            nvfp4_grouped_gate_up_q8_dp4a_sm61_kernel<true, 16u><<<grid_gu, 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_q8_scratch, x_sc_scratch, inter_q8, inter_sc, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev,
                gate_softcap, up_softcap);
        }
    } else {
        if (batch <= 8u) {
            nvfp4_grouped_gate_up_q8_dp4a_sm61_kernel<false, 8u><<<grid_gu, 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_q8_scratch, x_sc_scratch, inter_q8, inter_sc, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev);
        } else {
            nvfp4_grouped_gate_up_q8_dp4a_sm61_kernel<false, 16u><<<grid_gu, 256u, 0, cs>>>(
                unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev,
                x_q8_scratch, x_sc_scratch, inter_q8, inter_sc, hidden_size, inter_size,
                gate_data_off, gate_scale_off, up_data_off, up_scale_off, meta_off, num_unique_dev);
        }
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_gate_up_q8_dp4a_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    const dim3 grid_d(hidden_size / 16u, num_unique);
    if (batch <= 8u) {
        nvfp4_grouped_down_q8_dp4a_sm61_kernel<8u><<<grid_d, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_q8, inter_sc, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off, num_unique_dev);
    } else {
        nvfp4_grouped_down_q8_dp4a_sm61_kernel<16u><<<grid_d, 256u, 0, cs>>>(
            unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev, pair_w_dev,
            inter_q8, inter_sc, out_dev, hidden_size, inter_size,
            down_data_off, down_scale_off, meta_off, num_unique_dev);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("nvfp4_grouped_down_q8_dp4a_sm61 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

namespace {

// Device-side exactness check of the dual-PRMT E2M1->int8 LUT: all 16 nibble codes, 8 lanes each.
__global__ void fp4_i8_lut_check_kernel(int32_t* out_dev) {
    const uint32_t c = threadIdx.x;
    int a[2];
    fp4x8_to_i8x2(c * 0x11111111u, a);
    out_dev[c * 2u] = a[0];
    out_dev[c * 2u + 1u] = a[1];
}

}  // namespace

bool fp4_i8_lut_sm61_check(int32_t* host_out32, void* stream, std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    int32_t* d = nullptr;
    if (cudaMalloc(&d, 32 * sizeof(int32_t)) != cudaSuccess) {
        err = "fp4_i8_lut_sm61_check: device alloc failed";
        return false;
    }
    fp4_i8_lut_check_kernel<<<1, 16u, 0, cs>>>(d);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpy(host_out32, d, 32 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d);
    if (e != cudaSuccess) {
        err = std::string("fp4_i8_lut_sm61_check: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

namespace {

// -----------------------------------------------------------------------------
// NVFP4 Four-over-Six dense GEMV & Blackwell FP16 Tensor Core batched GEMV
// -----------------------------------------------------------------------------
__global__ void gemv_nvfp4_warp_kernel(const uint8_t* __restrict__ w_data,
                                       const uint8_t* __restrict__ g_scales,
                                       const float* __restrict__ r_scales,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t rows,
                                       uint32_t cols) {
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t num_groups = cols >> 4;
    const uint2* w_v2 = reinterpret_cast<const uint2*>(w_data + static_cast<size_t>(row) * (cols >> 1));
    const uint8_t* gs = g_scales + static_cast<size_t>(row) * num_groups;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
        acc += nvfp4_group16_dot_hw(w_v2[g], gs[g], x4 + g * 4u);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[row] = acc * r_scales[row];
    }
}

[[maybe_unused]] __device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sA, uint32_t sB) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sA), "r"(sB));
#else
    (void) d;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1; (void) sA; (void) sB;
    __trap();  // mma.sync kind::mxf4nvf4 requires Blackwell (sm_100+)
#endif
}

// Quantize one group of 16 floats (already scaled by inv_row_scale so |v| <= 1440) -> 8 packed NVFP4 bytes + 1 ue4m3 scale.
// Uses native Blackwell hardware cvt.rn.satfinite.e2m1x2.f32 (8 instructions for 16 floats!).
[[maybe_unused]] __device__ __forceinline__ void quantize_f32_group16_to_nvfp4_hw(const float* __restrict__ src16,
                                                                 float inv_row_scale,
                                                                 uint32_t* dst_u32_2,
                                                                 uint8_t& dst_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    const float4 v0 = reinterpret_cast<const float4*>(src16)[0];
    const float4 v1 = reinterpret_cast<const float4*>(src16)[1];
    const float4 v2 = reinterpret_cast<const float4*>(src16)[2];
    const float4 v3 = reinterpret_cast<const float4*>(src16)[3];
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    const float gamax = amax * inv_row_scale;
    if (gamax == 0.0f) {
        dst_u32_2[0] = 0u;
        dst_u32_2[1] = 0u;
        dst_scale = 0u;
        return;
    }
    const __nv_fp8_e4m3 sc_q(fminf(gamax * (1.0f / 6.0f), 448.0f));
    const float sc = static_cast<float>(sc_q);
    const float inv = (sc > 0.0f) ? (inv_row_scale / sc) : 0.0f;
    dst_scale = sc_q.__x;
    const uint8_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.x * inv, v0.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0.z * inv, v0.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b2 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.x * inv, v1.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b3 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v1.z * inv, v1.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b4 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.x * inv, v2.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b5 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v2.z * inv, v2.w * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b6 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.x * inv, v3.y * inv), __NV_E2M1, cudaRoundNearest));
    const uint8_t b7 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v3.z * inv, v3.w * inv), __NV_E2M1, cudaRoundNearest));
    dst_u32_2[0] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8)
                 | (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
    dst_u32_2[1] = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 8)
                 | (static_cast<uint32_t>(b6) << 16) | (static_cast<uint32_t>(b7) << 24);
#else
    (void) src16;
    (void) inv_row_scale;
    dst_u32_2[0] = 0u;
    dst_u32_2[1] = 0u;
    dst_scale = 0u;
    __trap();  // cvt.rn.satfinite.e2m1x2.f32 requires Blackwell (sm_100+)
#endif
}

// Blackwell W4A16 FP16 Tensor Core batched NVFP4 GEMM (exact FP16 activations + Four-over-Six NVFP4 weights!).
// Uses coalesced 16B (4x uint32) scale prefetch across 4 K-tiles + native cvt.rn.f16x2.e2m1x2 -> ~6% RMSE (2x cleaner than W4A4!).
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_large_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
                                  const float* __restrict__ r_scales,
                                  const float* __restrict__ x,
                                  float* __restrict__ y,
                                  uint32_t batch,
                                  uint32_t rows,
                                  uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t warp_row0 = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = warp_row0 + g;
    const uint32_t r1 = warp_row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    __shared__ uint16_t s_x[2][8][72];
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t stage = 0;

    uint32_t sc0_pack = 0u, sc1_pack = 0u;
    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        const uint32_t sub = (k0 >> 6) & 3u;
        if (sub == 0u) {
            const uint32_t gbase = k0 >> 4;
            const bool in_bounds = (gbase + c * 4u + 4u <= num_groups);
            sc0_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r0 + gbase)[c] : 0u;
            sc1_pack = in_bounds ? reinterpret_cast<const uint32_t*>(s_r1 + gbase)[c] : 0u;
        }
        for (uint32_t idx = tid; idx < 8u * 64u; idx += 128u) {
            const uint32_t b = idx >> 6;
            const uint32_t j = idx & 63u;
            s_x[stage][b][j] = (b < batch) ? f32_to_f16_clamped(x[static_cast<size_t>(b) * cols + k0 + j]) : 0u;
        }
        __syncthreads();

        const uint32_t src_lane = (g << 2) | sub;
        const uint32_t s0_word = __shfl_sync(0xffffffffu, sc0_pack, src_lane);
        const uint32_t s1_word = __shfl_sync(0xffffffffu, sc1_pack, src_lane);
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);

        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_x[stage][g][c * 16u]);
        const uint4 xv0 = sx_ptr[0];
        const uint4 xv1 = sx_ptr[1];

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
        stage ^= 1u;
    }

    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    if (r0_ok) {
        const float sc0 = r_scales[r0];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r0] = d[0] * sc0;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r0] = d[1] * sc0;
    }
    if (r1_ok) {
        const float sc1 = r_scales[r1];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r1] = d[2] * sc1;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r1] = d[3] * sc1;
    }
}

__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_batch8_small_kernel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ g_scales,
                                  const float* __restrict__ r_scales,
                                  const float* __restrict__ x,
                                  float* __restrict__ y,
                                  uint32_t batch,
                                  uint32_t rows,
                                  uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* w_r0 = w_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* w_r1 = w_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* s_r0 = g_scales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* s_r1 = g_scales + static_cast<size_t>(r1_s) * num_groups;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto run_k64 = [&](uint32_t k0, uint32_t s0_word, uint32_t s1_word) {
        const uint32_t grp = (k0 >> 4) + c;
        const uint2 u0 = reinterpret_cast<const uint2*>(w_r0)[grp];
        const uint2 u1 = reinterpret_cast<const uint2*>(w_r1)[grp];
        const uint8_t s0_b = static_cast<uint8_t>((s0_word >> (c * 8u)) & 0xFFu);
        const uint8_t s1_b = static_cast<uint8_t>((s1_word >> (c * 8u)) & 0xFFu);
        const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(s0_b)));
        const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(s1_b)));

        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
            xv0.x, xv0.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
            xv0.z, xv0.w);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
            xv1.x, xv1.y);
        mma_m16n8k16_f16(d,
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
            fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
            xv1.z, xv1.w);
    };

    if ((cols & 255u) == 0u) {
        // Coalesced 16B scale prefetch: 4 lanes c=0..3 load 16 contiguous group scales once per 256 cols!
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t s0_chunk = reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4))[c];
            const uint32_t s1_chunk = reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                const uint32_t s0_word = __shfl_sync(0xffffffffu, s0_chunk, src_lane);
                const uint32_t s1_word = __shfl_sync(0xffffffffu, s1_chunk, src_lane);
                run_k64(k0 + sub * 64u, s0_word, s1_word);
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            const uint32_t s0_word = *reinterpret_cast<const uint32_t*>(s_r0 + (k0 >> 4));
            const uint32_t s1_word = *reinterpret_cast<const uint32_t*>(s_r1 + (k0 >> 4));
            run_k64(k0, s0_word, s1_word);
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// Fused NVFP4 (4/6) Gate + Up + SwiGLU TC GEMV (1 <= batch <= 8, 16 rows/block, 4-warp Split-K, coalesced 16B scales):
// Reads x ONCE for both gate and up, eliminates 2 extra launches & 384 KB intermediate R/W per DFlash2 MLP layer!
__global__ void __launch_bounds__(128)
gemv_nvfp4_tc_gate_up_swiglu_kernel(const uint8_t* __restrict__ g_data,
                                    const uint8_t* __restrict__ g_gscales,
                                    const float* __restrict__ g_rscales,
                                    const uint8_t* __restrict__ u_data,
                                    const uint8_t* __restrict__ u_gscales,
                                    const float* __restrict__ u_rscales,
                                    const float* __restrict__ x,
                                    float* __restrict__ out,
                                    uint32_t batch,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint8_t* gw_r0 = g_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* gw_r1 = g_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* gs_r0 = g_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* gs_r1 = g_gscales + static_cast<size_t>(r1_s) * num_groups;
    const uint8_t* uw_r0 = u_data + static_cast<size_t>(r0_s) * row_bytes;
    const uint8_t* uw_r1 = u_data + static_cast<size_t>(r1_s) * row_bytes;
    const uint8_t* us_r0 = u_gscales + static_cast<size_t>(r0_s) * num_groups;
    const uint8_t* us_r1 = u_gscales + static_cast<size_t>(r1_s) * num_groups;

    float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto run_k64 = [&](uint32_t k0, uint32_t gs0_w, uint32_t gs1_w, uint32_t us0_w, uint32_t us1_w) {
        const uint32_t grp = (k0 >> 4) + c;
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
        if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + k0 + c * 16u, xv0, xv1);

        {
            const uint2 u0 = reinterpret_cast<const uint2*>(gw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(gw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(dg,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
        {
            const uint2 u0 = reinterpret_cast<const uint2*>(uw_r0)[grp];
            const uint2 u1 = reinterpret_cast<const uint2*>(uw_r1)[grp];
            const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us0_w >> (c * 8u)) & 0xFFu))));
            const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((us1_w >> (c * 8u)) & 0xFFu))));
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 8) & 0xFFu), sc1),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.x >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.x >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.x >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.x >> 24), sc1),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 8) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 8) & 0xFFu), sc1),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(du,
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u0.y >> 16) & 0xFFu), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>((u1.y >> 16) & 0xFFu), sc1),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u0.y >> 24), sc0),
                fp4x2_scaled_to_f16x2_u32(static_cast<uint8_t>(u1.y >> 24), sc1),
                xv1.z, xv1.w);
        }
    };

    if ((cols & 255u) == 0u) {
        for (uint32_t k0 = warp * 256u; k0 < cols; k0 += 1024u) {
            const uint32_t gs0_c = reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4))[c];
            const uint32_t gs1_c = reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4))[c];
            const uint32_t us0_c = reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4))[c];
            const uint32_t us1_c = reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4))[c];
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t src_lane = (g << 2) | sub;
                run_k64(k0 + sub * 64u,
                        __shfl_sync(0xffffffffu, gs0_c, src_lane),
                        __shfl_sync(0xffffffffu, gs1_c, src_lane),
                        __shfl_sync(0xffffffffu, us0_c, src_lane),
                        __shfl_sync(0xffffffffu, us1_c, src_lane));
            }
        }
    } else {
        for (uint32_t k0 = warp * 64u; k0 < cols; k0 += 256u) {
            run_k64(k0,
                    *reinterpret_cast<const uint32_t*>(gs_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(gs_r1 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r0 + (k0 >> 4)),
                    *reinterpret_cast<const uint32_t*>(us_r1 + (k0 >> 4)));
        }
    }

    __shared__ float s_g[4][16][8];
    __shared__ float s_u[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_g[warp][g][col0] = dg[0];
    s_g[warp][g][col1] = dg[1];
    s_g[warp][g + 8u][col0] = dg[2];
    s_g[warp][g + 8u][col1] = dg[3];
    s_u[warp][g][col0] = du[0];
    s_u[warp][g][col1] = du[1];
    s_u[warp][g + 8u][col0] = du[2];
    s_u[warp][g + 8u][col1] = du[3];
    __syncthreads();

    if (warp == 0) {
        auto swiglu_val = [](float gv, float uv) -> float {
            return (gv / (1.0f + expf(-gv))) * uv;
        };
        if (r0_ok) {
            const float gsc = g_rscales[r0];
            const float usc = u_rscales[r0];
            if (col0 < batch) {
                const float gv = (s_g[0][g][col0] + s_g[1][g][col0] + s_g[2][g][col0] + s_g[3][g][col0]) * gsc;
                const float uv = (s_u[0][g][col0] + s_u[1][g][col0] + s_u[2][g][col0] + s_u[3][g][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r0] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g][col1] + s_g[1][g][col1] + s_g[2][g][col1] + s_g[3][g][col1]) * gsc;
                const float uv = (s_u[0][g][col1] + s_u[1][g][col1] + s_u[2][g][col1] + s_u[3][g][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r0] = swiglu_val(gv, uv);
            }
        }
        if (r1_ok) {
            const float gsc = g_rscales[r1];
            const float usc = u_rscales[r1];
            if (col0 < batch) {
                const float gv = (s_g[0][g + 8u][col0] + s_g[1][g + 8u][col0] + s_g[2][g + 8u][col0] + s_g[3][g + 8u][col0]) * gsc;
                const float uv = (s_u[0][g + 8u][col0] + s_u[1][g + 8u][col0] + s_u[2][g + 8u][col0] + s_u[3][g + 8u][col0]) * usc;
                out[static_cast<size_t>(col0) * rows + r1] = swiglu_val(gv, uv);
            }
            if (col1 < batch) {
                const float gv = (s_g[0][g + 8u][col1] + s_g[1][g + 8u][col1] + s_g[2][g + 8u][col1] + s_g[3][g + 8u][col1]) * gsc;
                const float uv = (s_u[0][g + 8u][col1] + s_u[1][g + 8u][col1] + s_u[2][g + 8u][col1] + s_u[3][g + 8u][col1]) * usc;
                out[static_cast<size_t>(col1) * rows + r1] = swiglu_val(gv, uv);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2-Bit Lloyd-Max __dp4a Screening + Exact FP8 Rescore for 248K lm_head
// -----------------------------------------------------------------------------
constexpr uint32_t kScreenBlocks = 128u;
constexpr uint32_t kScreenWarps = kScreenBlocks * 4u;  // 512 strided warps

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

// Stage 0: Per-64-element group quantization of x[b, 0..cols-1] -> int8 x_q8[b, cols],
// float x_gsc[b, cols/64], float x_gbias[b, cols/64] (= -3.0 * group_sum * group_scale).
// Immune to transformer activation outlier channels!
// Grid: (cols/64, batch), Block: 64 threads (1 block per 64-element group).
__global__ void screen_quant_x_kernel(const float* __restrict__ x,
                                      int8_t* __restrict__ x_q8,
                                      float* __restrict__ x_gsc,
                                      float* __restrict__ x_gbias,
                                      uint32_t cols) {
    const uint32_t grp = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..63
    const uint32_t ngroups = cols >> 6;
    const size_t base = static_cast<size_t>(b) * cols + static_cast<size_t>(grp) * 64u;
    const float val = x[base + tid];

    float amax = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
    __shared__ float s_max[2];
    if ((tid & 31u) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    const float gmax = fmaxf(s_max[0], s_max[1]);
    const float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 1.0f;
    const float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;

    int q = __float2int_rn(val * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    x_q8[base + tid] = static_cast<int8_t>(q);

    int sp = warp_sum_i32(q);
    __shared__ int s_sum[2];
    if ((tid & 31u) == 0) s_sum[tid >> 5] = sp;
    __syncthreads();
    if (tid == 0) {
        const size_t goff = static_cast<size_t>(b) * ngroups + grp;
        x_gsc[goff] = 2.0f * sc;  // pre-multiplied by 2.0f!
        x_gbias[goff] = -3.0f * static_cast<float>(s_sum[0] + s_sum[1]) * sc;
    }
}

// Stage 1: Low-register (<48 regs -> high occupancy!), outlier-immune per-64-group 2-bit __dp4a screen!
// Processes one uint32 (16 weights) at a time so only 4 live weight regs; keeps top-K in shared memory!
template <int B, int TOPK_PER_WARP>
__global__ void __launch_bounds__(128, 4)
screen_2bit_stage1_kernel(const uint32_t* __restrict__ w_data,
                          const float* __restrict__ w_scales,
                          const int8_t* __restrict__ x_q8,
                          const float* __restrict__ x_gsc,
                          const float* __restrict__ x_gbias,
                          int32_t* __restrict__ out_cand_ids,
                          uint32_t rows,
                          uint32_t cols) {
    extern __shared__ int8_t s_xq_raw[];  // B * cols bytes (max 16 KiB)
    __shared__ float s_best0_v[4][B];
    __shared__ int32_t s_best0_r[4][B];
    __shared__ float s_best1_v[4][B];
    __shared__ int32_t s_best1_r[4][B];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_gid = blockIdx.x * 4u + warp;

    const uint32_t total_u4 = (static_cast<uint32_t>(B) * cols) >> 4;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(x_q8);
    uint4* dst_u4 = reinterpret_cast<uint4*>(s_xq_raw);
    for (uint32_t i = tid; i < total_u4; i += 128u) {
        dst_u4[i] = src_u4[i];
    }
    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            s_best0_v[warp][b] = -1e30f;
            s_best0_r[warp][b] = 0;
            s_best1_v[warp][b] = -1e30f;
            s_best1_r[warp][b] = 0;
        }
    }
    __syncthreads();

    const uint32_t nwords = cols >> 4;    // cols / 16
    const uint32_t ngroups = cols >> 6;   // cols / 64 (32 for cols=2048!)
    const uint32_t x_stride_u4 = cols >> 4;

    // Fast path for cols == 2048 (ngroups == 32): each lane owns 1 exact 64-element group!
    float gsc_lane[B];
    float gbias_lane[B];
    if (lane < ngroups) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            gsc_lane[b] = x_gsc[static_cast<size_t>(b) * ngroups + lane];
            gbias_lane[b] = x_gbias[static_cast<size_t>(b) * ngroups + lane];
        }
    } else {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            gsc_lane[b] = 0.0f;
            gbias_lane[b] = 0.0f;
        }
    }

    for (uint32_t r = warp_gid; r < rows; r += kScreenWarps) {
        const uint4* row_u4 = reinterpret_cast<const uint4*>(w_data + static_cast<size_t>(r) * nwords);
        float acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = 0.0f;

        if (lane < ngroups) {
            const uint4 wb = row_u4[lane];
            const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
            const uint32_t xoff = lane * 4u;
            int dot[B];
#pragma unroll
            for (int b = 0; b < B; ++b) dot[b] = 0;

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = words[j];
                const int w0 = static_cast<int>(u & 0x03030303u);
                const int w1 = static_cast<int>((u >> 2) & 0x03030303u);
                const int w2 = static_cast<int>((u >> 4) & 0x03030303u);
                const int w3 = static_cast<int>((u >> 6) & 0x03030303u);
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const uint4 xv = dst_u4[static_cast<size_t>(b) * x_stride_u4 + xoff + j];
                    int d = dot[b];
                    d = __dp4a(w0, static_cast<int>(xv.x), d);
                    d = __dp4a(w1, static_cast<int>(xv.y), d);
                    d = __dp4a(w2, static_cast<int>(xv.z), d);
                    d = __dp4a(w3, static_cast<int>(xv.w), d);
                    dot[b] = d;
                }
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                acc[b] = fmaf(static_cast<float>(dot[b]), gsc_lane[b], gbias_lane[b]);
            }
        }

        const float r_sc = w_scales[r];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float tot = warp_sum(acc[b]) * r_sc;
            if (lane == 0) {
                if (tot > s_best0_v[warp][b]) {
                    if constexpr (TOPK_PER_WARP >= 2) {
                        s_best1_v[warp][b] = s_best0_v[warp][b];
                        s_best1_r[warp][b] = s_best0_r[warp][b];
                    }
                    s_best0_v[warp][b] = tot;
                    s_best0_r[warp][b] = static_cast<int32_t>(r);
                } else if constexpr (TOPK_PER_WARP >= 2) {
                    if (tot > s_best1_v[warp][b]) {
                        s_best1_v[warp][b] = tot;
                        s_best1_r[warp][b] = static_cast<int32_t>(r);
                    }
                }
            }
        }
    }

    if (lane == 0) {
        constexpr uint32_t n_cand = kScreenWarps * TOPK_PER_WARP;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            out_cand_ids[static_cast<size_t>(b) * n_cand + warp_gid * TOPK_PER_WARP] = s_best0_r[warp][b];
            if constexpr (TOPK_PER_WARP >= 2) {
                out_cand_ids[static_cast<size_t>(b) * n_cand + warp_gid * TOPK_PER_WARP + 1u] = s_best1_r[warp][b];
            }
        }
    }
}

// Stage 2: Exact FP8 rescore of `n_cand` candidate rows for each token in `batch`.
// Grid: (n_cand / 4, batch), Block: (32, 4).
__global__ void screen_rescore_fp8_kernel(const uint8_t* __restrict__ w_fp8,
                                          const float* __restrict__ w_scales,
                                          const float* __restrict__ x,
                                          const int32_t* __restrict__ cand_ids,
                                          float* __restrict__ cand_logits,
                                          uint32_t n_cand,
                                          uint32_t cols) {
    const uint32_t cidx = blockIdx.x * 4u + threadIdx.y;
    const uint32_t b = blockIdx.y;
    if (cidx >= n_cand) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t row = static_cast<uint32_t>(cand_ids[static_cast<size_t>(b) * n_cand + cidx]);
    const uint32_t nvec = cols >> 4;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * cols);
    const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * cols);

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        const uint4 wb = w_vec[v];
        const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 xv = x_vec[v * 4u + j];
            const uint32_t u = words[j];
            const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
            const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(u >> 16));
            acc = fmaf(f01.x, xv.x, acc);
            acc = fmaf(f01.y, xv.y, acc);
            acc = fmaf(f23.x, xv.z, acc);
            acc = fmaf(f23.y, xv.w, acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        cand_logits[static_cast<size_t>(b) * n_cand + cidx] = acc * w_scales[row];
    }
}

// Stage 3a: Exact argmax over `n_cand` rescored logits (1 block/token, 256 threads).
__global__ void screen_argmax_final_kernel(const int32_t* __restrict__ cand_ids,
                                           const float* __restrict__ cand_logits,
                                           int32_t* __restrict__ out_ids,
                                           uint32_t n_cand) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const int32_t* ids = cand_ids + static_cast<size_t>(b) * n_cand;
    const float* lg = cand_logits + static_cast<size_t>(b) * n_cand;

    float bv = -1e30f;
    int32_t bi = 0;
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        const float v = lg[i];
        const int32_t id = ids[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31u) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv || (sv[w] == fv && si[w] < fi)) {
                fv = sv[w];
                fi = si[w];
            }
        }
        out_ids[b] = fi;
    }
}

// Stage 3b: Exact top-K (id, log_prob) over `n_cand` (<= 1024) rescored logits (1 block/token, 256 threads).
__global__ void screen_topk_lp_final_kernel(const int32_t* __restrict__ cand_ids,
                                            const float* __restrict__ cand_logits,
                                            int32_t* __restrict__ out_ids,
                                            float* __restrict__ out_lp,
                                            uint32_t n_cand,
                                            uint32_t top_k) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const int32_t* ids = cand_ids + static_cast<size_t>(b) * n_cand;
    const float* lg = cand_logits + static_cast<size_t>(b) * n_cand;

    __shared__ float s_val[1024];
    __shared__ int32_t s_id[1024];
    float local_max = -1e30f;
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        const float v = lg[i];
        s_val[i] = v;
        s_id[i] = ids[i];
        local_max = fmaxf(local_max, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 32));
    __shared__ float s_red[8];
    if ((tid & 31u) == 0) s_red[tid >> 5] = local_max;
    __syncthreads();
    if (tid < 32u) {
        float m = (tid < 8u) ? s_red[tid] : -1e30f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off, 32));
        if (tid == 0) s_red[0] = m;
    }
    __syncthreads();
    const float max_v = s_red[0];

    float sum_exp = 0.0f;
    for (uint32_t i = tid; i < n_cand; i += 256u) {
        sum_exp += expf(s_val[i] - max_v);
    }
    sum_exp = warp_sum(sum_exp);
    if ((tid & 31u) == 0) s_red[tid >> 5] = sum_exp;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = max_v + logf(fmaxf(tot, 1e-30f));
    }
    __syncthreads();
    const float lse = s_red[0];

    // Select exact top_k (<= 16) in shared memory
    __shared__ float wv[8];
    __shared__ int32_t wi[8];
    __shared__ uint32_t wp[8];
    for (uint32_t k = 0; k < top_k; ++k) {
        float bv = -1e30f;
        int32_t bi = 0;
        uint32_t bp = 0;
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            const float v = s_val[i];
            if (v > bv || (v == bv && s_id[i] < bi)) {
                bv = v;
                bi = s_id[i];
                bp = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
            const uint32_t op = __shfl_xor_sync(0xffffffffu, bp, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        if ((tid & 31u) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bi;
            wp[tid >> 5] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = wv[0];
            int32_t fi = wi[0];
            uint32_t fp = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) {
                    fv = wv[w];
                    fi = wi[w];
                    fp = wp[w];
                }
            }
            out_ids[static_cast<size_t>(b) * top_k + k] = fi;
            out_lp[static_cast<size_t>(b) * top_k + k] = fv - lse;
            s_val[fp] = -1e30f;
        }
        __syncthreads();
    }
}

template <int TOPK_PER_WARP>
void launch_screen_stage1(uint32_t batch,
                          const Screen2BitMatrix& screen,
                          const int8_t* x_q8,
                          const float* x_gsc,
                          const float* x_gbias,
                          int32_t* cand_ids,
                          cudaStream_t cs) {
    const size_t smem = static_cast<size_t>(batch) * screen.cols;
    switch (batch) {
        case 1: screen_2bit_stage1_kernel<1, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 2: screen_2bit_stage1_kernel<2, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 3: screen_2bit_stage1_kernel<3, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 4: screen_2bit_stage1_kernel<4, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 5: screen_2bit_stage1_kernel<5, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 6: screen_2bit_stage1_kernel<6, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 7: screen_2bit_stage1_kernel<7, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        case 8: screen_2bit_stage1_kernel<8, TOPK_PER_WARP><<<kScreenBlocks, 128u, smem, cs>>>(screen.data, screen.row_scales, x_q8, x_gsc, x_gbias, cand_ids, screen.rows, screen.cols); break;
        default: break;
    }
}

// -----------------------------------------------------------------------------
// Q6_32 Sector-Aligned Q6Block1024 (800 B = exact 25 x 32-B GDDR7 sectors!) TC GEMV
// -----------------------------------------------------------------------------
struct Q6Block1024Pod {
    uint2 lo[64];      // 512 B: 16 exact 32-B sectors (half2-interleaved low-4-bits)
    uint2 hi_pair[32]; // 256 B: 8 exact 32-B sectors (paired K=64 even/odd high-2-bits)
    uint8_t gs[32];    //  32 B: 1 exact 32-B sector (32 FP8-E4M3 group scales)
};
static_assert(sizeof(Q6Block1024Pod) == 800);

// Parallel 3-instruction half2 Q6 unpack: unpacks (even, odd) 6-bit weights simultaneously!
// (Reverted q6_h2_unpack_fma: extra nb0/nb1 registers regressed hc/gdn/qsa by +2.4-4.8% on sm_120a.)
__device__ __forceinline__ uint32_t q6_h2_unpack(uint32_t lo_s, uint32_t hi_s, __half2 sc) {
    const uint32_t raw = ((lo_s & 0x000F000Fu) | (hi_s & 0x00300030u)) | 0x64006400u;
    const __half2 h_bias = __floats2half2_rn(1056.0f, 1056.0f);
    const __half2 h_w = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&raw), h_bias), sc);
    return *reinterpret_cast<const uint32_t*>(&h_w);
}

// Single-token Q6Block1024 GEMV: 4 warps/block = 4 rows/block, 100% sector-coalesced!
__global__ void gemv_q6_warp_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t nblk = cols >> 10;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    auto dot4 = [](uint32_t lo_w, uint32_t hi_w, uint32_t j0, uint32_t hi_base, float4 xv) -> float {
        const float q0 = static_cast<float>(static_cast<int>(((lo_w >> (j0 * 4u)) & 0xFu) | (((hi_w >> (hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q1 = static_cast<float>(static_cast<int>(((lo_w >> (16u + j0 * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + j0 * 2u)) & 3u) << 4)) - 32);
        const float q2 = static_cast<float>(static_cast<int>(((lo_w >> ((j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        const float q3 = static_cast<float>(static_cast<int>(((lo_w >> (16u + (j0 + 1u) * 4u)) & 0xFu) | (((hi_w >> (16u + hi_base + (j0 + 1u) * 2u)) & 3u) << 4)) - 32);
        return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
    };

    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp = row_blks + blk;
        const uint32_t p = lane >> 2;  // 0..7
        const uint32_t c = lane & 3u;  // 0..3
        const uint2 hi01 = bp->hi_pair[lane];
        const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp->gs)[p];
        const float gs0 = ue4m3_to_f32_fast((gs_w >> ((c >> 1) * 8u)) & 0x7Fu);
        const float gs1 = ue4m3_to_f32_fast((gs_w >> ((2u + (c >> 1)) * 8u)) & 0x7Fu);

        const uint2 lo0 = bp->lo[p * 8u + c];
        const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
        float d0 = dot4(lo0.x, hi01.x, 0u, 0u, x4[xb0 + 0u]) + dot4(lo0.x, hi01.x, 2u, 0u, x4[xb0 + 1u]) +
                   dot4(lo0.y, hi01.x, 0u, 8u, x4[xb0 + 2u]) + dot4(lo0.y, hi01.x, 2u, 8u, x4[xb0 + 3u]);
        acc = fmaf(d0, gs0, acc);

        const uint2 lo1 = bp->lo[p * 8u + 4u + c];
        const uint32_t xb1 = xb0 + 16u;
        float d1 = dot4(lo1.x, hi01.y, 0u, 0u, x4[xb1 + 0u]) + dot4(lo1.x, hi01.y, 2u, 0u, x4[xb1 + 1u]) +
                   dot4(lo1.y, hi01.y, 0u, 8u, x4[xb1 + 2u]) + dot4(lo1.y, hi01.y, 2u, 8u, x4[xb1 + 3u]);
        acc = fmaf(d1, gs1, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[row] = acc * r_scales[row];
}

// Helper: execute 4 x m16n8k16 FP16 MMA instructions for 16 Q6 weights from (lo0, hi0, sc0) & (lo1, hi1, sc1)!
__device__ __forceinline__ void mma_q6_chunk16(float (&d)[4],
                                               uint2 lo0, uint32_t hi0, __half2 sc0,
                                               uint2 lo1, uint32_t hi1, __half2 sc1,
                                               uint4 xv0, uint4 xv1) {
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x,       hi0 << 4, sc0),
        q6_h2_unpack(lo1.x,       hi1 << 4, sc1),
        q6_h2_unpack(lo0.x >> 4,  hi0 << 2, sc0),
        q6_h2_unpack(lo1.x >> 4,  hi1 << 2, sc1),
        xv0.x, xv0.y);
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.x >> 8,  hi0,      sc0),
        q6_h2_unpack(lo1.x >> 8,  hi1,      sc1),
        q6_h2_unpack(lo0.x >> 12, hi0 >> 2, sc0),
        q6_h2_unpack(lo1.x >> 12, hi1 >> 2, sc1),
        xv0.z, xv0.w);
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y,       hi0 >> 4, sc0),
        q6_h2_unpack(lo1.y,       hi1 >> 4, sc1),
        q6_h2_unpack(lo0.y >> 4,  hi0 >> 6, sc0),
        q6_h2_unpack(lo1.y >> 4,  hi1 >> 6, sc1),
        xv1.x, xv1.y);
    mma_m16n8k16_f16(d,
        q6_h2_unpack(lo0.y >> 8,  hi0 >> 8,  sc0),
        q6_h2_unpack(lo1.y >> 8,  hi1 >> 8,  sc1),
        q6_h2_unpack(lo0.y >> 12, hi0 >> 10, sc0),
        q6_h2_unpack(lo1.y >> 12, hi1 >> 10, sc1),
        xv1.z, xv1.w);
}

// Batched Q6Block1024 Blackwell FP16 TC GEMV (large rows: 64 rows/block, ZERO smem, ZERO __syncthreads(), ZERO sector amplification!).
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_large_kernel(const uint8_t* __restrict__ blocks,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ x,
                               float* __restrict__ y,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row_base = (blockIdx.x * 4u + warp) * 16u;
    const uint32_t r0 = row_base + g;
    const uint32_t r1 = row_base + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        // 4 lanes c=0..3 load 4 x 8B = 32B (EXACT 1 GDDR7 sector!) for all 32 group scales!
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = 0; p < 8u; ++p) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            // Issue ALL 3 sector loads (hi_pair + lo_even + lo_odd) up front to hide GDDR7 latency!
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            // Even K=64 sub-tile: direct L1 float4 -> clamped half2 -> TC MMA (ZERO smem, ZERO barrier!)
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            // Odd K=64 sub-tile
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    if (r0_ok) {
        const float sc0 = r_scales[r0];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r0] = d[0] * sc0;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r0] = d[1] * sc0;
    }
    if (r1_ok) {
        const float sc1 = r_scales[r1];
        if (col0 < batch) y[static_cast<size_t>(col0) * rows + r1] = d[2] * sc1;
        if (col1 < batch) y[static_cast<size_t>(col1) * rows + r1] = d[3] * sc1;
    }
}

// Batched Q6Block1024 Blackwell FP16 TC GEMV (Split-K 4-warp: 16 rows/block, ZERO sector amplification & ZERO __syncthreads() in K-loop!).
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_small_kernel(const uint8_t* __restrict__ blocks,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ x,
                               float* __restrict__ y,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        // Each warp processes 2 of the 8 K=128 pairs (warp 0 -> p=0,4; warp 1 -> p=1,5; etc.)
        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            // Even K=64 sub-tile: direct L1 float4 -> clamped half2 -> TC MMA (ZERO shared memory, ZERO barrier!)
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            // Odd K=64 sub-tile
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// CUDA-Graph-safe indirect-row Q6Block1024 Blackwell FP16 TC GEMV (16 gathered rows/block, 4-warp Split-K).
// Reads *n_rows_dev at runtime so the grid is fixed to ceil(max_rows / 16) and unused tail blocks exit immediately.
__global__ void __launch_bounds__(128)
gemv_q6_tc_batch8_gather_kernel(const uint8_t* __restrict__ blocks,
                                const float* __restrict__ r_scales,
                                const int32_t* __restrict__ row_ids,
                                const uint32_t* __restrict__ n_rows_dev,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                uint32_t batch,
                                uint32_t max_rows,
                                uint32_t total_rows,
                                uint32_t cols) {
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t row0 = blockIdx.x * 16u;
    if (row0 >= n_rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < n_rows);
    const bool r1_ok = (r1 < n_rows);
    const int32_t id0 = r0_ok ? row_ids[r0] : 0;
    const int32_t id1 = r1_ok ? row_ids[r1] : 0;
    const uint32_t r0_s = (id0 >= 0 && static_cast<uint32_t>(id0) < total_rows) ? static_cast<uint32_t>(id0) : 0u;
    const uint32_t r1_s = (id1 >= 0 && static_cast<uint32_t>(id1) < total_rows) ? static_cast<uint32_t>(id1) : 0u;

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c, col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        if (r0_ok) {
            const float sc0 = r_scales[r0_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r0] =
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r0] =
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1_s];
            if (col0 < batch)
                y[static_cast<size_t>(col0) * max_rows + r1] =
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
            if (col1 < batch)
                y[static_cast<size_t>(col1) * max_rows + r1] =
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// Monotonic uint64 order key for fused lm_head argmax/top-K (bit-exact with ops.cu f32_id_order_key).
__device__ __forceinline__ uint64_t q6_lmhead_order_key(float v, uint32_t id) {
    if (isnan(v)) v = -FLT_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}
__device__ __forceinline__ float q6_lmhead_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}
__device__ __forceinline__ int32_t q6_lmhead_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

// Zero-loop 16-rows/CTA 4-warp Split-K fused Q6_32 lm_head + exact argmax:
// Identical inner loop & occupancy to gemv_q6_tc_batch8_small_kernel, except warp 0 reduces its 16 rows
// via 3 warp shuffles and writes 1 uint64_t order key per batch column (16x less DRAM traffic than FP32 logits!).
__global__ void __launch_bounds__(128)
gemv_q6_lmhead_argmax_tile16_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const float* __restrict__ x,
                                    uint64_t* __restrict__ cta_best,
                                    uint32_t batch,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;

    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;
    const bool r0_ok = (r0 < rows);
    const bool r1_ok = (r1 < rows);
    const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
    const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

    const uint32_t nblk = cols >> 10;
    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = 0; blk < nblk; ++blk) {
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            {
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(x + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0u) {
        uint64_t best0 = 0ull;
        uint64_t best1 = 0ull;
        if (r0_ok) {
            const float sc0 = r_scales[r0];
            if (col0 < batch) {
                best0 = q6_lmhead_order_key(
                    (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0, r0);
            }
            if (col1 < batch) {
                best1 = q6_lmhead_order_key(
                    (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0, r0);
            }
        }
        if (r1_ok) {
            const float sc1 = r_scales[r1];
            if (col0 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1, r1);
                if (k > best0) best0 = k;
            }
            if (col1 < batch) {
                const uint64_t k = q6_lmhead_order_key(
                    (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1, r1);
                if (k > best1) best1 = k;
            }
        }
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t o0 = __shfl_xor_sync(0xffffffffu, best0, off, 32);
            const uint64_t o1 = __shfl_xor_sync(0xffffffffu, best1, off, 32);
            if (o0 > best0) best0 = o0;
            if (o1 > best1) best1 = o1;
        }
        if (g == 0u) {
            if (col0 < batch) cta_best[static_cast<size_t>(col0) * gridDim.x + blockIdx.x] = best0;
            if (col1 < batch) cta_best[static_cast<size_t>(col1) * gridDim.x + blockIdx.x] = best1;
        }
    }
}

__global__ void __launch_bounds__(256)
gemv_q6_lmhead_argmax_finalize_kernel(const uint64_t* __restrict__ cta_best,
                                      uint32_t num_ctas,
                                      int32_t* __restrict__ out_ids) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint64_t* row = cta_best + static_cast<size_t>(b) * num_ctas;
    uint64_t best = 0ull;
    for (uint32_t i = tid; i < num_ctas; i += 256u) {
        const uint64_t k = row[i];
        if (k > best) best = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, best, off, 32);
        if (o > best) best = o;
    }
    __shared__ uint64_t s_w[8];
    if ((tid & 31u) == 0u) s_w[tid >> 5] = best;
    __syncthreads();
    if (tid < 32u) {
        uint64_t wb = (tid < 8u) ? s_w[tid] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, wb, off, 32);
            if (o > wb) wb = o;
        }
        if (tid == 0u) out_ids[b] = q6_lmhead_key_to_id(wb);
    }
}

// Helper: in-place descending bitonic sort of 128 uint64_t keys in shared memory using 128 threads (64 active pairs).
__device__ __forceinline__ void bitonic_sort_128_desc_128t(uint64_t* s_arr, uint32_t tid) {
    for (uint32_t k_len = 2u; k_len <= 128u; k_len <<= 1) {
        for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
            if (tid < 64u) {
                const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                const uint32_t hi = lo | j_step;
                const bool desc = ((lo & k_len) == 0u);
                const uint64_t a = s_arr[lo];
                const uint64_t b = s_arr[hi];
                if (desc ? (a < b) : (a > b)) {
                    s_arr[lo] = b;
                    s_arr[hi] = a;
                }
            }
            __syncthreads();
        }
    }
}

// Persistent 104-CTA 4-warp Split-K fused Q6_32 lm_head + exact top-K (1 <= batch <= 8, 1 <= top_k <= 64):
// Exact 16-rows/CTA 4-warp Split-K DRAM burst pattern + ballot-filtered warp-0-only candidate collection (8 KB smem)!
__global__ void __launch_bounds__(128, 4)
gemv_q6_lmhead_topk_persistent_kernel(const uint8_t* __restrict__ blocks,
                                      const float* __restrict__ r_scales,
                                      const uint16_t* __restrict__ x_f16,
                                      uint64_t* __restrict__ cta_topk,
                                      uint32_t batch,
                                      uint32_t top_k,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t row_stride = gridDim.x * 16u;

    __shared__ float s_red[4][16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;

    // Bitmask of the 8 lanes in warp 0 sharing the same `c` (lanes c, c+4, c+8, c+12, c+16, c+20, c+24, c+28)
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        const uint32_t r0 = row0 + g;
        const uint32_t r1 = row0 + g + 8u;
        const bool r0_ok = (r0 < rows);
        const bool r1_ok = (r1 < rows);
        const uint32_t r0_s = r0_ok ? r0 : (rows - 1u);
        const uint32_t r1_s = r1_ok ? r1 : (rows - 1u);

        const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0_s) * nblk * 800ull);
        const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1_s) * nblk * 800ull);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const Q6Block1024Pod* bp0 = blk_r0 + blk;
            const Q6Block1024Pod* bp1 = blk_r1 + blk;
            const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
            const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

            for (uint32_t p = warp; p < 8u; p += 4u) {
                const uint32_t src_lane = (g << 2) | (p >> 1);
                const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
                const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
                const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
                const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
                const uint2 lo0_a = bp0->lo[p * 8u + c];
                const uint2 lo1_a = bp1->lo[p * 8u + c];
                const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
                const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (c >> 1) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
                }
                {
                    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                    if (g < batch) {
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(g) * cols + blk * 1024u + p * 128u + 64u + c * 16u);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                    const uint32_t sh = (2u + (c >> 1)) * 8u;
                    const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                    const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                    mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
                }
            }
        }

        s_red[warp][g][col0] = d[0];
        s_red[warp][g][col1] = d[1];
        s_red[warp][g + 8u][col0] = d[2];
        s_red[warp][g + 8u][col1] = d[3];
        __syncthreads();

        if (warp == 0u) {
            const float sc0 = r0_ok ? r_scales[r0] : 0.0f;
            const float sc1 = r1_ok ? r_scales[r1] : 0.0f;
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
                    k00 = q6_lmhead_order_key(v, r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
                    k01 = q6_lmhead_order_key(v, r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    const float v = (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
                    k10 = q6_lmhead_order_key(v, r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    const float v = (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
                    k11 = q6_lmhead_order_key(v, r1);
                    p11 = (k11 > th1);
                }
            }

            // Fast ballot-filtered append (zero atomics! zero writes when no row beats threshold!)
            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        // Compact only when any column reaches >= 112 (at most 16 added per step -> <= 128 guaranteed!)
        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
gemv_q6_lmhead_topk_finalize_kernel(const uint64_t* __restrict__ cta_topk,
                                    uint32_t num_ctas,
                                    uint32_t top_k,
                                    int32_t* __restrict__ out_ids,
                                    float* __restrict__ out_vals) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t total = num_ctas * top_k;
    const uint64_t* in = cta_topk + static_cast<size_t>(b) * total;

    __shared__ uint64_t s_buf[256];
    __shared__ uint32_t s_cnt;
    __shared__ uint64_t s_thresh;

    s_buf[tid] = (tid < total) ? in[tid] : 0ull;
    __syncthreads();
    if (tid < 128u) {
        // Inline 256-elem bitonic sort (all 256 threads must participate in __syncthreads!)
    }
    for (uint32_t k_len = 2u; k_len <= 256u; k_len <<= 1) {
        for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
            if (tid < 128u) {
                const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                const uint32_t hi = lo | j_step;
                const bool desc = ((lo & k_len) == 0u);
                const uint64_t a = s_buf[lo];
                const uint64_t bv = s_buf[hi];
                if (desc ? (a < bv) : (a > bv)) {
                    s_buf[lo] = bv;
                    s_buf[hi] = a;
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0u) {
        const uint32_t nc = (total < top_k) ? total : top_k;
        s_cnt = nc;
        s_thresh = (nc >= top_k) ? s_buf[top_k - 1u] : 0ull;
    }
    __syncthreads();

    for (uint32_t base = 256u; base < total; base += 192u) {
        const uint64_t th = s_thresh;
        if (tid < 192u && (base + tid) < total) {
            const uint64_t k = in[base + tid];
            if (k > th) {
                s_buf[atomicAdd(&s_cnt, 1u)] = k;
            }
        }
        __syncthreads();
        const uint32_t cnt = s_cnt;
        if (cnt > top_k) {
            if (tid >= cnt) s_buf[tid] = 0ull;
            __syncthreads();
            for (uint32_t k_len = 2u; k_len <= 256u; k_len <<= 1) {
                for (uint32_t j_step = k_len >> 1; j_step > 0u; j_step >>= 1) {
                    if (tid < 128u) {
                        const uint32_t lo = ((tid & ~(j_step - 1u)) << 1) | (tid & (j_step - 1u));
                        const uint32_t hi = lo | j_step;
                        const bool desc = ((lo & k_len) == 0u);
                        const uint64_t a = s_buf[lo];
                        const uint64_t bv = s_buf[hi];
                        if (desc ? (a < bv) : (a > bv)) {
                            s_buf[lo] = bv;
                            s_buf[hi] = a;
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) {
                s_cnt = top_k;
                s_thresh = s_buf[top_k - 1u];
            }
            __syncthreads();
        }
    }

    if (tid < top_k) {
        const uint64_t k = s_buf[tid];
        out_ids[static_cast<size_t>(b) * top_k + tid] = q6_lmhead_key_to_id(k);
        out_vals[static_cast<size_t>(b) * top_k + tid] = q6_lmhead_key_to_f32(k);
    }
}

// =============================================================================
// sm_61 Pure-FP32 Sector-Coalesced Batched NVFP4 & Q6Block1024 Kernels
// =============================================================================
__device__ __forceinline__ void q6_unpack16_to_f32(uint2 lo_w, uint32_t hi_w, float (&q)[16]) {
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        q[j * 2u + 0u] = static_cast<float>(static_cast<int>(((lo_w.x >> (j * 4u)) & 0xFu) | (((hi_w >> (j * 2u)) & 3u) << 4)) - 32);
        q[j * 2u + 1u] = static_cast<float>(static_cast<int>(((lo_w.x >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (16u + j * 2u)) & 3u) << 4)) - 32);
    }
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        q[8u + j * 2u + 0u] = static_cast<float>(static_cast<int>(((lo_w.y >> (j * 4u)) & 0xFu) | (((hi_w >> (8u + j * 2u)) & 3u) << 4)) - 32);
        q[8u + j * 2u + 1u] = static_cast<float>(static_cast<int>(((lo_w.y >> (16u + j * 4u)) & 0xFu) | (((hi_w >> (24u + j * 2u)) & 3u) << 4)) - 32);
    }
}

__device__ __forceinline__ void q6_block1024_warp_accum_batch(const Q6Block1024Pod* __restrict__ bp,
                                                              const float4* __restrict__ x4,
                                                              uint32_t x_stride_f4,
                                                              uint32_t blk,
                                                              uint32_t batch,
                                                              uint32_t lane,
                                                              float (&acc)[8]) {
    const uint32_t p = lane >> 2;  // 0..7
    const uint32_t c = lane & 3u;  // 0..3
    const uint2 hi01 = bp->hi_pair[lane];
    const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp->gs)[p];
    const float gs0 = ue4m3_to_f32_fast((gs_w >> ((c >> 1) * 8u)) & 0x7Fu);
    const float gs1 = ue4m3_to_f32_fast((gs_w >> ((2u + (c >> 1)) * 8u)) & 0x7Fu);

    float q[16];
    const uint32_t xb0 = (blk * 64u + p * 8u + c) * 4u;
    q6_unpack16_to_f32(bp->lo[p * 8u + c], hi01.x, q);
    for (uint32_t b = 0u; b < batch; ++b) {
        const float4* xp = x4 + static_cast<size_t>(b) * x_stride_f4 + xb0;
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float d = fmaf(q[0], x0.x, fmaf(q[1], x0.y, fmaf(q[2], x0.z, q[3] * x0.w)));
        d = fmaf(q[4], x1.x, fmaf(q[5], x1.y, fmaf(q[6], x1.z, fmaf(q[7], x1.w, d))));
        d = fmaf(q[8], x2.x, fmaf(q[9], x2.y, fmaf(q[10], x2.z, fmaf(q[11], x2.w, d))));
        d = fmaf(q[12], x3.x, fmaf(q[13], x3.y, fmaf(q[14], x3.z, fmaf(q[15], x3.w, d))));
        acc[b] = fmaf(d, gs0, acc[b]);
    }

    const uint32_t xb1 = xb0 + 16u;
    q6_unpack16_to_f32(bp->lo[p * 8u + 4u + c], hi01.y, q);
    for (uint32_t b = 0u; b < batch; ++b) {
        const float4* xp = x4 + static_cast<size_t>(b) * x_stride_f4 + xb1;
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        float d = fmaf(q[0], x0.x, fmaf(q[1], x0.y, fmaf(q[2], x0.z, q[3] * x0.w)));
        d = fmaf(q[4], x1.x, fmaf(q[5], x1.y, fmaf(q[6], x1.z, fmaf(q[7], x1.w, d))));
        d = fmaf(q[8], x2.x, fmaf(q[9], x2.y, fmaf(q[10], x2.z, fmaf(q[11], x2.w, d))));
        d = fmaf(q[12], x3.x, fmaf(q[13], x3.y, fmaf(q[14], x3.z, fmaf(q[15], x3.w, d))));
        acc[b] = fmaf(d, gs1, acc[b]);
    }
}

// ---------------------------------------------------------------------------
// sm_61 __dp4a Q6_32 GEMV family (Stage B1): GP104's INT8 pipe replaces the FP32
// dequant+FMA path that ran ~10x below the GDDR5X roof. Activations are quantized
// once per call to int8 (per-32-element amax scale); the exact q = u6 - 32 bias is
// folded via per-8 int8 sums (u6 in [0,63] fits signed int8). x bytes are stored
// pre-permuted so each 16-weight chunk unpacks to 4 dp4a words with 7 bit-ops.
// Weights stay untouched Q6Block1024Pod (zero extra VRAM, zero repacking).
// ---------------------------------------------------------------------------

// Lazy device scratch for sm_61 dp4a x-quantization: sized for B=8 x cols=10240 (160 KiB).
//   [0   ..  96 KiB): x_q8    (8 * 10240 = 80 KiB)
//   [96  .. 128 KiB): x_sum16 (8 * 640  int32 = 20 KiB)
//   [128 .. 160 KiB): x_sc32  (8 * 320  f32  = 10 KiB)
// Verify-path launchers all run on one stream, so reuse across calls is ordered. The slab is
// eagerly allocated at BlasContext::init (never inside CUDA graph capture) and its pointer is
// reset before cudaDeviceReset (--idle-sleep) via reset_sm61_q8_scratch_state().
static constexpr uint32_t kSm61Q8MaxCols = 10240u;
static uint8_t* g_sm61_q8_scratch_base = nullptr;

static bool sm61_q8_scratch(uint8_t*& x_q8, int32_t*& x_sum16, float*& x_sc32, std::string& err) {
    if (g_sm61_q8_scratch_base == nullptr && !ensure_sm61_q8_scratch(err)) return false;
    x_q8 = g_sm61_q8_scratch_base;
    x_sum16 = reinterpret_cast<int32_t*>(g_sm61_q8_scratch_base + (96ull << 10));
    x_sc32 = reinterpret_cast<float*>(g_sm61_q8_scratch_base + (128ull << 10));
    return true;
}

}  // namespace

bool ensure_sm61_q8_scratch(std::string& err) {
    if (!sm61_device()) return true;
    if (g_sm61_q8_scratch_base != nullptr) return true;
    const cudaError_t ce = cudaMalloc(&g_sm61_q8_scratch_base, 160ull * 1024ull);
    if (ce != cudaSuccess) {
        g_sm61_q8_scratch_base = nullptr;
        err = std::string("sm61 q8 scratch alloc: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void reset_sm61_q8_scratch_state(bool free_device_mem) {
    if (free_device_mem && g_sm61_q8_scratch_base != nullptr) {
        (void)cudaFree(g_sm61_q8_scratch_base);
    }
    g_sm61_q8_scratch_base = nullptr;
}

namespace {

// Quantize x[B, cols] to int8 with per-32 amax scales + per-16 int sums pre-multiplied by
// 32 (the u6-32 bias fold, so the dp4a hot loop needs one load, no add, no shift); bytes
// permuted into the Q6 dp4a word order (x0,x4,x1,x5)|(x2,x6,x3,x7)|(x8,x12,x9,x13)|(x10,x14,x11,x15).
__global__ void quantize_x_q8_sm61_kernel(const float* __restrict__ x,
                                          uint8_t* __restrict__ x_q8,
                                          int32_t* __restrict__ x_sum16,
                                          float* __restrict__ x_sc32,
                                          uint32_t cols) {
    const uint32_t g = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const uint32_t e = g * 32u + t;
    const float v = x[static_cast<size_t>(b) * cols + e];
    float am = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    const bool nz = (am > 1e-30f);  // 1e-30f floor: subnormal am would turn 0*x into NaN via 127/am=inf
    int q = __float2int_rn(v * (nz ? (127.0f / am) : 0.0f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    const uint32_t j = e & 7u;
    const uint32_t word = ((e & 8u) >> 3) * 2u + ((j & 2u) >> 1);
    const uint32_t byte = ((j & 1u) << 1) | ((j >> 2) & 1u);
    x_q8[static_cast<size_t>(b) * cols + (e & ~15u) + word * 4u + byte] = static_cast<uint8_t>(q);
    int s16 = q;
    s16 += __shfl_down_sync(0xffffffffu, s16, 1);
    s16 += __shfl_down_sync(0xffffffffu, s16, 2);
    s16 += __shfl_down_sync(0xffffffffu, s16, 4);
    s16 += __shfl_down_sync(0xffffffffu, s16, 8);
    if ((t & 15u) == 0u) x_sum16[static_cast<size_t>(b) * (cols >> 4) + (e >> 4)] = s16 << 5;
    if (t == 0u) x_sc32[static_cast<size_t>(b) * (cols >> 5) + g] = nz ? (am / 127.0f) : 1.0f;
}

// One 1024-weight Q6 block for ALL B tokens (kg_blk = blk*64 in 16-weight-chunk space):
// the weight byte unpack + fp8 scale decode are loop-invariant, so they run once per block
// instead of once per token-chunk. Bias is pre-folded in x_sum16 (<<5 = *32). Accumulation
// order per acc[b] is chunk k0 then k0+4 — bit-identical to the original q6_chunk_dp4a.
// batch is a runtime guard for the persistent top-K kernel (1..8); templated callers pass
// their compile-time B so it folds away.
template <int B>
__device__ __forceinline__ void q6_block1024_dp4a_batch(const Q6Block1024Pod* __restrict__ bp,
                                                       uint32_t kg_blk,
                                                       uint32_t lane,
                                                       const uint4* __restrict__ xq_base,
                                                       const int32_t* __restrict__ xsum16_base,
                                                       const float* __restrict__ xsc32_base,
                                                       uint32_t n16,
                                                       uint32_t nsc,
                                                       uint32_t batch,
                                                       float (&acc)[B]) {
    const uint32_t p = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t k0 = p * 8u + c;
    const uint2 hp = bp->hi_pair[lane];
    const uint32_t gs_w = reinterpret_cast<const uint32_t*>(bp->gs)[p];
    const float gs0 = ue4m3_to_f32_fast((gs_w >> ((c >> 1) * 8u)) & 0x7Fu);
    const float gs1 = ue4m3_to_f32_fast((gs_w >> ((2u + (c >> 1)) * 8u)) & 0x7Fu);
    auto run_half = [&](uint32_t k, uint32_t hi, float gs) {
        const uint2 lo = bp->lo[k];
        const uint32_t hi_y = hi >> 8;
        const int w02x = static_cast<int>((lo.x & 0x0F0F0F0Fu) | ((hi & 0x00030003u) << 4) | ((hi & 0x00300030u) << 8));
        const int w13x = static_cast<int>(((lo.x >> 4) & 0x0F0F0F0Fu) | ((hi & 0x000C000Cu) << 2) | ((hi & 0x00C000C0u) << 6));
        const int w02y = static_cast<int>((lo.y & 0x0F0F0F0Fu) | ((hi_y & 0x00030003u) << 4) | ((hi_y & 0x00300030u) << 8));
        const int w13y = static_cast<int>(((lo.y >> 4) & 0x0F0F0F0Fu) | ((hi_y & 0x000C000Cu) << 2) | ((hi_y & 0x00C000C0u) << 6));
        const uint32_t kg = kg_blk + k;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            if (b >= static_cast<int>(batch)) break;
            const uint4 xw = xq_base[static_cast<size_t>(b) * n16 + kg];
            int32_t d = __dp4a(w02x, static_cast<int>(xw.x), 0);
            d = __dp4a(w13x, static_cast<int>(xw.y), d);
            d = __dp4a(w02y, static_cast<int>(xw.z), d);
            d = __dp4a(w13y, static_cast<int>(xw.w), d);
            const int32_t b32 = xsum16_base[static_cast<size_t>(b) * n16 + kg];
            const float xsc = xsc32_base[static_cast<size_t>(b) * nsc + (kg >> 1)];
            acc[b] = fmaf(static_cast<float>(d - b32), gs * xsc, acc[b]);
        }
    };
    run_half(k0, hp.x, gs0);
    run_half(k0 + 4u, hp.y, gs1);
}

// sm_61 dp4a batched Q6 GEMV (4 warps = 4 rows/CTA, zero smem, zero barriers!)
template <int B>
__global__ void __launch_bounds__(128)
gemv_q6_sm61_warp_batch_dp4a_kernel(const uint8_t* __restrict__ blocks,
                                    const float* __restrict__ r_scales,
                                    const uint8_t* __restrict__ x_q8,
                                    const int32_t* __restrict__ x_sum16,
                                    const float* __restrict__ x_sc32,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    float acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) acc[i] = 0.f;

    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                   xq_base, x_sum16, x_sc32, n16, nsc,
                                   static_cast<uint32_t>(B), acc);
    }
    const float sc = r_scales[row];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]) * sc;
        if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum;
    }
}

// sm_61 dp4a Split-K batched Q6 GEMV (1 row/CTA, NW warps split blocks for small-row matrices).
template <int NW, int B>
__global__ void __launch_bounds__(NW * 32u)
gemv_q6_sm61_splitk_batch_dp4a_kernel(const uint8_t* __restrict__ blocks,
                                      const float* __restrict__ r_scales,
                                      const uint8_t* __restrict__ x_q8,
                                      const int32_t* __restrict__ x_sum16,
                                      const float* __restrict__ x_sc32,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    float acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) acc[i] = 0.f;

    for (uint32_t blk = warp; blk < nblk; blk += NW) {
        q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                   xq_base, x_sum16, x_sc32, n16, nsc,
                                   static_cast<uint32_t>(B), acc);
    }
    __shared__ float s_red[NW][B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = sum;
    }
    __syncthreads();
    if (tid < B) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < NW; ++w) tot += s_red[w][tid];
        y[static_cast<size_t>(tid) * rows + row] = tot * r_scales[row];
    }
}

// sm_61 dp4a CUDA-Graph-safe indirect-row batched Q6 GEMV (4 warps = 4 gathered rows/CTA)
template <int B>
__global__ void __launch_bounds__(128)
gemv_q6_sm61_gather_batch_dp4a_kernel(const uint8_t* __restrict__ blocks,
                                      const float* __restrict__ r_scales,
                                      const int32_t* __restrict__ row_ids,
                                      const uint32_t* __restrict__ n_rows_dev,
                                      const uint8_t* __restrict__ x_q8,
                                      const int32_t* __restrict__ x_sum16,
                                      const float* __restrict__ x_sc32,
                                      float* __restrict__ y,
                                      uint32_t max_rows,
                                      uint32_t total_rows,
                                      uint32_t cols) {
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= n_rows) return;
    const int32_t id = row_ids[r];
    const uint32_t r_s = (id >= 0 && static_cast<uint32_t>(id) < total_rows) ? static_cast<uint32_t>(id) : 0u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r_s) * nblk * 800ull);
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    float acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) acc[i] = 0.f;

    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                   xq_base, x_sum16, x_sc32, n16, nsc,
                                   static_cast<uint32_t>(B), acc);
    }
    const float sc = r_scales[r_s];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = warp_sum(acc[b]) * sc;
        if (lane == 0u) y[static_cast<size_t>(b) * max_rows + r] = sum;
    }
}

// sm_61 dp4a 16-rows/CTA fused Q6 lm_head + exact argmax (4 warps x 4 rows/warp).
// Template <int B> keeps acc[B]/w_best[B] in registers (the FP32 version's 96 B local
// frame came from runtime-indexed acc[8]+w_best[8]).
template <int B>
__global__ void __launch_bounds__(128)
gemv_q6_lmhead_argmax_tile16_dp4a_sm61_kernel(const uint8_t* __restrict__ blocks,
                                               const float* __restrict__ r_scales,
                                               const uint8_t* __restrict__ x_q8,
                                               const int32_t* __restrict__ x_sum16,
                                               const float* __restrict__ x_sc32,
                                               uint64_t* __restrict__ cta_best,
                                               uint32_t rows,
                                               uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    uint64_t w_best[B];
#pragma unroll
    for (int b = 0; b < B; ++b) w_best[b] = 0ull;
    const uint32_t row_base = blockIdx.x * 16u + warp * 4u;
#pragma unroll
    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        const uint32_t r = row_base + rr;
        if (r >= rows) break;
        const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
            blocks + static_cast<size_t>(r) * nblk * 800ull);
        float acc[B];
#pragma unroll
        for (int i = 0; i < B; ++i) acc[i] = 0.f;
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                       xq_base, x_sum16, x_sc32, n16, nsc,
                                       static_cast<uint32_t>(B), acc);
        }
        const float sc = r_scales[r];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float sum = warp_sum(acc[b]) * sc;
            if (lane == 0u) {
                const uint64_t key = q6_lmhead_order_key(sum, r);
                if (key > w_best[b]) w_best[b] = key;
            }
        }
    }

    __shared__ uint64_t s_best[4][B];
    if (lane == 0u) {
#pragma unroll
        for (int b = 0; b < B; ++b) s_best[warp][b] = w_best[b];
    }
    __syncthreads();
    if (tid < B) {
        uint64_t best = s_best[0][tid];
        if (s_best[1][tid] > best) best = s_best[1][tid];
        if (s_best[2][tid] > best) best = s_best[2][tid];
        if (s_best[3][tid] > best) best = s_best[3][tid];
        cta_best[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best;
    }
}

// sm_61 dp4a HC down (Q6Block1024) + fused block_inject (256 + 4 blocks, 128 threads).
template <int B>
__global__ void __launch_bounds__(128)
hc_down_q6_dp4a_sm61_kernel(const uint8_t* __restrict__ blocks,
                            const float* __restrict__ r_scales,
                            const float* __restrict__ xn,
                            const uint8_t* __restrict__ x_q8,
                            const int32_t* __restrict__ x_sum16,
                            const float* __restrict__ x_sc32,
                            float* __restrict__ partial,
                            const uint16_t* __restrict__ block_inject_bf16,
                            float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x >= kRows) {
        const uint32_t r = blockIdx.x - kRows;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        float acc[B];
#pragma unroll
        for (int i = 0; i < B; ++i) acc[i] = 0.f;
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
            }
        }
        __shared__ float s_inj[B][4];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float ws = warp_sum(acc[b]);
            if (lane == 0u) s_inj[b][warp] = ws;
        }
        __syncthreads();
        if (tid < B) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t r = blockIdx.x;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r) * kNblk * 800ull);
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);
    float acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) acc[i] = 0.f;
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t blk = warp + half * 4u;
        q6_block1024_dp4a_batch<B>(row_blks + blk, blk * 64u, lane,
                                   xq_base, x_sum16, x_sc32, kCols >> 4, kCols >> 5,
                                   static_cast<uint32_t>(B), acc);
    }

    __shared__ float s_red[4][B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float ws = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = ws;
    }
    __syncthreads();
    if (tid < B) {
        const float v = (s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]) * r_scales[r] * 0.25f;
        partial[static_cast<size_t>(tid) * kRows + r] = v / (1.0f + expf(-v));
    }
}

// sm_61 batched NVFP4 GEMV (1 <= batch <= 8, 8 rows/CTA, conflict-free s_x[8][16][32], CUDA-Graph-safe)
__global__ void __launch_bounds__(256, 4)
gemv_nvfp4_sm61_batch_kernel(const uint8_t* __restrict__ w_data,
                             const uint8_t* __restrict__ g_scales,
                             const float* __restrict__ r_scales,
                             const float* __restrict__ x,
                             float* __restrict__ y,
                             uint32_t batch,
                             uint32_t rows,
                             uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < rows);
    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint2* w_row = ok ? reinterpret_cast<const uint2*>(w_data + static_cast<size_t>(row) * row_bytes) : nullptr;
    const uint8_t* s_row = ok ? (g_scales + static_cast<size_t>(row) * num_groups) : nullptr;

    __shared__ float s_x[8][16][32];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        const uint32_t n_f4 = batch * (g_tile << 2);
        if (g_tile == 32u) {
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx >> 7;
                const uint32_t rem = idx & 127u;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        } else {
            const uint32_t f4_per_tok = g_tile << 2;
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx / f4_per_tok;
                const uint32_t rem = idx - b * f4_per_tok;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint32_t kg = g0 + lane;
            const uint2 u = w_row[kg];
            const float gsc = fp8_e4m3_to_f32(s_row[kg]);
            const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
            const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
            const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
            const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
            const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
            const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
            const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
            const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
            const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                  p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
            for (uint32_t b = 0; b < batch; ++b) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[b][j][lane], dot);
                acc[b] = fmaf(gsc, dot, acc[b]);
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
        const float rsc = r_scales[row];
        for (uint32_t b = 0; b < batch; ++b) {
            const float sum = warp_sum(acc[b]);
            if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum * rsc;
        }
    }
}

// sm_61 fused NVFP4 Gate + Up + SwiGLU (1 <= batch <= 8, 8 rows/CTA, conflict-free s_x[8][16][32], CUDA-Graph-safe)
template <int B>
__global__ void __launch_bounds__(256, (B <= 2) ? 4 : ((B <= 4) ? 2 : 1))
gemv_nvfp4_sm61_gate_up_swiglu_kernel(const uint8_t* __restrict__ g_data,
                                      const uint8_t* __restrict__ g_gscales,
                                      const float* __restrict__ g_rscales,
                                      const uint8_t* __restrict__ u_data,
                                      const uint8_t* __restrict__ u_gscales,
                                      const float* __restrict__ u_rscales,
                                      const float* __restrict__ x,
                                      float* __restrict__ out,
                                      uint32_t rows,
                                      uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const bool ok = (row < rows);
    const uint32_t num_groups = cols >> 4;
    const uint32_t row_bytes = cols >> 1;
    const uint2* gw_row = ok ? reinterpret_cast<const uint2*>(g_data + static_cast<size_t>(row) * row_bytes) : nullptr;
    const uint8_t* gs_row = ok ? (g_gscales + static_cast<size_t>(row) * num_groups) : nullptr;
    const uint2* uw_row = ok ? reinterpret_cast<const uint2*>(u_data + static_cast<size_t>(row) * row_bytes) : nullptr;
    const uint8_t* us_row = ok ? (u_gscales + static_cast<size_t>(row) * num_groups) : nullptr;

    __shared__ float s_x[8][16][32];
    float g_acc[B];
    float u_acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) {
        g_acc[i] = 0.f;
        u_acc[i] = 0.f;
    }

    for (uint32_t g0 = 0; g0 < num_groups; g0 += 32u) {
        const uint32_t g_tile = (num_groups - g0 < 32u) ? (num_groups - g0) : 32u;
        const uint32_t n_f4 = static_cast<uint32_t>(B) * (g_tile << 2);
        if (g_tile == 32u) {
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx >> 7;
                const uint32_t rem = idx & 127u;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        } else {
            const uint32_t f4_per_tok = g_tile << 2;
            for (uint32_t idx = tid; idx < n_f4; idx += 256u) {
                const uint32_t b = idx / f4_per_tok;
                const uint32_t rem = idx - b * f4_per_tok;
                const uint32_t g_loc = rem >> 2;
                const uint32_t j0 = (rem & 3u) << 2;
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(b) * cols + (g0 + g_loc) * 16u + j0);
                s_x[b][j0 + 0u][g_loc] = xv.x;
                s_x[b][j0 + 1u][g_loc] = xv.y;
                s_x[b][j0 + 2u][g_loc] = xv.z;
                s_x[b][j0 + 3u][g_loc] = xv.w;
            }
        }
        __syncthreads();

        if (ok && lane < g_tile) {
            const uint32_t kg = g0 + lane;
            {
                const uint2 u = gw_row[kg];
                const float gsc = ue4m3_to_f32_fast(gs_row[kg] & 0x7Fu);
                const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[b][j][lane], dot);
                    g_acc[b] = fmaf(gsc, dot, g_acc[b]);
                }
            }
            {
                const uint2 u = uw_row[kg];
                const float usc = ue4m3_to_f32_fast(us_row[kg] & 0x7Fu);
                const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x & 0xFFu));
                const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 8) & 0xFFu));
                const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((u.x >> 16) & 0xFFu));
                const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(u.x >> 24));
                const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y & 0xFFu));
                const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 8) & 0xFFu));
                const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((u.y >> 16) & 0xFFu));
                const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(u.y >> 24));
                const float wv[16] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                                      p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) dot = fmaf(wv[j], s_x[b][j][lane], dot);
                    u_acc[b] = fmaf(usc, dot, u_acc[b]);
                }
            }
        }
        if (g0 + 32u < num_groups) __syncthreads();
    }

    if (ok) {
        const float gsc = g_rscales[row];
        const float usc = u_rscales[row];
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float gv = warp_sum(g_acc[b]) * gsc;
            const float uv = warp_sum(u_acc[b]) * usc;
            if (lane == 0u) out[static_cast<size_t>(b) * rows + row] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
}

// sm_61 pure-FP32 batched Q6 GEMV (4 warps = 4 rows/CTA, zero smem, zero barriers!)
__global__ void __launch_bounds__(128)
gemv_q6_sm61_warp_batch_kernel(const uint8_t* __restrict__ blocks,
                               const float* __restrict__ r_scales,
                               const float* __restrict__ x,
                               float* __restrict__ y,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= rows) return;

    const uint32_t nblk = cols >> 10;
    const uint32_t x_stride_f4 = cols >> 2;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        q6_block1024_warp_accum_batch(row_blks + blk, x4, x_stride_f4, blk, batch, lane, acc);
    }
    const float sc = r_scales[row];
    for (uint32_t b = 0u; b < batch; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) y[static_cast<size_t>(b) * rows + row] = sum * sc;
    }
}

// sm_61 pure-FP32 Split-K batched Q6 GEMV (1 row/CTA, NW warps split Q6Block1024 blocks for small-row matrices!)
template <uint32_t NW>
__global__ void __launch_bounds__(NW * 32u)
gemv_q6_sm61_splitk_batch_kernel(const uint8_t* __restrict__ blocks,
                                 const float* __restrict__ r_scales,
                                 const float* __restrict__ x,
                                 float* __restrict__ y,
                                 uint32_t batch,
                                 uint32_t rows,
                                 uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nblk = cols >> 10;
    const uint32_t x_stride_f4 = cols >> 2;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(row) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t blk = warp; blk < nblk; blk += NW) {
        q6_block1024_warp_accum_batch(row_blks + blk, x4, x_stride_f4, blk, batch, lane, acc);
    }
    __shared__ float s_red[NW][8];
    for (uint32_t b = 0u; b < batch; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = sum;
    }
    __syncthreads();
    if (tid < batch) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < NW; ++w) tot += s_red[w][tid];
        y[static_cast<size_t>(tid) * rows + row] = tot * r_scales[row];
    }
}

// sm_61 CUDA-Graph-safe indirect-row batched Q6 GEMV (4 warps = 4 gathered rows/CTA)
__global__ void __launch_bounds__(128)
gemv_q6_sm61_gather_batch_kernel(const uint8_t* __restrict__ blocks,
                                 const float* __restrict__ r_scales,
                                 const int32_t* __restrict__ row_ids,
                                 const uint32_t* __restrict__ n_rows_dev,
                                 const float* __restrict__ x,
                                 float* __restrict__ y,
                                 uint32_t batch,
                                 uint32_t max_rows,
                                 uint32_t total_rows,
                                 uint32_t cols) {
    const uint32_t n_rows = min(max_rows, *n_rows_dev);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= n_rows) return;

    const int32_t id = row_ids[r];
    const uint32_t r_s = (id >= 0 && static_cast<uint32_t>(id) < total_rows) ? static_cast<uint32_t>(id) : 0u;
    const uint32_t nblk = cols >> 10;
    const uint32_t x_stride_f4 = cols >> 2;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r_s) * nblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t blk = 0u; blk < nblk; ++blk) {
        q6_block1024_warp_accum_batch(row_blks + blk, x4, x_stride_f4, blk, batch, lane, acc);
    }
    const float sc = r_scales[r_s];
    for (uint32_t b = 0u; b < batch; ++b) {
        const float sum = warp_sum(acc[b]);
        if (lane == 0u) y[static_cast<size_t>(b) * max_rows + r] = sum * sc;
    }
}

// sm_61 pure-FP32 16-rows/CTA fused Q6 lm_head + exact argmax (4 warps x 4 rows/warp; fits 1 MiB scratch!)
__global__ void __launch_bounds__(128)
gemv_q6_lmhead_argmax_tile16_sm61_kernel(const uint8_t* __restrict__ blocks,
                                         const float* __restrict__ r_scales,
                                         const float* __restrict__ x,
                                         uint64_t* __restrict__ cta_best,
                                         uint32_t batch,
                                         uint32_t rows,
                                         uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nblk = cols >> 10;
    const uint32_t x_stride_f4 = cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    uint64_t w_best[8] = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
    const uint32_t row_base = blockIdx.x * 16u + warp * 4u;
    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        const uint32_t r = row_base + rr;
        if (r >= rows) break;
        const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
            blocks + static_cast<size_t>(r) * nblk * 800ull);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t blk = 0u; blk < nblk; ++blk) {
            q6_block1024_warp_accum_batch(row_blks + blk, x4, x_stride_f4, blk, batch, lane, acc);
        }
        const float sc = r_scales[r];
        for (uint32_t b = 0u; b < batch; ++b) {
            const float sum = warp_sum(acc[b]);
            if (lane == 0u) {
                const uint64_t k = q6_lmhead_order_key(sum * sc, r);
                if (k > w_best[b]) w_best[b] = k;
            }
        }
    }

    __shared__ uint64_t s_best[4][8];
    if (lane == 0u) {
        for (uint32_t b = 0u; b < batch; ++b) s_best[warp][b] = w_best[b];
    }
    __syncthreads();
    if (tid < batch) {
        uint64_t best = s_best[0][tid];
        if (s_best[1][tid] > best) best = s_best[1][tid];
        if (s_best[2][tid] > best) best = s_best[2][tid];
        if (s_best[3][tid] > best) best = s_best[3][tid];
        cta_best[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = best;
    }
}

// sm_61 dp4a persistent 104-CTA fused Q6 lm_head + exact top-K (1 <= batch <= 8, 1 <= top_k <= 64).
// Uses the same dp4a chunk order as gemv_q6_sm61_warp_batch_dp4a_kernel -> bit-identical logits.
__global__ void __launch_bounds__(128, 4)
gemv_q6_lmhead_topk_persistent_sm61_kernel(const uint8_t* __restrict__ blocks,
                                           const float* __restrict__ r_scales,
                                           const uint8_t* __restrict__ x_q8,
                                           const int32_t* __restrict__ x_sum16,
                                           const float* __restrict__ x_sc32,
                                           uint64_t* __restrict__ cta_topk,
                                           uint32_t batch,
                                           uint32_t top_k,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    const uint32_t nblk = cols >> 10;
    const uint32_t n16 = cols >> 4;
    const uint32_t nsc = cols >> 5;
    const uint32_t row_stride = gridDim.x * 16u;
    const uint4* xq_base = reinterpret_cast<const uint4*>(x_q8);

    __shared__ float s_vals[16][8];
    __shared__ uint64_t s_cand[8][128];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint64_t s_thresh[8];
    __shared__ uint32_t s_need_compact;

    if (tid < 8u) {
        s_cnt[tid] = 0u;
        s_thresh[tid] = 0ull;
    }
    if (tid == 0u) s_need_compact = 0u;
    __syncthreads();

    const uint32_t start_row = blockIdx.x * 16u;
    const uint32_t my_steps = (start_row < rows) ? ((rows - start_row + row_stride - 1u) / row_stride) : 0u;
    const uint32_t c_lane_mask = 0x11111111u << c;
    const uint32_t lower_lane_mask = (1u << lane) - 1u;

    for (uint32_t step = 0u; step < my_steps; ++step) {
        const uint32_t row0 = start_row + step * row_stride;
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            const uint32_t loc_r = warp * 4u + rr;
            const uint32_t r = row0 + loc_r;
            if (r < rows) {
                const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
                    blocks + static_cast<size_t>(r) * nblk * 800ull);
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (uint32_t blk = 0u; blk < nblk; ++blk) {
                    q6_block1024_dp4a_batch<8>(row_blks + blk, blk * 64u, lane,
                                               xq_base, x_sum16, x_sc32, n16, nsc, batch, acc);
                }
                const float sc = r_scales[r];
                for (uint32_t b = 0u; b < batch; ++b) {
                    const float sum = warp_sum(acc[b]);
                    if (lane == 0u) s_vals[loc_r][b] = sum * sc;
                }
            }
        }
        __syncthreads();

        if (warp == 0u) {
            const uint32_t r0 = row0 + g;
            const uint32_t r1 = row0 + g + 8u;
            const bool r0_ok = (r0 < rows);
            const bool r1_ok = (r1 < rows);
            const uint64_t th0 = (col0 < batch) ? s_thresh[col0] : ~0ull;
            const uint64_t th1 = (col1 < batch) ? s_thresh[col1] : ~0ull;

            uint64_t k00 = 0ull, k01 = 0ull, k10 = 0ull, k11 = 0ull;
            bool p00 = false, p01 = false, p10 = false, p11 = false;
            if (r0_ok) {
                if (col0 < batch) {
                    k00 = q6_lmhead_order_key(s_vals[g][col0], r0);
                    p00 = (k00 > th0);
                }
                if (col1 < batch) {
                    k01 = q6_lmhead_order_key(s_vals[g][col1], r0);
                    p01 = (k01 > th1);
                }
            }
            if (r1_ok) {
                if (col0 < batch) {
                    k10 = q6_lmhead_order_key(s_vals[g + 8u][col0], r1);
                    p10 = (k10 > th0);
                }
                if (col1 < batch) {
                    k11 = q6_lmhead_order_key(s_vals[g + 8u][col1], r1);
                    p11 = (k11 > th1);
                }
            }

            const uint32_t m00 = __ballot_sync(0xffffffffu, p00) & c_lane_mask;
            const uint32_t m10 = __ballot_sync(0xffffffffu, p10) & c_lane_mask;
            const uint32_t m01 = __ballot_sync(0xffffffffu, p01) & c_lane_mask;
            const uint32_t m11 = __ballot_sync(0xffffffffu, p11) & c_lane_mask;
            if ((m00 | m10) && col0 < batch) {
                const uint32_t base = s_cnt[col0];
                const uint32_t n00 = __popc(m00);
                const uint32_t n10 = __popc(m10);
                if (p00) s_cand[col0][base + __popc(m00 & lower_lane_mask)] = k00;
                if (p10) s_cand[col0][base + n00 + __popc(m10 & lower_lane_mask)] = k10;
                if (g == 0u) {
                    const uint32_t nc = base + n00 + n10;
                    s_cnt[col0] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
            if ((m01 | m11) && col1 < batch) {
                const uint32_t base = s_cnt[col1];
                const uint32_t n01 = __popc(m01);
                const uint32_t n11 = __popc(m11);
                if (p01) s_cand[col1][base + __popc(m01 & lower_lane_mask)] = k01;
                if (p11) s_cand[col1][base + n01 + __popc(m11 & lower_lane_mask)] = k11;
                if (g == 0u) {
                    const uint32_t nc = base + n01 + n11;
                    s_cnt[col1] = nc;
                    if (nc >= 112u) s_need_compact = 1u;
                }
            }
        }
        __syncthreads();

        if (s_need_compact) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const uint32_t cnt = s_cnt[b];
                if (cnt > top_k) {
                    if (tid >= cnt) s_cand[b][tid] = 0ull;
                    __syncthreads();
                    bitonic_sort_128_desc_128t(s_cand[b], tid);
                    if (tid == 0u) {
                        s_cnt[b] = top_k;
                        s_thresh[b] = s_cand[b][top_k - 1u];
                    }
                    __syncthreads();
                }
            }
            if (tid == 0u) s_need_compact = 0u;
            __syncthreads();
        }
    }

    for (uint32_t b = 0u; b < batch; ++b) {
        const uint32_t cnt = s_cnt[b];
        if (tid >= cnt) s_cand[b][tid] = 0ull;
        __syncthreads();
        bitonic_sort_128_desc_128t(s_cand[b], tid);
        if (tid < top_k) {
            cta_topk[(static_cast<size_t>(b) * gridDim.x + blockIdx.x) * top_k + tid] = s_cand[b][tid];
        }
        __syncthreads();
    }
}

// sm_61 pure-FP32 HC down (Q6Block1024) + fused block_inject (256 + 4 blocks, 128 threads):
// 4 warps split kNblk=8 (2 blocks/warp), writes FP32 silu(sum * r_scales[r] * 0.25f) into partial[b * 256 + r].
__global__ void __launch_bounds__(128)
hc_down_q6_sm61_kernel(const uint8_t* __restrict__ blocks,
                       const float* __restrict__ r_scales,
                       const float* __restrict__ xn,
                       float* __restrict__ partial,
                       uint32_t batch,
                       const uint16_t* __restrict__ block_inject_bf16,
                       float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (blockIdx.x >= kRows) {
        const uint32_t r = blockIdx.x - kRows;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0u) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t r = blockIdx.x;
    const auto* row_blks = reinterpret_cast<const Q6Block1024Pod*>(
        blocks + static_cast<size_t>(r) * kNblk * 800ull);
    const float4* x4 = reinterpret_cast<const float4*>(xn);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q6_block1024_warp_accum_batch(row_blks + warp, x4, kCols >> 2, warp, batch, lane, acc);
    q6_block1024_warp_accum_batch(row_blks + warp + 4u, x4, kCols >> 2, warp + 4u, batch, lane, acc);

    __shared__ float s_red[4][8];
    for (uint32_t b = 0u; b < batch; ++b) {
        const float ws = warp_sum(acc[b]);
        if (lane == 0u) s_red[warp][b] = ws;
    }
    __syncthreads();
    if (tid < batch) {
        const float v = (s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]) * r_scales[r] * 0.25f;
        partial[static_cast<size_t>(tid) * kRows + r] = v / (1.0f + expf(-v));
    }
}

}  // namespace

bool gemv_nvfp4(const Nvfp4Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemv_nvfp4 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    gemv_nvfp4_warp_kernel<<<grid, block, 0, cs>>>(w.data, w.group_scales, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_nvfp4_batch(const Nvfp4Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_nvfp4(w, x_dev, y_dev, stream, err);
    if ((w.cols & 63u) != 0) {
        err = "gemv_nvfp4_batch requires cols % 64 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool is_sm61 = sm61_device();
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        uint8_t* xq8 = nullptr;
        int32_t* xsum16 = nullptr;
        float* xsc32 = nullptr;
        std::string scratch_err;
        if (is_sm61 && (w.cols & 31u) == 0u && w.cols <= kSm61Q8MaxCols &&
            sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
            // dp4a path: q8 x per slice, weight unpack shared across all B tokens.
            quantize_mixed_q8_per32_sm61_kernel<<<dim3(w.cols >> 5, b), 32u, 0, cs>>>(
                xb, xq8, xsc32, w.cols);
            const uint32_t grid = (w.rows + 3u) / 4u;
            switch (b) {
                case 1: gemv_nvfp4_sm61_batch_dp4a_kernel<1><<<grid, 128u, 0, cs>>>(
                    w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols); break;
                case 2: gemv_nvfp4_sm61_batch_dp4a_kernel<2><<<grid, 128u, 0, cs>>>(
                    w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols); break;
                case 3: gemv_nvfp4_sm61_batch_dp4a_kernel<3><<<grid, 128u, 0, cs>>>(
                    w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols); break;
                case 4: gemv_nvfp4_sm61_batch_dp4a_kernel<4><<<grid, 128u, 0, cs>>>(
                    w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols); break;
                case 5: gemv_nvfp4_sm61_batch_dp4a_kernel<5><<<grid, 128u, 0, cs>>>(
                    w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols); break;
                case 6: gemv_nvfp4_sm61_batch_dp4a_kernel<6><<<grid, 128u, 0, cs>>>(
                    w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols); break;
                case 7: gemv_nvfp4_sm61_batch_dp4a_kernel<7><<<grid, 128u, 0, cs>>>(
                    w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols); break;
                default: gemv_nvfp4_sm61_batch_dp4a_kernel<8><<<grid, 128u, 0, cs>>>(
                    w.data, w.group_scales, w.row_scales, xq8, xsc32, yb, w.rows, w.cols); break;
            }
        } else if (b == 1) {
            if (!gemv_nvfp4(w, xb, yb, stream, err)) return false;
        } else if (is_sm61) {
            const uint32_t grid = (w.rows + 7u) / 8u;
            gemv_nvfp4_sm61_batch_kernel<<<grid, 256u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols);
        } else if (w.rows <= 8192u && w.cols >= 256u) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            gemv_nvfp4_tc_batch8_small_kernel<<<grid, 128u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols);
        } else {
            const uint32_t grid = (w.rows + 63u) / 64u;
            gemv_nvfp4_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, xb, yb, b, w.rows, w.cols);
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err) {
    if (batch == 0) return true;
    if (gate_w.rows != up_w.rows || gate_w.cols != up_w.cols) {
        err = "gemv_nvfp4_gate_up_swiglu_batch shape mismatch";
        return false;
    }
    if ((gate_w.cols & 63u) != 0) {
        err = "gemv_nvfp4_gate_up_swiglu_batch requires cols % 64 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_sm61 = sm61_device();
    const uint32_t grid = use_sm61 ? ((gate_w.rows + 7u) / 8u) : ((gate_w.rows + 15u) / 16u);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * gate_w.cols;
        float* ob = out_dev + static_cast<size_t>(off) * gate_w.rows;
        uint8_t* xq8 = nullptr;
        int32_t* xsum16 = nullptr;
        float* xsc32 = nullptr;
        std::string scratch_err;
        if (use_sm61 && (gate_w.cols & 31u) == 0u && gate_w.cols <= kSm61Q8MaxCols &&
            sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
            // dp4a path: q8 x per slice, both matrices' unpack shared across all B tokens.
            quantize_mixed_q8_per32_sm61_kernel<<<dim3(gate_w.cols >> 5, b), 32u, 0, cs>>>(
                xb, xq8, xsc32, gate_w.cols);
            const uint32_t grid_dp4a = (gate_w.rows + 3u) / 4u;
            auto run_b = [&](auto Bc) {
                constexpr int BT = decltype(Bc)::value;
                gemv_nvfp4_sm61_gate_up_swiglu_dp4a_kernel<BT><<<grid_dp4a, 128u, 0, cs>>>(
                    gate_w.data, gate_w.group_scales, gate_w.row_scales,
                    up_w.data, up_w.group_scales, up_w.row_scales,
                    xq8, xsc32, ob, gate_w.rows, gate_w.cols);
            };
            switch (b) {
                case 1: run_b(std::integral_constant<int, 1>{}); break;
                case 2: run_b(std::integral_constant<int, 2>{}); break;
                case 3: run_b(std::integral_constant<int, 3>{}); break;
                case 4: run_b(std::integral_constant<int, 4>{}); break;
                case 5: run_b(std::integral_constant<int, 5>{}); break;
                case 6: run_b(std::integral_constant<int, 6>{}); break;
                case 7: run_b(std::integral_constant<int, 7>{}); break;
                default: run_b(std::integral_constant<int, 8>{}); break;
            }
        } else if (use_sm61) {
            auto run_b = [&](auto Bc) {
                constexpr int BT = decltype(Bc)::value;
                gemv_nvfp4_sm61_gate_up_swiglu_kernel<BT><<<grid, 256u, 0, cs>>>(
                    gate_w.data, gate_w.group_scales, gate_w.row_scales,
                    up_w.data, up_w.group_scales, up_w.row_scales,
                    xb, ob, gate_w.rows, gate_w.cols);
            };
            switch (b) {
                case 1: run_b(std::integral_constant<int, 1>{}); break;
                case 2: run_b(std::integral_constant<int, 2>{}); break;
                case 3: run_b(std::integral_constant<int, 3>{}); break;
                case 4: run_b(std::integral_constant<int, 4>{}); break;
                case 5: run_b(std::integral_constant<int, 5>{}); break;
                case 6: run_b(std::integral_constant<int, 6>{}); break;
                case 7: run_b(std::integral_constant<int, 7>{}); break;
                default: run_b(std::integral_constant<int, 8>{}); break;
            }
        } else {
            gemv_nvfp4_tc_gate_up_swiglu_kernel<<<grid, 128u, 0, cs>>>(
                gate_w.data, gate_w.group_scales, gate_w.row_scales,
                up_w.data, up_w.group_scales, up_w.row_scales,
                xb, ob, b, gate_w.rows, gate_w.cols);
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_nvfp4_gate_up_swiglu_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6(const Q6Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemv_bf16(w.bf16_ref, x_dev, y_dev, w.rows, w.cols, stream, err);
    }
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const dim3 block(32u, 4u);
    const dim3 grid((w.rows + 3u) / 4u);
    gemv_q6_warp_kernel<<<grid, block, 0, cs>>>(
        w.blocks, w.row_scales, x_dev, y_dev, w.rows, w.cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6 launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_batch(const Q6Matrix& w,
                   const float* x_dev,
                   float* y_dev,
                   uint32_t batch,
                   void* stream,
                   std::string& err) {
    if (batch == 0) return true;
    if (batch == 1) return gemv_q6(w, x_dev, y_dev, stream, err);
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_batch requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * w.rows;
        if (b == 1) {
            if (!gemv_q6(w, xb, yb, stream, err)) return false;
        } else if (sm61_device()) {
            uint8_t* xq8 = nullptr;
            int32_t* xsum16 = nullptr;
            float* xsc32 = nullptr;
            std::string scratch_err;
            if (b >= 2u && w.cols <= kSm61Q8MaxCols && sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
                quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, b), 32u, 0, cs>>>(xb, xq8, xsum16, xsc32, w.cols);
                const cudaError_t qe = cudaGetLastError();
                if (qe != cudaSuccess) {
                    err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
                    return false;
                }
                auto run_b = [&](auto Bc) {
                    constexpr int BT = decltype(Bc)::value;
                    const uint32_t nblk = w.cols >> 10;
                    if (w.rows <= 64u && nblk >= 4u) {
                        gemv_q6_sm61_splitk_batch_dp4a_kernel<4u, BT><<<w.rows, 128u, 0, cs>>>(
                            w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                    } else if (w.rows <= 64u && nblk >= 2u) {
                        gemv_q6_sm61_splitk_batch_dp4a_kernel<2u, BT><<<w.rows, 64u, 0, cs>>>(
                            w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                    } else {
                        const uint32_t grid = (w.rows + 3u) / 4u;
                        gemv_q6_sm61_warp_batch_dp4a_kernel<BT><<<grid, 128u, 0, cs>>>(
                            w.blocks, w.row_scales, xq8, xsum16, xsc32, yb, w.rows, w.cols);
                    }
                };
                switch (b) {
                    case 2: run_b(std::integral_constant<int, 2>{}); break;
                    case 3: run_b(std::integral_constant<int, 3>{}); break;
                    case 4: run_b(std::integral_constant<int, 4>{}); break;
                    case 5: run_b(std::integral_constant<int, 5>{}); break;
                    case 6: run_b(std::integral_constant<int, 6>{}); break;
                    case 7: run_b(std::integral_constant<int, 7>{}); break;
                    default: run_b(std::integral_constant<int, 8>{}); break;
                }
            } else {
                const uint32_t nblk = w.cols >> 10;
                if (w.rows <= 64u && nblk >= 4u) {
                    gemv_q6_sm61_splitk_batch_kernel<4u><<<w.rows, 128u, 0, cs>>>(
                        w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
                } else if (w.rows <= 64u && nblk >= 2u) {
                    gemv_q6_sm61_splitk_batch_kernel<2u><<<w.rows, 64u, 0, cs>>>(
                        w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
                } else {
                    const uint32_t grid = (w.rows + 3u) / 4u;
                    gemv_q6_sm61_warp_batch_kernel<<<grid, 128u, 0, cs>>>(
                        w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
                }
            }
        } else if (w.cols >= 1024u) {
            const uint32_t grid = (w.rows + 15u) / 16u;
            gemv_q6_tc_batch8_small_kernel<<<grid, 128u, 0, cs>>>(
                w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
        } else {
            const uint32_t grid = (w.rows + 63u) / 64u;
            gemv_q6_tc_batch8_large_kernel<<<grid, 128u, 0, cs>>>(
                w.blocks, w.row_scales, xb, yb, b, w.rows, w.cols);
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_gather_batch(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          uint32_t max_rows,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err) {
    if (batch == 0 || max_rows == 0) return true;
    if ((w.cols & 1023u) != 0) {
        err = "gemv_q6_gather_batch requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const bool use_sm61 = sm61_device();
    const uint32_t grid = use_sm61 ? ((max_rows + 3u) / 4u) : ((max_rows + 15u) / 16u);
    uint32_t off = 0;
    while (off < batch) {
        const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
        const float* xb = x_dev + static_cast<size_t>(off) * w.cols;
        float* yb = y_dev + static_cast<size_t>(off) * max_rows;
        if (use_sm61) {
            uint8_t* xq8 = nullptr;
            int32_t* xsum16 = nullptr;
            float* xsc32 = nullptr;
            std::string scratch_err;
            if (w.cols <= kSm61Q8MaxCols && sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
                quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, b), 32u, 0, cs>>>(xb, xq8, xsum16, xsc32, w.cols);
                const cudaError_t qe = cudaGetLastError();
                if (qe != cudaSuccess) {
                    err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
                    return false;
                }
                auto run_b = [&](auto Bc) {
                    constexpr int BT = decltype(Bc)::value;
                    gemv_q6_sm61_gather_batch_dp4a_kernel<BT><<<grid, 128u, 0, cs>>>(
                        w.blocks, w.row_scales, row_ids_dev, n_rows_dev,
                        xq8, xsum16, xsc32, yb, max_rows, w.rows, w.cols);
                };
                switch (b) {
                    case 1: run_b(std::integral_constant<int, 1>{}); break;
                    case 2: run_b(std::integral_constant<int, 2>{}); break;
                    case 3: run_b(std::integral_constant<int, 3>{}); break;
                    case 4: run_b(std::integral_constant<int, 4>{}); break;
                    case 5: run_b(std::integral_constant<int, 5>{}); break;
                    case 6: run_b(std::integral_constant<int, 6>{}); break;
                    case 7: run_b(std::integral_constant<int, 7>{}); break;
                    default: run_b(std::integral_constant<int, 8>{}); break;
                }
            } else {
                gemv_q6_sm61_gather_batch_kernel<<<grid, 128u, 0, cs>>>(
                    w.blocks, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols);
            }
        } else {
            gemv_q6_tc_batch8_gather_kernel<<<grid, 128u, 0, cs>>>(
                w.blocks, w.row_scales, row_ids_dev, n_rows_dev, xb, yb, b, max_rows, w.rows, w.cols);
        }
        off += b;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_gather_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_lmhead_argmax_batch(const Q6Matrix& w,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 int32_t* out_ids_dev,
                                 void* stream,
                                 std::string& err) {
    if (batch == 0) return true;
    if (batch > 8u || (w.cols & 1023u) != 0 || !scratch_dev) {
        err = "gemv_q6_lmhead_argmax_batch invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* cta_best = static_cast<uint64_t*>(scratch_dev);
    const uint32_t num_ctas = (w.rows + 15u) / 16u;
    if (sm61_device()) {
        uint8_t* xq8 = nullptr;
        int32_t* xsum16 = nullptr;
        float* xsc32 = nullptr;
        std::string scratch_err;
        if (w.cols <= kSm61Q8MaxCols && sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
            quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, batch), 32u, 0, cs>>>(
                x_dev, xq8, xsum16, xsc32, w.cols);
            const cudaError_t qe = cudaGetLastError();
            if (qe != cudaSuccess) {
                err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
                return false;
            }
            auto run_b = [&](auto Bc) {
                constexpr int BT = decltype(Bc)::value;
                gemv_q6_lmhead_argmax_tile16_dp4a_sm61_kernel<BT><<<num_ctas, 128u, 0, cs>>>(
                    w.blocks, w.row_scales, xq8, xsum16, xsc32, cta_best, w.rows, w.cols);
            };
            switch (batch) {
                case 1: run_b(std::integral_constant<int, 1>{}); break;
                case 2: run_b(std::integral_constant<int, 2>{}); break;
                case 3: run_b(std::integral_constant<int, 3>{}); break;
                case 4: run_b(std::integral_constant<int, 4>{}); break;
                case 5: run_b(std::integral_constant<int, 5>{}); break;
                case 6: run_b(std::integral_constant<int, 6>{}); break;
                case 7: run_b(std::integral_constant<int, 7>{}); break;
                default: run_b(std::integral_constant<int, 8>{}); break;
            }
        } else {
            gemv_q6_lmhead_argmax_tile16_sm61_kernel<<<num_ctas, 128u, 0, cs>>>(
                w.blocks, w.row_scales, x_dev, cta_best, batch, w.rows, w.cols);
        }
    } else {
        gemv_q6_lmhead_argmax_tile16_kernel<<<num_ctas, 128u, 0, cs>>>(
            w.blocks, w.row_scales, x_dev, cta_best, batch, w.rows, w.cols);
    }
    gemv_q6_lmhead_argmax_finalize_kernel<<<batch, 256u, 0, cs>>>(cta_best, num_ctas, out_ids_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_lmhead_argmax_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool gemv_q6_lmhead_topk_batch(const Q6Matrix& w,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t top_k,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               float* out_vals_dev,
                               void* stream,
                               std::string& err) {
    if (batch == 0) return true;
    if (batch > 8u || top_k == 0u || top_k > 64u || (w.cols & 1023u) != 0 || !scratch_dev) {
        err = "gemv_q6_lmhead_topk_batch invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* x_f16 = static_cast<uint16_t*>(scratch_dev);
    const size_t x_f16_bytes = (static_cast<size_t>(batch) * w.cols * sizeof(uint16_t) + 255ull) & ~255ull;
    auto* cta_topk = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch_dev) + x_f16_bytes);

    const uint32_t max_tiles = (w.rows + 15u) / 16u;
    const uint32_t num_ctas = (max_tiles < 104u) ? max_tiles : 104u;
    if (sm61_device()) {
        uint8_t* xq8 = nullptr;
        int32_t* xsum16 = nullptr;
        float* xsc32 = nullptr;
        std::string scratch_err;
        if (w.cols <= kSm61Q8MaxCols && sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
            quantize_x_q8_sm61_kernel<<<dim3(w.cols >> 5, batch), 32u, 0, cs>>>(
                x_dev, xq8, xsum16, xsc32, w.cols);
            const cudaError_t qe = cudaGetLastError();
            if (qe != cudaSuccess) {
                err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
                return false;
            }
            gemv_q6_lmhead_topk_persistent_sm61_kernel<<<num_ctas, 128u, 0, cs>>>(
                w.blocks, w.row_scales, xq8, xsum16, xsc32, cta_topk, batch, top_k, w.rows, w.cols);
        } else {
            err = scratch_err.empty() ? "gemv_q6_lmhead_topk_batch: q8 scratch unavailable" : scratch_err;
            return false;
        }
    } else {
        const uint32_t total_x = batch * w.cols;
        f32_to_f16_vec_kernel<<<(total_x + 1023u) / 1024u, 256u, 0, cs>>>(x_dev, x_f16, total_x);
        gemv_q6_lmhead_topk_persistent_kernel<<<num_ctas, 128u, 0, cs>>>(
            w.blocks, w.row_scales, x_f16, cta_topk, batch, top_k, w.rows, w.cols);
    }
    gemv_q6_lmhead_topk_finalize_kernel<<<batch, 256u, 0, cs>>>(cta_topk, num_ctas, top_k, out_ids_dev, out_vals_dev);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("gemv_q6_lmhead_topk_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

uint64_t lm_head_screen_scratch_bytes(uint32_t max_batch, uint32_t cols) {
    // x_q8 [B, cols] + x_gsc [B, cols/64] + x_gbias [B, cols/64] + cand_ids [B, 1024] + cand_logits [B, 1024]
    return static_cast<uint64_t>(max_batch) * (cols + 512u + 1024u * 8u) + 4096u;
}

bool lm_head_screen_argmax_batch(const Screen2BitMatrix& screen,
                                 const Fp8Matrix& exact_fp8,
                                 const float* x_dev,
                                 uint32_t batch,
                                 int32_t* out_ids_dev,
                                 void* scratch_dev,
                                 void* stream,
                                 std::string& err) {
    if (batch == 0 || batch > 8u || (screen.cols & 63u) != 0 || screen.cols > 2048u) {
        err = "lm_head_screen_argmax_batch: invalid batch or cols";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* x_q8 = reinterpret_cast<int8_t*>(base);
    uint64_t off = (static_cast<uint64_t>(batch) * screen.cols + 255ull) & ~255ull;
    const uint32_t ngroups = screen.cols >> 6;
    auto* x_gsc = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* x_gbias = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* cand_ids = reinterpret_cast<int32_t*>(base + off);
    constexpr uint32_t n_cand = kScreenWarps;
    off += (static_cast<uint64_t>(batch) * n_cand * sizeof(int32_t) + 255ull) & ~255ull;
    auto* cand_logits = reinterpret_cast<float*>(base + off);

    screen_quant_x_kernel<<<dim3(ngroups, batch), 64u, 0, cs>>>(x_dev, x_q8, x_gsc, x_gbias, screen.cols);
    launch_screen_stage1<1>(batch, screen, x_q8, x_gsc, x_gbias, cand_ids, cs);
    screen_rescore_fp8_kernel<<<dim3(n_cand / 4u, batch), dim3(32u, 4u), 0, cs>>>(
        exact_fp8.data, exact_fp8.row_scales, x_dev, cand_ids, cand_logits, n_cand, screen.cols);
    screen_argmax_final_kernel<<<batch, 256u, 0, cs>>>(cand_ids, cand_logits, out_ids_dev, n_cand);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("lm_head_screen_argmax_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool lm_head_screen_topk_logprobs_batch(const Screen2BitMatrix& screen,
                                        const Fp8Matrix& exact_fp8,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        int32_t* out_ids_dev,
                                        float* out_lp_dev,
                                        void* scratch_dev,
                                        void* stream,
                                        std::string& err) {
    if (batch == 0 || batch > 8u || top_k == 0 || top_k > 32u || (screen.cols & 63u) != 0 || screen.cols > 2048u) {
        err = "lm_head_screen_topk_logprobs_batch: invalid args";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* x_q8 = reinterpret_cast<int8_t*>(base);
    uint64_t off = (static_cast<uint64_t>(batch) * screen.cols + 255ull) & ~255ull;
    const uint32_t ngroups = screen.cols >> 6;
    auto* x_gsc = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* x_gbias = reinterpret_cast<float*>(base + off);
    off += (static_cast<uint64_t>(batch) * ngroups * sizeof(float) + 255ull) & ~255ull;
    auto* cand_ids = reinterpret_cast<int32_t*>(base + off);
    constexpr uint32_t n_cand = kScreenWarps * 2u;  // 1024 strided candidates/token!
    off += (static_cast<uint64_t>(batch) * n_cand * sizeof(int32_t) + 255ull) & ~255ull;
    auto* cand_logits = reinterpret_cast<float*>(base + off);

    screen_quant_x_kernel<<<dim3(ngroups, batch), 64u, 0, cs>>>(x_dev, x_q8, x_gsc, x_gbias, screen.cols);
    launch_screen_stage1<2>(batch, screen, x_q8, x_gsc, x_gbias, cand_ids, cs);
    screen_rescore_fp8_kernel<<<dim3(n_cand / 4u, batch), dim3(32u, 4u), 0, cs>>>(
        exact_fp8.data, exact_fp8.row_scales, x_dev, cand_ids, cand_logits, n_cand, screen.cols);
    screen_topk_lp_final_kernel<<<batch, 256u, 0, cs>>>(
        cand_ids, cand_logits, out_ids_dev, out_lp_dev, n_cand, top_k);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("lm_head_screen_topk_logprobs_batch launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// =============================================================================
// Fused 4-way Split-K Q6_32 hc.down + 2-tile 64-block FP8 hc.up (68 + 64 blocks!)
// =============================================================================
__global__ void __launch_bounds__(128)
hc_down_splitk_q6_tc_kernel(const uint8_t* __restrict__ blocks,
                            const float* __restrict__ r_scales,
                            const float* __restrict__ xn,
                            float* __restrict__ partial,
                            uint32_t batch,
                            const uint16_t* __restrict__ block_inject_bf16,
                            float* __restrict__ inject_out) {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 8192u;
    constexpr uint32_t kNblk = 8u;  // 8192 / 1024

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Fused tail blocks 64..67 compute block_inject [4, 8192] BF16 dot xn [B, 8192]
    if (blockIdx.x >= 64u) {
        const uint32_t r = blockIdx.x - 64u;
        const uint16_t* wr = block_inject_bf16 + static_cast<size_t>(r) * kCols;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t k = tid * 4u; k < kCols; k += 128u * 4u) {
            const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
            const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
            const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
#pragma unroll
            for (uint32_t b = 0; b < 8u; ++b) {
                if (b < batch) {
                    const float4 xv = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(b) * kCols + k);
                    acc[b] = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, acc[b]))));
                }
            }
        }
        __shared__ float s_inj[8][4];
#pragma unroll
        for (uint32_t b = 0; b < 8u; ++b) {
            if (b < batch) {
                const float ws = warp_sum(acc[b]);
                if (lane == 0) s_inj[b][warp] = ws;
            }
        }
        __syncthreads();
        if (tid < batch) {
            inject_out[static_cast<size_t>(tid) * 4u + r] =
                s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3];
        }
        return;
    }

    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;
    const uint32_t row0 = (blockIdx.x & 15u) * 16u;
    const uint32_t sk = blockIdx.x >> 4;  // 0..3 (each slice = 2 Q6Block1024 blocks = 2048 cols!)
    const uint32_t r0 = row0 + g;
    const uint32_t r1 = row0 + g + 8u;

    const auto* blk_r0 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r0) * kNblk * 800ull);
    const auto* blk_r1 = reinterpret_cast<const Q6Block1024Pod*>(blocks + static_cast<size_t>(r1) * kNblk * 800ull);

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t blk0 = sk * 2u;
#pragma unroll
    for (uint32_t bi = 0; bi < 2u; ++bi) {
        const uint32_t blk = blk0 + bi;
        const Q6Block1024Pod* bp0 = blk_r0 + blk;
        const Q6Block1024Pod* bp1 = blk_r1 + blk;
        const uint2 gs0_lane = reinterpret_cast<const uint2*>(bp0->gs)[c];
        const uint2 gs1_lane = reinterpret_cast<const uint2*>(bp1->gs)[c];

        for (uint32_t p = warp; p < 8u; p += 4u) {
            const uint32_t src_lane = (g << 2) | (p >> 1);
            const uint32_t gs0_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs0_lane.y : gs0_lane.x, src_lane);
            const uint32_t gs1_p = __shfl_sync(0xffffffffu, (p & 1u) ? gs1_lane.y : gs1_lane.x, src_lane);
            const uint2 hi0_ab = bp0->hi_pair[p * 4u + c];
            const uint2 hi1_ab = bp1->hi_pair[p * 4u + c];
            const uint2 lo0_a = bp0->lo[p * 8u + c];
            const uint2 lo1_a = bp1->lo[p * 8u + c];
            const uint2 lo0_b = bp0->lo[p * 8u + 4u + c];
            const uint2 lo1_b = bp1->lo[p * 8u + 4u + c];

            // Even K=64 sub-tile: zero-smem direct L1 float4 -> clamped half2 -> TC MMA
            {
                const uint32_t k0 = blk * 1024u + p * 128u;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(xn + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                const uint32_t sh = (c >> 1) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_a, hi0_ab.x, sc0, lo1_a, hi1_ab.x, sc1, xv0, xv1);
            }
            // Odd K=64 sub-tile
            {
                const uint32_t k0 = blk * 1024u + p * 128u + 64u;
                uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
                if (g < batch) load_x_f16_16_clamped(xn + static_cast<size_t>(g) * kCols + k0 + c * 16u, xv0, xv1);
                const uint32_t sh = (2u + (c >> 1)) * 8u;
                const __half2 sc0 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs0_p >> sh) & 0xFFu))));
                const __half2 sc1 = __half2half2(__half(fp8_e4m3_to_halfraw(static_cast<uint8_t>((gs1_p >> sh) & 0xFFu))));
                mma_q6_chunk16(d, lo0_b, hi0_ab.y, sc0, lo1_b, hi1_ab.y, sc1, xv0, xv1);
            }
        }
    }

    __shared__ float s_red[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    s_red[warp][g][col0] = d[0];
    s_red[warp][g][col1] = d[1];
    s_red[warp][g + 8u][col0] = d[2];
    s_red[warp][g + 8u][col1] = d[3];
    __syncthreads();

    if (warp == 0) {
        const float sc0 = r_scales[r0];
        const float sc1 = r_scales[r1];
        const size_t sk_base = static_cast<size_t>(sk) * batch * kRows;
        if (col0 < batch) {
            partial[sk_base + static_cast<size_t>(col0) * kRows + r0] =
                (s_red[0][g][col0] + s_red[1][g][col0] + s_red[2][g][col0] + s_red[3][g][col0]) * sc0;
            partial[sk_base + static_cast<size_t>(col0) * kRows + r1] =
                (s_red[0][g + 8u][col0] + s_red[1][g + 8u][col0] + s_red[2][g + 8u][col0] + s_red[3][g + 8u][col0]) * sc1;
        }
        if (col1 < batch) {
            partial[sk_base + static_cast<size_t>(col1) * kRows + r0] =
                (s_red[0][g][col1] + s_red[1][g][col1] + s_red[2][g][col1] + s_red[3][g][col1]) * sc0;
            partial[sk_base + static_cast<size_t>(col1) * kRows + r1] =
                (s_red[0][g + 8u][col1] + s_red[1][g + 8u][col1] + s_red[2][g + 8u][col1] + s_red[3][g + 8u][col1]) * sc1;
        }
    }
}

// 2-tile 64-block hc.up + silu(x/4) + pre_gated_mix (4-way Split-K -> 4x less partial reduction + expf overhead!)
__global__ void __launch_bounds__(128)
hc_up_silu_mix_4sk_fp8_tc_kernel(const uint8_t* __restrict__ up_data,
                                 const float* __restrict__ up_scales,
                                 const float* __restrict__ partial,
                                 const float* __restrict__ xn,
                                 float* __restrict__ mixed,
                                 uint32_t batch) {
    constexpr uint32_t kLo = 256u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3 = HC stream c
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t c = lane & 3u;

    // 1. Reduce 4 Split-K slices + silu(x/4) -> FP16 in shared memory ONCE for 2 tiles (32 hidden dims)!
    __shared__ uint16_t s_lo[8][264];
    for (uint32_t idx = tid; idx < 8u * kLo; idx += 128u) {
        const uint32_t b = idx >> 8;
        const uint32_t k = idx & 255u;
        if (b < batch) {
            const float sum = partial[(static_cast<size_t>(0) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(1) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(2) * batch + b) * kLo + k]
                            + partial[(static_cast<size_t>(3) * batch + b) * kLo + k];
            const float v = sum * 0.25f;
            s_lo[b][k] = f32_to_f16_clamped(v / (1.0f + expf(-v)));
        } else {
            s_lo[b][k] = 0u;
        }
    }
    __syncthreads();

    __shared__ float s_mix[4][16][8];
    const uint32_t col0 = 2u * c;
    const uint32_t col1 = 2u * c + 1u;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + expf(-x)); };

    // 2. Process 2 consecutive 16-row tiles (32 hidden dims per block -> 64 blocks = 2.46 waves on 26 SMs!)
    for (uint32_t tile = 0; tile < 2u; ++tile) {
        const uint32_t d_tile = (blockIdx.x * 2u + tile) * 16u;
        const uint32_t d0 = d_tile + g;
        const uint32_t d1 = d_tile + g + 8u;
        const uint32_t r0 = warp * kHidden + d0;
        const uint32_t r1 = warp * kHidden + d1;

        const uint8_t* w_r0 = up_data + static_cast<size_t>(r0) * kLo;
        const uint8_t* w_r1 = up_data + static_cast<size_t>(r1) * kLo;

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k0 = 0; k0 < kLo; k0 += 64u) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(w_r0 + k0 + c * 16u);
            const uint4 w1 = *reinterpret_cast<const uint4*>(w_r1 + k0 + c * 16u);
            const uint4* sx_ptr = reinterpret_cast<const uint4*>(&s_lo[g][k0 + c * 16u]);
            const uint4 xv0 = sx_ptr[0];
            const uint4 xv1 = sx_ptr[1];

            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.x >> 16)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.x >> 16)),
                xv0.x, xv0.y);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.y >> 16)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.y >> 16)),
                xv0.z, xv0.w);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.z >> 16)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.z >> 16)),
                xv1.x, xv1.y);
            mma_m16n8k16_f16(d,
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w & 0xFFFFu)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w0.w >> 16)),
                fp8x2_to_f16x2_u32(static_cast<uint16_t>(w1.w >> 16)),
                xv1.z, xv1.w);
        }

        const float sc0 = up_scales[r0];
        const float sc1 = up_scales[r1];
        if (col0 < batch) {
            const size_t xbase = (static_cast<size_t>(col0) * kHc + warp) * kHidden;
            s_mix[warp][g][col0] = xn[xbase + d0] * sig(d[0] * sc0);
            s_mix[warp][g + 8u][col0] = xn[xbase + d1] * sig(d[2] * sc1);
        }
        if (col1 < batch) {
            const size_t xbase = (static_cast<size_t>(col1) * kHc + warp) * kHidden;
            s_mix[warp][g][col1] = xn[xbase + d0] * sig(d[1] * sc0);
            s_mix[warp][g + 8u][col1] = xn[xbase + d1] * sig(d[3] * sc1);
        }
        __syncthreads();

        if (warp == 0) {
            if (col0 < batch) {
                mixed[static_cast<size_t>(col0) * kHidden + d0] =
                    0.25f * (s_mix[0][g][col0] + s_mix[1][g][col0] + s_mix[2][g][col0] + s_mix[3][g][col0]);
                mixed[static_cast<size_t>(col0) * kHidden + d1] =
                    0.25f * (s_mix[0][g + 8u][col0] + s_mix[1][g + 8u][col0] + s_mix[2][g + 8u][col0] + s_mix[3][g + 8u][col0]);
            }
            if (col1 < batch) {
                mixed[static_cast<size_t>(col1) * kHidden + d0] =
                    0.25f * (s_mix[0][g][col1] + s_mix[1][g][col1] + s_mix[2][g][col1] + s_mix[3][g][col1]);
                mixed[static_cast<size_t>(col1) * kHidden + d1] =
                    0.25f * (s_mix[0][g + 8u][col1] + s_mix[1][g + 8u][col1] + s_mix[2][g + 8u][col1] + s_mix[3][g + 8u][col1]);
            }
        }
        if (tile == 0) __syncthreads();
    }
}

bool hc_read_fused_q6_fp8_batch(const Q6Matrix& down,
                                const Fp8Matrix& up,
                                const float* xn_dev,
                                float* partial_dev,
                                float* mixed_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err,
                                const uint16_t* block_inject_bf16,
                                float* inject_out_dev) {
    if (batch == 0 || batch > 8u || down.rows != 256u || down.cols != 8192u || up.rows != 8192u || up.cols != 256u) {
        err = "hc_read_fused_q6_fp8_batch: invalid dimensions or batch";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (sm61_device()) {
        const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 260u : 256u;
        uint8_t* xq8 = nullptr;
        int32_t* xsum16 = nullptr;
        float* xsc32 = nullptr;
        std::string scratch_err;
        if (sm61_q8_scratch(xq8, xsum16, xsc32, scratch_err)) {
            quantize_x_q8_sm61_kernel<<<dim3(down.cols >> 5, batch), 32u, 0, cs>>>(
                xn_dev, xq8, xsum16, xsc32, down.cols);
            const cudaError_t qe = cudaGetLastError();
            if (qe != cudaSuccess) {
                err = std::string("quantize_x_q8_sm61 launch: ") + cudaGetErrorString(qe);
                return false;
            }
            auto run_b = [&](auto Bc) {
                constexpr int BT = decltype(Bc)::value;
                hc_down_q6_dp4a_sm61_kernel<BT><<<grid_down, 128u, 0, cs>>>(
                    down.blocks, down.row_scales, xn_dev, xq8, xsum16, xsc32,
                    partial_dev, block_inject_bf16, inject_out_dev);
            };
            switch (batch) {
                case 1: run_b(std::integral_constant<int, 1>{}); break;
                case 2: run_b(std::integral_constant<int, 2>{}); break;
                case 3: run_b(std::integral_constant<int, 3>{}); break;
                case 4: run_b(std::integral_constant<int, 4>{}); break;
                case 5: run_b(std::integral_constant<int, 5>{}); break;
                case 6: run_b(std::integral_constant<int, 6>{}); break;
                case 7: run_b(std::integral_constant<int, 7>{}); break;
                default: run_b(std::integral_constant<int, 8>{}); break;
            }
        } else {
            hc_down_q6_sm61_kernel<<<grid_down, 128u, 0, cs>>>(
                down.blocks, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("hc_down_q6_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        hc_up_mix_fp8_sm61_kernel<<<128u, 128u, 0, cs>>>(
            up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, batch);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("hc_up_mix_fp8_sm61 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    const uint32_t grid_down = (block_inject_bf16 != nullptr && inject_out_dev != nullptr) ? 68u : 64u;
    hc_down_splitk_q6_tc_kernel<<<grid_down, 128u, 0, cs>>>(
        down.blocks, down.row_scales, xn_dev, partial_dev, batch, block_inject_bf16, inject_out_dev);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_down_splitk_q6 launch: ") + cudaGetErrorString(e);
        return false;
    }
    hc_up_silu_mix_4sk_fp8_tc_kernel<<<64u, 128u, 0, cs>>>(
        up.data, up.row_scales, partial_dev, xn_dev, mixed_dev, batch);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("hc_up_silu_mix_4sk launch: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace extensa::ops
