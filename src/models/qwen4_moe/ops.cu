#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/philox.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace extensa::models::qwen4_moe::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    return v;
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    __half h = __float2half(f);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float f16_to_f32(uint16_t b) {
    return __half2float(*reinterpret_cast<const __half*>(&b));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    return __half2float(::extensa::ops::fp8_e4m3_to_halfraw(b));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    __trap();
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    __trap();
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma_m16n8k32_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
[[maybe_unused]] __device__ __forceinline__ uint32_t fp8x2_to_f16x2_u32(uint16_t pair) {
    const __half2_raw r = ::extensa::ops::fp8x2_e4m3_to_halfraw2(pair);
    return *reinterpret_cast<const uint32_t*>(&r);
}
#endif

__device__ __forceinline__ uint16_t f32x2_to_fp8x2_u16(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t pack_f32x2_f16x2_u32(float a, float b) {
    const __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Exact 100%-lossless 4-bit sign-magnitude (bit3=sign, bits0..2=|q| in 0..7) -> FP8-E4M3!
// 6 hardware instructions (__byte_perm + sign-bit scatter) for 4 elements; zero memory traffic.
__device__ __forceinline__ uint32_t int4x4_to_fp8x4(uint32_t nibs16) {
    const uint32_t mag = __byte_perm(0x44403800u, 0x4E4C4A48u, nibs16 & 0x7777u);
    const uint32_t sgn = ((nibs16 & 0x0008u) << 4) | ((nibs16 & 0x0080u) << 8)
                       | ((nibs16 & 0x0800u) << 12) | ((nibs16 & 0x8000u) << 16);
    return mag | sgn;
}

__device__ __forceinline__ float decode_i4_nib(uint32_t pk, uint32_t shift) {
    const uint32_t nib = (pk >> shift) & 0xFu;
    const int mag = static_cast<int>(nib & 7u);
    return static_cast<float>((nib & 8u) ? -mag : mag);
}

bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// SPEC-09 A': Exact FP64-computed IEEE-754 float32 RoPE inv_freq for Qwen4 QSA (theta=1e7, n_rot=64).
// Eliminates per-thread powf() AND matches HuggingFace float64->float32 RoPE frequency precision at 128K!
__constant__ float kQsaRopeInvFreq64[32] = {
    1.000000000e+00f, 6.042963862e-01f, 3.651741147e-01f, 2.206734121e-01f,
    1.333521456e-01f, 8.058422059e-02f, 4.869675264e-02f, 2.942727134e-02f,
    1.778279431e-02f, 1.074607857e-02f, 6.493816152e-03f, 3.924189601e-03f,
    2.371373819e-03f, 1.433012541e-03f, 8.659643354e-04f, 5.232990952e-04f,
    3.162277571e-04f, 1.910952997e-04f, 1.154782003e-04f, 6.978306192e-05f,
    4.216964953e-05f, 2.548296834e-05f, 1.539926598e-05f, 9.305720596e-06f,
    5.623413472e-06f, 3.398208264e-06f, 2.053525122e-06f, 1.240937763e-06f,
    7.498941841e-07f, 4.531583500e-07f, 2.738419767e-07f, 1.654817083e-07f,
};

__device__ __forceinline__ float qsa_rope_inv_freq(uint32_t pair, float theta_scale) {
    if (theta_scale < 0.0f && pair < 32u) return kQsaRopeInvFreq64[pair];
    return powf(theta_scale, static_cast<float>(pair));
}

inline float qsa_rope_theta_scale_arg(double rope_theta, uint32_t n_rot) {
    if (n_rot == 64u && std::fabs(rope_theta - 1e7) < 1e-3) return -1.0f;
    return static_cast<float>(std::pow(rope_theta, -2.0 / static_cast<double>(n_rot)));
}

__global__ void replicate_embed_kernel(const uint16_t* __restrict__ emb_bf16,
                                       float* __restrict__ R,
                                       uint32_t hidden,
                                       uint32_t hc) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d >= hidden) return;
    const float v = bf16_to_f32(emb_bf16[static_cast<size_t>(b) * hidden + d]);
    float* Rb = R + static_cast<size_t>(b) * hc * hidden;
    for (uint32_t c = 0; c < hc; ++c) {
        Rb[static_cast<size_t>(c) * hidden + d] = v;
    }
}

// 1 block of 256 threads per (stream c = blockIdx.x, token b = blockIdx.y).
__global__ void rmsnorm_per_stream_kernel(const float* __restrict__ in,
                                          const float* __restrict__ gamma,
                                          float* __restrict__ out,
                                          uint32_t hidden,
                                          uint32_t hc,
                                          float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t io_base = (static_cast<size_t>(b) * hc + c) * hidden;
    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float x = in[io_base + d];
        sum_sq += x * x;
    }
    __shared__ float smem[8];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float sc = inv_rms;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        out[io_base + d] = in[io_base + d] * sc * gamma[gamma_base + d];
    }
}

__global__ void gr_down_silu_kernel(float* __restrict__ lo, uint32_t n, float inv_hc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] * inv_hc;
    lo[i] = x * sigmoidf(x);
}

__global__ void gr_pre_gated_mix_kernel(const float* __restrict__ xn,
                                        const float* __restrict__ gate,
                                        float* __restrict__ mixed,
                                        uint32_t hidden,
                                        uint32_t hc) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d >= hidden) return;
    const size_t b_hc = static_cast<size_t>(b) * hc * hidden;
    float acc = 0.0f;
    for (uint32_t c = 0; c < hc; ++c) {
        const size_t idx = b_hc + static_cast<size_t>(c) * hidden + d;
        acc += xn[idx] * sigmoidf(gate[idx]);
    }
    mixed[static_cast<size_t>(b) * hidden + d] = acc / static_cast<float>(hc);
}

__global__ void gr_post_residual_kernel(float* __restrict__ R,
                                        const float* __restrict__ block_out,
                                        const float* __restrict__ inject,
                                        uint32_t hidden,
                                        uint32_t hc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t total = hidden * hc;
    if (i >= total) return;
    const uint32_t c = i / hidden;
    const uint32_t d = i % hidden;
    const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));
    R[static_cast<size_t>(b) * total + i] += block_out[static_cast<size_t>(b) * hidden + d] * w;
}

// Fused residual write + next per-stream RMSNorm: Grid (hc, batch), Block 256.
__global__ void gr_post_residual_rmsnorm_kernel(float* __restrict__ R,
                                                const float* __restrict__ block_out,
                                                const float* __restrict__ inject,
                                                const float* __restrict__ next_gamma,
                                                float* __restrict__ xn_out,
                                                uint32_t hidden,
                                                uint32_t hc,
                                                float eps) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float w = 2.0f * sigmoidf(inject[static_cast<size_t>(b) * hc + c] / static_cast<float>(hc));
    const size_t gamma_base = static_cast<size_t>(c) * hidden;
    const size_t r_base = (static_cast<size_t>(b) * hc + c) * hidden;
    const size_t bo_base = static_cast<size_t>(b) * hidden;

    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float rv = fmaf(block_out[bo_base + d], w, R[r_base + d]);
        R[r_base + d] = rv;
        sum_sq = fmaf(rv, rv, sum_sq);
    }
    __shared__ float smem[8];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(hidden) + eps);
    __syncthreads();
    const float sc = inv_rms;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        xn_out[r_base + d] = R[r_base + d] * sc * next_gamma[gamma_base + d];
    }
}

__global__ void ple_dequant_fp8_kernel(const uint8_t* __restrict__ raw,
                                       float scale,
                                       float* __restrict__ out,
                                       uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fp8_e4m3_to_f32(raw[i]) * scale;
}

// 1 block of 256 threads per (stream c = 0..hc-1, token b = 0..batch-1).
__global__ void ple_gate_broadcast_kernel(const float* __restrict__ key,
                                          const float* __restrict__ query,
                                          const float* __restrict__ val,
                                          float* __restrict__ gated,
                                          uint32_t hidden,
                                          uint32_t hc) {
    const uint32_t c = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(b) * hc + c) * hidden;
    const float* val_b = val + static_cast<size_t>(b) * hidden;
    float dot = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        dot += key[base + d] * query[base + d];
    }
    __shared__ float smem[8];
    dot = warp_sum(dot);
    if ((tid & 31u) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    float total = (tid < 8u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float s_gate;
    if (tid == 0) {
        const float s = total * rsqrtf(static_cast<float>(hidden));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        s_gate = sigmoidf(sgn * mag);
    }
    __syncthreads();
    const float g = s_gate;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        gated[base + d] = val_b[d] * g;
    }
}

__global__ void ple_dilated_conv_residual_kernel(float* __restrict__ hist,
                                                 const float* __restrict__ norm,
                                                 const float* __restrict__ conv_w,
                                                 const float* __restrict__ gated,
                                                 float* __restrict__ R,
                                                 uint32_t hc_dim) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    const float cur = norm[c];
    const float x0 = h[0];  // t - 9
    const float x1 = h[3];  // t - 6
    const float x2 = h[6];  // t - 3
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float sum = x0 * w[0] + x1 * w[1] + x2 * w[2] + cur * w[3];
    const float act = sum * sigmoidf(sum);
    R[c] += gated[c] + act;

    // Shift 9-slot history ring forward by 1
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
    h[8] = cur;
}

// Batched PLE dilated conv1d across `batch` tokens in ONE launch: keeps 9-slot history + 4 weights in registers!
// When snap_base != nullptr, writes post-step-t 9-slot history directly into verify small snapshot slots (0 D2D copies!).
template <bool HasBranch>
__global__ void ple_dilated_conv_residual_window_kernel(float* __restrict__ hist,
                                                        const float* __restrict__ norm,
                                                        const float* __restrict__ conv_w,
                                                        const float* __restrict__ gated,
                                                        float* __restrict__ R,
                                                        uint32_t hc_dim,
                                                        uint32_t batch,
                                                        uint8_t* __restrict__ snap_base,
                                                        uint64_t snap_stride_bytes,
                                                        uint64_t ple_small_off_bytes,
                                                        bool write_hist,
                                                        uint32_t branch_split) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f, f8 = 0.0f;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (uint32_t t = 0u; t < batch; ++t) {
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == branch_split) {
                r0 = f0; r1 = f1; r2 = f2; r3 = f3; r4 = f4; r5 = f5; r6 = f6; r7 = f7; r8 = f8;
            }
        }
        const size_t idx = static_cast<size_t>(t) * hc_dim + c;
        const float cur = norm[idx];
        const float sum = r0 * w0 + r3 * w1 + r6 * w2 + cur * w3;
        const float act = sum * sigmoidf(sum);
        R[idx] += gated[idx] + act;
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == 0u) {
                f0 = r0; f1 = r1; f2 = r2; f3 = r3; f4 = r4; f5 = r5; f6 = r6; f7 = r7; f8 = r8;
            }
        }
        if (snap_base != nullptr && (t + 1u) < batch) {
            float* sh = reinterpret_cast<float*>(
                            snap_base + static_cast<size_t>(t) * snap_stride_bytes + ple_small_off_bytes) +
                        static_cast<size_t>(c) * 9u;
            sh[0] = r0; sh[1] = r1; sh[2] = r2; sh[3] = r3; sh[4] = r4;
            sh[5] = r5; sh[6] = r6; sh[7] = r7; sh[8] = r8;
        }
    }
    if (write_hist) {
        h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
    }
}

__global__ void ple_commit_hist_window_kernel(float* __restrict__ hist,
                                              const float* __restrict__ verify_ple_norm,
                                              uint32_t accepted,
                                              uint32_t hc_dim,
                                              uint32_t branch_b_start) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float* h = hist + static_cast<size_t>(c) * 9u;
    float r0 = h[0], r1 = h[1], r2 = h[2], r3 = h[3], r4 = h[4], r5 = h[5], r6 = h[6], r7 = h[7], r8 = h[8];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
        const float cur = verify_ple_norm[static_cast<size_t>(row) * hc_dim + c];
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = r8; r8 = cur;
    }
    h[0] = r0; h[1] = r1; h[2] = r2; h[3] = r3; h[4] = r4; h[5] = r5; h[6] = r6; h[7] = r7; h[8] = r8;
}

__global__ void gdn_conv_silu_kernel(float* __restrict__ hist,
                                     const float* __restrict__ qkv_in,
                                     const float* __restrict__ conv_w,
                                     float* __restrict__ qkv_out,
                                     uint32_t channels) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    const float v0 = h[0], v1 = h[1], v2 = h[2], v3 = qkv_in[c];
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
    qkv_out[c] = sum * sigmoidf(sum);
    h[0] = v1;
    h[1] = v2;
    h[2] = v3;
}

__global__ void gdn_conv_silu_window_kernel(float* __restrict__ hist,
                                            const float* __restrict__ qkv_in,
                                            const float* __restrict__ conv_w,
                                            float* __restrict__ qkv_out,
                                            uint32_t batch,
                                            uint32_t channels,
                                            uint8_t* __restrict__ snap_base,
                                            uint64_t snap_stride_bytes,
                                            uint64_t conv_small_off_bytes,
                                            bool write_hist,
                                            uint32_t branch_split) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint32_t t = 0; t < batch; ++t) {
        if (branch_split > 0u && t == branch_split) {
            h0 = f0; h1 = f1; h2 = f2;
        }
        const size_t idx = static_cast<size_t>(t) * channels + c;
        const float v = qkv_in[idx];
        const float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, v * w3)));
        qkv_out[idx] = sum * sigmoidf(sum);
        h0 = h1;
        h1 = h2;
        h2 = v;
        if (branch_split > 0u && t == 0u) {
            f0 = h0; f1 = h1; f2 = h2;
        }
        if (snap_base != nullptr && (t + 1u) < batch) {
            float* sh = reinterpret_cast<float*>(
                snap_base + static_cast<size_t>(t) * snap_stride_bytes + conv_small_off_bytes)
                + static_cast<size_t>(c) * 3u;
            sh[0] = h0;
            sh[1] = h1;
            sh[2] = h2;
        }
    }
    if (write_hist) {
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
}

constexpr uint32_t kGdnConvParChunkT = 32u;

// 2D-parallel 4-tap causal conv1d + SiLU for prefill (out-of-place qkv_in != qkv_out).
// Grid: dim3((channels + 255) / 256, n_chunks), Block: 256.
// Bit-exact with gdn_conv_silu_window_kernel! When n_chunks == 1 && update_hist_inline, updates hist inline;
// otherwise gdn_conv_update_hist_tail_kernel commits the final 3 raw rows race-free in a tiny 2nd launch.
__global__ void gdn_conv_silu_prefill_par_kernel(float* __restrict__ hist,
                                                 const float* __restrict__ qkv_in,
                                                 const float* __restrict__ conv_w,
                                                 float* __restrict__ qkv_out,
                                                 uint32_t batch,
                                                 uint32_t channels,
                                                 bool update_hist_inline) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const uint32_t ch = blockIdx.y;
    const uint32_t b0 = ch * kGdnConvParChunkT;
    if (b0 >= batch) return;
    const uint32_t b1 = (b0 + kGdnConvParChunkT < batch) ? (b0 + kGdnConvParChunkT) : batch;

    const float* w = conv_w + static_cast<size_t>(c) * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    float h0, h1, h2;
    if (ch == 0u) {
        const float* h = hist + static_cast<size_t>(c) * 3u;
        h0 = h[0];
        h1 = h[1];
        h2 = h[2];
    } else {
        // ch >= 1 => b0 >= 32 >= 3, so reading the 3 preceding raw rows is always in bounds & coalesced!
        h0 = qkv_in[static_cast<size_t>(b0 - 3u) * channels + c];
        h1 = qkv_in[static_cast<size_t>(b0 - 2u) * channels + c];
        h2 = qkv_in[static_cast<size_t>(b0 - 1u) * channels + c];
    }

    for (uint32_t t = b0; t < b1; ++t) {
        const size_t idx = static_cast<size_t>(t) * channels + c;
        const float v = qkv_in[idx];
        const float sum = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, v * w3)));
        qkv_out[idx] = sum * sigmoidf(sum);
        h0 = h1;
        h1 = h2;
        h2 = v;
    }

    if (update_hist_inline) {
        float* h = hist + static_cast<size_t>(c) * 3u;
        h[0] = h0;
        h[1] = h1;
        h[2] = h2;
    }
}

__global__ void gdn_conv_update_hist_tail_kernel(float* __restrict__ hist,
                                                 const float* __restrict__ qkv_in,
                                                 uint32_t batch,
                                                 uint32_t channels) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + static_cast<size_t>(c) * 3u;
    h[0] = qkv_in[static_cast<size_t>(batch - 3u) * channels + c];
    h[1] = qkv_in[static_cast<size_t>(batch - 2u) * channels + c];
    h[2] = qkv_in[static_cast<size_t>(batch - 1u) * channels + c];
}

__global__ void gdn_commit_conv_hist_all_layers_kernel(float* __restrict__ hist_base,
                                                       uint64_t hist_layer_stride_floats,
                                                       const float* __restrict__ verify_conv_in,
                                                       uint32_t max_window,
                                                       uint32_t accepted,
                                                       uint32_t channels,
                                                       uint32_t branch_b_start) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t g = blockIdx.y;
    if (c >= channels) return;
    float* h = hist_base + static_cast<size_t>(g) * hist_layer_stride_floats + static_cast<size_t>(c) * 3u;
    const float* in_layer = verify_conv_in + static_cast<size_t>(g) * max_window * channels;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    for (uint32_t t = 0u; t < accepted; ++t) {
        const uint32_t row = (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
        const float v = in_layer[static_cast<size_t>(row) * channels + c];
        h0 = h1;
        h1 = h2;
        h2 = v;
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

// Blocks 0..h_k-1 normalize Q heads; blocks h_k..2*h_k-1 normalize K heads; block 2*h_k computes gate & beta.
__global__ void gdn_preprocess_kernel(float* __restrict__ q,
                                      float* __restrict__ k,
                                      const float* __restrict__ alpha,
                                      const float* __restrict__ beta_in,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ a_negexp,
                                      float* __restrict__ gate_out,
                                      float* __restrict__ beta_out,
                                      uint32_t h_k,
                                      uint32_t h_v,
                                      uint32_t head_dim,
                                      float eps) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (bid < 2u * h_k) {
        float* row = (bid < h_k) ? (q + static_cast<size_t>(bid) * head_dim)
                                 : (k + static_cast<size_t>(bid - h_k) * head_dim);
        const float x = (tid < head_dim) ? row[tid] : 0.0f;
        float sum_sq = x * x;
        __shared__ float smem[4];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 4u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_norm;
        if (tid == 0) inv_norm = rsqrtf(total + eps);
        __syncthreads();
        if (tid < head_dim) row[tid] = x * inv_norm;
    } else if (tid < h_v) {
        beta_out[tid] = sigmoidf(beta_in[tid]);
        const float v = alpha[tid] + dt_bias[tid];
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        gate_out[tid] = sp * a_negexp[tid];
    }
}

__global__ void gdn_preprocess_window_kernel(float* __restrict__ qkv,
                                             const float* __restrict__ alpha,
                                             const float* __restrict__ beta_in,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a_negexp,
                                             float* __restrict__ gate_out,
                                             float* __restrict__ beta_out,
                                             uint32_t qkv_stride,
                                             uint32_t key_dim,
                                             uint32_t h_k,
                                             uint32_t h_v,
                                             uint32_t head_dim,
                                             float eps) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (bid < 2u * h_k) {
        float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        float* row = (bid < h_k) ? (qt + static_cast<size_t>(bid) * head_dim)
                                 : (qt + key_dim + static_cast<size_t>(bid - h_k) * head_dim);
        const float x = (tid < head_dim) ? row[tid] : 0.0f;
        float sum_sq = x * x;
        __shared__ float smem[4];
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        const float total = smem[0] + smem[1] + smem[2] + smem[3];
        const float inv_norm = rsqrtf(total + eps);
        if (tid < head_dim) row[tid] = x * inv_norm;
    } else if (tid < h_v) {
        const size_t off = static_cast<size_t>(t) * h_v + tid;
        const float a = alpha[off];
        const float b = beta_in[off];
        beta_out[off] = sigmoidf(b);
        const float v = a + dt_bias[tid];
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        gate_out[off] = sp * a_negexp[tid];
    }
}

// Coalesced 1-block-per-head GDN recurrent step (dim3(128, 4) = 512 threads):
// State layout: [h_v, 128(row), 128(col)]. Adjacent threads (col=0..127) access contiguous floats
// -> 100% coalesced 128-byte GDDR7 cache lines (8x less memory traffic than strided col-per-warp!).
__global__ __launch_bounds__(512, 2) void gdn_recurrent_step_kernel(float* __restrict__ state,
                                                                    const float* __restrict__ q,
                                                                    const float* __restrict__ k,
                                                                    const float* __restrict__ v,
                                                                    const float* __restrict__ gate,
                                                                    const float* __restrict__ beta,
                                                                    float* __restrict__ attn_out,
                                                                    uint32_t ratio_v_per_k) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t rg = threadIdx.y;
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[S];
    __shared__ float smem_kv[4][S];
    __shared__ float smem_attn[4][S];

    if (rg == 0) smem_q[col] = q[static_cast<size_t>(qh) * S + col];
    else if (rg == 1) smem_k[col] = k[static_cast<size_t>(qh) * S + col];
    else if (rg == 2) smem_v[col] = v[static_cast<size_t>(head) * S + col];
    __syncthreads();

    float* head_state = state + static_cast<size_t>(head) * S * S;
    float s_reg[32];
    float kv_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        const float sv = head_state[static_cast<size_t>(row_base + r) * S + col];
        s_reg[r] = sv;
        kv_part = fmaf(sv, smem_k[row_base + r], kv_part);
    }
    smem_kv[rg][col] = kv_part;
    __syncthreads();

    const float g_val = expf(gate[head]);
    const float b_val = beta[head];
    const float kv_col = smem_kv[0][col] + smem_kv[1][col] + smem_kv[2][col] + smem_kv[3][col];
    const float delta_col = (smem_v[col] - g_val * kv_col) * b_val;

    float attn_part = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
        head_state[static_cast<size_t>(row_base + r) * S + col] = nv;
        attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
    }
    smem_attn[rg][col] = attn_part;
    __syncthreads();

    if (rg == 0) {
        const float attn_col = smem_attn[0][col] + smem_attn[1][col] + smem_attn[2][col] + smem_attn[3][col];
        attn_out[static_cast<size_t>(head) * S + col] = attn_col * 0.08838834764831844f;
    }
}

// Coalesced + Fused-RMSNorm-Gate Batched GDN Recurrent Window:
// Grid: (h_v), Block: (128, 4) = 512 threads/block.
// 1. Loads state[head][0..127][col] ONCE with 100% coalesced 128B GDDR7 cache lines into 32 registers/thread.
// 2. Runs all `batch` recurrent steps in registers (with smem Q/K/V reuse).
// 3. When z != nullptr && gamma != nullptr, fuses RMSNorm(o)*gamma*sigmoid(z) directly into `out` (zero intermediate traffic!).
// 4. Stores state back ONCE with 100% coalesced 128B writes.
__global__ __launch_bounds__(512, 2) void gdn_recurrent_window_kernel(float* __restrict__ state,
                                                                      const float* __restrict__ qkv,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ out,
                                                                      const float* __restrict__ z,
                                                                      const float* __restrict__ gamma,
                                                                      float eps,
                                                                      uint32_t batch,
                                                                      uint32_t qkv_stride,
                                                                      uint32_t key_dim,
                                                                      uint32_t h_v,
                                                                      uint32_t ratio_v_per_k,
                                                                      bool write_state) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x;
    const uint32_t col = threadIdx.x;
    const uint32_t rg = threadIdx.y;
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[S];
    __shared__ float smem_kv[4][S];
    __shared__ float smem_attn[4][S];
    __shared__ float smem_norm[4];

    float* head_state = state + static_cast<size_t>(head) * S * S;
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    const bool fuse_norm_gate = (out != nullptr && z != nullptr && gamma != nullptr);
    const float gamma_col = fuse_norm_gate ? gamma[col] : 0.0f;

    for (uint32_t t = 0; t < batch; ++t) {
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        if (rg == 0) smem_q[col] = qt[static_cast<size_t>(qh) * S + col];
        else if (rg == 1) smem_k[col] = qt[key_dim + static_cast<size_t>(qh) * S + col];
        else if (rg == 2) smem_v[col] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][col] = kv_part;
        __syncthreads();

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];
        const float kv_col = smem_kv[0][col] + smem_kv[1][col] + smem_kv[2][col] + smem_kv[3][col];
        const float delta_col = (smem_v[col] - g_val * kv_col) * b_val;

        float attn_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
            s_reg[r] = nv;
            if (out != nullptr) attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
        }

        if (out != nullptr) {
            smem_attn[rg][col] = attn_part;
            __syncthreads();
            float o_col = 0.0f;
            if (rg == 0) {
                o_col = (smem_attn[0][col] + smem_attn[1][col] + smem_attn[2][col] + smem_attn[3][col])
                        * 0.08838834764831844f;
                if (fuse_norm_gate) {
                    const float sq = warp_sum(o_col * o_col);
                    if ((col & 31u) == 0) smem_norm[col >> 5] = sq;
                } else {
                    out[(static_cast<size_t>(t) * h_v + head) * S + col] = o_col;
                }
            }
            if (fuse_norm_gate) {
                __syncthreads();
                if (rg == 0) {
                    const float total = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
                    const float inv_rms = rsqrtf(total * (1.0f / 128.0f) + eps);
                    const size_t base = (static_cast<size_t>(t) * h_v + head) * S + col;
                    out[base] = (o_col * inv_rms * gamma_col) * sigmoidf(z[base]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
        }
    }
}

// Stage 3B + Top-3 Branching Tree: 4-CTA/head Batched GDN Recurrent Window.
// Templated on HasBranch so linear verify (HasBranch=false) keeps exact 2 KB smem & zero overhead,
// while 2-branch tree verify (HasBranch=true) forks at t==0 using 16 KB smem_fork (still 4 blocks/SM!).
template <bool HasBranch>
__global__ __launch_bounds__(128, 4) void gdn_recurrent_window_4cta_kernel(float* __restrict__ state,
                                                                           const float* __restrict__ qkv,
                                                                           const float* __restrict__ gate,
                                                                           const float* __restrict__ beta,
                                                                           float* __restrict__ raw_out,
                                                                           uint32_t batch,
                                                                           uint32_t qkv_stride,
                                                                           uint32_t key_dim,
                                                                           uint32_t h_v,
                                                                           uint32_t ratio_v_per_k,
                                                                           bool write_state,
                                                                           uint32_t branch_split) {
    constexpr uint32_t S = 128u;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t ctile = blockIdx.x & 3u;
    const uint32_t c_local = threadIdx.x;  // 0..31
    const uint32_t col = ctile * 32u + c_local;
    const uint32_t rg = threadIdx.y;       // 0..3
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_q[S];
    __shared__ float smem_k[S];
    __shared__ float smem_v[32];
    __shared__ float smem_kv[4][32];
    __shared__ float smem_attn[4][32];
    __shared__ float smem_fork[HasBranch ? 32 : 1][HasBranch ? 4 : 1][HasBranch ? 32 : 1];

    float* head_state = state + static_cast<size_t>(head) * S * S;
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    for (uint32_t t = 0; t < batch; ++t) {
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == branch_split) {
#pragma unroll
                for (uint32_t r = 0; r < 32u; ++r) {
                    s_reg[r] = smem_fork[r][rg][c_local];
                }
            }
        }
        const float* qt = qkv + static_cast<size_t>(t) * qkv_stride;
        if (raw_out != nullptr) {
            smem_q[row_base + c_local] = qt[static_cast<size_t>(qh) * S + row_base + c_local];
        }
        smem_k[row_base + c_local] = qt[key_dim + static_cast<size_t>(qh) * S + row_base + c_local];
        if (rg == 0) smem_v[c_local] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][c_local] = kv_part;
        __syncthreads();

        const float g_val = expf(gate[static_cast<size_t>(t) * h_v + head]);
        const float b_val = beta[static_cast<size_t>(t) * h_v + head];
        const float kv_col = smem_kv[0][c_local] + smem_kv[1][c_local] + smem_kv[2][c_local] + smem_kv[3][c_local];
        const float delta_col = (smem_v[c_local] - g_val * kv_col) * b_val;

        float attn_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            const float nv = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
            s_reg[r] = nv;
            if (raw_out != nullptr) attn_part = fmaf(nv, smem_q[row_base + r], attn_part);
        }
        if constexpr (HasBranch) {
            if (branch_split > 0u && t == 0u) {
#pragma unroll
                for (uint32_t r = 0; r < 32u; ++r) {
                    smem_fork[r][rg][c_local] = s_reg[r];
                }
            }
        }

        if (raw_out != nullptr) {
            smem_attn[rg][c_local] = attn_part;
            __syncthreads();
            if (rg == 0) {
                const float o_col = (smem_attn[0][c_local] + smem_attn[1][c_local] +
                                     smem_attn[2][c_local] + smem_attn[3][c_local]) * 0.08838834764831844f;
                raw_out[(static_cast<size_t>(t) * h_v + head) * S + col] = o_col;
            }
        }
        if (t + 1u < batch) __syncthreads();
    }

    if (write_state) {
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
        }
    }
}

// Single-launch 4-CTA/head ReplaySSM deferred commit across all 30 GDN layers!
// Grid: (4 * h_v, num_gdn_layers), Block: (32, 4) = 128 threads (4 blocks/SM, 100% coalesced 128B warp R/W!).
__global__ __launch_bounds__(128, 4) void gdn_commit_all_layers_kernel(float* __restrict__ state_base,
                                                                       uint64_t state_layer_stride_floats,
                                                                       const float* __restrict__ verify_qkv,
                                                                       const float* __restrict__ verify_gate,
                                                                       const float* __restrict__ verify_beta,
                                                                       uint32_t max_window,
                                                                       uint32_t accepted,
                                                                       uint32_t qkv_stride,
                                                                       uint32_t key_dim,
                                                                       uint32_t h_v,
                                                                       uint32_t ratio_v_per_k,
                                                                       uint32_t branch_b_start) {
    constexpr uint32_t S = 128u;
    const uint32_t g = blockIdx.y;
    const uint32_t head = blockIdx.x >> 2;
    const uint32_t ctile = blockIdx.x & 3u;
    const uint32_t c_local = threadIdx.x;  // 0..31
    const uint32_t col = ctile * 32u + c_local;
    const uint32_t rg = threadIdx.y;       // 0..3
    const uint32_t row_base = rg * 32u;
    const uint32_t qh = head / ratio_v_per_k;

    __shared__ float smem_k[S];
    __shared__ float smem_v[32];
    __shared__ float smem_kv[4][32];

    float* head_state = state_base + static_cast<size_t>(g) * state_layer_stride_floats
                      + static_cast<size_t>(head) * S * S;
    float s_reg[32];
#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        s_reg[r] = head_state[static_cast<size_t>(row_base + r) * S + col];
    }

    const float* qkv_layer = verify_qkv + static_cast<size_t>(g) * max_window * qkv_stride;
    const float* gate_layer = verify_gate + static_cast<size_t>(g) * max_window * h_v;
    const float* beta_layer = verify_beta + static_cast<size_t>(g) * max_window * h_v;

    for (uint32_t t = 0; t < accepted; ++t) {
        const uint32_t row = (t == 0u || branch_b_start == 0u) ? t : (branch_b_start + t - 1u);
        const float* qt = qkv_layer + static_cast<size_t>(row) * qkv_stride;
        // All 128 threads cooperatively load the 128-element K vector (4 warps x 32!)
        smem_k[row_base + c_local] = qt[key_dim + static_cast<size_t>(qh) * S + row_base + c_local];
        if (rg == 0) smem_v[c_local] = qt[2u * key_dim + static_cast<size_t>(head) * S + col];
        __syncthreads();

        float kv_part = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            kv_part = fmaf(s_reg[r], smem_k[row_base + r], kv_part);
        }
        smem_kv[rg][c_local] = kv_part;
        __syncthreads();

        const float g_val = expf(gate_layer[static_cast<size_t>(row) * h_v + head]);
        const float b_val = beta_layer[static_cast<size_t>(row) * h_v + head];
        const float kv_col = smem_kv[0][c_local] + smem_kv[1][c_local] + smem_kv[2][c_local] + smem_kv[3][c_local];
        const float delta_col = (smem_v[c_local] - g_val * kv_col) * b_val;

#pragma unroll
        for (uint32_t r = 0; r < 32u; ++r) {
            s_reg[r] = fmaf(smem_k[row_base + r], delta_col, g_val * s_reg[r]);
        }
        if (t + 1u < accepted) __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0; r < 32u; ++r) {
        head_state[static_cast<size_t>(row_base + r) * S + col] = s_reg[r];
    }
}

// 1 block of 128 threads per (value head h = blockIdx.x, token b = blockIdx.y).
__global__ void gdn_out_norm_gate_kernel(const float* __restrict__ attn,
                                         const float* __restrict__ z,
                                         const float* __restrict__ gamma,
                                         float* __restrict__ out,
                                         uint32_t h_v,
                                         uint32_t head_dim,
                                         float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(b) * h_v + h) * head_dim;
    const float x = (tid < head_dim) ? attn[base + tid] : 0.0f;
    float sum_sq = x * x;
    __shared__ float smem[4];
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
    __syncthreads();
    float total = (tid < 4u) ? smem[tid] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    __syncthreads();
    if (tid < head_dim) {
        const float norm_x = x * inv_rms * gamma[tid];
        out[base + tid] = norm_x * sigmoidf(z[base + tid]);
    }
}

// ============================================================================
// Chunk-64 32x32 Schur-Complement WY GDN Prefill (Blackwell / Ampere / Ada)
//   - gdn_wy_prep_kernel:          Grid (h_v, n_chunks), Block 128, 33.5 KiB SMEM, 0 spills
//   - gdn_wy_state_and_out_kernel: Grid (h_v, 4),        Block 256, 28.9 KiB SMEM, 0 spills
// Preserves Extensa's global FP32 state layout [h_v, K=128, V=128] via coalesced SMEM
// transpose once on load and once on store per prefill tile.
// ============================================================================
struct GdnWyScratchLayout {
    uint32_t n_chunks{0};
    uint32_t c_pad{0};
    uint64_t off_W{0};
    uint64_t off_U{0};
    uint64_t off_Q{0};
    uint64_t off_K{0};
    uint64_t off_M{0};
    uint64_t off_G{0};
    uint64_t total_bytes{0};

    static GdnWyScratchLayout compute(uint32_t batch, uint32_t h_v) {
        GdnWyScratchLayout L{};
        if (batch == 0u || h_v == 0u) return L;
        L.n_chunks = (batch + 63u) / 64u;
        L.c_pad = L.n_chunks * 64u;
        auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
        const uint64_t mat_bytes = static_cast<uint64_t>(h_v) * L.c_pad * 128ull * sizeof(__nv_bfloat16);
        const uint64_t mqk_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * 64ull * 64ull * sizeof(__nv_bfloat16);
        const uint64_t gl_bytes = static_cast<uint64_t>(h_v) * L.n_chunks * sizeof(float);
        uint64_t off = 0;
        L.off_W = off; off = align256(off + mat_bytes);
        L.off_U = off; off = align256(off + mat_bytes);
        L.off_Q = off; off = align256(off + mat_bytes);
        L.off_K = off; off = align256(off + mat_bytes);
        L.off_M = off; off = align256(off + mqk_bytes);
        L.off_G = off; off = align256(off + gl_bytes);
        L.total_bytes = off;
        return L;
    }
};

union GdnWyPrepSmem {
    struct QkView {
        alignas(16) __nv_bfloat16 s_q[64][132];   // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_k[64][132];   // 16,896 B (offset 16,896)
    } qk;
    struct AkView {
        alignas(16) float         s_A[64][66];    // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_k2[64][132];  // 16,896 B (offset 16,896)
    } ak;
    struct InvView {
        alignas(16) float         s_A2[64][66];   // 16,896 B (offset 0)
        alignas(16) float         s_T[64][66];    // 16,896 B (offset 16,896)
    } inv;
    struct SchurView {
        alignas(16) __nv_bfloat16 s_T00t[32][34]; //  2,176 B
        alignas(16) __nv_bfloat16 s_T11[32][34];  //  2,176 B
        alignas(16) __nv_bfloat16 s_A10[32][34];  //  2,176 B
        alignas(16) __nv_bfloat16 s_Bt[32][34];   //  2,176 B (8,704 B total <= 16,896 B)
        alignas(16) uint8_t       pad_to_16896[16896 - 8704];
        alignas(16) float         s_T_keep[64][66]; // EXACT offset 16,896!
    } schur;
    struct MmView {
        alignas(16) __nv_bfloat16 s_x[64][132];   // 16,896 B (offset 0)
        alignas(16) __nv_bfloat16 s_Tbf[64][68];  //  8,704 B (offset 16,896)
    } mm;
};

static_assert(sizeof(GdnWyPrepSmem) == 33792u, "GdnWyPrepSmem must stay 33,792 B");
static_assert(offsetof(GdnWyPrepSmem::QkView, s_k) == 16896u, "QkView::s_k offset");
static_assert(offsetof(GdnWyPrepSmem::AkView, s_k2) == 16896u, "AkView::s_k2 offset");
static_assert(offsetof(GdnWyPrepSmem::InvView, s_T) == 16896u, "InvView::s_T offset");
static_assert(offsetof(GdnWyPrepSmem::SchurView, s_T_keep) == 16896u, "SchurView::s_T_keep offset");
static_assert(offsetof(GdnWyPrepSmem::MmView, s_Tbf) == 16896u, "MmView::s_Tbf offset");

__global__ __launch_bounds__(128, 2) void gdn_wy_prep_kernel(
    const float* __restrict__ qkv,         // [batch, qkv_stride] (post-conv FP32, pre-L2-norm)
    const float* __restrict__ alpha,       // [batch, h_v] (raw a)
    const float* __restrict__ beta_in,     // [batch, h_v] (raw b)
    const float* __restrict__ dt_bias,     // [h_v]
    const float* __restrict__ a_negexp,    // [h_v] (-exp(A_log))
    __nv_bfloat16* __restrict__ W_chunk,   // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ U_tilde,   // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ Q_scaled,  // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ K_scaled,  // [h_v, c_pad, 128]
    __nv_bfloat16* __restrict__ M_qk,      // [h_v, n_chunks, 64, 64]
    float* __restrict__ G_last,            // [h_v, n_chunks]
    uint32_t batch,
    uint32_t c_pad,
    uint32_t n_chunks,
    uint32_t qkv_stride,
    uint32_t key_dim,
    uint32_t h_v,
    uint32_t ratio_v_per_k,
    float eps
) {
    __shared__ GdnWyPrepSmem sm;
    __shared__ float s_beta[64];
    __shared__ float s_G[64];

    const uint32_t vh = blockIdx.x;
    const uint32_t ch = blockIdx.y;
    const uint32_t kh = vh / ratio_v_per_k;
    const uint32_t b0 = ch * 64u;
    if (b0 >= batch) return;
    const int nb = (batch - b0 < 64u) ? static_cast<int>(batch - b0) : 64;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const float nA = a_negexp[vh];
    const float dtb = dt_bias[vh];
    constexpr float kQScale = 0.08838834764831844f;

    // 1. Load FP32 Q, K from post-conv qkv, L2-normalize (+ kQScale on Q), compute beta & g_t.
    for (int t = wid; t < 64; t += 4) {
        if (t < nb) {
            const float* row = qkv + static_cast<size_t>(b0 + t) * qkv_stride;
            const float4 qv = reinterpret_cast<const float4*>(row + static_cast<size_t>(kh) * 128u)[lane];
            const float4 kv = reinterpret_cast<const float4*>(row + key_dim + static_cast<size_t>(kh) * 128u)[lane];
            float qsq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
            float ksq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
            qsq = warp_sum(qsq);
            ksq = warp_sum(ksq);
            const float qi = rsqrtf(qsq + eps) * kQScale;
            const float ki = rsqrtf(ksq + eps);
            const __nv_bfloat162 qout0 = __floats2bfloat162_rn(qv.x * qi, qv.y * qi);
            const __nv_bfloat162 qout1 = __floats2bfloat162_rn(qv.z * qi, qv.w * qi);
            const __nv_bfloat162 kout0 = __floats2bfloat162_rn(kv.x * ki, kv.y * ki);
            const __nv_bfloat162 kout1 = __floats2bfloat162_rn(kv.z * ki, kv.w * ki);
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&qout0), *reinterpret_cast<const uint32_t*>(&qout1));
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&kout0), *reinterpret_cast<const uint32_t*>(&kout1));
            if (lane == 0) {
                const size_t off = static_cast<size_t>(b0 + t) * h_v + vh;
                const float b_raw = beta_in[off];
                const float a_raw = alpha[off];
                s_beta[t] = sigmoidf(b_raw);
                const float sp_in = a_raw + dtb;
                const float sp = (sp_in > 20.0f) ? sp_in : log1pf(expf(sp_in));
                s_G[t] = nA * sp;
            }
        } else {
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(0u, 0u);
            if (lane == 0) {
                s_beta[t] = 0.0f;
                s_G[t] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < nb; ++t) {
            acc += s_G[t];
            s_G[t] = acc;
        }
        const float gl = acc;
        for (int t = nb; t < 64; ++t) s_G[t] = gl;
        G_last[static_cast<size_t>(vh) * n_chunks + ch] = expf(gl);
    }
    __syncthreads();

    const float G_end = s_G[nb - 1];
    const size_t head_tok_off = static_cast<size_t>(vh) * c_pad + b0;

    // 2. Write Q_scaled, K_scaled, and K_be (staged into W_chunk).
    for (int t = wid; t < 64; t += 4) {
        const float eg = (t < nb) ? expf(s_G[t]) : 0.0f;
        const float egl = (t < nb) ? expf(G_end - s_G[t]) : 0.0f;
        const float be = (t < nb) ? (s_beta[t] * eg) : 0.0f;
        const uint2 q2 = reinterpret_cast<const uint2*>(&sm.qk.s_q[t][0])[lane];
        const uint2 k2 = reinterpret_cast<const uint2*>(&sm.qk.s_k[t][0])[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
        const float2 qf0 = __bfloat1622float2(qp[0]);
        const float2 qf1 = __bfloat1622float2(qp[1]);
        const float2 kf0 = __bfloat1622float2(kp[0]);
        const float2 kf1 = __bfloat1622float2(kp[1]);
        const __nv_bfloat162 qs0 = __floats2bfloat162_rn(qf0.x * eg, qf0.y * eg);
        const __nv_bfloat162 qs1 = __floats2bfloat162_rn(qf1.x * eg, qf1.y * eg);
        const __nv_bfloat162 ks0 = __floats2bfloat162_rn(kf0.x * egl, kf0.y * egl);
        const __nv_bfloat162 ks1 = __floats2bfloat162_rn(kf1.x * egl, kf1.y * egl);
        const __nv_bfloat162 kb0 = __floats2bfloat162_rn(kf0.x * be, kf0.y * be);
        const __nv_bfloat162 kb1 = __floats2bfloat162_rn(kf1.x * be, kf1.y * be);
        reinterpret_cast<uint2*>(Q_scaled + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&qs0), *reinterpret_cast<const uint32_t*>(&qs1));
        reinterpret_cast<uint2*>(K_scaled + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&ks0), *reinterpret_cast<const uint32_t*>(&ks1));
        reinterpret_cast<uint2*>(W_chunk + (head_tok_off + t) * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
    }

    // 3. Causal intra-chunk attention matrix M_qk[64, 64] = (Q @ K^T) * exp(G[r] - G[c]) for c <= r.
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo];
        const float G_hi = s_G[r_hi];
        __nv_bfloat16* mqk_base = M_qk + (static_cast<size_t>(vh) * n_chunks + ch) * 64u * 64u;
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 <= r0 + 15) {
#pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int ko = ki * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + t4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + t4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + t4 * 2]);
                    const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
                }
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            const float v0 = (r_lo < nb && col0 <= r_lo) ? (d0 * expf(G_lo - s_G[col0])) : 0.0f;
            const float v1 = (r_lo < nb && col1 <= r_lo) ? (d1 * expf(G_lo - s_G[col1])) : 0.0f;
            const float v2 = (r_hi < nb && col0 <= r_hi) ? (d2 * expf(G_hi - s_G[col0])) : 0.0f;
            const float v3 = (r_hi < nb && col1 <= r_hi) ? (d3 * expf(G_hi - s_G[col1])) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_lo * 64 + col0) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_hi * 64 + col0) = __floats2bfloat162_rn(v2, v3);
        }
    }
    __syncthreads();

    // 4. Strictly lower-triangular A[64, 64] into sm.ak.s_A (reuses s_q slot while s_k2 aliases s_k).
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo];
        const float G_hi = s_G[r_hi];
        const float B_lo = s_beta[r_lo];
        const float B_hi = s_beta[r_hi];
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            const int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 < r0 + 15) {
#pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int ko = ki * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + t4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + t4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + t4 * 2]);
                    const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
                }
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.ak.s_A[r_lo][col0] = (r_lo < nb && col0 < r_lo) ? (B_lo * expf(G_lo - s_G[col0]) * d0) : 0.0f;
            sm.ak.s_A[r_lo][col1] = (r_lo < nb && col1 < r_lo) ? (B_lo * expf(G_lo - s_G[col1]) * d1) : 0.0f;
            sm.ak.s_A[r_hi][col0] = (r_hi < nb && col0 < r_hi) ? (B_hi * expf(G_hi - s_G[col0]) * d2) : 0.0f;
            sm.ak.s_A[r_hi][col1] = (r_hi < nb && col1 < r_hi) ? (B_hi * expf(G_hi - s_G[col1]) * d3) : 0.0f;
        }
    }
    __syncthreads();

    // 5. Parallel 32x32 Schur-Complement inversion T = (I + A)^-1.
    //    Step 5a: Invert T_00 (threads 0..31) & T_11 (threads 32..63) in parallel; zero T_01 (threads 64..127).
    if (tid < 32) {
        const int s = tid;
        const int nb0 = (nb < 32) ? nb : 32;
        for (int t = 0; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb0) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb0; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = (s + 1 > nb0 ? s + 1 : nb0); t < 32; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else if (tid < 64) {
        const int s = tid;
        for (int t = 32; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = (s + 1 > nb ? s + 1 : nb); t < 64; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else {
        const int idx0 = tid - 64;
        for (int i = idx0; i < 32 * 32; i += 64) {
            sm.inv.s_T[i >> 5][32 + (i & 31)] = 0.0f;
        }
    }
    __syncthreads();

    // Step 5b: Stage A_10[32, 32] in registers before reusing s_A2 as sm.schur (s_T_keep untouched!).
    float a10_reg[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        a10_reg[k] = sm.inv.s_A2[32 + (idx >> 5)][idx & 31];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        const int r = idx >> 5;
        const int c = idx & 31;
        sm.schur.s_A10[r][c] = __float2bfloat16(a10_reg[k]);
        sm.schur.s_T00t[c][r] = __float2bfloat16(sm.schur.s_T_keep[r][c]);
        sm.schur.s_T11[r][c] = __float2bfloat16(sm.schur.s_T_keep[32 + r][32 + c]);
    }
    __syncthreads();

    // Step 5c: B = A_10 @ T_00 via Tensor Cores -> store B^T into sm.schur.s_Bt.
    {
        const int r0 = (wid >> 1) * 16;
        const int c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + 8 + t4 * 2]);
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.schur.s_Bt[col0][r_lo] = __float2bfloat16(d0);
            sm.schur.s_Bt[col1][r_lo] = __float2bfloat16(d1);
            sm.schur.s_Bt[col0][r_hi] = __float2bfloat16(d2);
            sm.schur.s_Bt[col1][r_hi] = __float2bfloat16(d3);
        }
    }
    __syncthreads();

    // Step 5d: T_10 = -T_11 @ B -> write into s_T_keep[32..63][0..31].
    {
        const int r0 = (wid >> 1) * 16;
        const int c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp;
        const int r_hi = r0 + grp + 8;
#pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            const int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + 8 + t4 * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + 8 + t4 * 2]);
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0m, b1m);
            }
            const int col0 = c0 + t4 * 2;
            const int col1 = col0 + 1;
            sm.schur.s_T_keep[32 + r_lo][col0] = (32 + r_lo < nb) ? -d0 : 0.0f;
            sm.schur.s_T_keep[32 + r_lo][col1] = (32 + r_lo < nb) ? -d1 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col0] = (32 + r_hi < nb) ? -d2 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col1] = (32 + r_hi < nb) ? -d3 : 0.0f;
        }
    }
    __syncthreads();

    // Compact FP32 s_T -> BF16 sm.mm.s_Tbf (via sm.mm.s_x so offset-16896 copy is race-free).
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5;
        const int c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_x[r][c2]) =
            __floats2bfloat162_rn(sm.inv.s_T[r][c2], sm.inv.s_T[r][c2 + 1]);
    }
    __syncthreads();
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5;
        const int c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_Tbf[r][c2]) =
            *reinterpret_cast<const __nv_bfloat162*>(&sm.mm.s_x[r][c2]);
    }
    __syncthreads();

    // 6. WY Factors: W_chunk = T @ K_be (pass=0), U_tilde = T @ (beta * V) (pass=1).
    for (int pass = 0; pass < 2; ++pass) {
        for (int dh = 0; dh < 2; ++dh) {
            for (int t = wid; t < 64; t += 4) {
                if (pass == 0) {
                    const __nv_bfloat162 v2 = reinterpret_cast<const __nv_bfloat162*>(
                        W_chunk + (head_tok_off + t) * 128u + dh * 64)[lane];
                    sm.mm.s_x[lane * 2 + 0][t] = v2.x;
                    sm.mm.s_x[lane * 2 + 1][t] = v2.y;
                } else if (t < nb) {
                    const float* vrow = qkv + static_cast<size_t>(b0 + t) * qkv_stride
                                      + 2u * key_dim + static_cast<size_t>(vh) * 128u + dh * 64;
                    const float bt = s_beta[t];
                    const float2 vf = *reinterpret_cast<const float2*>(vrow + lane * 2);
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(vf.x * bt);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(vf.y * bt);
                } else {
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(0.0f);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(0.0f);
                }
            }
            __syncthreads();

            const int r0 = wid * 16;
            const int r_lo = r0 + grp;
            const int r_hi = r0 + grp + 8;
            __nv_bfloat16* dst_base = (pass == 0) ? W_chunk : U_tilde;
#pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                const int d0 = nc * 8;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    const int ko = ki * 16;
                    if (ko > r0 + 15) break;
                    const uint32_t ta0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + t4 * 2]);
                    const uint32_t ta1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + t4 * 2]);
                    const uint32_t ta2 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + 8 + t4 * 2]);
                    const uint32_t ta3 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + 8 + t4 * 2]);
                    const uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + t4 * 2]);
                    const uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(a0, a1, a2, a3, ta0, ta1, ta2, ta3, xb0, xb1);
                }
                const int col = dh * 64 + d0 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_lo) * 128u + col) =
                    __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_hi) * 128u + col) =
                    __floats2bfloat162_rn(a2, a3);
            }
            __syncthreads();
        }
    }
}

// Stage 2: V_TILE=32 WY State Carry & Output.
// Grid: dim3(h_v, 4), Block: 256 (8 warps = 2 V-halves of 16 dims x 4 warps).
// SMEM: 8,448 + 4,224 + 16,896 = 29,568 B (28.9 KiB <= 48 KiB; 3 CTAs/SM on RTX 5060).
__global__ __launch_bounds__(256, 3) void gdn_wy_state_and_out_kernel(
    const __nv_bfloat16* __restrict__ W_chunk,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ Q_scaled,
    const __nv_bfloat16* __restrict__ K_scaled,
    const __nv_bfloat16* __restrict__ M_qk,
    const float* __restrict__ G_last,
    float* __restrict__ state,          // [h_v, K=128, V=128] (Extensa layout!)
    float* __restrict__ out,            // [batch, h_v * 128] FP32 (optional; nullptr for state-only)
    uint32_t batch,
    uint32_t c_pad,
    uint32_t n_chunks,
    uint32_t h_v,
    bool write_state
) {
    __shared__ alignas(16) __nv_bfloat16 s_S[2][16][132];   //  8,448 B
    __shared__ alignas(16) __nv_bfloat16 s_Ut[2][16][66];   //  4,224 B
    union {
        alignas(16) __nv_bfloat16 s_Kt[128][66];            // 16,896 B
        alignas(16) float         s_trans[128][33];         // 16,896 B (coalesced [K,V] <-> [V,K] transpose)
    } __shared__ u_kt;

    if (n_chunks == 0u) return;

    const uint32_t vh = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int vh_loc = wid >> 2;  // 0..1
    const int wid4 = wid & 3;     // 0..3
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int v_tile_base = static_cast<int>(blockIdx.y) * 32;
    const int v0 = v_tile_base + vh_loc * 16;
    const int v_lo_loc = vh_loc * 16 + grp;
    const int v_hi_loc = v_lo_loc + 8;

    // 1. Coalesced load of Extensa state[vh, K=0..127, V=v_tile_base..v_tile_base+31] -> transposed S[4][4]
    float* head_state = state + static_cast<size_t>(vh) * 128u * 128u + v_tile_base;
#pragma unroll
    for (int k = wid; k < 128; k += 8) {
        u_kt.s_trans[k][lane] = head_state[static_cast<size_t>(k) * 128u + lane];
    }
    __syncthreads();

    float S[4][4];
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int kc = wid4 * 32 + kt * 8 + t4 * 2;
        S[kt][0] = u_kt.s_trans[kc][v_lo_loc];
        S[kt][1] = u_kt.s_trans[kc + 1][v_lo_loc];
        S[kt][2] = u_kt.s_trans[kc][v_hi_loc];
        S[kt][3] = u_kt.s_trans[kc + 1][v_hi_loc];
    }
    __syncthreads();

    const size_t head_tok_base = static_cast<size_t>(vh) * c_pad;
    const int r0 = wid4 * 16;
    const int r_lo = r0 + grp;
    const int r_hi = r0 + grp + 8;

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t b0 = ch * 64u;
        const int nb = (batch - b0 < 64u) ? static_cast<int>(batch - b0) : 64;

        // Stage BF16 copy of S[V_half=16, K=128] into s_S and cooperatively preload K_scaled^T[128, 64].
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp][kc]) = __floats2bfloat162_rn(S[kt][0], S[kt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp + 8][kc]) = __floats2bfloat162_rn(S[kt][2], S[kt][3]);
        }
        for (int t = wid; t < 64; t += 8) {
            const uint2 k2 = reinterpret_cast<const uint2*>(K_scaled + (head_tok_base + b0 + t) * 128u)[lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&k2);
            u_kt.s_Kt[lane * 4 + 0][t] = kp[0];
            u_kt.s_Kt[lane * 4 + 1][t] = kp[1];
            u_kt.s_Kt[lane * 4 + 2][t] = kp[2];
            u_kt.s_Kt[lane * 4 + 3][t] = kp[3];
        }
        __syncthreads();

        // U = U_tilde - W_chunk @ S^T -> store transposed into s_Ut[vh_loc][16][66].
        {
            const __nv_bfloat16* w_lo = W_chunk + (head_tok_base + b0 + r_lo) * 128u;
            const __nv_bfloat16* w_hi = W_chunk + (head_tok_base + b0 + r_hi) * 128u;
            float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w_lo + ko + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w_hi + ko + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w_lo + ko + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w_hi + ko + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* ut_lo = U_tilde + (head_tok_base + b0 + r_lo) * 128u + v0;
            const __nv_bfloat16* ut_hi = U_tilde + (head_tok_base + b0 + r_hi) * 128u + v0;
            const float2 tlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + t4 * 2));
            const float2 thi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + t4 * 2));
            const float2 tlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + 8 + t4 * 2));
            const float2 thi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + 8 + t4 * 2));
            const float mlo = (r_lo < nb) ? 1.0f : 0.0f;
            const float mhi = (r_hi < nb) ? 1.0f : 0.0f;
            s_Ut[vh_loc][t4 * 2 + 0][r_lo]     = __float2bfloat16((tlo0.x - u0[0]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 1][r_lo]     = __float2bfloat16((tlo0.y - u0[1]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 0][r_hi]     = __float2bfloat16((thi0.x - u0[2]) * mhi);
            s_Ut[vh_loc][t4 * 2 + 1][r_hi]     = __float2bfloat16((thi0.y - u0[3]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_lo] = __float2bfloat16((tlo1.x - u1[0]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_lo] = __float2bfloat16((tlo1.y - u1[1]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_hi] = __float2bfloat16((thi1.x - u1[2]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_hi] = __float2bfloat16((thi1.y - u1[3]) * mhi);
        }
        __syncthreads();

        // O = Q_scaled @ S^T + M_qk @ U -> write FP32 out[batch, h_v * 128].
        if (out != nullptr) {
            const __nv_bfloat16* q_lo = Q_scaled + (head_tok_base + b0 + r_lo) * 128u;
            const __nv_bfloat16* q_hi = Q_scaled + (head_tok_base + b0 + r_hi) * 128u;
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int ko = ki * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_lo + ko + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_hi + ko + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_lo + ko + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_hi + ko + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* m_base = M_qk + (static_cast<size_t>(vh) * n_chunks + ch) * 64u * 64u;
            const __nv_bfloat16* m_lo = m_base + r_lo * 64;
            const __nv_bfloat16* m_hi = m_base + r_hi * 64;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                const int to = ti * 16;
                if (to > r0 + 15) break;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(m_lo + to + t4 * 2);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(m_hi + to + t4 * 2);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(m_lo + to + 8 + t4 * 2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(m_hi + to + 8 + t4 * 2);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            if (r_lo < nb) {
                float* out_lo = out + (static_cast<size_t>(b0 + r_lo) * h_v + vh) * 128u + v0;
                *reinterpret_cast<float2*>(out_lo + t4 * 2) = make_float2(o0[0], o0[1]);
                *reinterpret_cast<float2*>(out_lo + 8 + t4 * 2) = make_float2(o1[0], o1[1]);
            }
            if (r_hi < nb) {
                float* out_hi = out + (static_cast<size_t>(b0 + r_hi) * h_v + vh) * 128u + v0;
                *reinterpret_cast<float2*>(out_hi + t4 * 2) = make_float2(o0[2], o0[3]);
                *reinterpret_cast<float2*>(out_hi + 8 + t4 * 2) = make_float2(o1[2], o1[3]);
            }
        }

        // S = G_last * S + U^T @ K_scaled (FP32 accumulation in registers!).
        const float gl = G_last[static_cast<size_t>(vh) * n_chunks + ch];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            S[kt][0] *= gl;
            S[kt][1] *= gl;
            S[kt][2] *= gl;
            S[kt][3] *= gl;
        }
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int to = ti * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kr = wid4 * 32 + kt * 8 + grp;
                const uint32_t b0m = *reinterpret_cast<const uint32_t*>(&u_kt.s_Kt[kr][to + t4 * 2]);
                const uint32_t b1m = *reinterpret_cast<const uint32_t*>(&u_kt.s_Kt[kr][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0m, b1m);
            }
        }
        __syncthreads();
    }

    // 2. Transpose final FP32 S[4][4] back to Extensa's [h_v, K=128, V=128] with 100% coalesced stores.
    if (write_state) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kc = wid4 * 32 + kt * 8 + t4 * 2;
            u_kt.s_trans[kc][v_lo_loc] = S[kt][0];
            u_kt.s_trans[kc + 1][v_lo_loc] = S[kt][1];
            u_kt.s_trans[kc][v_hi_loc] = S[kt][2];
            u_kt.s_trans[kc + 1][v_hi_loc] = S[kt][3];
        }
        __syncthreads();
#pragma unroll
        for (int k = wid; k < 128; k += 8) {
            head_state[static_cast<size_t>(k) * 128u + lane] = u_kt.s_trans[k][lane];
        }
    }
}

// Quantize 256 floats in shared memory into int8_t[256] + 4 FP16 scales (1 scale per 64 dims).
__device__ __forceinline__ void quantize_256_i8_group64(const float val,
                                                        uint32_t tid,
                                                        int8_t* dst_i8,
                                                        uint16_t* dst_sc) {
    const uint32_t grp = tid >> 6;  // 0..3 (each group = 64 threads = 2 warps)
    const uint32_t lane = tid & 31u;
    const uint32_t subwarp = (tid >> 5) & 1u;
    float amax = warp_max(fabsf(val));
    __shared__ float g_max[8];
    if (lane == 0) g_max[grp * 2u + subwarp] = amax;
    __syncthreads();
    const float grp_amax = fmaxf(g_max[grp * 2u], g_max[grp * 2u + 1u]);
    const float sc = (grp_amax > 0.0f) ? (grp_amax / 127.0f) : 1.0f;
    const float inv = (grp_amax > 0.0f) ? (127.0f / grp_amax) : 0.0f;
    const int q = __float2int_rn(val * inv);
    dst_i8[tid] = static_cast<int8_t>(max(-127, min(127, q)));
    if ((tid & 63u) == 0) {
        dst_sc[grp] = f32_to_f16(sc);
    }
}

// Sign-Magnitude Group-32 INT4 quantization: 256 threads = 8 warps = 8 groups of 32 dims!
// Bit 3 = sign, bits 0..2 = |q| in 0..7; packed 2 nibbles/byte -> 128 B + 8 FP16 scales.
// Zero __syncthreads() required (each group-32 is exactly one warp).
__device__ __forceinline__ void quantize_256_i4_group32(const float val,
                                                        uint32_t tid,
                                                        uint8_t* dst_q4,
                                                        uint16_t* dst_sc) {
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float amax = warp_max(fabsf(val));
    const __half h_sc = __float2half(fmaxf(amax * (1.0f / 7.0f), 1e-6f));
    const float sc = fmaxf(__half2float(h_sc), 1e-6f);
    if (lane == 0u) {
        dst_sc[wid] = *reinterpret_cast<const uint16_t*>(&h_sc);
    }
    const int q_s = max(-7, min(7, __float2int_rn(val / sc)));
    const uint32_t nib = static_cast<uint32_t>((q_s < 0) ? (8 | (-q_s)) : q_s);
    const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, nib, 1);
    if ((tid & 1u) == 0u) {
        dst_q4[tid >> 1] = static_cast<uint8_t>((nib_hi << 4) | (nib & 0xFu));
    }
}

__device__ __forceinline__ const uint8_t* kv_layer_page_ro(QsaKvView kv, uint32_t page_id) {
    return kv.pages[page_id] + static_cast<size_t>(kv.layer_idx) * kv.layer_stride();
}
__device__ __forceinline__ uint8_t* kv_layer_page_rw(QsaKvView kv, uint32_t page_id) {
    return kv.pages[page_id] + static_cast<size_t>(kv.layer_idx) * kv.layer_stride();
}
__device__ __forceinline__ const float* kv_layer_idx_pool_ro(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        const uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return reinterpret_cast<const float*>(ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxLayerStride);
        }
    }
    return reinterpret_cast<const float*>(kv_layer_page_ro(kv, page_id) + QsaKvView::kIdxPoolOff);
}
__device__ __forceinline__ float* kv_layer_idx_pool_rw(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return reinterpret_cast<float*>(ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxLayerStride);
        }
    }
    return reinterpret_cast<float*>(kv_layer_page_rw(kv, page_id) + QsaKvView::kIdxPoolOff);
}
__device__ __forceinline__ const uint8_t* kv_layer_idx_fp8_ro(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        const uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxFp8LayerStride;
        }
    }
    return kv_layer_page_ro(kv, page_id) + kv.idx_pool_off();
}
__device__ __forceinline__ uint8_t* kv_layer_idx_fp8_rw(QsaKvView kv, uint32_t page_id) {
    if (kv.idx_pages != nullptr) {
        uint8_t* ip = kv.idx_pages[page_id];
        if (ip != nullptr) {
            return ip + static_cast<size_t>(kv.layer_idx) * QsaKvView::kIdxFp8LayerStride;
        }
    }
    return kv_layer_page_rw(kv, page_id) + kv.idx_pool_off();
}

// Grid: (h_q + h_kv + h_kv), Block: 256.
// Blocks 0..h_q-1: Q extract + RMSNorm + partial RoPE -> q_out[h, d].
// Blocks h_q..h_q+h_kv-1: K RMSNorm + partial RoPE -> INT8 k_cache[pos, kh].
// Blocks h_q+h_kv..h_q+2*h_kv-1: V -> INT8 v_cache[pos, kh].
__global__ void qsa_prep_qkv_rope_i8_kernel(const float* __restrict__ q_full,
                                            const float* __restrict__ k_in,
                                            const float* __restrict__ v_in,
                                            const float* __restrict__ q_norm,
                                            const float* __restrict__ k_norm,
                                            float* __restrict__ q_out,
                                            int8_t* __restrict__ k_cache,
                                            uint16_t* __restrict__ k_scales,
                                            int8_t* __restrict__ v_cache,
                                            uint16_t* __restrict__ v_scales,
                                            int32_t pos,
                                            uint32_t h_q,
                                            uint32_t h_kv,
                                            uint32_t head_dim,
                                            uint32_t n_rot,
                                            float eps,
                                            float theta_scale,
                                            QsaKvView kv,
                                            int32_t rope_delta) {
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ float buf[256];
    __shared__ float smem[8];

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float x = is_q ? q_full[static_cast<size_t>(h) * 2u * head_dim + tid]
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = x * x;
        sum_sq = warp_sum(sum_sq);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        const float* gamma = is_q ? q_norm : k_norm;
        buf[tid] = x * inv_rms * gamma[tid];
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            const float angle = static_cast<float>(pos + rope_delta) * qsa_rope_inv_freq(pair, theta_scale);
            float s_ang, c_ang;
            sincosf(angle, &s_ang, &c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            q_out[static_cast<size_t>(h) * head_dim + tid] = val;
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
}

// Batched QSA prep across `batch` tokens in ONE launch: Grid (h_q + 2*h_kv, batch), Block 256.
__global__ void qsa_prep_qkv_rope_i8_window_kernel(const float* __restrict__ q_full_all,
                                                   const float* __restrict__ k_in_all,
                                                   const float* __restrict__ v_in_all,
                                                   const float* __restrict__ q_norm,
                                                   const float* __restrict__ k_norm,
                                                   float* __restrict__ q_out_all,
                                                   int8_t* __restrict__ k_cache,
                                                   uint16_t* __restrict__ k_scales,
                                                   int8_t* __restrict__ v_cache,
                                                   uint16_t* __restrict__ v_scales,
                                                   int32_t base_pos,
                                                   uint32_t h_q,
                                                   uint32_t h_kv,
                                                   uint32_t head_dim,
                                                   uint32_t n_rot,
                                                   float eps,
                                                   float theta_scale,
                                                   QsaKvView kv,
                                                   uint32_t branch_split,
                                                   int32_t rope_delta,
                                                   const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int32_t pos = base_pos + static_cast<int32_t>(t);
    const int32_t rope_pos = (branch_split > 0u && t >= branch_split)
                                 ? (base_pos + 1 + static_cast<int32_t>(t - branch_split))
                                 : pos;
    const float* q_full = q_full_all + static_cast<size_t>(t) * h_q * 2u * head_dim;
    const float* k_in = k_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    const float* v_in = v_in_all + static_cast<size_t>(t) * h_kv * head_dim;
    float* q_out = q_out_all + static_cast<size_t>(t) * h_q * head_dim;

    __shared__ float buf[256];
    __shared__ float smem[8];

    if (bid < h_q + h_kv) {
        const bool is_q = (bid < h_q);
        const uint32_t h = is_q ? bid : (bid - h_q);
        const float x = is_q ? q_full[static_cast<size_t>(h) * 2u * head_dim + tid]
                             : k_in[static_cast<size_t>(h) * head_dim + tid];
        float sum_sq = warp_sum(x * x);
        if ((tid & 31u) == 0) smem[tid >> 5] = sum_sq;
        __syncthreads();
        float total = (tid < 8u) ? smem[tid] : 0.0f;
        total = warp_sum(total);
        __shared__ float inv_rms;
        if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
        __syncthreads();

        const float* gamma = is_q ? q_norm : k_norm;
        buf[tid] = x * inv_rms * gamma[tid];
        __syncthreads();

        float val = buf[tid];
        const uint32_t half_rot = n_rot >> 1;
        if (tid < n_rot) {
            const uint32_t pair = (tid < half_rot) ? tid : (tid - half_rot);
            const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                       ? mrope_pos_3d_all[static_cast<size_t>(rope_pos) * 3u + (pair % 3u)]
                                       : (rope_pos + rope_delta);
            const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
            float s_ang, c_ang;
            sincosf(angle, &s_ang, &c_ang);
            const float a = buf[pair];
            const float b = buf[pair + half_rot];
            val = (tid < half_rot) ? (a * c_ang - b * s_ang) : (a * s_ang + b * c_ang);
        }

        if (is_q) {
            q_out[static_cast<size_t>(h) * head_dim + tid] = val;
        } else if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4KDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(k_cache) + row_idx * (head_dim >> 1),
                                        k_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, k_cache + row_idx * head_dim, k_scales + row_idx * 4u);
            }
        }
    } else {
        const uint32_t h = bid - (h_q + h_kv);
        const float val = v_in[static_cast<size_t>(h) * head_dim + tid];
        if (kv.pages != nullptr) {
            const uint32_t upos = static_cast<uint32_t>(pos);
            uint8_t* pg = kv_layer_page_rw(kv, upos >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(upos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        pg + QsaKvView::kQ4VDataOff + row_idx * (head_dim >> 1),
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid,
                                        reinterpret_cast<int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim,
                                        reinterpret_cast<uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u);
            }
        } else {
            const size_t row_idx = static_cast<size_t>(pos) * h_kv + h;
            if (kv.q4_kv) {
                quantize_256_i4_group32(val, tid,
                                        reinterpret_cast<uint8_t*>(v_cache) + row_idx * (head_dim >> 1),
                                        v_scales + row_idx * 8u);
            } else {
                quantize_256_i8_group64(val, tid, v_cache + row_idx * head_dim, v_scales + row_idx * 4u);
            }
        }
    }
}

// Batched QSA MQA indexer key append across `batch` tokens + inline verify tail snapshot (1 launch, 0 D2D copies!).
__global__ void qsa_indexer_append_k_window_kernel(const float* __restrict__ idx_qk,
                                                   uint32_t idx_qk_stride,
                                                   uint32_t idx_k_off,
                                                   const float* __restrict__ k_ln,
                                                   float* __restrict__ tail,
                                                   float* __restrict__ pooled_k,
                                                   int32_t base_pos,
                                                   uint32_t batch,
                                                   uint32_t idx_dim,
                                                   uint32_t n_rot,
                                                   float eps,
                                                   float theta_scale,
                                                   uint8_t* __restrict__ snap_base,
                                                   uint64_t snap_stride_bytes,
                                                   uint64_t idx_tail_small_off_bytes,
                                                   QsaKvView kv,
                                                   uint32_t branch_split,
                                                   float* __restrict__ save_k_raw,
                                                   int32_t rope_delta,
                                                   const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    float t0 = tail[d];
    float t1 = tail[idx_dim + d];
    float t2 = tail[2u * idx_dim + d];
    __shared__ float smem[4];
    __shared__ float normed[128];
    const uint32_t half_rot = n_rot >> 1;

    for (uint32_t step = 0; step < batch; ++step) {
        const float incoming = idx_qk[static_cast<size_t>(step) * idx_qk_stride + idx_k_off + d];
        if (save_k_raw != nullptr) {
            save_k_raw[static_cast<size_t>(step) * idx_dim + d] = incoming;
        }
        if (branch_split > 0u && step >= branch_split) continue;
        const int32_t pos = base_pos + static_cast<int32_t>(step);
        const uint32_t slot = static_cast<uint32_t>(pos) & 3u;
        if (slot == 0u) t0 = incoming;
        else if (slot == 1u) t1 = incoming;
        else if (slot == 2u) t2 = incoming;
        else {
            const float mean = 0.25f * (t0 + t1 + t2 + incoming);
            float ss = warp_sum(mean * mean);
            if ((d & 31u) == 0) smem[d >> 5] = ss;
            __syncthreads();
            const float total = smem[0] + smem[1] + smem[2] + smem[3];
            const float inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
            normed[d] = mean * inv_rms * k_ln[d];
            __syncthreads();

            const uint32_t b = static_cast<uint32_t>(pos) >> 2;
            const uint32_t grp_start = b << 2;
            float y = normed[d];
            if (d < n_rot) {
                const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                           ? mrope_pos_3d_all[static_cast<size_t>(grp_start) * 3u + (pair % 3u)]
                                           : (static_cast<int32_t>(grp_start) + rope_delta);
                const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
                float s_ang, c_ang;
                sincosf(angle, &s_ang, &c_ang);
                const float a = normed[pair];
                const float z = normed[pair + half_rot];
                y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
            }
            if (kv.idx_fp8) {
                __syncthreads();
                const float am = warp_max(fabsf(y));
                if ((d & 31u) == 0u) smem[d >> 5] = am;
                __syncthreads();
                const float gm = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
                const __half h_sc = __float2half(fmaxf(gm * (1.0f / 448.0f), 1e-6f));
                const float sc = fmaxf(__half2float(h_sc), 1e-6f);
                const uint8_t q8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y / sc, __NV_SATFINITE, __NV_E4M3));
                uint8_t* ip = kv_layer_idx_fp8_rw(kv, b >> QsaKvView::kPageIdxShift);
                const uint32_t lb = b & QsaKvView::kPageIdxMask;
                ip[static_cast<size_t>(lb) * idx_dim + d] = q8;
                if (d == 0u) {
                    reinterpret_cast<uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb] =
                        *reinterpret_cast<const uint16_t*>(&h_sc);
                }
            } else if (kv.pages != nullptr) {
                float* pk = kv_layer_idx_pool_rw(kv, b >> QsaKvView::kPageIdxShift);
                pk[static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim + d] = y;
            } else {
                pooled_k[static_cast<size_t>(b) * idx_dim + d] = y;
            }
            __syncthreads();
        }
        if (snap_base != nullptr && (step + 1u) < batch) {
            float* st = reinterpret_cast<float*>(
                snap_base + static_cast<size_t>(step) * snap_stride_bytes + idx_tail_small_off_bytes);
            st[d] = t0;
            st[idx_dim + d] = t1;
            st[2u * idx_dim + d] = t2;
        }
    }
    tail[d] = t0;
    tail[idx_dim + d] = t1;
    tail[2u * idx_dim + d] = t2;
}

// Overlap-safe sequential compaction of winning Branch B INT8 K/V + scales:
// Moves slots [base_pos + branch_b_start + k] -> [base_pos + 1 + k] for k = 0..n_move-1 (dst < src always!).
// Grid: (2 * h_kv), Block: head_dim (256).
__global__ void qsa_compact_branch_b_kv_kernel(int8_t* __restrict__ k_cache,
                                               uint16_t* __restrict__ k_scales,
                                               int8_t* __restrict__ v_cache,
                                               uint16_t* __restrict__ v_scales,
                                               int32_t base_pos,
                                               uint32_t branch_b_start,
                                               uint32_t n_move,
                                               uint32_t h_kv,
                                               uint32_t head_dim,
                                               QsaKvView kv) {
    const uint32_t bid = blockIdx.x;
    const bool is_k = (bid < h_kv);
    const uint32_t h = is_k ? bid : (bid - h_kv);
    const uint32_t d = threadIdx.x;
    if (d >= head_dim) return;
    for (uint32_t k = 0u; k < n_move; ++k) {
        const uint32_t src_pos = static_cast<uint32_t>(base_pos) + branch_b_start + k;
        const uint32_t dst_pos = static_cast<uint32_t>(base_pos) + 1u + k;
        if (kv.pages != nullptr) {
            const uint8_t* spg = kv_layer_page_ro(kv, src_pos >> QsaKvView::kPageShift);
            uint8_t* dpg = kv_layer_page_rw(kv, dst_pos >> QsaKvView::kPageShift);
            const size_t srow = static_cast<size_t>(src_pos & QsaKvView::kPageMask) * h_kv + h;
            const size_t drow = static_cast<size_t>(dst_pos & QsaKvView::kPageMask) * h_kv + h;
            if (kv.q4_kv) {
                const uint64_t data_off = is_k ? QsaKvView::kQ4KDataOff : QsaKvView::kQ4VDataOff;
                const uint64_t sc_off = is_k ? QsaKvView::kQ4KScaleOff : QsaKvView::kQ4VScaleOff;
                const uint32_t half_dim = head_dim >> 1;
                if (d < half_dim) {
                    (dpg + data_off)[drow * half_dim + d] = (spg + data_off)[srow * half_dim + d];
                }
                if (d < 8u) {
                    reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 8u + d] =
                        reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 8u + d];
                }
            } else {
                const uint64_t data_off = is_k ? QsaKvView::kKDataOff : QsaKvView::kVDataOff;
                const uint64_t sc_off = is_k ? QsaKvView::kKScaleOff : QsaKvView::kVScaleOff;
                reinterpret_cast<int8_t*>(dpg + data_off)[drow * head_dim + d] =
                    reinterpret_cast<const int8_t*>(spg + data_off)[srow * head_dim + d];
                if (d < 4u) {
                    reinterpret_cast<uint16_t*>(dpg + sc_off)[drow * 4u + d] =
                        reinterpret_cast<const uint16_t*>(spg + sc_off)[srow * 4u + d];
                }
            }
        } else {
            const size_t srow = static_cast<size_t>(src_pos) * h_kv + h;
            const size_t drow = static_cast<size_t>(dst_pos) * h_kv + h;
            int8_t* dc = is_k ? k_cache : v_cache;
            uint16_t* ds = is_k ? k_scales : v_scales;
            if (kv.q4_kv) {
                const uint32_t half_dim = head_dim >> 1;
                auto* du8 = reinterpret_cast<uint8_t*>(dc);
                if (d < half_dim) du8[drow * half_dim + d] = du8[srow * half_dim + d];
                if (d < 8u) ds[drow * 8u + d] = ds[srow * 8u + d];
            } else {
                dc[drow * head_dim + d] = dc[srow * head_dim + d];
                if (d < 4u) ds[drow * 4u + d] = ds[srow * 4u + d];
            }
        }
    }
}

// Single-block (128 threads) QSA MQA indexer key append (compress_ratio=4, idx_dim=128).
__global__ void qsa_indexer_append_k_kernel(const float* __restrict__ k_raw,
                                            const float* __restrict__ k_ln,
                                            float* __restrict__ tail,
                                            float* __restrict__ pooled_k,
                                            int32_t pos,
                                            uint32_t idx_dim,
                                            uint32_t n_rot,
                                            float eps,
                                            float theta_scale,
                                            QsaKvView kv,
                                            int32_t rope_delta) {
    const uint32_t d = threadIdx.x;
    if (d >= idx_dim) return;
    const uint32_t slot = static_cast<uint32_t>(pos) & 3u;
    const float incoming = k_raw[d];
    if (slot < 3u) {
        tail[static_cast<size_t>(slot) * idx_dim + d] = incoming;
        return;
    }
    const float mean = 0.25f * (tail[d] + tail[idx_dim + d] + tail[2u * idx_dim + d] + incoming);
    float ss = warp_sum(mean * mean);
    __shared__ float smem[4];
    if ((d & 31u) == 0) smem[d >> 5] = ss;
    __syncthreads();
    float total = (d < 4u) ? smem[d] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    __syncthreads();

    __shared__ float normed[128];
    normed[d] = mean * inv_rms * k_ln[d];
    __syncthreads();

    const uint32_t b = static_cast<uint32_t>(pos) >> 2;
    const int32_t rope_pos = static_cast<int32_t>(b << 2) + rope_delta;
    float y = normed[d];
    const uint32_t half_rot = n_rot >> 1;
    if (d < n_rot) {
        const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
        const float angle = static_cast<float>(rope_pos) * qsa_rope_inv_freq(pair, theta_scale);
        float s_ang, c_ang;
        sincosf(angle, &s_ang, &c_ang);
        const float a = normed[pair];
        const float z = normed[pair + half_rot];
        y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
    }
    if (kv.idx_fp8) {
        __syncthreads();
        const float am = warp_max(fabsf(y));
        if ((d & 31u) == 0u) smem[d >> 5] = am;
        __syncthreads();
        const float gm = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const __half h_sc = __float2half(fmaxf(gm * (1.0f / 448.0f), 1e-6f));
        const float sc = fmaxf(__half2float(h_sc), 1e-6f);
        const uint8_t q8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y / sc, __NV_SATFINITE, __NV_E4M3));
        uint8_t* ip = kv_layer_idx_fp8_rw(kv, b >> QsaKvView::kPageIdxShift);
        const uint32_t lb = b & QsaKvView::kPageIdxMask;
        ip[static_cast<size_t>(lb) * idx_dim + d] = q8;
        if (d == 0u) {
            reinterpret_cast<uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb] =
                *reinterpret_cast<const uint16_t*>(&h_sc);
        }
    } else if (kv.pages != nullptr) {
        float* pk = kv_layer_idx_pool_rw(kv, b >> QsaKvView::kPageIdxShift);
        pk[static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim + d] = y;
    } else {
        pooled_k[static_cast<size_t>(b) * idx_dim + d] = y;
    }
}

// Normalize idx_q [4, 128] + RoPE(pos) and compute ReLU-sum scores across all n_blocks completed blocks.
// Grid: n_blocks, Block: 128 (4 warps = 4 indexer query heads).
__global__ void qsa_indexer_score_kernel(const float* __restrict__ q_raw,
                                         const float* __restrict__ q_ln,
                                         const float* __restrict__ pooled_k,
                                         float* __restrict__ block_scores,
                                         int32_t pos,
                                         uint32_t n_blocks,
                                         uint32_t idx_dim,
                                         uint32_t n_rot,
                                         float eps,
                                         float theta_scale,
                                         QsaKvView kv) {
    const uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    const uint32_t wid = threadIdx.x >> 5;  // 0..3 = indexer query head
    const uint32_t lane = threadIdx.x & 31u;
    const float* pk = (kv.pages != nullptr)
        ? (kv_layer_idx_pool_ro(kv, b >> QsaKvView::kPageIdxShift) +
           static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim)
        : (pooled_k + static_cast<size_t>(b) * idx_dim);
    const float* qh = q_raw + static_cast<size_t>(wid) * idx_dim;  // already normed+rotated!

    float acc = 0.0f;
    for (uint32_t d = lane; d < idx_dim; d += 32u) {
        acc = fmaf(pk[d], qh[d], acc);
    }
    acc = warp_sum(acc);
    __shared__ float h_dots[4];
    if (lane == 0) h_dots[wid] = fmaxf(acc, 0.0f);
    __syncthreads();
    if (threadIdx.x == 0) {
        block_scores[b] = h_dots[0] + h_dots[1] + h_dots[2] + h_dots[3];
    }
}

__global__ void qsa_indexer_prep_q_kernel(const float* __restrict__ q_raw,
                                          const float* __restrict__ q_ln,
                                          float* __restrict__ q_rot,
                                          int32_t pos,
                                          uint32_t idx_dim,
                                          uint32_t n_rot,
                                          float eps,
                                          float theta_scale,
                                          int32_t rope_delta,
                                          const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t h = blockIdx.x;
    const uint32_t d = threadIdx.x;
    const float x = q_raw[static_cast<size_t>(h) * idx_dim + d];
    float ss = warp_sum(x * x);
    __shared__ float smem[4];
    if ((d & 31u) == 0) smem[d >> 5] = ss;
    __syncthreads();
    float total = (d < 4u) ? smem[d] : 0.0f;
    total = warp_sum(total);
    __shared__ float inv_rms;
    if (d == 0) inv_rms = rsqrtf(total / static_cast<float>(idx_dim) + eps);
    __syncthreads();

    __shared__ float normed[128];
    normed[d] = x * inv_rms * q_ln[d];
    __syncthreads();

    float y = normed[d];
    const uint32_t half_rot = n_rot >> 1;
    if (d < n_rot) {
        const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
        const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                   ? mrope_pos_3d_all[static_cast<size_t>(pos) * 3u + (pair % 3u)]
                                   : (pos + rope_delta);
        const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
        float s_ang, c_ang;
        sincosf(angle, &s_ang, &c_ang);
        const float a = normed[pair];
        const float z = normed[pair + half_rot];
        y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
    }
    q_rot[static_cast<size_t>(h) * idx_dim + d] = y;
}

__device__ __forceinline__ uint32_t f32_to_order_key(float s) {
    const float v = s + 0.0f;
    if (isnan(v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Single-block (256 threads) exact 32-bit binary-search threshold top-K block selector + expansion to cells.
// Selects the exact `need_blocks` highest-scoring blocks (ties broken by lower block index) + all tail cells.
__global__ void qsa_indexer_topk_cells_kernel(const float* __restrict__ block_scores,
                                              uint32_t n_blocks,
                                              uint32_t need_blocks,
                                              uint32_t seq_len,
                                              int32_t* __restrict__ out_cells) {
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cnt;

    // 32-bit binary search for threshold key T such that count(key >= T) >= need_blocks and count(key > T) < need_blocks.
    uint32_t lo = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint32_t mid = lo | (1u << bit);
        uint32_t local_ge = 0u;
        for (uint32_t b = tid; b < n_blocks; b += 256u) {
            if (f32_to_order_key(block_scores[b]) >= mid) ++local_ge;
        }
        // Block sum of local_ge
        uint32_t sum = local_ge;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 32);
        __shared__ uint32_t warp_sums[8];
        if ((tid & 31u) == 0) warp_sums[tid >> 5] = sum;
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u;
            for (int w = 0; w < 8; ++w) tot += warp_sums[w];
            s_cnt = tot;
        }
        __syncthreads();
        if (s_cnt >= need_blocks) lo = mid;
    }
    const uint32_t thresh = lo;

    // Count strictly greater than thresh so we know how many equal-to-thresh ties to include.
    uint32_t local_gt = 0u;
    for (uint32_t b = tid; b < n_blocks; b += 256u) {
        if (f32_to_order_key(block_scores[b]) > thresh) ++local_gt;
    }
    uint32_t sum_gt = local_gt;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_gt += __shfl_xor_sync(0xffffffffu, sum_gt, off, 32);
    __shared__ uint32_t warp_gt[8];
    if ((tid & 31u) == 0) warp_gt[tid >> 5] = sum_gt;
    __syncthreads();
    __shared__ uint32_t s_eq_quota;
    if (tid == 0) {
        uint32_t tot_gt = 0u;
        for (int w = 0; w < 8; ++w) tot_gt += warp_gt[w];
        s_eq_quota = (need_blocks > tot_gt) ? (need_blocks - tot_gt) : 0u;
    }
    __syncthreads();

    // Thread 0 writes selected cells in ascending block order (deterministic, fast: n_blocks <= 16K takes ~10 us).
    if (tid == 0) {
        uint32_t out_n = 0u;
        uint32_t eq_left = s_eq_quota;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const uint32_t k = f32_to_order_key(block_scores[b]);
            bool take = false;
            if (k > thresh) {
                take = true;
            } else if (k == thresh && eq_left > 0u) {
                take = true;
                --eq_left;
            }
            if (take) {
                const int32_t c0 = static_cast<int32_t>(b << 2);
                out_cells[out_n++] = c0;
                out_cells[out_n++] = c0 + 1;
                out_cells[out_n++] = c0 + 2;
                out_cells[out_n++] = c0 + 3;
            }
        }
        for (uint32_t c = n_blocks << 2; c < seq_len; ++c) {
            out_cells[out_n++] = static_cast<int32_t>(c);
        }
    }
}

// Shared 256-thread exclusive prefix sum of a boolean flag across 8 warps using __ballot_sync + __popc.
__device__ __forceinline__ uint32_t block_exclusive_scan_bool_256(bool flag,
                                                                  uint32_t wid,
                                                                  uint32_t lane,
                                                                  uint32_t* s_warp_tot,
                                                                  uint32_t& out_total) {
    const uint32_t mask = __ballot_sync(0xffffffffu, flag);
    const uint32_t lane_mask = (1u << lane) - 1u;
    const uint32_t intra = __popc(mask & lane_mask);
    if (lane == 0u) s_warp_tot[wid] = __popc(mask);
    __syncthreads();
    uint32_t warp_off = 0u;
    uint32_t tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < wid) warp_off += s_warp_tot[w];
        tot += s_warp_tot[w];
    }
    __syncthreads();
    out_total = tot;
    return warp_off + intra;
}

// 4-pass 8-bit radix threshold + 256-thread parallel ascending compaction (SPEC-05 A0).
// Bit-exact match with 32-bit binary search + ascending tie-breaking, ~8-20x faster at 8K-256K!
__device__ __forceinline__ void radix_select_and_compact_256(const float* __restrict__ block_scores,
                                                             uint32_t n_blocks,
                                                             uint32_t need_blocks,
                                                             uint32_t seq_len,
                                                             int32_t* __restrict__ out_cells,
                                                             uint32_t tid,
                                                             uint32_t wid,
                                                             uint32_t lane,
                                                             uint32_t* s_hist,
                                                             uint32_t* s_meta) {
    uint32_t prefix = 0u;
    uint32_t rem_need = need_blocks;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint32_t b = tid; b < n_blocks; b += 256u) {
            const uint32_t k = f32_to_order_key(block_scores[b]);
            if ((k & mask) == prefix) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (int bucket = 255; bucket >= 0; --bucket) {
                const uint32_t c = s_hist[bucket];
                if (acc + c >= rem_need) {
                    chosen = static_cast<uint32_t>(bucket);
                    break;
                }
                acc += c;
            }
            s_meta[0] = chosen;
            s_meta[1] = rem_need - acc;
        }
        __syncthreads();
        prefix |= (s_meta[0] << shift);
        rem_need = s_meta[1];
    }
    const uint32_t thresh = prefix;
    const uint32_t eq_quota = rem_need;

    uint32_t out_blocks = 0u;
    uint32_t eq_so_far = 0u;
    for (uint32_t base = 0u; base < n_blocks; base += 256u) {
        const uint32_t b = base + tid;
        const bool valid = (b < n_blocks);
        const uint32_t k = valid ? f32_to_order_key(block_scores[b]) : 0u;
        const bool is_gt = valid && (k > thresh);
        const bool is_eq = valid && (k == thresh);

        uint32_t chunk_eq = 0u;
        const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
        const bool take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));

        uint32_t chunk_take = 0u;
        const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
        if (take) {
            const uint32_t dst = (out_blocks + take_rank) << 2;
            const int32_t c0 = static_cast<int32_t>(b << 2);
            out_cells[dst + 0u] = c0;
            out_cells[dst + 1u] = c0 + 1;
            out_cells[dst + 2u] = c0 + 2;
            out_cells[dst + 3u] = c0 + 3;
        }
        out_blocks += chunk_take;
        eq_so_far += chunk_eq;
    }
    const uint32_t tail_start = n_blocks << 2;
    const uint32_t tail_len = seq_len - tail_start;
    if (tid < tail_len) {
        out_cells[(out_blocks << 2) + tid] = static_cast<int32_t>(tail_start + tid);
    }
}

// SPEC-05 A0 Kernel 1 (batch <= 8): Multi-CTA tiled block scoring across ALL SMs!
// Loads each pooled_k block ONCE across all `batch` verify rows (8x less memory traffic!) with bit-exact dot order!
__global__ void qsa_indexer_score_tiled_window_kernel(const float* __restrict__ idx_qk_batch,
                                                      uint32_t idx_qk_stride,
                                                      const float* __restrict__ q_ln,
                                                      const float* __restrict__ pooled_k,
                                                      float* __restrict__ block_scores_batch,
                                                      uint32_t scores_stride,
                                                      int32_t orig_base_pos,
                                                      uint32_t step_off,
                                                      uint32_t batch,
                                                      int32_t budget,
                                                      uint32_t idx_heads,
                                                      uint32_t idx_dim,
                                                      uint32_t n_rot,
                                                      float eps,
                                                      float theta_scale,
                                                      QsaKvView kv,
                                                      uint32_t branch_split,
                                                      int32_t rope_delta,
                                                      const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_rot = n_rot >> 1;
    const uint32_t half_blk = tid >> 7;
    const uint32_t d = tid & 127u;

    __shared__ float s_q[8][4][128];  // 16 KB (fits up to 6 CTAs/SM)
    __shared__ float s_norm[2][128];
    __shared__ float s_red[8];

    // 1. Prepare RMSNorm + RoPE queries for all active sparse verify rows (<= 8)
    for (uint32_t step = 0u; step < batch; ++step) {
        const uint32_t gstep = step_off + step;
        const bool is_b = (branch_split > 0u && gstep >= branch_split);
        const int32_t cur_pos = is_b ? (orig_base_pos + 1 + static_cast<int32_t>(gstep - branch_split))
                                     : (orig_base_pos + static_cast<int32_t>(gstep));
        const uint32_t seq_len = static_cast<uint32_t>(cur_pos + 1);
        if (static_cast<int32_t>(seq_len) <= budget) continue;
        const float* q_raw = idx_qk_batch + static_cast<size_t>(step) * idx_qk_stride;
        for (uint32_t h0 = 0u; h0 < idx_heads; h0 += 2u) {
            const uint32_t h = h0 + half_blk;
            const float x = (h < idx_heads && d < idx_dim) ? q_raw[static_cast<size_t>(h) * idx_dim + d] : 0.0f;
            const float ss = warp_sum(x * x);
            if (lane == 0u) s_red[wid] = ss;
            __syncthreads();
            if (h < idx_heads && d < idx_dim) {
                const uint32_t wbase = half_blk * 4u;
                const float tot = s_red[wbase] + s_red[wbase + 1u] + s_red[wbase + 2u] + s_red[wbase + 3u];
                const float inv_rms = rsqrtf(tot / static_cast<float>(idx_dim) + eps);
                s_norm[half_blk][d] = x * inv_rms * q_ln[d];
            }
            __syncthreads();
            if (h < idx_heads && d < idx_dim) {
                float y = s_norm[half_blk][d];
                if (d < n_rot) {
                    const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                    const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                               ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                               : (cur_pos + rope_delta);
                    const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
                    float s_ang, c_ang;
                    sincosf(angle, &s_ang, &c_ang);
                    const float a = s_norm[half_blk][pair];
                    const float z = s_norm[half_blk][pair + half_rot];
                    y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
                }
                s_q[step][h][d] = y;
            }
            __syncthreads();
        }
    }

    // 2. Multi-CTA tiled scoring: each warp loads each pooled key ONCE into 4 registers for all active rows!
    const uint32_t max_seq = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + batch));
    const uint32_t max_blocks = max_seq >> 2;
    const uint32_t comm_blocks = static_cast<uint32_t>(orig_base_pos + 1) >> 2;
    const uint32_t stride_b = gridDim.x * 8u;
    for (uint32_t b = blockIdx.x * 8u + wid; b < max_blocks; b += stride_b) {
        const float* pk = (kv.pages != nullptr)
            ? (kv_layer_idx_pool_ro(kv, b >> QsaKvView::kPageIdxShift) +
               static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim)
            : (pooled_k + static_cast<size_t>(b) * idx_dim);
        const float kv0 = pk[lane];
        const float kv1 = pk[lane + 32u];
        const float kv2 = pk[lane + 64u];
        const float kv3 = pk[lane + 96u];

        for (uint32_t step = 0u; step < batch; ++step) {
            const uint32_t gstep = step_off + step;
            const bool is_b = (branch_split > 0u && gstep >= branch_split);
            const uint32_t seq_len = is_b ? static_cast<uint32_t>(orig_base_pos + 2 + static_cast<int32_t>(gstep - branch_split))
                                          : static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(gstep) + 1);
            if (static_cast<int32_t>(seq_len) <= budget) continue;
            const uint32_t row_blocks = is_b ? comm_blocks : (seq_len >> 2);
            if (b >= row_blocks) continue;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            a0 = fmaf(kv0, s_q[step][0][lane], a0);
            a0 = fmaf(kv1, s_q[step][0][lane + 32u], a0);
            a0 = fmaf(kv2, s_q[step][0][lane + 64u], a0);
            a0 = fmaf(kv3, s_q[step][0][lane + 96u], a0);
            if (idx_heads > 1u) {
                a1 = fmaf(kv0, s_q[step][1][lane], a1);
                a1 = fmaf(kv1, s_q[step][1][lane + 32u], a1);
                a1 = fmaf(kv2, s_q[step][1][lane + 64u], a1);
                a1 = fmaf(kv3, s_q[step][1][lane + 96u], a1);
            }
            if (idx_heads > 2u) {
                a2 = fmaf(kv0, s_q[step][2][lane], a2);
                a2 = fmaf(kv1, s_q[step][2][lane + 32u], a2);
                a2 = fmaf(kv2, s_q[step][2][lane + 64u], a2);
                a2 = fmaf(kv3, s_q[step][2][lane + 96u], a2);
            }
            if (idx_heads > 3u) {
                a3 = fmaf(kv0, s_q[step][3][lane], a3);
                a3 = fmaf(kv1, s_q[step][3][lane + 32u], a3);
                a3 = fmaf(kv2, s_q[step][3][lane + 64u], a3);
                a3 = fmaf(kv3, s_q[step][3][lane + 96u], a3);
            }
            a0 = warp_sum(a0);
            if (idx_heads > 1u) a1 = warp_sum(a1);
            if (idx_heads > 2u) a2 = warp_sum(a2);
            if (idx_heads > 3u) a3 = warp_sum(a3);
            if (lane == 0u) {
                block_scores_batch[static_cast<size_t>(step) * scores_stride + b] =
                    fmaxf(a0, 0.0f) + fmaxf(a1, 0.0f) + fmaxf(a2, 0.0f) + fmaxf(a3, 0.0f);
            }
        }
    }
}

// 26-SM FP8-TC QSA Indexer Scorer for compressed group-4 FP8-E4M3 + FP16 scale K_idx (batch <= 8).
// Loads each 32-block FP8 K_idx tile ONCE for up to 8 verify tokens (2 M-groups x 4 N-warps = 8 warps).
// Uses native mma.sync.m16n8k32.e4m3 on sm_89+/sm_120a/sm_121a and mma.sync.m16n8k16.f16 fallback on sm_86.
__global__ void __launch_bounds__(256, 2)
qsa_indexer_score_fp8tc_window_kernel(const float* __restrict__ idx_qk_batch,
                                      uint32_t idx_qk_stride,
                                      const float* __restrict__ q_ln,
                                      float* __restrict__ block_scores_batch,
                                      uint32_t scores_stride,
                                      int32_t orig_base_pos,
                                      uint32_t step_off,
                                      uint32_t batch,
                                      int32_t budget,
                                      uint32_t idx_heads,
                                      uint32_t idx_dim,
                                      uint32_t n_rot,
                                      float eps,
                                      float theta_scale,
                                      QsaKvView kv,
                                      uint32_t branch_split,
                                      int32_t rope_delta,
                                      const int32_t* __restrict__ mrope_pos_3d_all) {
    struct IdxFp8TcSmem {
        alignas(16) uint8_t s_q[8][4][128];   // 4,096 B
        alignas(16) float s_qsc[8][4];        //   128 B
        alignas(16) uint8_t s_k[32][136];     // 4,352 B (+8B pad -> 0 bank conflicts)
        alignas(16) float s_ksc[32];          //   128 B
        alignas(16) float s_norm[2][128];     // 1,024 B
        alignas(16) float s_red[8];           //    32 B
    };
    static_assert(sizeof(IdxFp8TcSmem) <= 12288u, "IdxFp8TcSmem must fit well within 48 KiB");
    __shared__ IdxFp8TcSmem sm;

    if (batch == 0u || batch > 8u || idx_heads == 0u || idx_heads > 4u || idx_dim != 128u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t half_rot = n_rot >> 1;
    const uint32_t half_blk = tid >> 7;
    const uint32_t d = tid & 127u;

    // Zero s_q and s_qsc unconditionally so padded tokens/heads are strictly 0.
    for (uint32_t i = tid; i < 8u * 4u * 128u; i += 256u) {
        (&sm.s_q[0][0][0])[i] = 0u;
    }
    if (tid < 32u) {
        (&sm.s_qsc[0][0])[tid] = 0.0f;
    }
    __syncthreads();

    // 1. Prepare RMSNorm + RoPE + FP8-E4M3 queries for active sparse rows (CTA-uniform outer loops).
    for (uint32_t step = 0u; step < batch; ++step) {
        const uint32_t gstep = step_off + step;
        const bool is_b = (branch_split > 0u && gstep >= branch_split);
        const int32_t cur_pos = is_b ? (orig_base_pos + 1 + static_cast<int32_t>(gstep - branch_split))
                                     : (orig_base_pos + static_cast<int32_t>(gstep));
        const uint32_t seq_len = static_cast<uint32_t>(cur_pos + 1);
        if (static_cast<int32_t>(seq_len) <= budget) continue;
        const float* q_raw = idx_qk_batch + static_cast<size_t>(step) * idx_qk_stride;

        for (uint32_t h0 = 0u; h0 < idx_heads; h0 += 2u) {
            const uint32_t h = h0 + half_blk;
            const float x = (h < idx_heads) ? q_raw[static_cast<size_t>(h) * 128u + d] : 0.0f;
            const float ss = warp_sum(x * x);
            if (lane == 0u) sm.s_red[wid] = ss;
            __syncthreads();

            if (h < idx_heads) {
                const uint32_t wbase = half_blk * 4u;
                const float tot = sm.s_red[wbase] + sm.s_red[wbase + 1u] + sm.s_red[wbase + 2u] + sm.s_red[wbase + 3u];
                const float inv_rms = rsqrtf(tot * (1.0f / 128.0f) + eps);
                sm.s_norm[half_blk][d] = x * inv_rms * q_ln[d];
            }
            __syncthreads();

            float y = 0.0f;
            if (h < idx_heads) {
                y = sm.s_norm[half_blk][d];
                if (d < n_rot) {
                    const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                    const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                               ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                               : (cur_pos + rope_delta);
                    const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
                    float s_ang, c_ang;
                    sincosf(angle, &s_ang, &c_ang);
                    const float a = sm.s_norm[half_blk][pair];
                    const float z = sm.s_norm[half_blk][pair + half_rot];
                    y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
                }
            }
            const float am = warp_max(fabsf(y));
            if (lane == 0u) sm.s_red[wid] = am;
            __syncthreads();

            if (h < idx_heads) {
                const uint32_t wbase = half_blk * 4u;
                const float gm = fmaxf(fmaxf(sm.s_red[wbase], sm.s_red[wbase + 1u]),
                                       fmaxf(sm.s_red[wbase + 2u], sm.s_red[wbase + 3u]));
                const float qsc = fmaxf(gm * (1.0f / 448.0f), 1e-12f);
                sm.s_q[step][h][d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y / qsc, __NV_SATFINITE, __NV_E4M3));
                if (d == 0u) sm.s_qsc[step][h] = qsc;
            }
            __syncthreads();
        }
    }

    // 2. Map 8 warps = 2 M-groups (4 tokens x 4 heads = 16 rows each) x 4 N-warps (8 K-blocks each = 32/tile).
    const uint32_t m_grp = wid >> 2;
    const uint32_t nw = wid & 3u;
    const uint32_t bl_lo = m_grp * 4u + (grp >> 2);
    const uint32_t bl_hi = m_grp * 4u + 2u + (grp >> 2);
    const uint32_t h_loc = grp & 3u;

    const uint32_t comm_blocks = static_cast<uint32_t>(orig_base_pos + 1) >> 2;
    bool valid_lo = false, valid_hi = false;
    uint32_t row_blocks_lo = 0u, row_blocks_hi = 0u;
    if (bl_lo < batch) {
        const uint32_t gs = step_off + bl_lo;
        const bool is_b = (branch_split > 0u && gs >= branch_split);
        const uint32_t sl = is_b ? static_cast<uint32_t>(orig_base_pos + 2 + static_cast<int32_t>(gs - branch_split))
                                 : static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(gs) + 1);
        valid_lo = (static_cast<int32_t>(sl) > budget);
        row_blocks_lo = is_b ? comm_blocks : (sl >> 2);
    }
    if (bl_hi < batch) {
        const uint32_t gs = step_off + bl_hi;
        const bool is_b = (branch_split > 0u && gs >= branch_split);
        const uint32_t sl = is_b ? static_cast<uint32_t>(orig_base_pos + 2 + static_cast<int32_t>(gs - branch_split))
                                 : static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(gs) + 1);
        valid_hi = (static_cast<int32_t>(sl) > budget);
        row_blocks_hi = is_b ? comm_blocks : (sl >> 2);
    }
    const float qsc_lo = (valid_lo && h_loc < idx_heads) ? sm.s_qsc[bl_lo][h_loc] : 0.0f;
    const float qsc_hi = (valid_hi && h_loc < idx_heads) ? sm.s_qsc[bl_hi][h_loc] : 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[4][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = ki * 32u;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo][h_loc][ko + t4 * 4u]) : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi][h_loc][ko + t4 * 4u]) : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo][h_loc][ko + 16u + t4 * 4u]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi][h_loc][ko + 16u + t4 * 4u]) : 0u;
    }
#else
    uint32_t qa16[8][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 8u; ++ki) {
        const uint32_t ko = ki * 16u;
        qa16[ki][0] = valid_lo ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo][h_loc][ko + t4 * 2u])) : 0u;
        qa16[ki][1] = valid_hi ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi][h_loc][ko + t4 * 2u])) : 0u;
        qa16[ki][2] = valid_lo ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_lo][h_loc][ko + 8u + t4 * 2u])) : 0u;
        qa16[ki][3] = valid_hi ? fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q[bl_hi][h_loc][ko + 8u + t4 * 2u])) : 0u;
    }
#endif

    const uint32_t max_seq = static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(step_off + batch));
    const uint32_t max_blocks = max_seq >> 2;
    const uint32_t n_splits = gridDim.x;
    const uint32_t per_sp = (((max_blocks + n_splits - 1u) / n_splits) + 31u) & ~31u;
    const uint32_t g_start = blockIdx.x * per_sp;
    const uint32_t g_end = (g_start < max_blocks) ? min(max_blocks, g_start + per_sp) : g_start;

    // 3. CTA-uniform loop over 32-block compressed FP8 K_idx tiles.
    for (uint32_t gb = g_start; gb < g_end; gb += 32u) {
        for (uint32_t gl = wid; gl < 32u; gl += 8u) {
            const uint32_t g = gb + gl;
            if (g < g_end) {
                const uint8_t* ip = kv_layer_idx_fp8_ro(kv, g >> QsaKvView::kPageIdxShift);
                const uint32_t lb = g & QsaKvView::kPageIdxMask;
                reinterpret_cast<uint32_t*>(&sm.s_k[gl][0])[lane] =
                    reinterpret_cast<const uint32_t*>(ip + static_cast<size_t>(lb) * 128u)[lane];
                if (lane == 0u) {
                    sm.s_ksc[gl] = f16_to_f32(reinterpret_cast<const uint16_t*>(ip + QsaKvView::kIdxFp8ScaleOff)[lb]);
                }
            } else {
                reinterpret_cast<uint32_t*>(&sm.s_k[gl][0])[lane] = 0u;
                if (lane == 0u) sm.s_ksc[gl] = 0.0f;
            }
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const uint32_t kr = nw * 8u + grp;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = ki * 32u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.s_k[kr][ko + t4 * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.s_k[kr][ko + 16u + t4 * 4u]);
            mma_m16n8k32_fp8(d0, d1, d2, d3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
        }
#else
#pragma unroll
        for (uint32_t ki = 0u; ki < 8u; ++ki) {
            const uint32_t ko = ki * 16u;
            const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[kr][ko + t4 * 2u]));
            const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_k[kr][ko + 8u + t4 * 2u]));
            mma_m16n8k16_f16(d0, d1, d2, d3, qa16[ki][0], qa16[ki][1], qa16[ki][2], qa16[ki][3], b0, b1);
        }
#endif

        const uint32_t c0 = nw * 8u + t4 * 2u;
        const uint32_t c1 = c0 + 1u;
        const float ksc0 = sm.s_ksc[c0];
        const float ksc1 = sm.s_ksc[c1];

        // Exact ReLU per head + unconditional warp-wide sum across all 4 heads (lane ^ 4, lane ^ 8).
        float r0 = fmaxf(0.0f, d0 * qsc_lo * ksc0);
        float r1 = fmaxf(0.0f, d1 * qsc_lo * ksc1);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 8);

        float r2 = fmaxf(0.0f, d2 * qsc_hi * ksc0);
        float r3 = fmaxf(0.0f, d3 * qsc_hi * ksc1);
        r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
        r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
        r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
        r3 += __shfl_xor_sync(0xffffffffu, r3, 8);

        if (valid_lo && h_loc == 0u) {
            const uint32_t g0 = gb + c0;
            const uint32_t g1 = gb + c1;
            if (g0 < row_blocks_lo && g0 < scores_stride) {
                block_scores_batch[static_cast<size_t>(bl_lo) * scores_stride + g0] = r0;
            }
            if (g1 < row_blocks_lo && g1 < scores_stride) {
                block_scores_batch[static_cast<size_t>(bl_lo) * scores_stride + g1] = r1;
            }
        }
        if (valid_hi && h_loc == 0u) {
            const uint32_t g0 = gb + c0;
            const uint32_t g1 = gb + c1;
            if (g0 < row_blocks_hi && g0 < scores_stride) {
                block_scores_batch[static_cast<size_t>(bl_hi) * scores_stride + g0] = r2;
            }
            if (g1 < row_blocks_hi && g1 < scores_stride) {
                block_scores_batch[static_cast<size_t>(bl_hi) * scores_stride + g1] = r3;
            }
        }
        __syncthreads();
    }
}

// SPEC-05 A0 Kernel 2: Per-row 4-pass 8-bit radix selection + 256-thread parallel ascending compaction!
__global__ void qsa_indexer_radix_compact_window_kernel(const float* __restrict__ block_scores_batch,
                                                        uint32_t scores_stride,
                                                        int32_t* __restrict__ out_cells_batch,
                                                        int32_t orig_base_pos,
                                                        uint32_t step_off,
                                                        int32_t budget,
                                                        uint32_t branch_split) {
    const uint32_t step = blockIdx.x;
    const uint32_t gstep = step_off + step;
    const bool is_b = (branch_split > 0u && gstep >= branch_split);
    const uint32_t seq_len = is_b ? static_cast<uint32_t>(orig_base_pos + 2 + static_cast<int32_t>(gstep - branch_split))
                                  : static_cast<uint32_t>(orig_base_pos + static_cast<int32_t>(gstep) + 1);
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget);

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[8];
    if (!is_b) {
        const uint32_t n_blocks = seq_len >> 2;
        const uint32_t tail_len = seq_len & 3u;
        const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;
        radix_select_and_compact_256(block_scores, n_blocks, need_blocks, seq_len, out_cells, tid, wid, lane, s_hist, s_meta);
    } else {
        const uint32_t comm_seq = static_cast<uint32_t>(orig_base_pos + 1);
        const uint32_t n_blocks = comm_seq >> 2;
        const uint32_t comm_tail_len = comm_seq & 3u;
        const uint32_t b_tail_len = gstep - branch_split + 1u;
        const uint32_t total_tail = comm_tail_len + b_tail_len;
        const uint32_t need_blocks = (static_cast<uint32_t>(budget) - total_tail) >> 2;
        radix_select_and_compact_256(block_scores, n_blocks, need_blocks, comm_seq, out_cells, tid, wid, lane, s_hist, s_meta);
        if (tid < b_tail_len) {
            out_cells[(need_blocks << 2) + comm_tail_len + tid] =
                orig_base_pos + static_cast<int32_t>(branch_split + tid);
        }
    }
}

// Batched QSA MQA Indexer for large prefill tiles (batch > 8): Grid = batch blocks, Block = 256 threads.
// Uses the same 4-pass 8-bit radix threshold + 256-thread parallel ascending compaction!
__global__ void qsa_indexer_select_window_kernel(const float* __restrict__ idx_qk_batch,
                                                 uint32_t idx_qk_stride,
                                                 const float* __restrict__ q_ln,
                                                 const float* __restrict__ pooled_k,
                                                 float* __restrict__ block_scores_batch,
                                                 uint32_t scores_stride,
                                                 int32_t* __restrict__ out_cells_batch,
                                                 int32_t base_pos,
                                                 int32_t budget,
                                                 uint32_t idx_heads,
                                                 uint32_t idx_dim,
                                                 uint32_t n_rot,
                                                 float eps,
                                                 float theta_scale,
                                                 QsaKvView kv,
                                                 int32_t rope_delta,
                                                 const int32_t* __restrict__ mrope_pos_3d_all) {
    const uint32_t step = blockIdx.x;
    const int32_t cur_pos = base_pos + static_cast<int32_t>(step);
    const uint32_t seq_len = static_cast<uint32_t>(cur_pos + 1);
    if (static_cast<int32_t>(seq_len) <= budget) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = (static_cast<uint32_t>(budget) - tail_len) >> 2;

    const float* q_raw = idx_qk_batch + static_cast<size_t>(step) * idx_qk_stride;
    float* block_scores = block_scores_batch + static_cast<size_t>(step) * scores_stride;
    int32_t* out_cells = out_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget);

    // 1. RMSNorm + RoPE all `idx_heads` (4) heads into shared memory s_q[4][128] (2 KB)
    __shared__ float s_q[4][128];
    __shared__ float s_norm[2][128];
    __shared__ float s_red[8];
    const uint32_t half_rot = n_rot >> 1;
    const uint32_t half_blk = tid >> 7;    // 0 or 1 (2 heads in parallel!)
    const uint32_t d = tid & 127u;         // 0..127
    for (uint32_t h0 = 0; h0 < idx_heads; h0 += 2u) {
        const uint32_t h = h0 + half_blk;
        float x = (h < idx_heads && d < idx_dim) ? q_raw[static_cast<size_t>(h) * idx_dim + d] : 0.0f;
        float ss = warp_sum(x * x);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (h < idx_heads && d < idx_dim) {
            const uint32_t wbase = half_blk * 4u;
            const float tot = s_red[wbase] + s_red[wbase + 1u] + s_red[wbase + 2u] + s_red[wbase + 3u];
            const float inv_rms = rsqrtf(tot / static_cast<float>(idx_dim) + eps);
            s_norm[half_blk][d] = x * inv_rms * q_ln[d];
        }
        __syncthreads();
        if (h < idx_heads && d < idx_dim) {
            float y = s_norm[half_blk][d];
            if (d < n_rot) {
                const uint32_t pair = (d < half_rot) ? d : (d - half_rot);
                const int32_t p_axis = (mrope_pos_3d_all != nullptr)
                                           ? mrope_pos_3d_all[static_cast<size_t>(cur_pos) * 3u + (pair % 3u)]
                                           : (cur_pos + rope_delta);
                const float angle = static_cast<float>(p_axis) * qsa_rope_inv_freq(pair, theta_scale);
                float s_ang, c_ang;
                sincosf(angle, &s_ang, &c_ang);
                const float a = s_norm[half_blk][pair];
                const float z = s_norm[half_blk][pair + half_rot];
                y = (d < half_rot) ? (a * c_ang - z * s_ang) : (a * s_ang + z * c_ang);
            }
            s_q[h][d] = y;
        }
        __syncthreads();
    }

    // 2. Score all `n_blocks` pooled keys across 8 warps (reads pooled_k ONCE per block for all 4 Q heads!)
    for (uint32_t b = wid; b < n_blocks; b += 8u) {
        const float* pk = (kv.pages != nullptr)
            ? (kv_layer_idx_pool_ro(kv, b >> QsaKvView::kPageIdxShift) +
               static_cast<size_t>(b & QsaKvView::kPageIdxMask) * idx_dim)
            : (pooled_k + static_cast<size_t>(b) * idx_dim);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t k = lane; k < idx_dim; k += 32u) {
            const float kv = pk[k];
            a0 = fmaf(kv, s_q[0][k], a0);
            if (idx_heads > 1u) a1 = fmaf(kv, s_q[1][k], a1);
            if (idx_heads > 2u) a2 = fmaf(kv, s_q[2][k], a2);
            if (idx_heads > 3u) a3 = fmaf(kv, s_q[3][k], a3);
        }
        a0 = warp_sum(a0);
        if (idx_heads > 1u) a1 = warp_sum(a1);
        if (idx_heads > 2u) a2 = warp_sum(a2);
        if (idx_heads > 3u) a3 = warp_sum(a3);
        if (lane == 0) {
            block_scores[b] = fmaxf(a0, 0.0f) + fmaxf(a1, 0.0f) + fmaxf(a2, 0.0f) + fmaxf(a3, 0.0f);
        }
    }
    __syncthreads();

    // 3. 4-pass 8-bit radix selection + 256-thread parallel ascending compaction!
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[8];
    radix_select_and_compact_256(block_scores, n_blocks, need_blocks, seq_len, out_cells, tid, wid, lane, s_hist, s_meta);
}

// High-throughput Warp-Parallel Split-KV online-softmax GQA decode over lossless INT8 KV cache
// (dense or sparse selected_cells), fused with sigmoid output gate from q_full[h, 1, d].
// Grid: h_q (16 blocks), Block: 256 (8 warps per head).
// Each warp processes 1/8 of the KV cells with ZERO __syncthreads() inside the KV loop!
// Each lane owns 8 contiguous dims [lane*8 .. lane*8+7] -> single 64-bit (int2) coalesced load per cell!
__global__ void qsa_gqa_decode_i8_gated_kernel(const float* __restrict__ q,
                                               const int8_t* __restrict__ k_cache,
                                               const uint16_t* __restrict__ k_scales,
                                               const int8_t* __restrict__ v_cache,
                                               const uint16_t* __restrict__ v_scales,
                                               const float* __restrict__ q_full,
                                               const int32_t* __restrict__ selected_cells,
                                               float* __restrict__ out,
                                               int32_t n_cells,
                                               uint32_t h_q,
                                               uint32_t h_kv,
                                               uint32_t head_dim,
                                               QsaKvView kv) {
    const uint32_t qh = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;    // 0..7 (8 warps split the KV sequence!)
    const uint32_t lane = tid & 31u;  // 0..31 (each lane owns 8 contiguous dims: lane*8 .. lane*8+7)
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;     // 0..3 (all 8 dims lie inside ONE 64-element scale group!)
    const uint32_t kh = qh / (h_q / h_kv);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    const float* q_ptr = q + static_cast<size_t>(qh) * head_dim + d0;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4u);

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    // ZERO __syncthreads() inside this entire loop!
    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (selected_cells != nullptr) ? selected_cells[idx] : idx;
        float dot = 0.0f;
        float k_sc = 0.0f;
        float v_sc_base = 0.0f;
        float fv0, fv1, fv2, fv3, fv4, fv5, fv6, fv7;
        if (kv.q4_kv) {
            const uint8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const uint8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            const uint32_t half_dim = head_dim >> 1;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * half_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * half_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * half_dim;
                ks_ptr = k_scales + row_idx * 8u;
                v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * half_dim;
                vs_ptr = v_scales + row_idx * 8u;
            }
            const uint32_t grp4 = d0 >> 5;
            k_sc = f16_to_f32(ks_ptr[grp4]);
            const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
            dot = fmaf(q0.x, decode_i4_nib(pk, 0u), dot);
            dot = fmaf(q0.y, decode_i4_nib(pk, 4u), dot);
            dot = fmaf(q0.z, decode_i4_nib(pk, 8u), dot);
            dot = fmaf(q0.w, decode_i4_nib(pk, 12u), dot);
            dot = fmaf(q1.x, decode_i4_nib(pk, 16u), dot);
            dot = fmaf(q1.y, decode_i4_nib(pk, 20u), dot);
            dot = fmaf(q1.z, decode_i4_nib(pk, 24u), dot);
            dot = fmaf(q1.w, decode_i4_nib(pk, 28u), dot);
            dot *= k_sc;
            v_sc_base = f16_to_f32(vs_ptr[grp4]);
            const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
            fv0 = decode_i4_nib(pv, 0u);
            fv1 = decode_i4_nib(pv, 4u);
            fv2 = decode_i4_nib(pv, 8u);
            fv3 = decode_i4_nib(pv, 12u);
            fv4 = decode_i4_nib(pv, 16u);
            fv5 = decode_i4_nib(pv, 20u);
            fv6 = decode_i4_nib(pv, 24u);
            fv7 = decode_i4_nib(pv, 28u);
        } else {
            const int8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const int8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = k_cache + row_idx * head_dim;
                ks_ptr = k_scales + row_idx * 4u;
                v_row_ptr = v_cache + row_idx * head_dim;
                vs_ptr = v_scales + row_idx * 4u;
            }
            k_sc = f16_to_f32(ks_ptr[grp]);
            const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
            const int32_t k0 = kb.x;
            const int32_t k1 = kb.y;
            dot = fmaf(q0.x, static_cast<float>(static_cast<int8_t>(k0 & 0xFF)), dot);
            dot = fmaf(q0.y, static_cast<float>(static_cast<int8_t>((k0 >> 8) & 0xFF)), dot);
            dot = fmaf(q0.z, static_cast<float>(static_cast<int8_t>((k0 >> 16) & 0xFF)), dot);
            dot = fmaf(q0.w, static_cast<float>(static_cast<int8_t>((k0 >> 24) & 0xFF)), dot);
            dot = fmaf(q1.x, static_cast<float>(static_cast<int8_t>(k1 & 0xFF)), dot);
            dot = fmaf(q1.y, static_cast<float>(static_cast<int8_t>((k1 >> 8) & 0xFF)), dot);
            dot = fmaf(q1.z, static_cast<float>(static_cast<int8_t>((k1 >> 16) & 0xFF)), dot);
            dot = fmaf(q1.w, static_cast<float>(static_cast<int8_t>((k1 >> 24) & 0xFF)), dot);
            dot *= k_sc;
            v_sc_base = f16_to_f32(vs_ptr[grp]);
            const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
            const int32_t v0 = vb.x;
            const int32_t v1 = vb.y;
            fv0 = static_cast<float>(static_cast<int8_t>(v0 & 0xFF));
            fv1 = static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFF));
            fv2 = static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFF));
            fv3 = static_cast<float>(static_cast<int8_t>((v0 >> 24) & 0xFF));
            fv4 = static_cast<float>(static_cast<int8_t>(v1 & 0xFF));
            fv5 = static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFF));
            fv6 = static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFF));
            fv7 = static_cast<float>(static_cast<int8_t>((v1 >> 24) & 0xFF));
        }

        const float score = warp_sum(dot) * inv_sqrt_d;
        const float new_max = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float exp_cur = expf(score - new_max);
        const float v_sc = v_sc_base * exp_cur;
        o0 = fmaf(fv0, v_sc, o0 * exp_old);
        o1 = fmaf(fv1, v_sc, o1 * exp_old);
        o2 = fmaf(fv2, v_sc, o2 * exp_old);
        o3 = fmaf(fv3, v_sc, o3 * exp_old);
        o4 = fmaf(fv4, v_sc, o4 * exp_old);
        o5 = fmaf(fv5, v_sc, o5 * exp_old);
        o6 = fmaf(fv6, v_sc, o6 * exp_old);
        o7 = fmaf(fv7, v_sc, o7 * exp_old);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    // Merge the 8 warps' partial softmax accumulators in ONE single __syncthreads()!
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0u] = o0;
    s_o[wid][d0 + 1u] = o1;
    s_o[wid][d0 + 2u] = o2;
    s_o[wid][d0 + 3u] = o3;
    s_o[wid][d0 + 4u] = o4;
    s_o[wid][d0 + 5u] = o5;
    s_o[wid][d0 + 6u] = o6;
    s_o[wid][d0 + 7u] = o7;
    __syncthreads();

    // Thread tid (0..255) merges dim `tid` across all 8 warps and applies sigmoid output gate!
    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - g_max);
            g_l += s_l[w] * scale_w;
            g_o += s_o[w][tid] * scale_w;
        }
    }
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out[static_cast<size_t>(qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Batched exact causal GQA decode over INT8 KV cache + fused sigmoid gate: Grid (h_q, batch), Block 256!
// Runs all `batch` tokens in parallel (96 blocks saturating all 26 SMs, sharing prefix KV cache in L2!).
__global__ void qsa_gqa_decode_i8_gated_window_kernel(const float* __restrict__ q_all,
                                                      const int8_t* __restrict__ k_cache,
                                                      const uint16_t* __restrict__ k_scales,
                                                      const int8_t* __restrict__ v_cache,
                                                      const uint16_t* __restrict__ v_scales,
                                                      const float* __restrict__ q_full_all,
                                                      float* __restrict__ out_all,
                                                      int32_t base_pos,
                                                      uint32_t h_q,
                                                      uint32_t h_kv,
                                                      uint32_t head_dim,
                                                      const int32_t* __restrict__ selected_cells_batch,
                                                      int32_t budget,
                                                      QsaKvView kv,
                                                      uint32_t branch_split) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh / (h_q / h_kv);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    const float* q_ptr = q_all + (static_cast<size_t>(step) * h_q + qh) * head_dim + d0;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4u);

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (sel != nullptr) ? sel[idx]
                          : ((is_b && idx > base_pos) ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1)) : idx);
        float dot = 0.0f;
        float k_sc = 0.0f;
        float v_sc_base = 0.0f;
        float fv0, fv1, fv2, fv3, fv4, fv5, fv6, fv7;
        if (kv.q4_kv) {
            const uint8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const uint8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            const uint32_t half_dim = head_dim >> 1;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * half_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * half_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * half_dim;
                ks_ptr = k_scales + row_idx * 8u;
                v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * half_dim;
                vs_ptr = v_scales + row_idx * 8u;
            }
            const uint32_t grp4 = d0 >> 5;
            k_sc = f16_to_f32(ks_ptr[grp4]);
            const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
            dot = fmaf(q0.x, decode_i4_nib(pk, 0u), dot);
            dot = fmaf(q0.y, decode_i4_nib(pk, 4u), dot);
            dot = fmaf(q0.z, decode_i4_nib(pk, 8u), dot);
            dot = fmaf(q0.w, decode_i4_nib(pk, 12u), dot);
            dot = fmaf(q1.x, decode_i4_nib(pk, 16u), dot);
            dot = fmaf(q1.y, decode_i4_nib(pk, 20u), dot);
            dot = fmaf(q1.z, decode_i4_nib(pk, 24u), dot);
            dot = fmaf(q1.w, decode_i4_nib(pk, 28u), dot);
            dot *= k_sc;
            v_sc_base = f16_to_f32(vs_ptr[grp4]);
            const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
            fv0 = decode_i4_nib(pv, 0u);
            fv1 = decode_i4_nib(pv, 4u);
            fv2 = decode_i4_nib(pv, 8u);
            fv3 = decode_i4_nib(pv, 12u);
            fv4 = decode_i4_nib(pv, 16u);
            fv5 = decode_i4_nib(pv, 20u);
            fv6 = decode_i4_nib(pv, 24u);
            fv7 = decode_i4_nib(pv, 28u);
        } else {
            const int8_t* k_row_ptr;
            const uint16_t* ks_ptr;
            const int8_t* v_row_ptr;
            const uint16_t* vs_ptr;
            if (kv.pages != nullptr) {
                const uint32_t ut = static_cast<uint32_t>(t);
                const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
                k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
                ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
                vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
            } else {
                const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
                k_row_ptr = k_cache + row_idx * head_dim;
                ks_ptr = k_scales + row_idx * 4u;
                v_row_ptr = v_cache + row_idx * head_dim;
                vs_ptr = v_scales + row_idx * 4u;
            }
            k_sc = f16_to_f32(ks_ptr[grp]);
            const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
            const int32_t k0 = kb.x;
            const int32_t k1 = kb.y;
            dot = fmaf(q0.x, static_cast<float>(static_cast<int8_t>(k0 & 0xFF)), dot);
            dot = fmaf(q0.y, static_cast<float>(static_cast<int8_t>((k0 >> 8) & 0xFF)), dot);
            dot = fmaf(q0.z, static_cast<float>(static_cast<int8_t>((k0 >> 16) & 0xFF)), dot);
            dot = fmaf(q0.w, static_cast<float>(static_cast<int8_t>((k0 >> 24) & 0xFF)), dot);
            dot = fmaf(q1.x, static_cast<float>(static_cast<int8_t>(k1 & 0xFF)), dot);
            dot = fmaf(q1.y, static_cast<float>(static_cast<int8_t>((k1 >> 8) & 0xFF)), dot);
            dot = fmaf(q1.z, static_cast<float>(static_cast<int8_t>((k1 >> 16) & 0xFF)), dot);
            dot = fmaf(q1.w, static_cast<float>(static_cast<int8_t>((k1 >> 24) & 0xFF)), dot);
            dot *= k_sc;
            v_sc_base = f16_to_f32(vs_ptr[grp]);
            const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
            const int32_t v0 = vb.x;
            const int32_t v1 = vb.y;
            fv0 = static_cast<float>(static_cast<int8_t>(v0 & 0xFF));
            fv1 = static_cast<float>(static_cast<int8_t>((v0 >> 8) & 0xFF));
            fv2 = static_cast<float>(static_cast<int8_t>((v0 >> 16) & 0xFF));
            fv3 = static_cast<float>(static_cast<int8_t>((v0 >> 24) & 0xFF));
            fv4 = static_cast<float>(static_cast<int8_t>(v1 & 0xFF));
            fv5 = static_cast<float>(static_cast<int8_t>((v1 >> 8) & 0xFF));
            fv6 = static_cast<float>(static_cast<int8_t>((v1 >> 16) & 0xFF));
            fv7 = static_cast<float>(static_cast<int8_t>((v1 >> 24) & 0xFF));
        }

        const float score = warp_sum(dot) * inv_sqrt_d;
        const float new_max = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float exp_cur = expf(score - new_max);
        const float v_sc = v_sc_base * exp_cur;
        o0 = fmaf(fv0, v_sc, o0 * exp_old);
        o1 = fmaf(fv1, v_sc, o1 * exp_old);
        o2 = fmaf(fv2, v_sc, o2 * exp_old);
        o3 = fmaf(fv3, v_sc, o3 * exp_old);
        o4 = fmaf(fv4, v_sc, o4 * exp_old);
        o5 = fmaf(fv5, v_sc, o5 * exp_old);
        o6 = fmaf(fv6, v_sc, o6 * exp_old);
        o7 = fmaf(fv7, v_sc, o7 * exp_old);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0u] = o0;
    s_o[wid][d0 + 1u] = o1;
    s_o[wid][d0 + 2u] = o2;
    s_o[wid][d0 + 3u] = o3;
    s_o[wid][d0 + 4u] = o4;
    s_o[wid][d0 + 5u] = o5;
    s_o[wid][d0 + 6u] = o6;
    s_o[wid][d0 + 7u] = o7;
    __syncthreads();

    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);

    float g_l = 0.0f;
    float g_o = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - g_max);
            g_l += s_l[w] * scale_w;
            g_o += s_o[w][tid] * scale_w;
        }
    }
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Phase 10 Zero-Barrier 4-Head-Per-Warp Split-KV QSA Attention (Grid (h_q/4, batch), Block 256):
// All 8 warps split n_cells in parallel with ZERO __syncthreads() in the K/V loop!
// Each thread holds 4 Q-heads sharing 1 KV head in registers -> 4x LESS L2/GDDR7 K/V traffic AND 4x fewer int8->f32 unpacks!
// Works identically for BOTH dense AND sparse QSA (all 4 Q-heads of token `step` share the exact same selected_cells)!
__global__ void __launch_bounds__(256, 2)
qsa_gqa_decode_i8_gated_q4_window_kernel(const float* __restrict__ q_all,
                                         const int8_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ k_scales,
                                         const int8_t* __restrict__ v_cache,
                                         const uint16_t* __restrict__ v_scales,
                                         const float* __restrict__ q_full_all,
                                         float* __restrict__ out_all,
                                         int32_t base_pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         const int32_t* __restrict__ selected_cells_batch,
                                         int32_t budget,
                                         QsaKvView kv,
                                         uint32_t branch_split) {
    const uint32_t qh0 = blockIdx.x * 4u;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    // Load 4 Q-heads into registers (32 floats) and pre-scale by log2(e)/sqrt(d) ONCE!
    float4 q0[4], q1[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        q0[h] = a;
        q1[h] = b;
    }

    float m_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

    // ZERO __syncthreads() in the entire K/V loop!
    for (int32_t idx = static_cast<int32_t>(wid); idx < n_cells; idx += 8) {
        const int32_t t = (sel != nullptr) ? sel[idx]
                          : ((is_b && idx > base_pos) ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1)) : idx);
        const int8_t* k_row_ptr;
        const uint16_t* ks_ptr;
        const int8_t* v_row_ptr;
        const uint16_t* vs_ptr;
        if (kv.pages != nullptr) {
            const uint32_t ut = static_cast<uint32_t>(t);
            const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
            k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
            v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
        } else {
            const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
            k_row_ptr = k_cache + row_idx * head_dim;
            ks_ptr = k_scales + row_idx * 4u;
            v_row_ptr = v_cache + row_idx * head_dim;
            vs_ptr = v_scales + row_idx * 4u;
        }

        // Unpack K ONCE into 8 floats and reuse across all 4 Q-heads!
        const float k_sc = f16_to_f32(ks_ptr[grp]);
        const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
        const float fk0 = static_cast<float>(static_cast<int8_t>(kb.x & 0xFF));
        const float fk1 = static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF));
        const float fk2 = static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF));
        const float fk3 = static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF));
        const float fk4 = static_cast<float>(static_cast<int8_t>(kb.y & 0xFF));
        const float fk5 = static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF));
        const float fk6 = static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF));
        const float fk7 = static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF));

        // Unpack V ONCE into 8 floats and reuse across all 4 Q-heads!
        const float v_sc_base = f16_to_f32(vs_ptr[grp]);
        const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
        const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
        const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
        const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
        const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
        const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
        const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
        const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
        const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));

#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            float dot = 0.0f;
            dot = fmaf(q0[h].x, fk0, dot);
            dot = fmaf(q0[h].y, fk1, dot);
            dot = fmaf(q0[h].z, fk2, dot);
            dot = fmaf(q0[h].w, fk3, dot);
            dot = fmaf(q1[h].x, fk4, dot);
            dot = fmaf(q1[h].y, fk5, dot);
            dot = fmaf(q1[h].z, fk6, dot);
            dot = fmaf(q1[h].w, fk7, dot);
            const float score = warp_sum(dot * k_sc);
            const float new_max = fmaxf(m_max[h], score);
            const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
            const float exp_cur = exp2f(score - new_max);
            const float v_sc = v_sc_base * exp_cur;
            o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
            o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
            o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
            o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
            o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
            o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
            o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
            o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
            l_sum[h] = l_sum[h] * exp_old + exp_cur;
            m_max[h] = new_max;
        }
    }

    // Reuse ONE 8 KB shared-memory slab sequentially across the 4 Q-heads (only 4 tiny merges total!)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;

#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
        const uint32_t qh = qh0 + h;
        const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
        out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
        if (h < 3u) __syncthreads();
    }
}

// Stage 3B: Split-KV=2 4-Head-Per-Warp QSA Attention (Grid (h_q/4, batch, 2) = 40..64 CTAs on 26 SMs!).
// Eliminates SM under-fill at batch=4..6 and wave tail at batch=7..8, writing 258-float partials per (step, qh, split).
__global__ void __launch_bounds__(256, 2)
qsa_gqa_decode_i8_gated_q4_split2_kernel(const float* __restrict__ q_all,
                                         const int8_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ k_scales,
                                         const int8_t* __restrict__ v_cache,
                                         const uint16_t* __restrict__ v_scales,
                                         float* __restrict__ split_scratch,
                                         int32_t base_pos,
                                         uint32_t h_q,
                                         uint32_t h_kv,
                                         uint32_t head_dim,
                                         const int32_t* __restrict__ selected_cells_batch,
                                         int32_t budget,
                                         QsaKvView kv,
                                         uint32_t branch_split) {
    const uint32_t qh0 = blockIdx.x * 4u;
    const uint32_t step = blockIdx.y;
    const uint32_t split = blockIdx.z;  // 0 or 1
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = lane * 8u;
    const uint32_t grp = d0 >> 6;
    const uint32_t kh = qh0 / (h_q / h_kv);
    const float q_scale = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel =
        use_sparse ? (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)) : nullptr;
    const int32_t total_tail = is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells = use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len;

    float4 q0[4], q1[4];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + (qh0 + h)) * head_dim + d0;
        float4 a = *reinterpret_cast<const float4*>(qp);
        float4 b = *reinterpret_cast<const float4*>(qp + 4u);
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        q0[h] = a;
        q1[h] = b;
    }

    float m_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) o[h][j] = 0.0f;
    }

    for (int32_t idx = static_cast<int32_t>(split * 8u + wid); idx < n_cells; idx += 16) {
        const int32_t t = (sel != nullptr) ? sel[idx]
                          : ((is_b && idx > base_pos) ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1)) : idx);
        const int8_t* k_row_ptr;
        const uint16_t* ks_ptr;
        const int8_t* v_row_ptr;
        const uint16_t* vs_ptr;
        if (kv.pages != nullptr) {
            const uint32_t ut = static_cast<uint32_t>(t);
            const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
            const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kh;
            k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * head_dim;
            ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
            v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * head_dim;
            vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
        } else {
            const size_t row_idx = static_cast<size_t>(t) * h_kv + kh;
            k_row_ptr = k_cache + row_idx * head_dim;
            ks_ptr = k_scales + row_idx * 4u;
            v_row_ptr = v_cache + row_idx * head_dim;
            vs_ptr = v_scales + row_idx * 4u;
        }

        const float k_sc = f16_to_f32(ks_ptr[grp]);
        const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + d0);
        const float fk0 = static_cast<float>(static_cast<int8_t>(kb.x & 0xFF));
        const float fk1 = static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF));
        const float fk2 = static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF));
        const float fk3 = static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF));
        const float fk4 = static_cast<float>(static_cast<int8_t>(kb.y & 0xFF));
        const float fk5 = static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF));
        const float fk6 = static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF));
        const float fk7 = static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF));

        const float v_sc_base = f16_to_f32(vs_ptr[grp]);
        const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + d0);
        const float fv0 = static_cast<float>(static_cast<int8_t>(vb.x & 0xFF));
        const float fv1 = static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF));
        const float fv2 = static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF));
        const float fv3 = static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF));
        const float fv4 = static_cast<float>(static_cast<int8_t>(vb.y & 0xFF));
        const float fv5 = static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF));
        const float fv6 = static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF));
        const float fv7 = static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF));

#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            float dot = 0.0f;
            dot = fmaf(q0[h].x, fk0, dot);
            dot = fmaf(q0[h].y, fk1, dot);
            dot = fmaf(q0[h].z, fk2, dot);
            dot = fmaf(q0[h].w, fk3, dot);
            dot = fmaf(q1[h].x, fk4, dot);
            dot = fmaf(q1[h].y, fk5, dot);
            dot = fmaf(q1[h].z, fk6, dot);
            dot = fmaf(q1[h].w, fk7, dot);
            const float score = warp_sum(dot * k_sc);
            const float new_max = fmaxf(m_max[h], score);
            const float exp_old = (m_max[h] == -FLT_MAX) ? 0.0f : exp2f(m_max[h] - new_max);
            const float exp_cur = exp2f(score - new_max);
            const float v_sc = v_sc_base * exp_cur;
            o[h][0] = fmaf(fv0, v_sc, o[h][0] * exp_old);
            o[h][1] = fmaf(fv1, v_sc, o[h][1] * exp_old);
            o[h][2] = fmaf(fv2, v_sc, o[h][2] * exp_old);
            o[h][3] = fmaf(fv3, v_sc, o[h][3] * exp_old);
            o[h][4] = fmaf(fv4, v_sc, o[h][4] * exp_old);
            o[h][5] = fmaf(fv5, v_sc, o[h][5] * exp_old);
            o[h][6] = fmaf(fv6, v_sc, o[h][6] * exp_old);
            o[h][7] = fmaf(fv7, v_sc, o[h][7] * exp_old);
            l_sum[h] = l_sum[h] * exp_old + exp_cur;
            m_max[h] = new_max;
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];

#pragma unroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        if (lane == 0u) {
            s_m[wid] = m_max[h];
            s_l[wid] = l_sum[h];
        }
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) s_o[wid][d0 + j] = o[h][j];
        __syncthreads();

        float g_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                const float scale_w = exp2f(s_m[w] - g_max);
                g_l += s_l[w] * scale_w;
                g_o += s_o[w][tid] * scale_w;
            }
        }
        const uint32_t qh = qh0 + h;
        float* sp = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * 2u + split) * 258u;
        if (tid == 0u) {
            sp[0] = g_max;
            sp[1] = g_l;
        }
        sp[2u + tid] = g_o;
        if (h < 3u) __syncthreads();
    }
}

__global__ void qsa_gqa_decode_i8_gated_merge2_kernel(const float* __restrict__ split_scratch,
                                                      const float* __restrict__ q_full_all,
                                                      float* __restrict__ out_all,
                                                      uint32_t h_q,
                                                      uint32_t head_dim) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float* s0 = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * 2u + 0u) * 258u;
    const float* s1 = s0 + 258u;
    const float m0 = s0[0], l0 = s0[1];
    const float m1 = s1[0], l1 = s1[1];
    const float g_max = fmaxf(m0, m1);
    const float w0 = (l0 > 0.0f) ? exp2f(m0 - g_max) : 0.0f;
    const float w1 = (l1 > 0.0f) ? exp2f(m1 - g_max) : 0.0f;
    const float g_l = l0 * w0 + l1 * w1;
    const float g_o = s0[2u + tid] * w0 + s1[2u + tid] * w1;
    const float attn_d = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Unified Sparse + Dense Split-KV Tensor-Core Attention for Sign-Magnitude Group-32 INT4 KV!
// Unpacks 4 INT4 nibbles -> 4 FP8-E4M3 bytes in 6 instructions via __byte_perm (int4x4_to_fp8x4).
// Uses native mma.sync.m16n8k32.e4m3 on sm_89+/sm_120a/sm_121a and mma.sync.m16n8k16.f16 fallback on sm_86.
// Grid: dim3(h_kv=2, n_splits<=16, batch), Block: 128 (4 warps x 64 dims/warp = 2 Group-32 scales/warp).
__global__ void __launch_bounds__(128, 3)
qsa_sparse_splitkv_i4_tc_kernel(const float* __restrict__ q_all,
                                const int8_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ k_scales,
                                const int8_t* __restrict__ v_cache,
                                const uint16_t* __restrict__ v_scales,
                                float* __restrict__ split_scratch,
                                int32_t base_pos,
                                uint32_t h_q,
                                uint32_t h_kv,
                                const int32_t* __restrict__ selected_cells_batch,
                                int32_t budget,
                                int32_t n_cells_override,
                                QsaKvView kv,
                                uint32_t branch_split) {
    union QsaI4TcSmem {
        alignas(16) uint8_t s_q_init[8][256];      //  2,048 B
        struct {
            alignas(16) uint8_t s_k[32][264];      //  8,448 B
            alignas(16) uint8_t s_vt[4][64][36];   //  9,216 B
            alignas(16) float s_sp[4][8][33];      //  4,224 B
            alignas(16) float s_al[8];             //     32 B
            alignas(16) float s_ksc4[32][8];       //  1,024 B
            alignas(16) float s_vsc4[32][8];       //  1,024 B
        } kv;                                      // 23,968 B
        alignas(16) float s_out[8][256];           //  8,192 B
    };
    static_assert(sizeof(QsaI4TcSmem) <= 25600u, "QsaI4TcSmem must fit well within 48 KiB");
    __shared__ QsaI4TcSmem sm;
    __shared__ float s_qsc[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 2 group-32 scales)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;
    const uint32_t qh = kvh * 8u + grp;

    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (n_cells_override > 0)
                                ? (selected_cells_batch != nullptr)
                                : (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse
                             ? ((n_cells_override > 0)
                                    ? selected_cells_batch
                                    : (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)))
                             : nullptr;
    const int32_t total_tail =
        is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells =
        (n_cells_override > 0) ? n_cells_override : (use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len);

    const int32_t per_sp = (n_cells + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits);
    const int32_t idx_lo = static_cast<int32_t>(sp) * per_sp;
    const int32_t idx_hi = (idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo;
    const int32_t n_toks = idx_hi - idx_lo;

    if (n_toks <= 0) {
        if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh_w) * n_splits + sp) * 258u;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        return;
    }

    // 0. Quantize all 8 GQA Q heads for this (step, kvh) to FP8-E4M3.
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
        float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
        qm = warp_max(qm);
        const float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
        const float inv = 1.0f / qsc;
        const uint16_t p0 = f32x2_to_fp8x2_u16(q0.x * inv, q0.y * inv);
        const uint16_t p1 = f32x2_to_fp8x2_u16(q0.z * inv, q0.w * inv);
        const uint16_t p2 = f32x2_to_fp8x2_u16(q1.x * inv, q1.y * inv);
        const uint16_t p3 = f32x2_to_fp8x2_u16(q1.z * inv, q1.w * inv);
        *reinterpret_cast<uint2*>(&sm.s_q_init[h_loc][lane * 8u]) =
            make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                       static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        if (lane == 0u) s_qsc[h_loc] = qsc;
    }
    __syncthreads();

    constexpr float kAttnScale = 0.0625f;  // 1 / sqrt(256)
    const float qsc = s_qsc[grp] * kAttnScale;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t qa[2][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 2u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 32u;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4u]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16u + t4 * 4u]);
    }
#else
    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + t4 * 2u]));
        qa16[ki][1] = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]));
    }
#endif
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;         // 0..3 (64 dims each)
    const uint32_t d_loc0 = (lane & 7u) * 8u;

    // 1. CTA-uniform loop over 32-token KV tiles.
    for (int32_t off = 0; off < n_toks; off += 32) {
        const int32_t n_t = min(32, n_toks - off);
#pragma unroll
        for (int32_t step_l = 0; step_l < 8; ++step_l) {
            const int32_t t_loc = static_cast<int32_t>(d_grp) + step_l * 4;
            if (t_loc < n_t) {
                const int32_t idx = idx_lo + off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx]
                                  : ((is_b && idx > base_pos)
                                         ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1))
                                         : idx);
                const uint8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                const uint8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = pg + QsaKvView::kQ4KDataOff + row_idx * 128u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4KScaleOff) + row_idx * 8u;
                    v_row_ptr = pg + QsaKvView::kQ4VDataOff + row_idx * 128u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kQ4VScaleOff) + row_idx * 8u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const uint8_t*>(k_cache) + row_idx * 128u;
                    ks_ptr = k_scales + row_idx * 8u;
                    v_row_ptr = reinterpret_cast<const uint8_t*>(v_cache) + row_idx * 128u;
                    vs_ptr = v_scales + row_idx * 8u;
                }
                const uint32_t pk = reinterpret_cast<const uint32_t*>(k_row_ptr)[lane];
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) =
                    make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                const uint32_t pv = reinterpret_cast<const uint32_t*>(v_row_ptr)[lane];
                uint32_t v2[2] = {int4x4_to_fp8x4(pv & 0xFFFFu), int4x4_to_fp8x4(pv >> 16)};
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(v2);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = vb[j];
                }
                if (lane < 8u) {
                    sm.kv.s_ksc4[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                    sm.kv.s_vsc4[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint2(0u, 0u);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = 0u;
                }
                if (lane < 8u) {
                    sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                    sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        // QK^T via Tensor Cores (each ki = 32 dims = 1 exact Group-32 scale).
        float ps[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t ko = d_grp * 64u + ki * 32u;
            const uint32_t g = d_grp * 2u + ki;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t kr = nb * 8u + grp;
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8(t0, t1, d2, d3, qa[ki][0], 0u, qa[ki][1], 0u, b0, b1);
#else
#pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = ko + sub * 16u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + t4 * 2u]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_k[kr][ks + 8u + t4 * 2u]));
                    mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki * 2u + sub][0], 0u, qa16[ki * 2u + sub][1], 0u, b0, b1);
                }
#endif
                ps[nb][0] = fmaf(t0, sm.kv.s_ksc4[c0][g], ps[nb][0]);
                ps[nb][1] = fmaf(t1, sm.kv.s_ksc4[c1][g], ps[nb][1]);
            }
        }
#pragma unroll
        for (uint32_t nb = 0u; nb < 4u; ++nb) {
            const uint32_t c0 = nb * 8u + t4 * 2u;
            sm.kv.s_sp[d_grp][grp][c0 + 0u] = ps[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1u] = ps[nb][1];
        }
        __syncthreads();

        // Online softmax on warp 0 (d_grp == 0 is warp-uniform; all 32 lanes participate in shuffles).
        if (d_grp == 0u) {
            float sv[4][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][grp][c0] + sm.kv.s_sp[1][grp][c0] +
                                  sm.kv.s_sp[2][grp][c0] + sm.kv.s_sp[3][grp][c0]) * qsc;
                const float s1 = (sm.kv.s_sp[0][grp][c1] + sm.kv.s_sp[1][grp][c1] +
                                  sm.kv.s_sp[2][grp][c1] + sm.kv.s_sp[3][grp][c1]) * qsc;
                sv[nb][0] = (static_cast<int32_t>(c0) < n_t) ? s0 : -1e30f;
                sv[nb][1] = (static_cast<int32_t>(c1) < n_t) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? __expf(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 4u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && static_cast<int32_t>(c0) < n_t) ? __expf(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && static_cast<int32_t>(c1) < n_t) ? __expf(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][grp][c0] = e0;
                sm.kv.s_sp[0][grp][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[grp] = alpha;
        }
        __syncthreads();

        // PV via Tensor Cores (2 Group-32 V groups per warp = 64 output dims).
        const float alpha = sm.kv.s_al[grp];
#pragma unroll
        for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
            const uint32_t g = d_grp * 2u + g2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const uint32_t k0 = t4 * 4u;
            const uint32_t k1 = 16u + t4 * 4u;
            float p0[4], p1[4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                p0[j] = sm.kv.s_sp[0][grp][k0 + j] * sm.kv.s_vsc4[k0 + j][g];
                p1[j] = sm.kv.s_sp[0][grp][k1 + j] * sm.kv.s_vsc4[k1 + j][g];
                pmax = fmaxf(pmax, fmaxf(p0[j], p1[j]));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            const uint32_t pa0 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[0] * inv_p, p0[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p0[2] * inv_p, p0[3] * inv_p)) << 16);
            const uint32_t pa2 = static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[0] * inv_p, p1[1] * inv_p)) |
                                 (static_cast<uint32_t>(f32x2_to_fp8x2_u16(p1[2] * inv_p, p1[3] * inv_p)) << 16);
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][16u + t4 * 4u]);
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k32_fp8(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
                o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
            }
#else
            float pv_f[2][4];
            float pmax = 0.0f;
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                const uint32_t ka = sk * 16u + t4 * 2u;
                const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                pv_f[sk][0] = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_vsc4[ka + 0u][g];
                pv_f[sk][1] = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_vsc4[ka + 1u][g];
                pv_f[sk][2] = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_vsc4[kb + 0u][g];
                pv_f[sk][3] = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_vsc4[kb + 1u][g];
                pmax = fmaxf(pmax, fmaxf(fmaxf(pv_f[sk][0], pv_f[sk][1]), fmaxf(pv_f[sk][2], pv_f[sk][3])));
            }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
            const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
            const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            uint32_t pa16[2][2];
#pragma unroll
            for (uint32_t sk = 0u; sk < 2u; ++sk) {
                pa16[sk][0] = pack_f32x2_f16x2_u32(pv_f[sk][0] * inv_p, pv_f[sk][1] * inv_p);
                pa16[sk][1] = pack_f32x2_f16x2_u32(pv_f[sk][2] * inv_p, pv_f[sk][3] * inv_p);
            }
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t dt = g2 * 4u + sub;
                const uint32_t dv = dt * 8u + grp;
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (uint32_t sk = 0u; sk < 2u; ++sk) {
                    const uint32_t ka = sk * 16u + t4 * 2u;
                    const uint32_t kb = sk * 16u + 8u + t4 * 2u;
                    const uint32_t b0 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_vt[d_grp][dv][ka]));
                    const uint32_t b1 = fp8x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&sm.kv.s_vt[d_grp][dv][kb]));
                    mma_m16n8k16_f16(t0, t1, d2, d3, pa16[sk][0], 0u, pa16[sk][1], 0u, b0, b1);
                }
                o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
            }
#endif
        }
        __syncthreads();
    }

    // 2. Write split partial (m, l, o[256]) to split_scratch with 100% coalesced 128B warp stores.
    if (d_grp == 0u && t4 == 0u) {
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * n_splits + sp) * 258u;
        dst[0] = m_cur;
        dst[1] = l_cur;
    }
    __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0];
        sm.s_out[grp][d0 + 1u] = o[dt][1];
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
        }
    }
}

// Unified Sparse + Dense Split-KV FP16 Tensor-Core Attention for lossless Group-64 INT8 KV!
// Works identically on sm_86, sm_89, sm_120a, and sm_121a (int8 [-127..127] -> FP16 is 100% lossless!).
// Each warp owns 64 dims = exactly ONE INT8 scale group -> 21.4 KiB SMEM, 0 spills, up to 16 splits!
__global__ void __launch_bounds__(128, 3)
qsa_sparse_splitkv_i8_tc_kernel(const float* __restrict__ q_all,
                                const int8_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ k_scales,
                                const int8_t* __restrict__ v_cache,
                                const uint16_t* __restrict__ v_scales,
                                float* __restrict__ split_scratch,
                                int32_t base_pos,
                                uint32_t h_q,
                                uint32_t h_kv,
                                const int32_t* __restrict__ selected_cells_batch,
                                int32_t budget,
                                int32_t n_cells_override,
                                QsaKvView kv,
                                uint32_t branch_split) {
    union QsaI8TcSmem {
        alignas(16) uint16_t s_q_init[8][256];      //  4,096 B (__half)
        struct {
            alignas(16) uint16_t s_k[16][264];      //  8,448 B (__half, 16-byte aligned rows)
            alignas(16) uint16_t s_vt[4][64][20];   // 10,240 B (__half, 4-byte aligned rows)
            alignas(16) float s_sp[4][8][17];       //  2,176 B
            alignas(16) float s_al[8];              //     32 B
            alignas(16) float s_ksc[16][4];         //    256 B
            alignas(16) float s_vsc[16][4];         //    256 B
        } kv;                                       // 21,408 B
        alignas(16) float s_out[8][256];            //  8,192 B
    };
    static_assert(sizeof(QsaI8TcSmem) <= 24576u, "QsaI8TcSmem must fit well within 48 KiB");
    __shared__ QsaI8TcSmem sm;
    __shared__ float s_qsc[8];

    const uint32_t kvh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t n_splits = gridDim.y;
    const uint32_t step = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t d_grp = tid >> 5;   // 0..3 (64 dims each = 1 exact INT8 group-64!)
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7 (GQA head)
    const uint32_t t4 = lane & 3u;
    const uint32_t qh = kvh * 8u + grp;

    const bool is_b = (branch_split > 0u && step >= branch_split);
    const int32_t seq_len = is_b ? (base_pos + 2 + static_cast<int32_t>(step - branch_split))
                                 : (base_pos + static_cast<int32_t>(step) + 1);
    const bool use_sparse = (n_cells_override > 0)
                                ? (selected_cells_batch != nullptr)
                                : (selected_cells_batch != nullptr && budget > 0 && seq_len > budget);
    const int32_t* sel = use_sparse
                             ? ((n_cells_override > 0)
                                    ? selected_cells_batch
                                    : (selected_cells_batch + static_cast<size_t>(step) * static_cast<uint32_t>(budget)))
                             : nullptr;
    const int32_t total_tail =
        is_b ? (((base_pos + 1) & 3) + static_cast<int32_t>(step - branch_split + 1u)) : (seq_len & 3);
    const int32_t n_cells =
        (n_cells_override > 0) ? n_cells_override : (use_sparse ? (((budget - total_tail) & ~3) + total_tail) : seq_len);

    const int32_t per_sp = (n_cells + static_cast<int32_t>(n_splits) - 1) / static_cast<int32_t>(n_splits);
    const int32_t idx_lo = static_cast<int32_t>(sp) * per_sp;
    const int32_t idx_hi = (idx_lo < n_cells) ? min(n_cells, idx_lo + per_sp) : idx_lo;
    const int32_t n_toks = idx_hi - idx_lo;

    if (n_toks <= 0) {
        if (tid < 8u) {
            const uint32_t qh_w = kvh * 8u + tid;
            float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh_w) * n_splits + sp) * 258u;
            dst[0] = -FLT_MAX;
            dst[1] = 0.0f;
        }
        return;
    }

    // 0. Normalize and convert all 8 GQA Q heads to FP16 (immune to FP16 overflow/underflow).
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        const float* qp = q_all + (static_cast<size_t>(step) * h_q + h_abs) * 256u + lane * 8u;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4u);
        float qm = fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w)));
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
        qm = warp_max(qm);
        const float qsc = fmaxf(qm * (1.0f / 256.0f), 1e-12f);
        const float inv = 1.0f / qsc;
        uint4 out4;
        out4.x = pack_f32x2_f16x2_u32(q0.x * inv, q0.y * inv);
        out4.y = pack_f32x2_f16x2_u32(q0.z * inv, q0.w * inv);
        out4.z = pack_f32x2_f16x2_u32(q1.x * inv, q1.y * inv);
        out4.w = pack_f32x2_f16x2_u32(q1.z * inv, q1.w * inv);
        *reinterpret_cast<uint4*>(&sm.s_q_init[h_loc][lane * 8u]) = out4;
        if (lane == 0u) s_qsc[h_loc] = qsc;
    }
    __syncthreads();

    constexpr float kAttnScale = 0.0625f;  // 1 / sqrt(256)
    const float qsc = s_qsc[grp] * kAttnScale;

    uint32_t qa16[4][2];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = d_grp * 64u + ki * 16u;
        qa16[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 2u]);
        qa16[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 8u + t4 * 2u]);
    }
    __syncthreads();  // sm.s_q_init is dead -> reuse as sm.kv!

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    float o[8][2];
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
    }

    const uint32_t d_w4 = lane >> 3;
    const uint32_t d_loc0 = (lane & 7u) * 8u;

    // 1. CTA-uniform loop over 16-token KV tiles.
    for (int32_t off = 0; off < n_toks; off += 16) {
        const int32_t n_t = min(16, n_toks - off);
#pragma unroll
        for (int32_t step_l = 0; step_l < 4; ++step_l) {
            const int32_t t_loc = static_cast<int32_t>(d_grp) + step_l * 4;
            if (t_loc < n_t) {
                const int32_t idx = idx_lo + off + t_loc;
                const int32_t t = (sel != nullptr) ? sel[idx]
                                  : ((is_b && idx > base_pos)
                                         ? (base_pos + static_cast<int32_t>(branch_split) + (idx - base_pos - 1))
                                         : idx);
                const int8_t* k_row_ptr;
                const uint16_t* ks_ptr;
                const int8_t* v_row_ptr;
                const uint16_t* vs_ptr;
                if (kv.pages != nullptr) {
                    const uint32_t ut = static_cast<uint32_t>(t);
                    const uint8_t* pg = kv_layer_page_ro(kv, ut >> QsaKvView::kPageShift);
                    const size_t row_idx = static_cast<size_t>(ut & QsaKvView::kPageMask) * h_kv + kvh;
                    k_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kKDataOff) + row_idx * 256u;
                    ks_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kKScaleOff) + row_idx * 4u;
                    v_row_ptr = reinterpret_cast<const int8_t*>(pg + QsaKvView::kVDataOff) + row_idx * 256u;
                    vs_ptr = reinterpret_cast<const uint16_t*>(pg + QsaKvView::kVScaleOff) + row_idx * 4u;
                } else {
                    const size_t row_idx = static_cast<size_t>(t) * h_kv + kvh;
                    k_row_ptr = k_cache + row_idx * 256u;
                    ks_ptr = k_scales + row_idx * 4u;
                    v_row_ptr = v_cache + row_idx * 256u;
                    vs_ptr = v_scales + row_idx * 4u;
                }
                const int2 kb = *reinterpret_cast<const int2*>(k_row_ptr + lane * 8u);
                uint4 kh4;
                kh4.x = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>(kb.x & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.x >> 8) & 0xFF)));
                kh4.y = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>((kb.x >> 16) & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.x >> 24) & 0xFF)));
                kh4.z = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>(kb.y & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.y >> 8) & 0xFF)));
                kh4.w = pack_f32x2_f16x2_u32(static_cast<float>(static_cast<int8_t>((kb.y >> 16) & 0xFF)),
                                             static_cast<float>(static_cast<int8_t>((kb.y >> 24) & 0xFF)));
                *reinterpret_cast<uint4*>(&sm.kv.s_k[t_loc][lane * 8u]) = kh4;

                const int2 vb = *reinterpret_cast<const int2*>(v_row_ptr + lane * 8u);
                sm.kv.s_vt[d_w4][d_loc0 + 0u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>(vb.x & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 1u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 8) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 2u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 16) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 3u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.x >> 24) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 4u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>(vb.y & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 5u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 8) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 6u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 16) & 0xFF)));
                sm.kv.s_vt[d_w4][d_loc0 + 7u][t_loc] = f32_to_f16(static_cast<float>(static_cast<int8_t>((vb.y >> 24) & 0xFF)));
                if (lane < 4u) {
                    sm.kv.s_ksc[t_loc][lane] = f16_to_f32(ks_ptr[lane]);
                    sm.kv.s_vsc[t_loc][lane] = f16_to_f32(vs_ptr[lane]);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.kv.s_k[t_loc][lane * 8u]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = 0u;
                }
                if (lane < 4u) {
                    sm.kv.s_ksc[t_loc][lane] = 0.0f;
                    sm.kv.s_vsc[t_loc][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        // QK^T via FP16 Tensor Cores (all 4 K=16 steps share ONE group-64 scale s_ksc[c][d_grp]).
#pragma unroll
        for (uint32_t nb = 0u; nb < 2u; ++nb) {
            const uint32_t kr = nb * 8u + grp;
            const uint32_t c0 = nb * 8u + t4 * 2u;
            const uint32_t c1 = c0 + 1u;
            float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                const uint32_t ko = d_grp * 64u + ki * 16u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 2u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 8u + t4 * 2u]);
                mma_m16n8k16_f16(t0, t1, d2, d3, qa16[ki][0], 0u, qa16[ki][1], 0u, b0, b1);
            }
            sm.kv.s_sp[d_grp][grp][c0] = t0 * sm.kv.s_ksc[c0][d_grp];
            sm.kv.s_sp[d_grp][grp][c1] = t1 * sm.kv.s_ksc[c1][d_grp];
        }
        __syncthreads();

        // Online softmax on warp 0 (d_grp == 0 is warp-uniform).
        if (d_grp == 0u) {
            float sv[2][2];
            float rmax = -1e30f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 2u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float s0 = (sm.kv.s_sp[0][grp][c0] + sm.kv.s_sp[1][grp][c0] +
                                  sm.kv.s_sp[2][grp][c0] + sm.kv.s_sp[3][grp][c0]) * qsc;
                const float s1 = (sm.kv.s_sp[0][grp][c1] + sm.kv.s_sp[1][grp][c1] +
                                  sm.kv.s_sp[2][grp][c1] + sm.kv.s_sp[3][grp][c1]) * qsc;
                sv[nb][0] = (static_cast<int32_t>(c0) < n_t) ? s0 : -1e30f;
                sv[nb][1] = (static_cast<int32_t>(c1) < n_t) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            const bool has = (rmax > -1e29f);
            const float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            const float alpha = has ? ((l_cur > 0.0f) ? __expf(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
#pragma unroll
            for (uint32_t nb = 0u; nb < 2u; ++nb) {
                const uint32_t c0 = nb * 8u + t4 * 2u;
                const uint32_t c1 = c0 + 1u;
                const float e0 = (has && static_cast<int32_t>(c0) < n_t) ? __expf(sv[nb][0] - nm) : 0.0f;
                const float e1 = (has && static_cast<int32_t>(c1) < n_t) ? __expf(sv[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[0][grp][c0] = e0;
                sm.kv.s_sp[0][grp][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            if (has) {
                l_cur = fmaf(l_cur, alpha, rsum);
                m_cur = nm;
            }
            if (t4 == 0u) sm.kv.s_al[grp] = alpha;
        }
        __syncthreads();

        // PV via FP16 Tensor Cores (1 Group-64 V scale per warp = 64 output dims).
        const float alpha = sm.kv.s_al[grp];
        const uint32_t ka = t4 * 2u;
        const uint32_t kb = 8u + t4 * 2u;
        const float p0 = sm.kv.s_sp[0][grp][ka + 0u] * sm.kv.s_vsc[ka + 0u][d_grp];
        const float p1 = sm.kv.s_sp[0][grp][ka + 1u] * sm.kv.s_vsc[ka + 1u][d_grp];
        const float p2 = sm.kv.s_sp[0][grp][kb + 0u] * sm.kv.s_vsc[kb + 0u][d_grp];
        const float p3 = sm.kv.s_sp[0][grp][kb + 1u] * sm.kv.s_vsc[kb + 1u][d_grp];
        float pmax = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
        const float psc = fmaxf(pmax * (1.0f / 256.0f), 1e-12f);
        const float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
        const uint32_t pa0 = pack_f32x2_f16x2_u32(p0 * inv_p, p1 * inv_p);
        const uint32_t pa2 = pack_f32x2_f16x2_u32(p2 * inv_p, p3 * inv_p);
#pragma unroll
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            const uint32_t dv = dt * 8u + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][ka]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][kb]);
            float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_f16(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
            o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
            o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
        }
        __syncthreads();
    }

    // 2. Write split partial (m, l, o[256]) to split_scratch.
    if (d_grp == 0u && t4 == 0u) {
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + qh) * n_splits + sp) * 258u;
        dst[0] = m_cur;
        dst[1] = l_cur;
    }
    __syncthreads();  // sm.kv is dead -> reuse as sm.s_out[8][256]!
#pragma unroll
    for (uint32_t dt = 0u; dt < 8u; ++dt) {
        const uint32_t d0 = d_grp * 64u + dt * 8u + t4 * 2u;
        sm.s_out[grp][d0 + 0u] = o[dt][0];
        sm.s_out[grp][d0 + 1u] = o[dt][1];
    }
    __syncthreads();
    for (uint32_t h_loc = d_grp; h_loc < 8u; h_loc += 4u) {
        const uint32_t h_abs = kvh * 8u + h_loc;
        float* dst = split_scratch + ((static_cast<size_t>(step) * h_q + h_abs) * n_splits + sp) * 258u + 2u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j * 32u + lane] = sm.s_out[h_loc][j * 32u + lane];
        }
    }
}

// Generalized Split-KV Reduce + Fused Sigmoid Gate for n_splits in [1..32] (Grid: (h_q, batch), Block: 256).
__global__ void qsa_sparse_splitkv_reduce_kernel(const float* __restrict__ split_scratch,
                                                 const float* __restrict__ q_full_all,
                                                 float* __restrict__ out_all,
                                                 uint32_t h_q,
                                                 uint32_t head_dim,
                                                 uint32_t n_splits) {
    const uint32_t qh = blockIdx.x;
    const uint32_t step = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (tid >= head_dim || n_splits == 0u || n_splits > 32u) return;

    __shared__ float s_fac[32];
    __shared__ float s_inv_gl;

    const float* base = split_scratch + (static_cast<size_t>(step) * h_q + qh) * n_splits * 258u;
    // Warp 0 only (tid < 32 is strictly warp-uniform!).
    if (tid < 32u) {
        const bool valid = (tid < n_splits);
        const float m_s = valid ? base[static_cast<size_t>(tid) * 258u + 0u] : -FLT_MAX;
        const float l_s = valid ? base[static_cast<size_t>(tid) * 258u + 1u] : 0.0f;
        const float gm = warp_max((l_s > 0.0f) ? m_s : -FLT_MAX);
        const float f = (valid && l_s > 0.0f) ? __expf(m_s - gm) : 0.0f;
        s_fac[tid] = f;
        const float gl = warp_sum(l_s * f);
        if (tid == 0u) s_inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float go = 0.0f;
    for (uint32_t sp = 0u; sp < n_splits; ++sp) {
        const float fac = s_fac[sp];
        if (fac > 0.0f) {
            go = fmaf(base[static_cast<size_t>(sp) * 258u + 2u + tid], fac, go);
        }
    }
    const float attn_d = go * s_inv_gl;
    const float* q_full = q_full_all + static_cast<size_t>(step) * h_q * 2u * head_dim;
    const float gate_raw = q_full[static_cast<size_t>(qh) * 2u * head_dim + head_dim + tid];
    out_all[(static_cast<size_t>(step) * h_q + qh) * head_dim + tid] = attn_d * sigmoidf(gate_raw);
}

// Monotonic uint64 order key: higher float wins; on equal float, lower ID wins (SPEC-09 C3/C6/B).
__device__ __forceinline__ uint64_t f32_id_order_key(float v, uint32_t id) {
    if (isnan(v)) v = -FLT_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}
__device__ __forceinline__ float order_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}
__device__ __forceinline__ int32_t order_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

// 1 warp (32 threads) per token b = blockIdx.x, 256 experts -> 8 experts per lane, order-key top-8 + renormalize (SPEC-09 C6).
__global__ void moe_router_top8_kernel(const float* __restrict__ logits,
                                       int32_t* __restrict__ ids,
                                       float* __restrict__ weights) {
    const uint32_t b = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(b) * 256u;
    int32_t* id_out = ids + static_cast<size_t>(b) * 8u;
    float* w_out = weights + static_cast<size_t>(b) * 8u;
    const uint32_t lane = threadIdx.x;
    float vals[8];
    float mx = -FLT_MAX;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vals[i] = lr[lane + i * 32u];
        mx = fmaxf(mx, vals[i]);
    }
    mx = warp_max(mx);

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vals[i] = expf(vals[i] - mx);
        sum += vals[i];
    }
    const float inv_sum = 1.0f / warp_sum(sum);
    uint64_t keys[8];
    uint64_t lane_best = 0ull;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        vals[i] *= inv_sum;
        if (isnan(vals[i])) vals[i] = -FLT_MAX;
        keys[i] = f32_id_order_key(vals[i], lane + i * 32u);
        if (keys[i] > lane_best) lane_best = keys[i];
    }

    float sel_w = 0.0f;
    float sel_sum = 0.0f;
    for (uint32_t rank = 0; rank < 8u; ++rank) {
        uint64_t best_k = lane_best;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
            if (ok > best_k) best_k = ok;
        }
        const int32_t best_id = order_key_to_id(best_k);
        const float best_v = order_key_to_f32(best_k);
        if ((best_id & 31) == static_cast<int32_t>(lane)) {
            keys[best_id >> 5] = 0ull;
            // Only the winning lane recomputes its local max!
            lane_best = keys[0];
#pragma unroll
            for (uint32_t i = 1; i < 8u; ++i) {
                if (keys[i] > lane_best) lane_best = keys[i];
            }
            id_out[rank] = best_id;
            sel_sum += best_v;
        }
        if (rank == lane) sel_w = best_v;
    }
    sel_sum = fmaxf(warp_sum(sel_sum), 6.103515625e-5f);
    if (lane < 8u) {
        w_out[lane] = sel_w / sel_sum;
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out,
                              uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g * sigmoidf(g)) * up[i];
    }
}

__global__ void add_gated_shared_kernel(float* __restrict__ routed_out,
                                        const float* __restrict__ shared_out,
                                        const float* __restrict__ shared_gate_scalar,
                                        const float* __restrict__ cpu_out,
                                        bool has_gpu_hits,
                                        uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < hidden) {
        float v = has_gpu_hits ? routed_out[d] : 0.0f;
        if (cpu_out != nullptr) v += cpu_out[d];
        v += shared_out[d] * sigmoidf(shared_gate_scalar[0]);
        routed_out[d] = v;
    }
}

__global__ void add_gated_shared_batch_kernel(float* __restrict__ routed_out,
                                              const float* __restrict__ shared_out,
                                              const float* __restrict__ shared_gate_scalars,
                                              const float* __restrict__ cpu_out,
                                              uint32_t has_gpu_mask,
                                              uint32_t has_cpu_mask,
                                              uint32_t hidden) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d < hidden) {
        const size_t idx = static_cast<size_t>(b) * hidden + d;
        const bool has_gpu = (has_gpu_mask == 0xFFFFFFFFu) || (b < 32u && ((has_gpu_mask >> b) & 1u));
        const bool has_cpu = (has_cpu_mask != 0u) && (b < 32u) && ((has_cpu_mask >> b) & 1u) && (cpu_out != nullptr);
        float v = has_gpu ? routed_out[idx] : 0.0f;
        if (has_cpu) v += cpu_out[idx];
        v += shared_out[idx] * sigmoidf(shared_gate_scalars[b]);
        routed_out[idx] = v;
    }
}

// Single-block parallel argmax over vocab logits (256 threads).
__global__ void argmax_f32_kernel(const float* __restrict__ logits, uint32_t n, int32_t* __restrict__ out_idx) {
    const uint32_t tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if ((tid & 31u) == 0) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        *out_idx = fi;
    }
}

// SPEC-09 C3: Multi-CTA Batched Argmax (64 tiles/row across all SMs, ~25 us for 8 x 248,320!)
constexpr uint32_t kArgmaxTiles = 64u;

__global__ void argmax_batch_stage1_kernel(const float* __restrict__ logits,
                                           uint32_t vocab,
                                           uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t slice = (vocab + kArgmaxTiles - 1u) / kArgmaxTiles;
    const uint32_t i0 = tile * slice;
    const uint32_t i1 = min(vocab, i0 + slice);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    uint64_t best_k = 0ull;
    for (uint32_t i = i0 + tid; i < i1; i += 256u) {
        const uint64_t k = f32_id_order_key(lr[i], i);
        if (k > best_k) best_k = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
        if (ok > best_k) best_k = ok;
    }
    __shared__ uint64_t s_k[8];
    if ((tid & 31u) == 0u) s_k[tid >> 5] = best_k;
    __syncthreads();
    if (tid == 0u) {
        uint64_t fk = s_k[0];
        for (int w = 1; w < 8; ++w) {
            if (s_k[w] > fk) fk = s_k[w];
        }
        partials[static_cast<size_t>(row) * kArgmaxTiles + tile] = fk;
    }
}

__global__ void argmax_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                                           int32_t* __restrict__ out_ids) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..63
    uint64_t k = partials[static_cast<size_t>(row) * kArgmaxTiles + tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, k, off, 32);
        if (ok > k) k = ok;
    }
    __shared__ uint64_t s_k[2];
    if ((tid & 31u) == 0u) s_k[tid >> 5] = k;
    __syncthreads();
    if (tid == 0u) {
        const uint64_t fk = (s_k[1] > s_k[0]) ? s_k[1] : s_k[0];
        out_ids[row] = order_key_to_id(fk);
    }
}

// SPEC-09 B: Warp-bitonic ballot-filtered top-64 extraction (64 tiles/row -> 4 KB D2H instead of 8 MB!).
__device__ __forceinline__ uint64_t warp_bitonic_merge32_desc(uint64_t v, uint32_t lane) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, off, 32);
        const bool upper = (lane & static_cast<uint32_t>(off)) != 0u;
        v = upper ? min(v, o) : max(v, o);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_bitonic_sort32_desc(uint64_t v, uint32_t lane) {
#pragma unroll
    for (uint32_t size = 2u; size <= 32u; size <<= 1) {
        const bool dir_asc = (lane & size) != 0u;  // alternating directions for bitonic build
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(stride), 32);
            const bool upper = (lane & stride) != 0u;
            const bool take_max = (size == 32u) ? !upper : (dir_asc ? upper : !upper);
            v = take_max ? max(v, o) : min(v, o);
        }
    }
    return v;
}

// Merge sorted descending 64-element list (a[0..31], b[32..63]) with sorted descending 32-element list c.
__device__ __forceinline__ void warp_merge_top64_with_32(uint64_t& a, uint64_t& b, uint64_t c_sorted, uint32_t lane) {
    // 1. Merge b (32..63) with c_sorted -> keep top-32 as b_new
    const uint64_t c_rev = __shfl_xor_sync(0xffffffffu, c_sorted, 31, 32);
    uint64_t b_new = warp_bitonic_merge32_desc(max(b, c_rev), lane);
    // 2. Merge a (0..31) with b_new -> hi (new 0..31) and lo (new 32..63)
    const uint64_t b_rev = __shfl_xor_sync(0xffffffffu, b_new, 31, 32);
    const uint64_t hi = max(a, b_rev);
    const uint64_t lo = min(a, b_rev);
    a = warp_bitonic_merge32_desc(hi, lane);
    b = warp_bitonic_merge32_desc(lo, lane);
}

__global__ void topk_batch_stage1_kernel(const float* __restrict__ logits,
                                         uint32_t vocab,
                                         uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slice = (vocab + kArgmaxTiles - 1u) / kArgmaxTiles;
    const uint32_t i0 = tile * slice;
    const uint32_t i1 = min(vocab, i0 + slice);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    uint64_t top_a = 0ull;
    uint64_t top_b = 0ull;

    for (uint32_t base = i0 + wid * 32u; base < i1; base += 256u) {
        const uint32_t idx = base + lane;
        const uint64_t k = (idx < i1) ? f32_id_order_key(lr[idx], idx) : 0ull;
        const uint64_t thr = __shfl_sync(0xffffffffu, top_b, 31);
        if (__any_sync(0xffffffffu, k > thr)) {
            const uint64_t c_sorted = warp_bitonic_sort32_desc(k, lane);
            warp_merge_top64_with_32(top_a, top_b, c_sorted, lane);
        }
    }

    __shared__ uint64_t s_a[8][32];
    __shared__ uint64_t s_b[8][32];
    s_a[wid][lane] = top_a;
    s_b[wid][lane] = top_b;
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t w = 1u; w < 8u; ++w) {
            warp_merge_top64_with_32(top_a, top_b, s_a[w][lane], lane);
            warp_merge_top64_with_32(top_a, top_b, s_b[w][lane], lane);
        }
        uint64_t* dst = partials + (static_cast<size_t>(row) * kArgmaxTiles + tile) * 64u;
        dst[lane] = top_a;
        dst[32u + lane] = top_b;
    }
}

__global__ void topk_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                                         uint32_t top_k,
                                         int32_t* __restrict__ out_ids,
                                         float* __restrict__ out_vals) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t* row_p = partials + static_cast<size_t>(row) * kArgmaxTiles * 64u;

    uint64_t top_a = row_p[wid * 64u + lane];
    uint64_t top_b = row_p[wid * 64u + 32u + lane];
    for (uint32_t t = wid + 8u; t < kArgmaxTiles; t += 8u) {
        const uint64_t ka = row_p[t * 64u + lane];
        const uint64_t kb = row_p[t * 64u + 32u + lane];
        const uint64_t thr = __shfl_sync(0xffffffffu, top_b, 31);
        if (__any_sync(0xffffffffu, ka > thr)) {
            warp_merge_top64_with_32(top_a, top_b, ka, lane);
            if (__any_sync(0xffffffffu, kb > __shfl_sync(0xffffffffu, top_b, 31))) {
                warp_merge_top64_with_32(top_a, top_b, kb, lane);
            }
        }
    }

    __shared__ uint64_t s_a[8][32];
    __shared__ uint64_t s_b[8][32];
    s_a[wid][lane] = top_a;
    s_b[wid][lane] = top_b;
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t w = 1u; w < 8u; ++w) {
            warp_merge_top64_with_32(top_a, top_b, s_a[w][lane], lane);
            warp_merge_top64_with_32(top_a, top_b, s_b[w][lane], lane);
        }
        int32_t* id_dst = out_ids + static_cast<size_t>(row) * top_k;
        float* val_dst = out_vals + static_cast<size_t>(row) * top_k;
        if (lane < top_k) {
            id_dst[lane] = order_key_to_id(top_a);
            val_dst[lane] = order_key_to_f32(top_a);
        }
        if (32u + lane < top_k) {
            id_dst[32u + lane] = order_key_to_id(top_b);
            val_dst[32u + lane] = order_key_to_f32(top_b);
        }
    }
}

// SPEC-09 §3.2: Exact sequential-equivalent on-GPU repetition penalty across `batch` rows.
// Grid: (ceil(n_pen / 128), batch), Block: 128. Unique pen_ids guarantee zero write-write races.
__global__ void apply_repetition_penalty_batch_kernel(float* __restrict__ logits,
                                                      uint32_t vocab,
                                                      const int32_t* __restrict__ pen_ids,
                                                      const uint32_t* __restrict__ pen_counts,
                                                      uint32_t n_pen,
                                                      const int32_t* __restrict__ draft_ids,
                                                      uint32_t n_draft,
                                                      float rp) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (idx >= n_pen) return;
    const int32_t tok = pen_ids[idx];
    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) return;
    uint32_t c = pen_counts[idx];
    if (draft_ids != nullptr && row > 0u) {
        const uint32_t lim = (row < n_draft) ? row : n_draft;
        for (uint32_t j = 0u; j < lim; ++j) {
            if (draft_ids[j] == tok) ++c;
        }
    }
    if (c == 0u) return;
    float* slot = logits + static_cast<size_t>(row) * vocab + static_cast<uint32_t>(tok);
    float x = *slot;
    for (uint32_t k = 0u; k < c; ++k) {
        x = (x > 0.0f) ? __fdiv_rn(x, rp) : __fmul_rn(x, rp);
    }
    *slot = x;
}

__global__ void test_philox_u01_kernel(uint64_t seed,
                                       const uint32_t* __restrict__ pos,
                                       const uint32_t* __restrict__ purpose,
                                       uint32_t count,
                                       float* __restrict__ out_u01) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    out_u01[idx] = ops::philox_u01(seed, pos[idx], purpose[idx]);
}

__device__ __forceinline__ double lookup_q_sum_dev(const DraftPosDist* __restrict__ draft_dists,
                                                   const int32_t* __restrict__ draft_ids,
                                                   bool has_stoch_draft,
                                                   uint32_t r,
                                                   int32_t tok_id) {
    if (!has_stoch_draft) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    const DraftPosDist& qd = draft_dists[r];
    double s = 0.0;
    const uint32_t cnt = min(qd.count, DraftPosDist::kMaxK);
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (qd.ids[i] == tok_id) s += static_cast<double>(qd.probs[i]);
    }
    return s;
}

__global__ void verify_accept_stochastic_kernel(const int32_t* __restrict__ tk_ids,
                                                const float* __restrict__ tk_vals,
                                                uint32_t V,
                                                uint32_t eff_k,
                                                const int32_t* __restrict__ draft_ids,
                                                const DraftPosDist* __restrict__ draft_dists,
                                                bool has_stoch_draft,
                                                bool use_block_verify,
                                                float temperature,
                                                float top_p,
                                                uint64_t seed,
                                                int32_t base_pos,
                                                int32_t eos_id,
                                                int32_t eot_id,
                                                VerifyAcceptResult* __restrict__ out_res) {
    constexpr uint32_t kMaxV = 16u;
    constexpr uint32_t kMaxK = 64u;
    __shared__ int32_t s_p_ids[kMaxV][kMaxK];
    __shared__ float s_p_probs[kMaxV][kMaxK];
    __shared__ uint32_t s_p_cnt[kMaxV];

    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t wid = tid >> 5;     // 0..7
    const uint32_t lane = tid & 31u;   // 0..31
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);

    // 1. All 8 warps build exact normalized target distributions p_0 .. p_{V-1} in parallel
    for (uint32_t r = wid; r < V; r += 8u) {
        if (lane == 0u) {
            const size_t base = static_cast<size_t>(r) * eff_k;
            const float ml = tk_vals[base];
            float sum = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                s_p_ids[r][i] = tk_ids[base + i];
                const float ex = expf((tk_vals[base + i] - ml) * inv_t);
                s_p_probs[r][i] = ex;
                sum += ex;
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
            for (uint32_t i = 0u; i < eff_k; ++i) s_p_probs[r][i] *= inv_sum;

            uint32_t cut = eff_k;
            if (top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    cum += s_p_probs[r][i];
                    if (cum >= top_p) {
                        cut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < cut; ++i) nsum += s_p_probs[r][i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < cut; ++i) s_p_probs[r][i] *= inv_n;
                }
            }
            s_p_cnt[r] = cut;
        }
    }
    __syncthreads();

    const uint32_t n_draft = (V > 0u) ? (V - 1u) : 0u;

    // 2. Warps 1..6 compute 6-grid counterfactual overlap at position 0 in parallel with Warp 0's accept/reject!
    if (wid >= 1u && wid <= 6u && lane == 0u) {
        static constexpr float kBetaGrid[6] = {0.45f, 0.55f, 0.65f, 0.75f, 0.85f, 0.95f};
        const uint32_t m = wid - 1u;
        float ov = 0.0f;
        if (has_stoch_draft && n_draft > 0u && draft_dists != nullptr) {
            const DraftPosDist& q0 = draft_dists[0];
            const uint32_t rk = min(q0.raw_count, kMaxK);
            if (rk > 0u) {
                const float inv_dt = 1.0f / fmaxf(kBetaGrid[m] * temperature, 1e-4f);
                const float max_s = q0.raw_scores[0];
                float qp[kMaxK];
                float qsum = 0.0f;
                for (uint32_t i = 0u; i < rk; ++i) {
                    qp[i] = expf((q0.raw_scores[i] - max_s) * inv_dt);
                    qsum += qp[i];
                }
                const float inv_qs = (qsum > 0.0f) ? (1.0f / qsum) : (1.0f / static_cast<float>(rk));
                for (uint32_t i = 0u; i < rk; ++i) qp[i] *= inv_qs;
                uint32_t qcut = rk;
                if (top_p < 1.0f) {
                    float cum = 0.0f;
                    for (uint32_t i = 0u; i < rk; ++i) {
                        cum += qp[i];
                        if (cum >= top_p) {
                            qcut = i + 1u;
                            break;
                        }
                    }
                    float nsum = 0.0f;
                    for (uint32_t i = 0u; i < qcut; ++i) nsum += qp[i];
                    if (nsum > 0.0f) {
                        const float inv_n = 1.0f / nsum;
                        for (uint32_t i = 0u; i < qcut; ++i) qp[i] *= inv_n;
                    }
                }
                const uint32_t pc = s_p_cnt[0];
                for (uint32_t i = 0u; i < pc; ++i) {
                    const int32_t pid = s_p_ids[0][i];
                    float qx = 0.0f;
                    for (uint32_t j = 0u; j < qcut; ++j) {
                        if (q0.raw_ids[j] == pid) qx += qp[j];
                    }
                    ov += fminf(s_p_probs[0][i], qx);
                }
            }
        }
        out_res->ov_grid[m] = ov;
    }

    // 3. Thread 0 runs exact Token-Level Leviathan-Chen OR Sun et al. Block Verification (in FP64 for zero drift)
    if (tid == 0u) {
        auto lookup_p = [&](uint32_t r, int32_t tok_id) -> double {
            const uint32_t pc = s_p_cnt[r];
            for (uint32_t i = 0u; i < pc; ++i) {
                if (s_p_ids[r][i] == tok_id) return static_cast<double>(s_p_probs[r][i]);
            }
            return 0.0;
        };

        auto sample_from_p = [&](uint32_t r, uint32_t sample_pos, uint32_t purpose) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose));
            int32_t pick = s_p_ids[r][pc - 1u];
            for (uint32_t i = 0u; i < pc; ++i) {
                draw -= static_cast<double>(s_p_probs[r][i]);
                if (draw <= 0.0) {
                    pick = s_p_ids[r][i];
                    break;
                }
            }
            return pick;
        };

        auto sample_residual = [&](uint32_t r, double rho_scale, int32_t fallback_tok, uint32_t sample_pos) -> int32_t {
            const uint32_t pc = s_p_cnt[r];
            double rem = 0.0;
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff > 0.0) rem += diff;
            }
            if (rem <= 0.0) return fallback_tok;
            double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxCorrect)) * rem;
            int32_t chosen = fallback_tok;  // overwritten by last positive-mass token (Opus P2 #8)
            for (uint32_t i = 0u; i < pc; ++i) {
                const double qx = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, s_p_ids[r][i]);
                const double diff = rho_scale * static_cast<double>(s_p_probs[r][i]) - qx;
                if (diff <= 0.0) continue;
                chosen = s_p_ids[r][i];
                draw -= diff;
                if (draw <= 0.0) break;
            }
            return chosen;
        };

        uint32_t matched = 0u;
        int32_t bonus_tok = -1;

        if (n_draft == 0u) {
            bonus_tok = sample_from_p(0u, static_cast<uint32_t>(base_pos + 1), ops::kPhiloxBonus);
        } else if (use_block_verify && has_stoch_draft) {
            // Exact Block Verification (Sun et al., NeurIPS 2024, Algorithm 4)
            double rho[kMaxV + 1u];
            rho[0] = 1.0;
            for (uint32_t j = 0u; j < n_draft; ++j) {
                const int32_t d = draft_ids[j];
                const double pd = lookup_p(j, d);
                const double qd = lookup_q_sum_dev(draft_dists, draft_ids, true, j, d);
                rho[j + 1u] = (qd > 0.0) ? fmin(1.0, rho[j] * (pd / qd)) : 0.0;
            }

            bool resolved = false;
            // Full-block test i = n_draft
            const double u_full = static_cast<double>(
                ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(n_draft)),
                                ops::kPhiloxAccept, 1u));
            if (u_full < rho[n_draft]) {
                matched = n_draft;
                bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                          ops::kPhiloxBonus);
                resolved = true;
            }

            // Backward sub-block scan i = n_draft - 1 down to 1
            if (!resolved) {
                for (int i = static_cast<int>(n_draft) - 1; i >= 1; --i) {
                    const uint32_t iu = static_cast<uint32_t>(i);
                    const double ri = rho[iu];
                    if (ri <= 0.0) continue;
                    const uint32_t pc = s_p_cnt[iu];
                    double z = 0.0;
                    for (uint32_t k = 0u; k < pc; ++k) {
                        const double qx = lookup_q_sum_dev(draft_dists, draft_ids, true, iu, s_p_ids[iu][k]);
                        const double diff = ri * static_cast<double>(s_p_probs[iu][k]) - qx;
                        if (diff > 0.0) z += diff;
                    }
                    // Exact identity: Zbar = sum_y max(0, q(y) - rho_i * p(y)) = Z + (1 - rho_i)
                    const double zbar = z + (1.0 - ri);
                    const double u_i = static_cast<double>(
                        ops::philox_u01(seed, static_cast<uint32_t>(base_pos + i), ops::kPhiloxAccept, 1u));
                    if (z > 0.0 && (zbar <= 0.0 || u_i < (z / zbar))) {
                        matched = iu;
                        bonus_tok = sample_residual(iu, ri, draft_ids[iu],
                                                    static_cast<uint32_t>(base_pos + 1 + i));
                        resolved = true;
                        break;
                    }
                }
            }

            // Zero-match fallback i = 0
            if (!resolved) {
                matched = 0u;
                bonus_tok = sample_residual(0u, 1.0, draft_ids[0], static_cast<uint32_t>(base_pos + 1));
            }
        } else {
            // Exact Token-Level Leviathan-Chen rejection sampling
            for (uint32_t r = 0u; r < n_draft; ++r) {
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                const int32_t d = draft_ids[r];
                const double pd = lookup_p(r, d);
                const double qd = lookup_q_sum_dev(draft_dists, draft_ids, has_stoch_draft, r, d);
                const double accept_prob = (qd > 0.0) ? fmin(1.0, pd / qd) : pd;
                if (static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxAccept)) < accept_prob) {
                    ++matched;
                } else {
                    bonus_tok = sample_residual(r, 1.0, d, sample_pos);
                    break;
                }
            }
            if (bonus_tok < 0) {
                bonus_tok = sample_from_p(n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)),
                                          ops::kPhiloxBonus);
            }
        }

        // Exact EOS/EOT stopping semantics (engine.cpp:2458-2471)
        uint32_t accepted = matched + 1u;
        uint32_t stopped_on_eos = 0u;
        for (uint32_t i = 0u; i < matched; ++i) {
            const int32_t dt = draft_ids[i];
            if (dt == eos_id || dt == eot_id) {
                accepted = i + 1u;
                stopped_on_eos = 1u;
                bonus_tok = -1;
                break;
            }
        }

        out_res->matched_drafts = matched;
        out_res->accepted = accepted;
        out_res->bonus_tok = bonus_tok;
        out_res->stopped_on_eos = stopped_on_eos;
        out_res->pos0_entropy = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr)
                                    ? draft_dists[0].entropy
                                    : 0.0f;
        out_res->has_ov_grid = (has_stoch_draft && n_draft > 0u && draft_dists != nullptr &&
                                draft_dists[0].raw_count > 0u)
                                   ? 1u
                                   : 0u;
    }
}

}  // namespace

bool replicate_embed_bf16_to_hc(const uint16_t* emb_bf16_dev, float* R_dev, uint32_t hidden, uint32_t hc,
                                void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    replicate_embed_kernel<<<dim3((hidden + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        emb_bf16_dev, R_dev, hidden, hc);
    return check_launch("replicate_embed", err);
}

bool rmsnorm_per_stream(const float* in_dev, const float* gamma_dev, float* out_dev,
                        uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err, uint32_t batch) {
    rmsnorm_per_stream_kernel<<<dim3(hc, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        in_dev, gamma_dev, out_dev, hidden, hc, eps);
    return check_launch("rmsnorm_per_stream", err);
}

bool gr_down_silu(float* lo_dev, uint32_t hc_lr, uint32_t hc, void* stream, std::string& err) {
    gr_down_silu_kernel<<<(hc_lr + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        lo_dev, hc_lr, 1.0f / static_cast<float>(hc));
    return check_launch("gr_down_silu", err);
}

bool gr_pre_gated_mix(const float* xn_dev, const float* gate_dev, float* mixed_dev,
                      uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    gr_pre_gated_mix_kernel<<<dim3((hidden + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        xn_dev, gate_dev, mixed_dev, hidden, hc);
    return check_launch("gr_pre_gated_mix", err);
}

bool gr_post_residual(float* R_dev, const float* block_out_dev, const float* inject_dev,
                      uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    const uint32_t total = hidden * hc;
    gr_post_residual_kernel<<<dim3((total + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        R_dev, block_out_dev, inject_dev, hidden, hc);
    return check_launch("gr_post_residual", err);
}

bool gr_post_residual_rmsnorm(float* R_dev, const float* block_out_dev, const float* inject_dev,
                              const float* next_gamma_dev, float* xn_out_dev,
                              uint32_t hidden, uint32_t hc, float eps, void* stream, std::string& err, uint32_t batch) {
    gr_post_residual_rmsnorm_kernel<<<dim3(hc, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        R_dev, block_out_dev, inject_dev, next_gamma_dev, xn_out_dev, hidden, hc, eps);
    return check_launch("gr_post_residual_rmsnorm", err);
}

bool ple_dequant_fp8(const uint8_t* raw_fp8_dev, float weight_scale, float* out_f32_dev,
                     uint32_t count, void* stream, std::string& err) {
    ple_dequant_fp8_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        raw_fp8_dev, weight_scale, out_f32_dev, count);
    return check_launch("ple_dequant_fp8", err);
}

bool ple_gate_broadcast(const float* key_dev, const float* query_dev, const float* val_dev,
                        float* gated_dev, uint32_t hidden, uint32_t hc, void* stream, std::string& err, uint32_t batch) {
    if (batch == 0u) return true;
    ple_gate_broadcast_kernel<<<dim3(hc, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        key_dev, query_dev, val_dev, gated_dev, hidden, hc);
    return check_launch("ple_gate_broadcast", err);
}

bool ple_dilated_conv_residual(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                               const float* gated_dev, float* R_dev, uint32_t hc_dim,
                               void* stream, std::string& err) {
    ple_dilated_conv_residual_kernel<<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim);
    return check_launch("ple_dilated_conv_residual", err);
}

bool ple_dilated_conv_residual_window(float* hist_dev, const float* norm_dev, const float* conv_w_dev,
                                      const float* gated_dev, float* R_dev, uint32_t hc_dim, uint32_t batch,
                                      void* stream, std::string& err,
                                      uint8_t* snap_base_dev, uint64_t snap_stride_bytes, uint64_t ple_small_off_bytes,
                                      bool write_hist, uint32_t branch_split) {
    if (batch == 0u) return true;
    if (branch_split > 0u) {
        ple_dilated_conv_residual_window_kernel<true><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim, batch,
            snap_base_dev, snap_stride_bytes, ple_small_off_bytes, write_hist, branch_split);
    } else {
        ple_dilated_conv_residual_window_kernel<false><<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
            hist_dev, norm_dev, conv_w_dev, gated_dev, R_dev, hc_dim, batch,
            snap_base_dev, snap_stride_bytes, ple_small_off_bytes, write_hist, 0u);
    }
    return check_launch("ple_dilated_conv_residual_window", err);
}

bool ple_commit_hist_window(float* hist_dev, const float* verify_ple_norm_dev,
                            uint32_t accepted, uint32_t hc_dim, void* stream, std::string& err,
                            uint32_t branch_b_start) {
    if (accepted == 0u) return true;
    ple_commit_hist_window_kernel<<<(hc_dim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, verify_ple_norm_dev, accepted, hc_dim, branch_b_start);
    return check_launch("ple_commit_hist_window", err);
}

bool gdn_conv_silu(float* hist_dev, const float* qkv_in_dev, const float* conv_w_dev,
                   float* qkv_out_dev, uint32_t channels, void* stream, std::string& err) {
    gdn_conv_silu_kernel<<<(channels + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, channels);
    return check_launch("gdn_conv_silu", err);
}

bool gdn_conv_silu_window(float* hist_dev,
                          const float* qkv_in_dev,
                          const float* conv_w_dev,
                          float* qkv_out_dev,
                          uint32_t batch,
                          uint32_t channels,
                          uint8_t* snap_base_dev,
                          uint64_t snap_stride_bytes,
                          uint64_t conv_small_off_bytes,
                          void* stream,
                          std::string& err,
                          bool write_hist,
                          uint32_t branch_split) {
    if (batch == 0) return true;
    gdn_conv_silu_window_kernel<<<(channels + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, batch, channels,
        snap_base_dev, snap_stride_bytes, conv_small_off_bytes, write_hist, branch_split);
    return check_launch("gdn_conv_silu_window", err);
}

bool gdn_conv_silu_prefill_par(float* hist_dev,
                               const float* qkv_in_dev,
                               const float* conv_w_dev,
                               float* qkv_out_dev,
                               uint32_t batch,
                               uint32_t channels,
                               void* stream,
                               std::string& err,
                               bool write_hist) {
    if (batch == 0u || channels == 0u) return true;
    if (qkv_in_dev == qkv_out_dev) {
        return gdn_conv_silu_window(hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev,
                                    batch, channels, nullptr, 0, 0, stream, err, write_hist, 0u);
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_chunks = (batch + kGdnConvParChunkT - 1u) / kGdnConvParChunkT;
    const uint32_t grid_x = (channels + 255u) / 256u;
    const bool update_hist_inline = (n_chunks == 1u && write_hist);
    gdn_conv_silu_prefill_par_kernel<<<dim3(grid_x, n_chunks), 256u, 0, cs>>>(
        hist_dev, qkv_in_dev, conv_w_dev, qkv_out_dev, batch, channels, update_hist_inline);
    if (!check_launch("gdn_conv_silu_prefill_par", err)) return false;
    if (n_chunks > 1u && write_hist) {
        gdn_conv_update_hist_tail_kernel<<<grid_x, 256u, 0, cs>>>(hist_dev, qkv_in_dev, batch, channels);
        if (!check_launch("gdn_conv_update_hist_tail", err)) return false;
    }
    return true;
}

bool gdn_commit_conv_hist_all_layers(float* hist_base_dev,
                                     uint64_t hist_layer_stride_floats,
                                     const float* verify_conv_in_dev,
                                     uint32_t num_gdn_layers,
                                     uint32_t max_window,
                                     uint32_t accepted,
                                     uint32_t channels,
                                     void* stream,
                                     std::string& err,
                                     uint32_t branch_b_start) {
    if (accepted == 0u || num_gdn_layers == 0u) return true;
    const dim3 grid((channels + 255u) / 256u, num_gdn_layers);
    gdn_commit_conv_hist_all_layers_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hist_base_dev, hist_layer_stride_floats, verify_conv_in_dev, max_window, accepted, channels, branch_b_start);
    return check_launch("gdn_commit_conv_hist_all_layers", err);
}

bool gdn_preprocess(float* q_dev, float* k_dev, const float* alpha_dev, const float* beta_in_dev,
                    const float* dt_bias_dev, const float* a_negexp_dev, float* gate_out_dev,
                    float* beta_out_dev, uint32_t h_k, uint32_t h_v, uint32_t head_dim,
                    float eps, void* stream, std::string& err) {
    gdn_preprocess_kernel<<<2u * h_k + 1u, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        q_dev, k_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        gate_out_dev, beta_out_dev, h_k, h_v, head_dim, eps);
    return check_launch("gdn_preprocess", err);
}

bool gdn_preprocess_window(float* qkv_dev,
                           const float* alpha_dev,
                           const float* beta_in_dev,
                           const float* dt_bias_dev,
                           const float* a_negexp_dev,
                           float* gate_out_dev,
                           float* beta_out_dev,
                           uint32_t batch,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           uint32_t head_dim,
                           float eps,
                           void* stream,
                           std::string& err) {
    if (batch == 0) return true;
    gdn_preprocess_window_kernel<<<dim3(2u * h_k + 1u, batch), 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev, gate_out_dev, beta_out_dev,
        qkv_stride, key_dim, h_k, h_v, head_dim, eps);
    return check_launch("gdn_preprocess_window", err);
}

bool gdn_recurrent_step(float* state_dev, const float* q_dev, const float* k_dev, const float* v_dev,
                        const float* gate_dev, const float* beta_dev, float* attn_out_dev,
                        uint32_t h_k, uint32_t h_v, void* stream, std::string& err) {
    const dim3 grid(h_v);
    const dim3 block(128u, 4u);
    gdn_recurrent_step_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_dev, q_dev, k_dev, v_dev, gate_dev, beta_dev, attn_out_dev, h_v / h_k);
    return check_launch("gdn_recurrent_step", err);
}

bool gdn_recurrent_window(float* state_dev,
                          const float* qkv_dev,
                          const float* gate_dev,
                          const float* beta_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t qkv_stride,
                          uint32_t key_dim,
                          uint32_t h_k,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          const float* z_dev,
                          const float* gamma_dev,
                          float eps,
                          bool write_state,
                          float* raw_out_scratch_dev,
                          uint32_t branch_split) {
    if (batch == 0) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (raw_out_scratch_dev != nullptr && out_dev != nullptr) {
        const bool fuse_norm_gate = (z_dev != nullptr && gamma_dev != nullptr);
        float* raw_dst = fuse_norm_gate ? raw_out_scratch_dev : out_dev;
        if (branch_split > 0u) {
            gdn_recurrent_window_4cta_kernel<true><<<dim3(4u * h_v), dim3(32u, 4u), 0, cs>>>(
                state_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, branch_split);
        } else {
            gdn_recurrent_window_4cta_kernel<false><<<dim3(4u * h_v), dim3(32u, 4u), 0, cs>>>(
                state_dev, qkv_dev, gate_dev, beta_dev, raw_dst,
                batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state, 0u);
        }
        if (!check_launch("gdn_recurrent_window_4cta", err)) return false;
        if (fuse_norm_gate) {
            gdn_out_norm_gate_kernel<<<dim3(h_v, batch), 128u, 0, cs>>>(
                raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps);
            return check_launch("gdn_out_norm_gate_4cta", err);
        }
        return true;
    }
    const dim3 grid(h_v);
    const dim3 block(128u, 4u);
    gdn_recurrent_window_kernel<<<grid, block, 0, cs>>>(
        state_dev, qkv_dev, gate_dev, beta_dev, out_dev, z_dev, gamma_dev, eps,
        batch, qkv_stride, key_dim, h_v, h_v / h_k, write_state);
    return check_launch("gdn_recurrent_window", err);
}

bool gdn_commit_all_layers(float* state_base_dev,
                           uint64_t state_layer_stride_floats,
                           const float* verify_qkv_dev,
                           const float* verify_gate_dev,
                           const float* verify_beta_dev,
                           uint32_t num_gdn_layers,
                           uint32_t max_window,
                           uint32_t accepted,
                           uint32_t qkv_stride,
                           uint32_t key_dim,
                           uint32_t h_k,
                           uint32_t h_v,
                           void* stream,
                           std::string& err,
                           uint32_t branch_b_start) {
    if (accepted == 0 || num_gdn_layers == 0) return true;
    const dim3 grid(4u * h_v, num_gdn_layers);
    const dim3 block(32u, 4u);
    gdn_commit_all_layers_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        state_base_dev, state_layer_stride_floats, verify_qkv_dev, verify_gate_dev, verify_beta_dev,
        max_window, accepted, qkv_stride, key_dim, h_v, h_v / h_k, branch_b_start);
    return check_launch("gdn_commit_all_layers", err);
}

bool gdn_out_norm_gate(const float* attn_dev, const float* z_dev, const float* gamma_dev,
                       float* out_dev, uint32_t h_v, uint32_t head_dim, float eps,
                       void* stream, std::string& err, uint32_t batch) {
    gdn_out_norm_gate_kernel<<<dim3(h_v, batch), 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        attn_dev, z_dev, gamma_dev, out_dev, h_v, head_dim, eps);
    return check_launch("gdn_out_norm_gate", err);
}

uint64_t gdn_wy_prefill_scratch_bytes(uint32_t batch, uint32_t h_v) {
    return GdnWyScratchLayout::compute(batch, h_v).total_bytes;
}

bool gdn_wy_prep(const float* qkv_dev,
                 const float* alpha_dev,
                 const float* beta_in_dev,
                 const float* dt_bias_dev,
                 const float* a_negexp_dev,
                 void* scratch_dev,
                 uint32_t batch,
                 uint32_t qkv_stride,
                 uint32_t key_dim,
                 uint32_t h_k,
                 uint32_t h_v,
                 float eps,
                 void* stream,
                 std::string& err) {
    if (batch == 0u || h_v == 0u) return true;
    if (h_k == 0u || (h_v % h_k) != 0u) {
        err = "gdn_wy_prep: invalid h_k/h_v ratio";
        return false;
    }
    if ((qkv_stride & 3u) != 0u || (key_dim & 3u) != 0u) {
        err = "gdn_wy_prep: qkv_stride and key_dim must be multiples of 4";
        return false;
    }
    if (scratch_dev == nullptr) {
        err = "gdn_wy_prep: null scratch_dev";
        return false;
    }
    const auto L = GdnWyScratchLayout::compute(batch, h_v);
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* W_chunk = reinterpret_cast<__nv_bfloat16*>(base + L.off_W);
    auto* U_tilde = reinterpret_cast<__nv_bfloat16*>(base + L.off_U);
    auto* Q_scaled = reinterpret_cast<__nv_bfloat16*>(base + L.off_Q);
    auto* K_scaled = reinterpret_cast<__nv_bfloat16*>(base + L.off_K);
    auto* M_qk = reinterpret_cast<__nv_bfloat16*>(base + L.off_M);
    auto* G_last = reinterpret_cast<float*>(base + L.off_G);
    auto cs = static_cast<cudaStream_t>(stream);
    static bool prep_carveout_set = false;
    if (!prep_carveout_set) {
        (void) cudaFuncSetAttribute(gdn_wy_prep_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        prep_carveout_set = true;
    }
    gdn_wy_prep_kernel<<<dim3(h_v, L.n_chunks), 128u, 0, cs>>>(
        qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
        W_chunk, U_tilde, Q_scaled, K_scaled, M_qk, G_last,
        batch, L.c_pad, L.n_chunks, qkv_stride, key_dim, h_v, h_v / h_k, eps);
    return check_launch("gdn_wy_prep", err);
}

bool gdn_wy_state_and_out(float* state_dev,
                          const void* scratch_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          bool write_state) {
    if (batch == 0u || h_v == 0u) return true;
    if (scratch_dev == nullptr) {
        err = "gdn_wy_state_and_out: null scratch_dev";
        return false;
    }
    const auto L = GdnWyScratchLayout::compute(batch, h_v);
    const auto* base = static_cast<const uint8_t*>(scratch_dev);
    const auto* W_chunk = reinterpret_cast<const __nv_bfloat16*>(base + L.off_W);
    const auto* U_tilde = reinterpret_cast<const __nv_bfloat16*>(base + L.off_U);
    const auto* Q_scaled = reinterpret_cast<const __nv_bfloat16*>(base + L.off_Q);
    const auto* K_scaled = reinterpret_cast<const __nv_bfloat16*>(base + L.off_K);
    const auto* M_qk = reinterpret_cast<const __nv_bfloat16*>(base + L.off_M);
    const auto* G_last = reinterpret_cast<const float*>(base + L.off_G);
    auto cs = static_cast<cudaStream_t>(stream);
    static bool so_carveout_set = false;
    if (!so_carveout_set) {
        (void) cudaFuncSetAttribute(gdn_wy_state_and_out_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        so_carveout_set = true;
    }
    gdn_wy_state_and_out_kernel<<<dim3(h_v, 4u), 256u, 0, cs>>>(
        W_chunk, U_tilde, Q_scaled, K_scaled, M_qk, G_last,
        state_dev, out_dev, batch, L.c_pad, L.n_chunks, h_v, write_state);
    return check_launch("gdn_wy_state_and_out", err);
}

bool gdn_wy_prefill(float* state_dev,
                    const float* qkv_dev,
                    const float* alpha_dev,
                    const float* beta_in_dev,
                    const float* dt_bias_dev,
                    const float* a_negexp_dev,
                    float* out_dev,
                    void* scratch_dev,
                    uint32_t batch,
                    uint32_t qkv_stride,
                    uint32_t key_dim,
                    uint32_t h_k,
                    uint32_t h_v,
                    void* stream,
                    std::string& err,
                    const float* z_dev,
                    const float* gamma_dev,
                    float eps,
                    bool write_state,
                    float* raw_out_scratch_dev) {
    if (batch == 0u || h_v == 0u) return true;
    if (!gdn_wy_prep(qkv_dev, alpha_dev, beta_in_dev, dt_bias_dev, a_negexp_dev,
                     scratch_dev, batch, qkv_stride, key_dim, h_k, h_v, eps, stream, err)) {
        return false;
    }
    const bool apply_norm_gate = (out_dev != nullptr && z_dev != nullptr && gamma_dev != nullptr);
    if (apply_norm_gate && out_dev == z_dev && raw_out_scratch_dev == nullptr) {
        err = "gdn_wy_prefill: raw_out_scratch_dev required when out_dev == z_dev";
        return false;
    }
    float* raw_dst = apply_norm_gate ? ((raw_out_scratch_dev != nullptr) ? raw_out_scratch_dev : out_dev) : out_dev;
    if (!gdn_wy_state_and_out(state_dev, scratch_dev, raw_dst, batch, h_v, stream, err, write_state)) {
        return false;
    }
    if (apply_norm_gate) {
        return gdn_out_norm_gate(raw_dst, z_dev, gamma_dev, out_dev, h_v, 128u, eps, stream, err, batch);
    }
    return true;
}

bool qsa_prep_qkv_rope_i8(const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
                          const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
                          int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                          int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev, int32_t pos,
                          uint32_t h_q, uint32_t h_kv, uint32_t head_dim, uint32_t n_rot,
                          float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                          int32_t rope_delta) {
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_prep_qkv_rope_i8_kernel<<<h_q + 2u * h_kv, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, rope_delta);
    return check_launch("qsa_prep_qkv_rope_i8", err);
}

bool qsa_indexer_append_k(const float* idx_k_raw_dev, const float* idx_k_ln_dev,
                          float* idx_tail_3x128_dev, float* idx_pooled_k_dev,
                          int32_t pos, uint32_t idx_dim, uint32_t n_rot,
                          float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                          int32_t rope_delta) {
    EXTENSA_ASSERT(!kv.idx_fp8 || (idx_dim == 128u && kv.pages != nullptr));
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_indexer_append_k_kernel<<<1u, idx_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_k_raw_dev, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
        pos, idx_dim, n_rot, eps, theta_scale, kv, rope_delta);
    return check_launch("qsa_indexer_append_k", err);
}

bool qsa_indexer_select(const float* idx_q_raw_dev, const float* idx_q_ln_dev,
                        const float* idx_pooled_k_dev, float* block_scores_dev,
                        int32_t* out_cells_dev, int32_t pos, int32_t budget,
                        uint32_t idx_heads, uint32_t idx_dim, uint32_t n_rot,
                        float eps, double rope_theta, void* stream, std::string& err, QsaKvView kv,
                        int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev) {
    // Stage 6B / Upgrade #5: Route single-token sparse decode through fast FP8-TC or tiled + radix-compact path!
    if (idx_heads <= 4u && idx_dim == 128u && pos + 1 > budget) {
        const uint32_t n_blocks = static_cast<uint32_t>(pos + 1) >> 2;
        return qsa_indexer_select_window(idx_q_raw_dev, idx_heads * idx_dim, idx_q_ln_dev, idx_pooled_k_dev,
                                         block_scores_dev, n_blocks + 16u, out_cells_dev, pos, 1u, budget,
                                         idx_heads, idx_dim, n_rot, eps, rope_theta, stream, err, kv, 0u,
                                         rope_delta, mrope_pos_3d_all_dev);
    }
    EXTENSA_ASSERT(!kv.idx_fp8);
    const uint32_t seq_len = static_cast<uint32_t>(pos + 1);
    const uint32_t n_blocks = seq_len >> 2;
    const uint32_t tail_len = seq_len & 3u;
    const uint32_t need_blocks = static_cast<uint32_t>(budget - static_cast<int32_t>(tail_len)) >> 2;
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);

    float* q_rot_dev = block_scores_dev + ((n_blocks + 63u) & ~63u);
    qsa_indexer_prep_q_kernel<<<idx_heads, idx_dim, 0, cs>>>(
        idx_q_raw_dev, idx_q_ln_dev, q_rot_dev, pos, idx_dim, n_rot, eps, theta_scale,
        rope_delta, mrope_pos_3d_all_dev);
    if (!check_launch("qsa_indexer_prep_q", err)) return false;

    qsa_indexer_score_kernel<<<n_blocks, 128u, 0, cs>>>(
        q_rot_dev, idx_q_ln_dev, idx_pooled_k_dev, block_scores_dev,
        pos, n_blocks, idx_dim, n_rot, eps, theta_scale, kv);
    if (!check_launch("qsa_indexer_score", err)) return false;

    qsa_indexer_topk_cells_kernel<<<1u, 256u, 0, cs>>>(
        block_scores_dev, n_blocks, need_blocks, seq_len, out_cells_dev);
    return check_launch("qsa_indexer_topk_cells", err);
}

static uint32_t choose_qsa_tc_splits(uint32_t batch, uint32_t h_q, uint32_t max_cells, uint32_t split_scratch_floats) {
    const uint64_t per_split_floats = static_cast<uint64_t>(batch) * h_q * QsaKvView::kSplitStrideFloats;
    if (per_split_floats == 0ull || split_scratch_floats < per_split_floats) return 0u;
    const uint32_t max_fit = static_cast<uint32_t>(split_scratch_floats / per_split_floats);
    uint32_t want = 1u;
    if (batch == 1u) want = QsaKvView::kSparseSplits;        // 16 splits -> 32 CTAs on 26 SMs
    else if (batch == 2u) want = QsaKvView::kSparseSplits;   // 16 splits -> 64 CTAs
    else if (batch <= 4u) want = 8u;                         // 48..64 CTAs
    else if (batch <= 8u) want = 4u;                         // 40..64 CTAs
    else if (batch <= 16u) want = 2u;                        // 36..64 CTAs
    else want = 1u;                                          // prefill already saturates 26 SMs
    const uint32_t useful = std::max<uint32_t>(1u, (max_cells + 31u) / 32u);
    const uint32_t capped = std::min<uint32_t>(std::min<uint32_t>(want, max_fit),
                                               std::min<uint32_t>(useful, QsaKvView::kSparseSplits));
    return std::max<uint32_t>(1u, capped);
}

bool qsa_gqa_decode_i8_gated(const float* q_dev, const int8_t* k_cache_i8_dev,
                             const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                             const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                             const int32_t* selected_cells_dev, float* out_dev, int32_t n_cells,
                             uint32_t h_q, uint32_t h_kv, uint32_t head_dim, void* stream, std::string& err,
                             QsaKvView kv, float* split_scratch_dev, uint32_t split_scratch_floats) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (split_scratch_dev != nullptr && split_scratch_floats > 0u &&
        head_dim == 256u && h_q == 16u && h_kv == 2u && n_cells > 0) {
        const uint32_t n_splits = choose_qsa_tc_splits(1u, h_q, static_cast<uint32_t>(n_cells), split_scratch_floats);
        if (n_splits >= 1u) {
            EXTENSA_ASSERT(static_cast<uint64_t>(h_q) * n_splits * QsaKvView::kSplitStrideFloats <= split_scratch_floats);
            if (kv.q4_kv) {
                qsa_sparse_splitkv_i4_tc_kernel<<<dim3(h_kv, n_splits, 1u), 128u, 0, cs>>>(
                    q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u);
                if (!check_launch("qsa_sparse_splitkv_i4_tc", err)) return false;
            } else {
                qsa_sparse_splitkv_i8_tc_kernel<<<dim3(h_kv, n_splits, 1u), 128u, 0, cs>>>(
                    q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    split_scratch_dev, 0, h_q, h_kv, selected_cells_dev, 0, n_cells, kv, 0u);
                if (!check_launch("qsa_sparse_splitkv_i8_tc", err)) return false;
            }
            qsa_sparse_splitkv_reduce_kernel<<<dim3(h_q, 1u), head_dim, 0, cs>>>(
                split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
            return check_launch("qsa_sparse_splitkv_reduce", err);
        }
    }
    qsa_gqa_decode_i8_gated_kernel<<<h_q, head_dim, 0, cs>>>(
        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        q_full_dev, selected_cells_dev, out_dev, n_cells, h_q, h_kv, head_dim, kv);
    return check_launch("qsa_gqa_decode_i8_gated", err);
}

bool qsa_prep_qkv_rope_i8_window(const float* q_full_dev, const float* k_in_dev, const float* v_in_dev,
                                 const float* q_norm_dev, const float* k_norm_dev, float* q_out_dev,
                                 int8_t* k_cache_i8_dev, uint16_t* k_scales_f16_dev,
                                 int8_t* v_cache_i8_dev, uint16_t* v_scales_f16_dev,
                                 int32_t base_pos, uint32_t batch, uint32_t h_q, uint32_t h_kv,
                                 uint32_t head_dim, uint32_t n_rot, float eps, double rope_theta,
                                 void* stream, std::string& err, QsaKvView kv, uint32_t branch_split,
                                 int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(!kv.q4_kv || head_dim == 256u);
    EXTENSA_ASSERT(!kv.q4_kv || kv.pages == nullptr || kv.idx_fp8);
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_prep_qkv_rope_i8_window_kernel<<<dim3(h_q + 2u * h_kv, batch), head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_full_dev, k_in_dev, v_in_dev, q_norm_dev, k_norm_dev, q_out_dev,
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        base_pos, h_q, h_kv, head_dim, n_rot, eps, theta_scale, kv, branch_split,
        rope_delta, mrope_pos_3d_all_dev);
    return check_launch("qsa_prep_qkv_rope_i8_window", err);
}

bool qsa_indexer_append_k_window(const float* idx_qk_dev, uint32_t idx_qk_stride, uint32_t idx_k_off,
                                 const float* idx_k_ln_dev, float* idx_tail_3x128_dev, float* idx_pooled_k_dev,
                                 int32_t base_pos, uint32_t batch, uint32_t idx_dim, uint32_t n_rot,
                                 float eps, double rope_theta, uint8_t* snap_base_dev,
                                 uint64_t snap_stride_bytes, uint64_t idx_tail_small_off_bytes,
                                 void* stream, std::string& err, QsaKvView kv,
                                 uint32_t branch_split, float* save_k_raw_dev,
                                 int32_t rope_delta, const int32_t* mrope_pos_3d_all_dev) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(!kv.idx_fp8 || (idx_dim == 128u && kv.pages != nullptr));
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    qsa_indexer_append_k_window_kernel<<<1u, idx_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_qk_dev, idx_qk_stride, idx_k_off, idx_k_ln_dev, idx_tail_3x128_dev, idx_pooled_k_dev,
        base_pos, batch, idx_dim, n_rot, eps, theta_scale,
        snap_base_dev, snap_stride_bytes, idx_tail_small_off_bytes, kv, branch_split, save_k_raw_dev,
        rope_delta, mrope_pos_3d_all_dev);
    return check_launch("qsa_indexer_append_k_window", err);
}

bool qsa_compact_branch_b_kv(int8_t* k_cache_i8_dev,
                             uint16_t* k_scales_f16_dev,
                             int8_t* v_cache_i8_dev,
                             uint16_t* v_scales_f16_dev,
                             int32_t base_pos,
                             uint32_t branch_b_start,
                             uint32_t n_move,
                             uint32_t h_kv,
                             uint32_t head_dim,
                             void* stream,
                             std::string& err,
                             QsaKvView kv) {
    if (n_move == 0u || branch_b_start <= 1u) return true;
    qsa_compact_branch_b_kv_kernel<<<2u * h_kv, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        base_pos, branch_b_start, n_move, h_kv, head_dim, kv);
    return check_launch("qsa_compact_branch_b_kv", err);
}

bool qsa_indexer_select_window(const float* idx_qk_batch_dev,
                               uint32_t idx_qk_stride,
                               const float* idx_q_ln_dev,
                               const float* idx_pooled_k_dev,
                               float* block_scores_batch_dev,
                               uint32_t scores_stride,
                               int32_t* out_cells_batch_dev,
                               int32_t base_pos,
                               uint32_t batch,
                               int32_t budget,
                               uint32_t idx_heads,
                               uint32_t idx_dim,
                               uint32_t n_rot,
                               float eps,
                               double rope_theta,
                               void* stream,
                               std::string& err,
                               QsaKvView kv,
                               uint32_t branch_split,
                               int32_t rope_delta,
                               const int32_t* mrope_pos_3d_all_dev) {
    if (batch == 0) return true;
    const float theta_scale = qsa_rope_theta_scale_arg(rope_theta, n_rot);
    auto cs = static_cast<cudaStream_t>(stream);
    if (kv.idx_fp8) {
        EXTENSA_ASSERT(idx_heads >= 1u && idx_heads <= 4u && idx_dim == 128u && kv.pages != nullptr);
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(off + b)) >> 2;
            const uint32_t n_splits =
                std::max<uint32_t>(1u, std::min<uint32_t>(QsaKvView::kIdxSplits, (max_blocks + 31u) >> 5));
            qsa_indexer_score_fp8tc_window_kernel<<<n_splits, 256u, 0, cs>>>(
                idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride, idx_qk_stride, idx_q_ln_dev,
                block_scores_batch_dev, scores_stride, base_pos, off, b, budget,
                idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                rope_delta, mrope_pos_3d_all_dev);
            if (!check_launch("qsa_indexer_score_fp8tc_window", err)) return false;
            qsa_indexer_radix_compact_window_kernel<<<b, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride,
                out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                base_pos, off, budget, branch_split);
            if (!check_launch("qsa_indexer_radix_compact_window", err)) return false;
        }
        return true;
    }
    if (batch <= 16u && idx_heads <= 4u && idx_dim == 128u) {
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = (batch - off > 8u) ? 8u : (batch - off);
            const uint32_t max_blocks = static_cast<uint32_t>(base_pos + static_cast<int32_t>(off + b)) >> 2;
            const uint32_t n_tiles = std::max<uint32_t>(1u, std::min<uint32_t>(128u, (max_blocks + 7u) >> 3));
            qsa_indexer_score_tiled_window_kernel<<<n_tiles, 256u, 0, cs>>>(
                idx_qk_batch_dev + static_cast<size_t>(off) * idx_qk_stride, idx_qk_stride, idx_q_ln_dev, idx_pooled_k_dev,
                block_scores_batch_dev, scores_stride, base_pos, off, b, budget,
                idx_heads, idx_dim, n_rot, eps, theta_scale, kv, branch_split,
                rope_delta, mrope_pos_3d_all_dev);
            if (!check_launch("qsa_indexer_score_tiled_window", err)) return false;
            qsa_indexer_radix_compact_window_kernel<<<b, 256u, 0, cs>>>(
                block_scores_batch_dev, scores_stride,
                out_cells_batch_dev + static_cast<size_t>(off) * static_cast<uint32_t>(budget),
                base_pos, off, budget, branch_split);
            if (!check_launch("qsa_indexer_radix_compact_window", err)) return false;
        }
        return true;
    }
    qsa_indexer_select_window_kernel<<<batch, 256u, 0, cs>>>(
        idx_qk_batch_dev, idx_qk_stride, idx_q_ln_dev, idx_pooled_k_dev,
        block_scores_batch_dev, scores_stride, out_cells_batch_dev,
        base_pos, budget, idx_heads, idx_dim, n_rot, eps, theta_scale, kv,
        rope_delta, mrope_pos_3d_all_dev);
    return check_launch("qsa_indexer_select_window", err);
}

bool qsa_gqa_decode_i8_gated_window(const float* q_dev, const int8_t* k_cache_i8_dev,
                                    const uint16_t* k_scales_f16_dev, const int8_t* v_cache_i8_dev,
                                    const uint16_t* v_scales_f16_dev, const float* q_full_dev,
                                    float* out_dev, int32_t base_pos, uint32_t batch,
                                    uint32_t h_q, uint32_t h_kv, uint32_t head_dim,
                                    void* stream, std::string& err,
                                    const int32_t* selected_cells_batch, int32_t budget,
                                    QsaKvView kv,
                                    float* split_scratch_dev,
                                    uint32_t branch_split,
                                    uint32_t split_scratch_floats) {
    if (batch == 0) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (split_scratch_dev != nullptr && split_scratch_floats > 0u &&
        head_dim == 256u && h_q == 16u && h_kv == 2u) {
        const uint32_t max_seq = static_cast<uint32_t>(std::max<int32_t>(1, base_pos + static_cast<int32_t>(batch)));
        const uint32_t max_cells = (selected_cells_batch != nullptr && budget > 0)
                                       ? std::min<uint32_t>(max_seq, static_cast<uint32_t>(budget))
                                       : max_seq;
        const uint32_t n_splits = choose_qsa_tc_splits(batch, h_q, max_cells, split_scratch_floats);
        if (n_splits >= 1u) {
            EXTENSA_ASSERT(static_cast<uint64_t>(batch) * h_q * n_splits * QsaKvView::kSplitStrideFloats <=
                           split_scratch_floats);
            if (kv.q4_kv) {
                qsa_sparse_splitkv_i4_tc_kernel<<<dim3(h_kv, n_splits, batch), 128u, 0, cs>>>(
                    q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split);
                if (!check_launch("qsa_sparse_splitkv_i4_tc", err)) return false;
            } else {
                qsa_sparse_splitkv_i8_tc_kernel<<<dim3(h_kv, n_splits, batch), 128u, 0, cs>>>(
                    q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
                    split_scratch_dev, base_pos, h_q, h_kv, selected_cells_batch, budget, 0, kv, branch_split);
                if (!check_launch("qsa_sparse_splitkv_i8_tc", err)) return false;
            }
            qsa_sparse_splitkv_reduce_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
                split_scratch_dev, q_full_dev, out_dev, h_q, head_dim, n_splits);
            return check_launch("qsa_sparse_splitkv_reduce", err);
        }
    }
    if (kv.q4_kv) {
        qsa_gqa_decode_i8_gated_window_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split);
        return check_launch("qsa_gqa_decode_i8_gated_window", err);
    }
    const uint32_t gqa_ratio = (h_kv > 0u) ? (h_q / h_kv) : 0u;
    if (split_scratch_dev != nullptr && head_dim == 256u && (h_q & 3u) == 0u &&
        (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u && batch >= 2u && batch <= 8u && base_pos >= 256) {
        qsa_gqa_decode_i8_gated_q4_split2_kernel<<<dim3(h_q >> 2, batch, 2u), 256u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            split_scratch_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split);
        if (!check_launch("qsa_gqa_decode_i8_gated_q4_split2", err)) return false;
        qsa_gqa_decode_i8_gated_merge2_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
            split_scratch_dev, q_full_dev, out_dev, h_q, head_dim);
        return check_launch("qsa_gqa_decode_i8_gated_merge2", err);
    }
    if (head_dim == 256u && (h_q & 3u) == 0u && (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u &&
        (batch >= 16u || (batch >= 2u && base_pos >= 256))) {
        qsa_gqa_decode_i8_gated_q4_window_kernel<<<dim3(h_q >> 2, batch), 256u, 0, cs>>>(
            q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
            q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split);
        return check_launch("qsa_gqa_decode_i8_gated_q4_window", err);
    }
    qsa_gqa_decode_i8_gated_window_kernel<<<dim3(h_q, batch), head_dim, 0, cs>>>(
        q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev, v_scales_f16_dev,
        q_full_dev, out_dev, base_pos, h_q, h_kv, head_dim, selected_cells_batch, budget, kv, branch_split);
    return check_launch("qsa_gqa_decode_i8_gated_window", err);
}

// Stage 5B: 1-CTA x 256-thread device MoE GPU-hit planner (~2 us, zero host sync!).
// Thread e in [0..255] owns expert e, checks layer_expert_to_slot[e], counts its routed tokens in batch*8,
// and emits contiguous grouped metadata directly into VRAM for immediate indirect NVFP4 launch!
__global__ void __launch_bounds__(256)
moe_plan_route_batch_kernel(const int32_t* __restrict__ router_ids,
                            const float* __restrict__ router_weights,
                            const int32_t* __restrict__ layer_expert_to_slot,
                            const uint8_t* cache_base,
                            uint64_t slot_bytes,
                            uint32_t batch,
                            const uint8_t** __restrict__ out_unique_slots,
                            uint32_t* __restrict__ out_unique_off,
                            uint32_t* __restrict__ out_unique_cnt,
                            uint32_t* __restrict__ out_pair_tok,
                            float* __restrict__ out_pair_w,
                            uint32_t* __restrict__ out_num_unique_hits) {
    __shared__ int32_t s_ids[128];
    __shared__ float s_w[128];
    __shared__ uint32_t s_num_u;
    __shared__ uint32_t s_tot_p;

    const uint32_t e = threadIdx.x;
    const uint32_t total_pairs = batch * 8u;
    if (e < total_pairs) {
        s_ids[e] = router_ids[e];
        s_w[e] = router_weights[e];
    }
    if (e == 0u) {
        s_num_u = 0u;
        s_tot_p = 0u;
    }
    const int32_t slot = layer_expert_to_slot[e];
    __syncthreads();

    if (slot >= 0) {
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < total_pairs; ++i) {
            if (s_ids[i] == static_cast<int32_t>(e)) ++cnt;
        }
        if (cnt > 0u) {
            const uint32_t u = atomicAdd(&s_num_u, 1u);
            uint32_t base = atomicAdd(&s_tot_p, cnt);
            out_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
            out_unique_off[u] = base;
            out_unique_cnt[u] = cnt;
            for (uint32_t i = 0u; i < total_pairs; ++i) {
                if (s_ids[i] == static_cast<int32_t>(e)) {
                    out_pair_tok[base] = i >> 3;
                    out_pair_w[base] = s_w[i];
                    ++base;
                }
            }
        }
    }
    __syncthreads();
    if (e == 0u) {
        *out_num_unique_hits = s_num_u;
    }
}

bool moe_router_top8(const float* logits_dev, int32_t* ids_dev, float* weights_dev,
                     void* stream, std::string& err, uint32_t batch) {
    moe_router_top8_kernel<<<batch, 32u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, ids_dev, weights_dev);
    return check_launch("moe_router_top8", err);
}

bool moe_plan_route_batch(const int32_t* router_ids_dev,
                          const float* router_weights_dev,
                          const int32_t* layer_expert_to_slot_dev,
                          const uint8_t* cache_base_dev,
                          uint64_t slot_bytes,
                          uint32_t batch,
                          const uint8_t** out_unique_slots_dev,
                          uint32_t* out_unique_off_dev,
                          uint32_t* out_unique_cnt_dev,
                          uint32_t* out_pair_tok_dev,
                          float* out_pair_w_dev,
                          uint32_t* out_num_unique_hits_dev,
                          void* stream,
                          std::string& err) {
    if (batch == 0u || batch > 16u) {
        err = "moe_plan_route_batch requires 1 <= batch <= 16";
        return false;
    }
    moe_plan_route_batch_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        router_ids_dev, router_weights_dev, layer_expert_to_slot_dev, cache_base_dev, slot_bytes, batch,
        out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev, out_pair_tok_dev, out_pair_w_dev,
        out_num_unique_hits_dev);
    return check_launch("moe_plan_route_batch", err);
}

bool swiglu(const float* gate_dev, const float* up_dev, float* out_dev, uint32_t n,
            void* stream, std::string& err) {
    swiglu_kernel<<<(n + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(gate_dev, up_dev, out_dev, n);
    return check_launch("swiglu", err);
}

bool add_gated_shared(float* routed_out_dev, const float* shared_out_dev, const float* shared_gate_scalar_dev,
                      uint32_t hidden, void* stream, std::string& err, const float* cpu_out_dev, bool has_gpu_hits) {
    add_gated_shared_kernel<<<(hidden + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalar_dev, cpu_out_dev, has_gpu_hits, hidden);
    return check_launch("add_gated_shared", err);
}

bool add_gated_shared_batch(float* routed_out_dev, const float* shared_out_dev,
                            const float* shared_gate_scalars_dev, const float* cpu_out_dev,
                            uint32_t has_gpu_mask, uint32_t has_cpu_mask,
                            uint32_t hidden, uint32_t batch, void* stream, std::string& err) {
    if (batch == 0) return true;
    add_gated_shared_batch_kernel<<<dim3((hidden + 255u) / 256u, batch), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        routed_out_dev, shared_out_dev, shared_gate_scalars_dev, cpu_out_dev, has_gpu_mask, has_cpu_mask, hidden);
    return check_launch("add_gated_shared_batch", err);
}

bool argmax_f32(const float* logits_dev, uint32_t n, int32_t* out_idx_dev, void* stream, std::string& err) {
    argmax_f32_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, n, out_idx_dev);
    return check_launch("argmax_f32", err);
}

bool argmax_batch_f32(const float* logits_dev,
                      uint32_t batch,
                      uint32_t vocab,
                      void* scratch_dev,
                      int32_t* out_ids_dev,
                      void* stream,
                      std::string& err) {
    if (batch == 0u || vocab == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    auto* partials = static_cast<uint64_t*>(scratch_dev);
    argmax_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, partials);
    if (!check_launch("argmax_batch_stage1", err)) return false;
    argmax_batch_stage2_kernel<<<batch, kArgmaxTiles, 0, cs>>>(partials, out_ids_dev);
    return check_launch("argmax_batch_stage2", err);
}

bool topk_batch_f32(const float* logits_dev,
                    uint32_t batch,
                    uint32_t vocab,
                    uint32_t top_k,
                    void* scratch_dev,
                    int32_t* out_ids_dev,
                    float* out_vals_dev,
                    void* stream,
                    std::string& err) {
    if (batch == 0u || vocab == 0u) return true;
    if (top_k == 0u || top_k > 64u) {
        err = "topk_batch_f32 requires 1 <= top_k <= 64";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* partials = static_cast<uint64_t*>(scratch_dev);
    topk_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, partials);
    if (!check_launch("topk_batch_stage1", err)) return false;
    topk_batch_stage2_kernel<<<batch, 256u, 0, cs>>>(partials, top_k, out_ids_dev, out_vals_dev);
    return check_launch("topk_batch_stage2", err);
}

bool apply_repetition_penalty_batch(float* logits_dev,
                                    uint32_t batch,
                                    uint32_t vocab,
                                    const int32_t* pen_ids_dev,
                                    const uint32_t* pen_counts_dev,
                                    uint32_t n_pen,
                                    const int32_t* draft_ids_dev,
                                    uint32_t n_draft,
                                    float repetition_penalty,
                                    void* stream,
                                    std::string& err) {
    if (batch == 0u || vocab == 0u || n_pen == 0u || repetition_penalty == 1.0f) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    apply_repetition_penalty_batch_kernel<<<dim3((n_pen + 127u) / 128u, batch), 128u, 0, cs>>>(
        logits_dev, vocab, pen_ids_dev, pen_counts_dev, n_pen, draft_ids_dev, n_draft, repetition_penalty);
    return check_launch("apply_repetition_penalty_batch", err);
}

bool verify_accept_stochastic_batch(const int32_t* tk_ids_dev,
                                    const float* tk_vals_dev,
                                    uint32_t V,
                                    uint32_t eff_k,
                                    const int32_t* draft_ids_dev,
                                    const DraftPosDist* draft_dists_dev,
                                    bool has_stoch_draft,
                                    bool use_block_verify,
                                    float temperature,
                                    float top_p,
                                    uint64_t seed,
                                    int32_t base_pos,
                                    int32_t eos_id,
                                    int32_t eot_id,
                                    VerifyAcceptResult* out_res_dev,
                                    void* stream,
                                    std::string& err) {
    if (V == 0u || V > 16u || eff_k == 0u || eff_k > 64u) {
        err = "verify_accept_stochastic_batch requires 1 <= V <= 16 and 1 <= eff_k <= 64";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    verify_accept_stochastic_kernel<<<1u, 256u, 0, cs>>>(
        tk_ids_dev, tk_vals_dev, V, eff_k, draft_ids_dev, draft_dists_dev,
        has_stoch_draft, use_block_verify, temperature, top_p, seed, base_pos,
        eos_id, eot_id, out_res_dev);
    return check_launch("verify_accept_stochastic_batch", err);
}

bool test_philox_u01_gpu(uint64_t seed,
                         const uint32_t* pos_dev,
                         const uint32_t* purpose_dev,
                         uint32_t count,
                         float* out_u01_dev,
                         void* stream,
                         std::string& err) {
    if (count == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    test_philox_u01_kernel<<<(count + 255u) / 256u, 256u, 0, cs>>>(seed, pos_dev, purpose_dev, count, out_u01_dev);
    return check_launch("test_philox_u01_gpu", err);
}

}  // namespace extensa::models::qwen4_moe::kernels
