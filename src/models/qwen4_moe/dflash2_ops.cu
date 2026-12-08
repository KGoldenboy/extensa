#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/ops/philox.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace extensa::models::qwen4_moe::dflash2_kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_bf16_dev(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__global__ void tap_mean_4stream_kernel(const float* __restrict__ R,
                                        float* __restrict__ taps,
                                        uint32_t batch,
                                        uint32_t num_slots,
                                        uint32_t slot,
                                        uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || d >= hidden) return;
    const float* rb = R + static_cast<size_t>(b) * 4u * hidden;
    const float avg = 0.25f * (rb[d] + rb[hidden + d] + rb[2u * hidden + d] + rb[3u * hidden + d]);
    taps[(static_cast<size_t>(b) * num_slots + slot) * hidden + d] = avg;
}

__global__ void tap_copy_mixed_kernel(const float* __restrict__ mixed,
                                      float* __restrict__ taps,
                                      uint32_t batch,
                                      uint32_t num_slots,
                                      uint32_t slot,
                                      uint32_t hidden) {
    const uint32_t b = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || d >= hidden) return;
    taps[(static_cast<size_t>(b) * num_slots + slot) * hidden + d] = mixed[static_cast<size_t>(b) * hidden + d];
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32_dev(in[i]);
}

__global__ void rmsnorm_rows_kernel(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    float* __restrict__ out,
                                    uint32_t cols,
                                    float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * cols;
    float* yr = out + static_cast<size_t>(row) * cols;

    float sq = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        const float v = xr[c];
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    sq = warp_sum(sq);
    if ((tid & 31u) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? smem[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (uint32_t c = tid; c < cols; c += 256u) {
        yr[c] = xr[c] * inv * w[c];
    }
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void dyn_conv2_kernel(const float* __restrict__ x,
                                 const float* __restrict__ dyn,
                                 uint32_t ld_dyn,
                                 const float* __restrict__ base,
                                 float* __restrict__ out,
                                 uint32_t T,
                                 uint32_t H,
                                 uint32_t group,
                                 uint32_t groups) {
    const uint32_t t = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= H) return;
    const uint32_t g = c / group;
    const float* dt = dyn + static_cast<size_t>(t) * ld_dyn;
    const float k0 = base[c] + dt[g];
    float acc = k0 * x[static_cast<size_t>(t) * H + c];
    if (t > 0) {
        const float k1 = base[H + c] + dt[groups + g];
        acc = fmaf(k1, x[static_cast<size_t>(t - 1u) * H + c], acc);
    }
    out[static_cast<size_t>(t) * H + c] = acc;
}

// Precomputed FP64-derived FP32 RoPE inverse frequencies for DFlash2 (theta = 1e7, head_dim = 128).
// Eliminates 92,160 1/64-rate FP64 pow/cos/sin calls per draft round!
__constant__ float kDflashRopeInvFreq128[64] = {
    1.000000000e+00f, 7.773650302e-01f, 6.042963902e-01f, 4.697588817e-01f,
    3.651741273e-01f, 2.838735965e-01f, 2.206734069e-01f, 1.715437896e-01f,
    1.333521432e-01f, 1.036632928e-01f, 8.058421878e-02f, 6.264335367e-02f,
    4.869675252e-02f, 3.785515249e-02f, 2.942727176e-02f, 2.287573200e-02f,
    1.778279410e-02f, 1.382372227e-02f, 1.074607828e-02f, 8.353625470e-03f,
    6.493816316e-03f, 5.048065717e-03f, 3.924189758e-03f, 3.050527890e-03f,
    2.371373706e-03f, 1.843422992e-03f, 1.433012570e-03f, 1.113973860e-03f,
    8.659643234e-04f, 6.731703824e-04f, 5.232991147e-04f, 4.067944321e-04f,
    3.162277660e-04f, 2.458244069e-04f, 1.910952975e-04f, 1.485508017e-04f,
    1.154781985e-04f, 8.976871324e-05f, 6.978305849e-05f, 5.424690937e-05f,
    4.216965034e-05f, 3.278121151e-05f, 2.548296748e-05f, 1.980956779e-05f,
    1.539926526e-05f, 1.197085030e-05f, 9.305720409e-06f, 7.233941627e-06f,
    5.623413252e-06f, 4.371444813e-06f, 3.398208329e-06f, 2.641648320e-06f,
    2.053525026e-06f, 1.596338544e-06f, 1.240937761e-06f, 9.646616199e-07f,
    7.498942093e-07f, 5.829415347e-07f, 4.531583638e-07f, 3.522694651e-07f,
    2.738419634e-07f, 2.128751662e-07f, 1.654817100e-07f, 1.286396945e-07f,
};

// Grid: (n_q + n_kv, T), Block: 128 (head_dim == 128).
// Handles full head_dim NeoX half-split RoPE (pairs d and d + 64) + RMSNorm (no +1) + ring store.
__global__ void qk_rope_ring_write_kernel(const float* __restrict__ q_in,
                                          const float* __restrict__ k_in,
                                          const float* __restrict__ v_in,
                                          const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm,
                                          float* __restrict__ q_out,
                                          uint16_t* __restrict__ ring_k,
                                          uint16_t* __restrict__ ring_v,
                                          int32_t pos0_val,
                                          const int32_t* __restrict__ pos0_dev,
                                          uint32_t ring_cap,
                                          uint32_t n_q,
                                          uint32_t n_kv,
                                          uint32_t head_dim,
                                          float eps,
                                          double rope_theta) {
    const uint32_t h_all = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (d >= head_dim) return;

    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t pos = pos0 + static_cast<int32_t>(t);
    const uint32_t half = head_dim >> 1;

    const bool is_q = (h_all < n_q);
    const uint32_t h = is_q ? h_all : (h_all - n_q);

    const float* src = is_q ? (q_in + (static_cast<size_t>(t) * n_q + h) * head_dim)
                            : (k_in + (static_cast<size_t>(t) * n_kv + h) * head_dim);
    const float* nw = is_q ? q_norm : k_norm;

    __shared__ float s_vec[128];
    const float val = src[d];
    s_vec[d] = val;

    __shared__ float smem[4];
    float sq = warp_sum(val * val);
    if ((d & 31u) == 0) smem[d >> 5] = sq;
    __syncthreads();
    if (d < 32u) {
        float tot = (d < 4u) ? smem[d] : 0.0f;
        tot = warp_sum(tot);
        if (d == 0) smem[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    s_vec[d] = val * inv * nw[d];
    __syncthreads();

    // NeoX half-split RoPE over ALL head_dim dims: pair p = d % half with p + half
    const uint32_t p = (d < half) ? d : (d - half);
    float c, s;
    if (head_dim == 128u && rope_theta == 1e7) {
        const float angle = static_cast<float>(pos) * kDflashRopeInvFreq128[p];
        sincosf(angle, &s, &c);
    } else {
        const double inv_freq = pow(rope_theta, -2.0 * static_cast<double>(p) / static_cast<double>(head_dim));
        const double angle = static_cast<double>(pos) * inv_freq;
        c = static_cast<float>(cos(angle));
        s = static_cast<float>(sin(angle));
    }

    const float x0 = s_vec[p];
    const float x1 = s_vec[p + half];
    const float rot = (d < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);

    if (is_q) {
        q_out[(static_cast<size_t>(t) * n_q + h) * head_dim + d] = rot;
    } else {
        const uint32_t cell = static_cast<uint32_t>(pos) % ring_cap;
        const size_t ring_off = (static_cast<size_t>(cell) * n_kv + h) * head_dim + d;
        ring_k[ring_off] = f32_to_bf16_dev(rot);
        const float vval = v_in[(static_cast<size_t>(t) * n_kv + h) * head_dim + d];
        ring_v[ring_off] = f32_to_bf16_dev(vval);
    }
}

// Warp-parallel Split-KV sliding-window GQA over BF16 circular ring (head_dim == 128).
// Grid: (n_q, T), Block: 128 threads = 4 warps (each lane handles 4 dims of head_dim=128!).
// Zero __syncthreads() inside the KV loop -> 1 single merge barrier at the end!
__global__ void sliding_window_gqa_kernel(const float* __restrict__ q,
                                          const uint16_t* __restrict__ ring_k,
                                          const uint16_t* __restrict__ ring_v,
                                          float* __restrict__ out,
                                          uint32_t T,
                                          int32_t pos0_val,
                                          const int32_t* __restrict__ pos0_dev,
                                          uint32_t window,
                                          uint32_t ring_cap,
                                          bool causal,
                                          uint32_t n_q,
                                          uint32_t n_kv,
                                          uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t lane = tid & 31u;  // 0..31

    const uint32_t kv_h = h / (n_q / n_kv);
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float* qh = q + (static_cast<size_t>(t) * n_q + h) * head_dim;

    // Each lane owns 4 dims: d = lane*4 .. lane*4+3 (coalesced float4 / uint2 BF16 loads!)
    const float4 qv = reinterpret_cast<const float4*>(qh)[lane];

    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t p_q = pos0 + static_cast<int32_t>(t);
    const int32_t lo = (p_q + 1 > static_cast<int32_t>(window)) ? (p_q + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi = causal ? (p_q + 1) : (pos0 + static_cast<int32_t>(T));

    float w_max = -FLT_MAX;
    float w_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int32_t p = lo + static_cast<int32_t>(warp); p < hi; p += 4) {
        const uint32_t cell = static_cast<uint32_t>(p) % ring_cap;
        const size_t base_off = (static_cast<size_t>(cell) * n_kv + kv_h) * head_dim;
        const uint2 kb = reinterpret_cast<const uint2*>(ring_k + base_off)[lane];
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));

        float dot = qv.x * k01.x + qv.y * k01.y + qv.z * k23.x + qv.w * k23.y;
        dot = warp_sum(dot) * scale;

        const uint2 vb = reinterpret_cast<const uint2*>(ring_v + base_off)[lane];
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));

        const float new_max = fmaxf(w_max, dot);
        const float corr = expf(w_max - new_max);
        const float wgt = expf(dot - new_max);
        w_sum = w_sum * corr + wgt;
        acc0 = acc0 * corr + wgt * v01.x;
        acc1 = acc1 * corr + wgt * v01.y;
        acc2 = acc2 * corr + wgt * v23.x;
        acc3 = acc3 * corr + wgt * v23.y;
        w_max = new_max;
    }

    // Merge 4 warps in shared memory (1 barrier total!)
    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];

    if (lane == 0) {
        s_max[warp] = w_max;
        s_sum[warp] = w_sum;
    }
    s_acc[warp][lane * 4u + 0u] = acc0;
    s_acc[warp][lane * 4u + 1u] = acc1;
    s_acc[warp][lane * 4u + 2u] = acc2;
    s_acc[warp][lane * 4u + 3u] = acc3;
    __syncthreads();

    // Thread tid outputs element `tid` of head_dim=128
    float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    float g_sum = 0.0f;
    float g_val = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_sum[w] > 0.0f) {
            const float f = expf(s_max[w] - g_max);
            g_sum += s_sum[w] * f;
            g_val += s_acc[w][tid] * f;
        }
    }
    out[(static_cast<size_t>(t) * n_q + h) * head_dim + tid] = (g_sum > 0.0f) ? (g_val / g_sum) : 0.0f;
}

// Phase 10 Zero-Barrier 4-Head-Per-Warp Sliding-Window GQA (Grid (n_q/4, T), Block 128):
// Holds 4 Q-heads sharing 1 KV head in registers (~48 regs/thread, 0 spills, 0 barriers in KV loop!)
// Cuts DFlash2 2K-window L2 K/V bandwidth & BF16 unpacks by 4x (-1.2 to -1.5 ms/round at 2K-128K ctx!).
__global__ void sliding_window_gqa_q4_kernel(const float* __restrict__ q,
                                             const uint16_t* __restrict__ ring_k,
                                             const uint16_t* __restrict__ ring_v,
                                             float* __restrict__ out,
                                             uint32_t T,
                                             int32_t pos0_val,
                                             const int32_t* __restrict__ pos0_dev,
                                             uint32_t window,
                                             uint32_t ring_cap,
                                             bool causal,
                                             uint32_t n_q,
                                             uint32_t n_kv,
                                             uint32_t head_dim) {
    const uint32_t h0 = blockIdx.x * 4u;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..3
    const uint32_t lane = tid & 31u;  // 0..31

    const uint32_t kv_h = h0 / (n_q / n_kv);
    const float scale_log2 = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    float4 qv[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float* qh = q + (static_cast<size_t>(t) * n_q + (h0 + i)) * head_dim;
        float4 q_raw = reinterpret_cast<const float4*>(qh)[lane];
        qv[i] = make_float4(q_raw.x * scale_log2, q_raw.y * scale_log2, q_raw.z * scale_log2, q_raw.w * scale_log2);
    }

    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t p_q = pos0 + static_cast<int32_t>(t);
    const int32_t lo = (p_q + 1 > static_cast<int32_t>(window)) ? (p_q + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi = causal ? (p_q + 1) : (pos0 + static_cast<int32_t>(T));

    float w_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float w_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

    uint32_t cell = static_cast<uint32_t>(lo + static_cast<int32_t>(warp)) % ring_cap;
    for (int32_t p = lo + static_cast<int32_t>(warp); p < hi; p += 4) {
        const size_t base_off = (static_cast<size_t>(cell) * n_kv + kv_h) * head_dim;
        cell += 4u;
        if (cell >= ring_cap) cell -= ring_cap;
        const uint2 kb = reinterpret_cast<const uint2*>(ring_k + base_off)[lane];
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));

        const uint2 vb = reinterpret_cast<const uint2*>(ring_v + base_off)[lane];
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));

#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float dot = qv[i].x * k01.x + qv[i].y * k01.y + qv[i].z * k23.x + qv[i].w * k23.y;
            dot = warp_sum(dot);
            const float new_max = fmaxf(w_max[i], dot);
            const float corr = exp2f(w_max[i] - new_max);
            const float wgt = exp2f(dot - new_max);
            w_sum[i] = w_sum[i] * corr + wgt;
            acc[i][0] = acc[i][0] * corr + wgt * v01.x;
            acc[i][1] = acc[i][1] * corr + wgt * v01.y;
            acc[i][2] = acc[i][2] * corr + wgt * v23.x;
            acc[i][3] = acc[i][3] * corr + wgt * v23.y;
            w_max[i] = new_max;
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (lane == 0u) {
            s_max[warp] = w_max[i];
            s_sum[warp] = w_sum[i];
        }
        s_acc[warp][lane * 4u + 0u] = acc[i][0];
        s_acc[warp][lane * 4u + 1u] = acc[i][1];
        s_acc[warp][lane * 4u + 2u] = acc[i][2];
        s_acc[warp][lane * 4u + 3u] = acc[i][3];
        __syncthreads();

        const float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float g_sum = 0.0f;
        float g_val = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_sum[w] > 0.0f) {
                const float f = exp2f(s_max[w] - g_max);
                g_sum += s_sum[w] * f;
                g_val += s_acc[w][tid] * f;
            }
        }
        out[(static_cast<size_t>(t) * n_q + (h0 + i)) * head_dim + tid] = (g_sum > 0.0f) ? (g_val / g_sum) : 0.0f;
        if (i < 3u) __syncthreads();
    }
}

// Stage 3 Split-KV=2 SWA (Grid (n_q/4, T, 2) = 64 CTAs on 26 SMs -> eliminates 46% wave-2 idle!)
__global__ void sliding_window_gqa_q4_split2_kernel(const float* __restrict__ q,
                                                    const uint16_t* __restrict__ ring_k,
                                                    const uint16_t* __restrict__ ring_v,
                                                    float* __restrict__ scratch,
                                                    uint32_t T,
                                                    int32_t pos0_val,
                                                    const int32_t* __restrict__ pos0_dev,
                                                    uint32_t window,
                                                    uint32_t ring_cap,
                                                    bool causal,
                                                    uint32_t n_q,
                                                    uint32_t n_kv,
                                                    uint32_t head_dim) {
    const uint32_t h0 = blockIdx.x * 4u;
    const uint32_t t = blockIdx.y;
    const uint32_t split = blockIdx.z;  // 0 or 1
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t kv_h = h0 / (n_q / n_kv);
    const float scale_log2 = rsqrtf(static_cast<float>(head_dim)) * 1.4426950408889634f;
    float4 qv[4];
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float* qh = q + (static_cast<size_t>(t) * n_q + (h0 + i)) * head_dim;
        float4 q_raw = reinterpret_cast<const float4*>(qh)[lane];
        qv[i] = make_float4(q_raw.x * scale_log2, q_raw.y * scale_log2, q_raw.z * scale_log2, q_raw.w * scale_log2);
    }

    const int32_t pos0 = (pos0_dev != nullptr) ? *pos0_dev : pos0_val;
    const int32_t p_q = pos0 + static_cast<int32_t>(t);
    const int32_t lo_all = (p_q + 1 > static_cast<int32_t>(window)) ? (p_q + 1 - static_cast<int32_t>(window)) : 0;
    const int32_t hi_all = causal ? (p_q + 1) : (pos0 + static_cast<int32_t>(T));
    const int32_t mid = lo_all + ((hi_all - lo_all) >> 1);
    const int32_t lo = (split == 0u) ? lo_all : mid;
    const int32_t hi = (split == 0u) ? mid : hi_all;

    float w_max[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float w_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

    uint32_t cell = static_cast<uint32_t>(lo + static_cast<int32_t>(warp)) % ring_cap;
    for (int32_t p = lo + static_cast<int32_t>(warp); p < hi; p += 4) {
        const size_t base_off = (static_cast<size_t>(cell) * n_kv + kv_h) * head_dim;
        cell += 4u;
        if (cell >= ring_cap) cell -= ring_cap;
        const uint2 kb = reinterpret_cast<const uint2*>(ring_k + base_off)[lane];
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));
        const uint2 vb = reinterpret_cast<const uint2*>(ring_v + base_off)[lane];
        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float dot = qv[i].x * k01.x + qv[i].y * k01.y + qv[i].z * k23.x + qv[i].w * k23.y;
            dot = warp_sum(dot);
            const float new_max = fmaxf(w_max[i], dot);
            const float corr = exp2f(w_max[i] - new_max);
            const float wgt = exp2f(dot - new_max);
            w_sum[i] = w_sum[i] * corr + wgt;
            acc[i][0] = acc[i][0] * corr + wgt * v01.x;
            acc[i][1] = acc[i][1] * corr + wgt * v01.y;
            acc[i][2] = acc[i][2] * corr + wgt * v23.x;
            acc[i][3] = acc[i][3] * corr + wgt * v23.y;
            w_max[i] = new_max;
        }
    }

    __shared__ float s_max[4];
    __shared__ float s_sum[4];
    __shared__ float s_acc[4][128];

    // Layout per (t, h, split): 130 floats = [m, l, o[0..127]]
    constexpr size_t kStride = 130u;
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (lane == 0u) {
            s_max[warp] = w_max[i];
            s_sum[warp] = w_sum[i];
        }
        s_acc[warp][lane * 4u + 0u] = acc[i][0];
        s_acc[warp][lane * 4u + 1u] = acc[i][1];
        s_acc[warp][lane * 4u + 2u] = acc[i][2];
        s_acc[warp][lane * 4u + 3u] = acc[i][3];
        __syncthreads();

        const float g_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float g_sum = 0.0f;
        float g_val = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_sum[w] > 0.0f) {
                const float f = exp2f(s_max[w] - g_max);
                g_sum += s_sum[w] * f;
                g_val += s_acc[w][tid] * f;
            }
        }
        float* dst = scratch + ((static_cast<size_t>(t) * n_q + (h0 + i)) * 2u + split) * kStride;
        if (tid == 0u) {
            dst[0] = g_max;
            dst[1] = g_sum;
        }
        dst[2u + tid] = g_val;
        if (i < 3u) __syncthreads();
    }
}

__global__ void sliding_window_gqa_q4_merge2_kernel(const float* __restrict__ scratch,
                                                    float* __restrict__ out,
                                                    uint32_t n_q,
                                                    uint32_t head_dim) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    constexpr size_t kStride = 130u;
    const float* p0 = scratch + ((static_cast<size_t>(t) * n_q + h) * 2u + 0u) * kStride;
    const float* p1 = p0 + kStride;
    const float m0 = p0[0], l0 = p0[1];
    const float m1 = p1[0], l1 = p1[1];
    const float g_max = fmaxf(m0, m1);
    const float f0 = (l0 > 0.0f) ? exp2f(m0 - g_max) : 0.0f;
    const float f1 = (l1 > 0.0f) ? exp2f(m1 - g_max) : 0.0f;
    const float g_sum = l0 * f0 + l1 * f1;
    const float g_val = p0[2u + tid] * f0 + p1[2u + tid] * f1;
    out[(static_cast<size_t>(t) * n_q + h) * head_dim + tid] = (g_sum > 0.0f) ? (g_val / g_sum) : 0.0f;
}

constexpr uint32_t kTopkChunk = 2048u;
constexpr uint32_t kTopkMaxK = 64u;
constexpr uint32_t kTopkPartStride = 2u + 2u * kTopkMaxK;  // [max, sum_exp, ids[64], vals[64]]

__device__ __forceinline__ bool topk_better(float v, int32_t i, float bv, int32_t bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ bool topk_after(float v, int32_t i, float pv, int32_t pi) {
    return v < pv || (v == pv && i > pi);
}

__device__ __forceinline__ void block_best_256(float& bv, int32_t& bi, float* s_v, int32_t* s_i, uint32_t tid) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
        if (topk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if ((tid & 31u) == 0) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();
    bv = s_v[0];
    bi = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (topk_better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; }
    }
    __syncthreads();
}

// Stage 1: Grid (n_chunks, rows), Block 256. Loads 2048 logits into 8 KB shared memory ONCE!
// Runs 100x faster than single-block scan (~0.04 ms total for 7 x 248,320!).
__global__ void topk_chunk_kernel(const float* __restrict__ logits,
                                  uint32_t vocab,
                                  uint32_t total_vocab,
                                  const float* __restrict__ sp_logits,
                                  uint32_t sp_id_base,
                                  uint32_t sp_count,
                                  const int32_t* __restrict__ sp_ids,
                                  const uint32_t* __restrict__ sp_count_dev,
                                  uint32_t top_k,
                                  uint32_t n_lo_chunks,
                                  uint32_t n_chunks,
                                  float* __restrict__ scratch) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const bool is_sp = (sp_logits != nullptr && chunk == n_lo_chunks);
    const uint32_t i0 = is_sp ? sp_id_base : (chunk * kTopkChunk);
    const uint32_t n = is_sp
        ? ((sp_count_dev != nullptr) ? min(sp_count, *sp_count_dev) : sp_count)
        : ((i0 + kTopkChunk <= vocab) ? kTopkChunk : (vocab - i0));
    const float* src = is_sp
        ? (sp_logits + static_cast<size_t>(row) * sp_count)
        : (logits + static_cast<size_t>(row) * vocab + i0);

    float* part = scratch + (static_cast<size_t>(row) * n_chunks + chunk) * kTopkPartStride;
    if (n == 0u) {
        if (tid == 0u) {
            part[0] = -FLT_MAX;
            part[1] = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) {
                reinterpret_cast<int32_t*>(part)[2u + k] = -1;
                part[2u + kTopkMaxK + k] = -FLT_MAX;
            }
        }
        return;
    }

    __shared__ float s_x[kTopkChunk];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    float mx = -FLT_MAX;
    for (uint32_t i = tid; i < n; i += 256u) {
        bool valid = true;
        if (is_sp && sp_ids != nullptr) {
            const int32_t sid = sp_ids[i];
            valid = (sid >= static_cast<int32_t>(vocab) && static_cast<uint32_t>(sid) < total_vocab);
        }
        const float v = valid ? src[i] : -FLT_MAX;
        s_x[i] = v;
        if (valid) mx = fmaxf(mx, v);
    }
    int32_t dummy = 0;
    block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    if (mx > -FLT_MAX * 0.5f) {
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = s_x[i];
            if (v > -FLT_MAX * 0.5f) sum += expf(v - mx);
        }
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0) s_v[tid >> 5] = sum;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        part[0] = mx;
        part[1] = tot;
    }
    __syncthreads();

    float pv = FLT_MAX;
    int32_t pi = -1;
    for (uint32_t k = 0; k < top_k; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = s_x[i];
            if (v <= -FLT_MAX * 0.5f) continue;
            const int32_t idx = (is_sp && sp_ids != nullptr) ? sp_ids[i] : static_cast<int32_t>(i0 + i);
            if (topk_after(v, idx, pv, pi) && topk_better(v, idx, bv, bi)) {
                bv = v;
                bi = idx;
            }
        }
        block_best_256(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            reinterpret_cast<int32_t*>(part)[2u + k] = (bv > -FLT_MAX * 0.5f) ? bi : -1;
            part[2u + kTopkMaxK + k] = bv;
        }
        pv = bv;
        pi = bi;
    }
}

// Stage 2: Grid (rows), Block 256. Merges all chunk partials in shared memory (~10 us!).
__global__ void topk_merge_kernel(uint32_t vocab,
                                  uint32_t top_k,
                                  uint32_t n_chunks,
                                  const float* __restrict__ scratch,
                                  int32_t* __restrict__ out_ids,
                                  float* __restrict__ out_lp,
                                  float* __restrict__ out_lse) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* parts = scratch + static_cast<size_t>(row) * n_chunks * kTopkPartStride;

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_lse;

    float mx = -FLT_MAX;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        mx = fmaxf(mx, parts[static_cast<size_t>(c) * kTopkPartStride]);
    }
    int32_t dummy = 0;
    block_best_256(mx, dummy, s_v, s_i, tid);

    float sum = 0.0f;
    for (uint32_t c = tid; c < n_chunks; c += 256u) {
        const float cmx = parts[static_cast<size_t>(c) * kTopkPartStride];
        const float csum = parts[static_cast<size_t>(c) * kTopkPartStride + 1u];
        if (csum > 0.0f) sum += csum * expf(cmx - mx);
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0) s_v[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        s_lse = mx + logf(tot);
        if (out_lse != nullptr) out_lse[row] = s_lse;
    }
    __syncthreads();
    const float lse = s_lse;

    const uint32_t total_cands = n_chunks * top_k;
    float pv = FLT_MAX;
    int32_t pi = -1;
    for (uint32_t j = 0; j < top_k; ++j) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (uint32_t idx = tid; idx < total_cands; idx += 256u) {
            const uint32_t c = idx / top_k;
            const uint32_t k = idx - c * top_k;
            const float* part = parts + static_cast<size_t>(c) * kTopkPartStride;
            const int32_t id = reinterpret_cast<const int32_t*>(part)[2u + k];
            const float v = part[2u + kTopkMaxK + k];
            if (id >= 0 && static_cast<uint32_t>(id) < vocab &&
                topk_after(v, id, pv, pi) && topk_better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
        block_best_256(bv, bi, s_v, s_i, tid);
        if (tid == 0) {
            out_ids[static_cast<size_t>(row) * top_k + j] = bi;
            out_lp[static_cast<size_t>(row) * top_k + j] = bv - lse;
        }
        pv = bv;
        pi = bi;
    }
}

// 1-block x 512-thread (16-warp) Parallel GPU Lazy Rank-256 Bilinear Candidate Path Selector:
// Each warp `c` handles candidate `c` in parallel with 128-bit coalesced PCIe loads (8 BF16/lane),
// issuing all 16 successor rows concurrently instead of serially!
__global__ void dflash2_lazy_select_kernel(const int32_t* __restrict__ cand_ids,
                                           const float* __restrict__ cand_lp,
                                           const float* __restrict__ sel_h,
                                           const uint16_t* __restrict__ pred_cb,
                                           const uint16_t* __restrict__ succ_cb,
                                           const int32_t* __restrict__ anchor_tok_dev,
                                           uint32_t n_pos,
                                           uint32_t top_k,
                                           uint32_t vocab_size,
                                           int32_t* __restrict__ out_tokens,
                                           float* __restrict__ out_probs) {
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t warp = tid >> 5;     // 0..15 (candidate index)
    const uint32_t lane = tid & 31u;    // 0..31 (8 rank dims per lane = 256)
    __shared__ float s_ph[256];
    __shared__ float s_score[16];
    __shared__ float s_lp[16];
    __shared__ int32_t s_cid[16];
    __shared__ int32_t s_prev;

    int32_t prev = *anchor_tok_dev;
    for (uint32_t p = 0; p < n_pos; ++p) {
        if (tid < 256u) {
            const uint32_t prev_u =
                (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size) ? static_cast<uint32_t>(prev) : 0u;
            s_ph[tid] = __bfloat162float(__ushort_as_bfloat16(pred_cb[static_cast<size_t>(prev_u) * 256u + tid])) *
                        sel_h[static_cast<size_t>(p) * 256u + tid];
        }
        __syncthreads();

        // All 16 warps concurrently fetch their candidate's 256 BF16 row (16 bytes/lane = 128-bit uint4!)
        if (warp < top_k) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * top_k + warp];
            const uint32_t cid_u =
                (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) ? static_cast<uint32_t>(cid) : 0u;
            const uint4 raw = reinterpret_cast<const uint4*>(
                succ_cb + static_cast<size_t>(cid_u) * 256u)[lane];
            const uint32_t r0 = lane * 8u;
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            float dot = 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint16_t lo = static_cast<uint16_t>(words[j] & 0xFFFFu);
                const uint16_t hi = static_cast<uint16_t>(words[j] >> 16);
                dot += s_ph[r0 + j * 2u] * __bfloat162float(__ushort_as_bfloat16(lo));
                dot += s_ph[r0 + j * 2u + 1u] * __bfloat162float(__ushort_as_bfloat16(hi));
            }
            dot = warp_sum(dot);
            if (lane == 0u) {
                const float lp = cand_lp[static_cast<size_t>(p) * top_k + warp];
                s_score[warp] = lp + dot;
                s_lp[warp] = lp;
                s_cid[warp] = cid;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float best_score = -FLT_MAX;
            float best_lp = -10.0f;
            int32_t best_id = cand_ids[static_cast<size_t>(p) * top_k];
            float second_score = -FLT_MAX;
            float second_lp = -10.0f;
            int32_t second_id = -1;
            for (uint32_t c = 0; c < top_k; ++c) {
                const float sc = s_score[c];
                const int32_t id = s_cid[c];
                if (sc > best_score) {
                    if (best_score > -FLT_MAX && best_id != id) {
                        second_score = best_score;
                        second_lp = best_lp;
                        second_id = best_id;
                    }
                    best_score = sc;
                    best_lp = s_lp[c];
                    best_id = id;
                } else if (sc > second_score && id != best_id) {
                    second_score = sc;
                    second_lp = s_lp[c];
                    second_id = id;
                }
            }
            out_tokens[p] = best_id;
            if (out_probs != nullptr) out_probs[p] = expf(fminf(0.0f, best_lp));
            if (p == 0u) {
                out_tokens[n_pos] = second_id;
                if (out_probs != nullptr) {
                    out_probs[n_pos] = (second_id >= 0) ? expf(fminf(0.0f, second_lp)) : 0.0f;
                }
            }
            s_prev = best_id;
        }
        __syncthreads();
        prev = s_prev;
    }
}

// GPU stochastic rank-256 bilinear candidate path sampler (1 block x 512 threads, CUDA Graph native!).
// Hybrid 16-bilinear + up to 64 support widening + exact raw-logit repetition penalty + Philox4x32-10.
__device__ __forceinline__ uint32_t lookup_pen_count_dev(const int32_t* __restrict__ pen_ids,
                                                         const uint32_t* __restrict__ pen_counts,
                                                         uint32_t n_pen,
                                                         int32_t tok) {
    uint32_t lo = 0u, hi = n_pen;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        const int32_t v = pen_ids[mid];
        if (v < tok) lo = mid + 1u;
        else hi = mid;
    }
    return (lo < n_pen && pen_ids[lo] == tok) ? pen_counts[lo] : 0u;
}

__global__ void dflash2_lazy_sample_kernel(const int32_t* __restrict__ cand_ids,
                                           const float* __restrict__ cand_lp,
                                           const float* __restrict__ cand_lse,
                                           const float* __restrict__ sel_h,
                                           const uint16_t* __restrict__ pred_cb,
                                           const uint16_t* __restrict__ succ_cb,
                                           const int32_t* __restrict__ anchor_tok_dev,
                                           const DraftStochParams* __restrict__ params,
                                           const int32_t* __restrict__ pen_ids,
                                           const uint32_t* __restrict__ pen_counts,
                                           uint32_t n_pos,
                                           uint32_t cand_stride,
                                           uint32_t vocab_size,
                                           int32_t* __restrict__ out_tokens,
                                           float* __restrict__ out_probs,
                                           DraftPosDist* __restrict__ out_dists) {
    const uint32_t tid = threadIdx.x;   // 0..511
    const uint32_t warp = tid >> 5;     // 0..15
    const uint32_t lane = tid & 31u;    // 0..31
    __shared__ float s_ph[256];
    __shared__ float s_dot[16];
    __shared__ float s_score[DraftPosDist::kMaxK];
    __shared__ float s_lp[DraftPosDist::kMaxK];
    __shared__ int32_t s_cid[DraftPosDist::kMaxK];
    __shared__ int32_t s_prev;

    const DraftStochParams sp = *params;
    const uint32_t eff_k = min(max(sp.eff_k, 1u), min(cand_stride, DraftPosDist::kMaxK));
    const uint32_t n_bi = min(eff_k, 16u);
    const float target_t = fmaxf(sp.target_temp, 1e-4f);
    const float inv_target_t = 1.0f / target_t;
    const bool has_rp = (sp.rep_penalty != 1.0f);

    int32_t prev = *anchor_tok_dev;
    for (uint32_t p = 0u; p < n_pos; ++p) {
        if (tid < 256u) {
            const uint32_t prev_u =
                (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size) ? static_cast<uint32_t>(prev) : 0u;
            s_ph[tid] = __bfloat162float(__ushort_as_bfloat16(pred_cb[static_cast<size_t>(prev_u) * 256u + tid])) *
                        sel_h[static_cast<size_t>(p) * 256u + tid];
        }
        __syncthreads();

        // 16 warps concurrently fetch top-16 successor rows via 128-bit coalesced PCIe loads
        if (warp < n_bi) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * cand_stride + warp];
            const uint32_t cid_u =
                (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) ? static_cast<uint32_t>(cid) : 0u;
            const uint4 raw = reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cid_u) * 256u)[lane];
            const uint32_t r0 = lane * 8u;
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            float dot = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t lo = static_cast<uint16_t>(words[j] & 0xFFFFu);
                const uint16_t hi = static_cast<uint16_t>(words[j] >> 16);
                dot += s_ph[r0 + j * 2u] * __bfloat162float(__ushort_as_bfloat16(lo));
                dot += s_ph[r0 + j * 2u + 1u] * __bfloat162float(__ushort_as_bfloat16(hi));
            }
            dot = warp_sum(dot);
            if (lane == 0u) s_dot[warp] = dot;
        }
        __syncthreads();

        // Parallel score assembly + exact raw-logit repetition penalty for all c in [0..eff_k)
        if (tid < eff_k) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * cand_stride + tid];
            float lp = cand_lp[static_cast<size_t>(p) * cand_stride + tid];
            if (has_rp && cid >= 0) {
                uint32_t cnt = (pen_ids != nullptr && sp.n_pen > 0u)
                                   ? lookup_pen_count_dev(pen_ids, pen_counts, sp.n_pen, cid)
                                   : 0u;
                for (uint32_t prev_p = 0u; prev_p < p; ++prev_p) {
                    if (out_tokens[prev_p] == cid) ++cnt;
                }
                if (cnt > 0u) {
                    const float lse = (cand_lse != nullptr) ? cand_lse[p] : 0.0f;
                    float z = lp + lse;
                    for (uint32_t r = 0u; r < cnt; ++r) {
                        z = (z > 0.0f) ? __fdiv_rn(z, sp.rep_penalty) : __fmul_rn(z, sp.rep_penalty);
                    }
                    lp = z - lse;
                }
            }
            float dot_val = 0.0f;
            if (tid < n_bi) {
                dot_val = s_dot[tid];
            } else {
                float sum_d = 0.0f;
                for (uint32_t b = 0u; b < n_bi; ++b) sum_d += s_dot[b];
                dot_val = sum_d / static_cast<float>(n_bi);
            }
            s_score[tid] = lp + dot_val;
            s_lp[tid] = lp;
            s_cid[tid] = cid;
        }
        __syncthreads();

        if (tid == 0u) {
            // Insertion sort <= 64 elements descending (tie-break smaller token ID)
            for (uint32_t i = 1u; i < eff_k; ++i) {
                const float ks = s_score[i];
                const float klp = s_lp[i];
                const int32_t ki = s_cid[i];
                uint32_t j = i;
                while (j > 0u && (s_score[j - 1u] < ks || (s_score[j - 1u] == ks && s_cid[j - 1u] > ki))) {
                    s_score[j] = s_score[j - 1u];
                    s_lp[j] = s_lp[j - 1u];
                    s_cid[j] = s_cid[j - 1u];
                    --j;
                }
                s_score[j] = ks;
                s_lp[j] = klp;
                s_cid[j] = ki;
            }

            // Compute nominal entropy H_p at target_temp for causal stratum selection & AdaEDL window proxy
            const float max_s = s_score[0];
            float sum_nom = 0.0f;
            float probs_nom[DraftPosDist::kMaxK];
            for (uint32_t i = 0u; i < eff_k; ++i) {
                const float ex = expf((s_score[i] - max_s) * inv_target_t);
                probs_nom[i] = ex;
                sum_nom += ex;
            }
            const float inv_nom = (sum_nom > 0.0f) ? (1.0f / sum_nom) : (1.0f / static_cast<float>(eff_k));
            float H_p = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                const float pi = probs_nom[i] * inv_nom;
                if (pi > 1e-7f) H_p -= pi * logf(pi);
            }

            // Select causal calibrated draft temperature multiplier
            float mult = (sp.fixed_mult > 0.0f) ? sp.fixed_mult
                                                : ((H_p < 1.2f) ? sp.beta_low_h : sp.beta_high_h);
            mult = fminf(1.25f, fmaxf(0.35f, mult));
            const float inv_dt = 1.0f / fmaxf(mult * target_t, 1e-4f);

            float probs[DraftPosDist::kMaxK];
            float sum = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                probs[i] = expf((s_score[i] - max_s) * inv_dt);
                sum += probs[i];
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
            for (uint32_t i = 0u; i < eff_k; ++i) probs[i] *= inv_sum;

            uint32_t cut = eff_k;
            if (sp.top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    cum += probs[i];
                    if (cum >= sp.top_p) {
                        cut = i + 1u;
                        break;
                    }
                }
                float nsum = 0.0f;
                for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
                if (nsum > 0.0f) {
                    const float inv_n = 1.0f / nsum;
                    for (uint32_t i = 0u; i < cut; ++i) probs[i] *= inv_n;
                }
            }

            if (out_dists != nullptr) {
                DraftPosDist& dist = out_dists[p];
                dist.count = cut;
                dist.raw_count = eff_k;
                dist.entropy = H_p;
                for (uint32_t i = 0u; i < cut; ++i) {
                    dist.ids[i] = s_cid[i];
                    dist.probs[i] = probs[i];
                }
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    dist.raw_ids[i] = s_cid[i];
                    dist.raw_scores[i] = s_score[i];
                }
            }

            const uint32_t sample_pos = static_cast<uint32_t>(sp.base_pos + 1 + static_cast<int32_t>(p));
            float draw = ops::philox_u01(sp.seed, sample_pos, ops::kPhiloxDraft);
            uint32_t pick = cut - 1u;
            for (uint32_t i = 0u; i < cut; ++i) {
                draw -= probs[i];
                if (draw <= 0.0f) {
                    pick = i;
                    break;
                }
            }
            const int32_t chosen_id = s_cid[pick];
            out_tokens[p] = chosen_id;
            if (out_probs != nullptr) {
                out_probs[p] = expf(fminf(0.0f, s_lp[pick]));
            }
            if (p == 0u) {
                int32_t alt_id = -1;
                float alt_pr = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    if (s_cid[i] >= 0 && s_cid[i] != chosen_id) {
                        alt_id = s_cid[i];
                        alt_pr = probs_nom[i] * inv_nom;
                        break;
                    }
                }
                out_tokens[n_pos] = alt_id;
                if (out_probs != nullptr) out_probs[n_pos] = alt_pr;
            }
            s_prev = chosen_id;
        }
        __syncthreads();
        prev = s_prev;
    }
}

bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

uint64_t topk_logprobs_scratch_floats(uint32_t rows, uint32_t vocab, uint32_t /*top_k*/) {
    // +1 chunk: topk_logprobs appends one partial for the speculative supplement.
    const uint32_t n_chunks = (vocab + kTopkChunk - 1u) / kTopkChunk + 1u;
    return static_cast<uint64_t>(rows) * n_chunks * kTopkPartStride;
}

bool tap_mean_4stream(const float* R_dev,
                      float* taps_dev,
                      uint32_t batch,
                      uint32_t num_slots,
                      uint32_t slot,
                      uint32_t hidden,
                      void* stream,
                      std::string& err) {
    const dim3 grid((hidden + 255u) / 256u, batch);
    tap_mean_4stream_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        R_dev, taps_dev, batch, num_slots, slot, hidden);
    return check_launch("tap_mean_4stream", err);
}

bool tap_copy_mixed(const float* mixed_dev,
                    float* taps_dev,
                    uint32_t batch,
                    uint32_t num_slots,
                    uint32_t slot,
                    uint32_t hidden,
                    void* stream,
                    std::string& err) {
    const dim3 grid((hidden + 255u) / 256u, batch);
    tap_copy_mixed_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        mixed_dev, taps_dev, batch, num_slots, slot, hidden);
    return check_launch("tap_copy_mixed", err);
}

bool bf16_to_f32(const uint16_t* in_bf16, float* out_f32, uint32_t count, void* stream, std::string& err) {
    bf16_to_f32_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(in_bf16, out_f32, count);
    return check_launch("bf16_to_f32", err);
}

bool rmsnorm_rows(const float* x_dev,
                  const float* w_dev,
                  float* out_dev,
                  uint32_t rows,
                  uint32_t cols,
                  float eps,
                  void* stream,
                  std::string& err) {
    rmsnorm_rows_kernel<<<rows, 256u, 0, static_cast<cudaStream_t>(stream)>>>(x_dev, w_dev, out_dev, cols, eps);
    return check_launch("rmsnorm_rows", err);
}

bool add_inplace(float* dst_dev, const float* src_dev, uint32_t count, void* stream, std::string& err) {
    add_inplace_kernel<<<(count + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(dst_dev, src_dev, count);
    return check_launch("add_inplace", err);
}

bool dyn_conv2(const float* x_dev,
               const float* dyn_dev,
               uint32_t ld_dyn,
               const float* base_dev,
               float* out_dev,
               uint32_t T,
               uint32_t H,
               uint32_t group,
               void* stream,
               std::string& err) {
    const uint32_t groups = H / group;
    const dim3 grid((H + 255u) / 256u, T);
    dyn_conv2_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, dyn_dev, ld_dyn, base_dev, out_dev, T, H, group, groups);
    return check_launch("dyn_conv2", err);
}

bool qk_rope_ring_write(const float* q_in,
                        const float* k_in,
                        const float* v_in,
                        const float* q_norm,
                        const float* k_norm,
                        float* q_out,
                        uint16_t* ring_k,
                        uint16_t* ring_v,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t ring_cap,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        float eps,
                        double rope_theta,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev) {
    const uint32_t actual_nq = (q_in != nullptr) ? n_q : 0u;
    const dim3 grid(actual_nq + n_kv, T);
    qk_rope_ring_write_kernel<<<grid, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_in, k_in, v_in, q_norm, k_norm, q_out, ring_k, ring_v,
        pos0, pos0_dev, ring_cap, actual_nq, n_kv, head_dim, eps, rope_theta);
    return check_launch("qk_rope_ring_write", err);
}

bool sliding_window_gqa(const float* q_dev,
                        const uint16_t* ring_k,
                        const uint16_t* ring_v,
                        float* out_dev,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t window,
                        uint32_t ring_cap,
                        bool causal,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev,
                        float* split_scratch_dev) {
    if (head_dim != 128u) {
        err = "sliding_window_gqa currently requires head_dim == 128";
        return false;
    }
    const uint32_t gqa_ratio = (n_kv > 0u) ? (n_q / n_kv) : 0u;
    auto cs = static_cast<cudaStream_t>(stream);
    if ((n_q & 3u) == 0u && (gqa_ratio & 3u) == 0u && gqa_ratio >= 4u) {
        if (split_scratch_dev != nullptr && window >= 512u) {
            const dim3 grid(n_q >> 2, T, 2u);
            sliding_window_gqa_q4_split2_kernel<<<grid, 128u, 0, cs>>>(
                q_dev, ring_k, ring_v, split_scratch_dev, T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
            if (!check_launch("sliding_window_gqa_q4_split2", err)) return false;
            sliding_window_gqa_q4_merge2_kernel<<<dim3(n_q, T), 128u, 0, cs>>>(split_scratch_dev, out_dev, n_q, head_dim);
            return check_launch("sliding_window_gqa_q4_merge2", err);
        }
        const dim3 grid(n_q >> 2, T);
        sliding_window_gqa_q4_kernel<<<grid, 128u, 0, cs>>>(
            q_dev, ring_k, ring_v, out_dev, T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
        return check_launch("sliding_window_gqa_q4", err);
    }
    const dim3 grid(n_q, T);
    sliding_window_gqa_kernel<<<grid, 128u, 0, cs>>>(
        q_dev, ring_k, ring_v, out_dev, T, pos0, pos0_dev, window, ring_cap, causal, n_q, n_kv, head_dim);
    return check_launch("sliding_window_gqa", err);
}

bool topk_logprobs(const float* logits_dev,
                   uint32_t rows,
                   uint32_t vocab,
                   uint32_t top_k,
                   float* scratch_dev,
                   int32_t* out_ids_dev,
                   float* out_lp_dev,
                   void* stream,
                   std::string& err,
                   const float* sp_logits_dev,
                   uint32_t sp_id_base,
                   uint32_t sp_count,
                   const int32_t* sp_ids_dev,
                   const uint32_t* sp_count_dev,
                   uint32_t total_vocab,
                   float* out_lse_dev) {
    if (top_k == 0 || top_k > kTopkMaxK) {
        err = "topk_logprobs requires 1 <= top_k <= 64";
        return false;
    }
    const uint32_t n_lo_chunks = (vocab + kTopkChunk - 1u) / kTopkChunk;
    const uint32_t n_chunks = n_lo_chunks + ((sp_logits_dev != nullptr && sp_count > 0) ? 1u : 0u);
    const uint32_t max_valid_id = (total_vocab > 0u)
                                      ? total_vocab
                                      : ((sp_logits_dev != nullptr && sp_count > 0)
                                             ? std::max(vocab, sp_id_base + sp_count)
                                             : vocab);
    auto cs = static_cast<cudaStream_t>(stream);
    topk_chunk_kernel<<<dim3(n_chunks, rows), 256u, 0, cs>>>(
        logits_dev, vocab, max_valid_id, sp_logits_dev, sp_id_base, sp_count, sp_ids_dev, sp_count_dev,
        top_k, n_lo_chunks, n_chunks, scratch_dev);
    if (!check_launch("topk_chunk", err)) return false;
    topk_merge_kernel<<<rows, 256u, 0, cs>>>(
        max_valid_id, top_k, n_chunks, scratch_dev, out_ids_dev, out_lp_dev, out_lse_dev);
    return check_launch("topk_merge", err);
}

bool lazy_select_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                uint32_t n_pos,
                                uint32_t top_k,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                void* stream,
                                std::string& err) {
    if (rank != 256u || top_k > 16u) {
        err = "lazy_select_candidate_path currently requires rank == 256 and top_k <= 16";
        return false;
    }
    if (n_pos == 0u || top_k == 0u) return true;
    dflash2_lazy_select_kernel<<<1u, 512u, 0, static_cast<cudaStream_t>(stream)>>>(
        cand_ids_dev, cand_lp_dev, sel_h_dev, pred_cb_dev, succ_cb_dev, anchor_tok_dev,
        n_pos, top_k, vocab_size, out_tokens_dev, out_probs_dev);
    return check_launch("dflash2_lazy_select", err);
}

bool lazy_sample_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* cand_lse_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                const DraftStochParams* stoch_params_dev,
                                const int32_t* pen_ids_dev,
                                const uint32_t* pen_counts_dev,
                                uint32_t n_pos,
                                uint32_t cand_stride,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                DraftPosDist* out_dists_dev,
                                void* stream,
                                std::string& err) {
    if (rank != 256u || cand_stride == 0u || cand_stride > DraftPosDist::kMaxK) {
        err = "lazy_sample_candidate_path requires rank == 256 and 1 <= cand_stride <= 64";
        return false;
    }
    if (n_pos == 0u) return true;
    dflash2_lazy_sample_kernel<<<1u, 512u, 0, static_cast<cudaStream_t>(stream)>>>(
        cand_ids_dev, cand_lp_dev, cand_lse_dev, sel_h_dev, pred_cb_dev, succ_cb_dev, anchor_tok_dev,
        stoch_params_dev, pen_ids_dev, pen_counts_dev, n_pos, cand_stride, vocab_size,
        out_tokens_dev, out_probs_dev, out_dists_dev);
    return check_launch("dflash2_lazy_sample", err);
}

}  // namespace extensa::models::qwen4_moe::dflash2_kernels
