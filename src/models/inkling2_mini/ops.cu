#include "extensa/models/inkling2_mini/ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace extensa::models::inkling2_mini::kernels {
namespace {

using S = Inkling2MiniShape;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    __nv_fp8_e4m3 v;
    v.__x = raw;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    __nv_fp8_e4m3 v(fminf(fmaxf(x, -448.0f), 448.0f));
    return v.__x;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t raw) {
    if (raw == 0xFFu) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(raw) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t quantize_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t code = 0u;
    if (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.5f) code = 4u;
    else if (a < 3.5f) code = 5u;
    else if (a < 5.0f) code = 6u;
    else code = 7u;
    return sign | code;
}

// 1. Embed RMSNorm (matches Inkling-2-Mini embed_norm_kernel)
__global__ void embed_norm_kernel(const uint16_t* __restrict__ emb_bf16,
                                  const uint16_t* __restrict__ norm_w_bf16,
                                  float* __restrict__ out,
                                  uint32_t hidden) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const auto* row = reinterpret_cast<const __nv_bfloat16*>(emb_bf16 + static_cast<size_t>(b) * hidden);
    const auto* nw = reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16);

    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float v = __bfloat162float(row[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = sum_sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot / static_cast<float>(hidden) + S::kRmsEps);
    }
    __syncthreads();

    const float s = inv_rms;
    float* o = out + static_cast<size_t>(b) * hidden;
    for (uint32_t d = tid; d < hidden; d += 256u) {
        const float v = round_bf16(__bfloat162float(row[d]) * s) * __bfloat162float(nw[d]);
        o[d] = round_bf16(v);
    }
}

// 2. Generic grouped RMSNorm
__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const uint16_t* __restrict__ weight_bf16,
                               float* __restrict__ out,
                               uint32_t width,
                               uint32_t group_size,
                               float eps) {
    const uint32_t groups_per_row = width / group_size;
    const uint32_t b = blockIdx.x / groups_per_row;
    const uint32_t g = blockIdx.x % groups_per_row;
    const uint32_t tid = threadIdx.x;
    const float* xi = x + static_cast<size_t>(b) * width + g * group_size;
    float* xo = out + static_cast<size_t>(b) * width + g * group_size;
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(weight_bf16);

    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < group_size; d += blockDim.x) {
        const float v = xi[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_sum(sum_sq);
    __shared__ float sm[8];
    const uint32_t nwarps = blockDim.x >> 5;
    if ((tid & 31u) == 0u) sm[tid >> 5] = sum_sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t i = 0; i < nwarps; ++i) tot += sm[i];
        inv_rms = rsqrtf(tot / static_cast<float>(group_size) + eps);
    }
    __syncthreads();

    const float s = inv_rms;
    for (uint32_t d = tid; d < group_size; d += blockDim.x) {
        float v = xi[d] * s;
        if (w) v *= __bfloat162float(w[d]);
        xo[d] = v;
    }
}

// 3. AttnRes depth attention over [blocks[0..n_blocks-1], partial]
__global__ void depth_attn_kernel(const float* __restrict__ blocks,
                                  uint32_t n_blocks,
                                  const float* __restrict__ partial,
                                  const float* __restrict__ query,
                                  float* __restrict__ out) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n_cand = n_blocks + 1u;

    __shared__ float partials[8][8];
    __shared__ float weights[8];

    const float* blk_b = blocks + static_cast<size_t>(b) * S::kMaxAttnResBlocks * S::kHiddenSize;
    const float* par_b = partial + static_cast<size_t>(b) * S::kHiddenSize;

    for (uint32_t c = 0; c < n_cand; ++c) {
        const float* src = (c < n_blocks) ? (blk_b + static_cast<size_t>(c) * S::kHiddenSize) : par_b;
        float acc = 0.0f;
        for (uint32_t d = tid; d < S::kHiddenSize; d += 256u) {
            acc = fmaf(query[d], src[d], acc);
        }
        acc = warp_sum(acc);
        if (lane == 0u) partials[warp][c] = acc;
    }
    __syncthreads();
    if (tid == 0u) {
        float logits[8];
        float mx = -1e30f;
        for (uint32_t c = 0; c < n_cand; ++c) {
            float dot = 0.0f;
            for (int w = 0; w < 8; ++w) dot += partials[w][c];
            logits[c] = dot * S::kInvSqrtHidden;
            mx = fmaxf(mx, logits[c]);
        }
        float den = 0.0f;
        for (uint32_t c = 0; c < n_cand; ++c) {
            weights[c] = expf(logits[c] - mx);
            den += weights[c];
        }
        const float inv_den = 1.0f / den;
        for (uint32_t c = 0; c < n_cand; ++c) weights[c] *= inv_den;
    }
    __syncthreads();

    float* o = out + static_cast<size_t>(b) * S::kHiddenSize;
    for (uint32_t d = tid; d < S::kHiddenSize; d += 256u) {
        float val = 0.0f;
        for (uint32_t c = 0; c < n_cand; ++c) {
            const float* src = (c < n_blocks) ? (blk_b + static_cast<size_t>(c) * S::kHiddenSize) : par_b;
            val = fmaf(weights[c], src[d], val);
        }
        o[d] = val;
    }
}

__global__ void store_block_kernel(const float* __restrict__ src,
                                   float* __restrict__ blocks,
                                   uint32_t slot_idx) {
    const uint32_t b = blockIdx.x;
    const float* s = src + static_cast<size_t>(b) * S::kHiddenSize;
    float* d = blocks + (static_cast<size_t>(b) * S::kMaxAttnResBlocks + slot_idx) * S::kHiddenSize;
    for (uint32_t i = threadIdx.x; i < S::kHiddenSize; i += 256u) d[i] = s[i];
}

__global__ void extract_block_kernel(const float* __restrict__ blocks,
                                     uint32_t slot_idx,
                                     float* __restrict__ dst) {
    const uint32_t b = blockIdx.x;
    const float* s = blocks + (static_cast<size_t>(b) * S::kMaxAttnResBlocks + slot_idx) * S::kHiddenSize;
    float* d = dst + static_cast<size_t>(b) * S::kHiddenSize;
    for (uint32_t i = threadIdx.x; i < S::kHiddenSize; i += 256u) d[i] = s[i];
}

// 4. Cross-pass controller prep: msg = depth_attn([saved, prior_last], q), cat = [norm(x), norm(msg)]
__global__ void controller_prep_kernel(const float* __restrict__ x,
                                       const float* __restrict__ saved,
                                       const float* __restrict__ prior_last,
                                       const float* __restrict__ cp_query,
                                       float* __restrict__ out_msg,
                                       float* __restrict__ out_cat) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    const float* xb = x + static_cast<size_t>(b) * S::kHiddenSize;
    const float* sv = saved + static_cast<size_t>(b) * S::kHiddenSize;
    const float* pl = prior_last + static_cast<size_t>(b) * S::kHiddenSize;

    float d0 = 0.0f, d1 = 0.0f, xsq = 0.0f;
    for (uint32_t d = tid; d < S::kHiddenSize; d += 256u) {
        const float qv = cp_query[d];
        d0 = fmaf(qv, sv[d], d0);
        d1 = fmaf(qv, pl[d], d1);
        const float xv = xb[d];
        xsq = fmaf(xv, xv, xsq);
    }
    d0 = warp_sum(d0);
    d1 = warp_sum(d1);
    xsq = warp_sum(xsq);
    __shared__ float sm0[8], sm1[8], smx[8];
    if (lane == 0u) {
        sm0[warp] = d0;
        sm1[warp] = d1;
        smx[warp] = xsq;
    }
    __syncthreads();

    __shared__ float w0, w1, inv_x;
    if (tid == 0u) {
        float t0 = 0.0f, t1 = 0.0f, tx = 0.0f;
        for (int i = 0; i < 8; ++i) {
            t0 += sm0[i];
            t1 += sm1[i];
            tx += smx[i];
        }
        const float l0 = t0 * S::kInvSqrtHidden;
        const float l1 = t1 * S::kInvSqrtHidden;
        const float mx = fmaxf(l0, l1);
        const float e0 = expf(l0 - mx);
        const float e1 = expf(l1 - mx);
        const float inv = 1.0f / (e0 + e1);
        w0 = e0 * inv;
        w1 = e1 * inv;
        inv_x = rsqrtf(tx / static_cast<float>(S::kHiddenSize) + S::kRmsEps);
    }
    __syncthreads();

    float* msg_b = out_msg + static_cast<size_t>(b) * S::kHiddenSize;
    float* cat_b = out_cat + static_cast<size_t>(b) * (2u * S::kHiddenSize);
    const float ww0 = w0, ww1 = w1, ix = inv_x;
    float msq = 0.0f;
    for (uint32_t d = tid; d < S::kHiddenSize; d += 256u) {
        const float mv = ww0 * sv[d] + ww1 * pl[d];
        msg_b[d] = mv;
        cat_b[d] = xb[d] * ix;
        msq = fmaf(mv, mv, msq);
    }
    msq = warp_sum(msq);
    if (lane == 0u) sm0[warp] = msq;
    __syncthreads();
    __shared__ float inv_m;
    if (tid == 0u) {
        float tm = 0.0f;
        for (int i = 0; i < 8; ++i) tm += sm0[i];
        inv_m = rsqrtf(tm / static_cast<float>(S::kHiddenSize) + S::kRmsEps);
    }
    __syncthreads();
    const float im = inv_m;
    for (uint32_t d = tid; d < S::kHiddenSize; d += 256u) {
        cat_b[S::kHiddenSize + d] = msg_b[d] * im;
    }
}

__global__ void controller_merge_kernel(const float* __restrict__ x,
                                        const float* __restrict__ msg,
                                        const float* __restrict__ f_in,
                                        const float* __restrict__ g_in,
                                        float* __restrict__ out,
                                        uint32_t numel) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        out[i] = (1.0f - tanhf(f_in[i])) * x[i] + tanhf(g_in[i]) * msg[i];
    }
}

// 5. Static & Dynamic 4-tap Short Convolutions (16-slot ring buffer)
__global__ void static_sconv_kernel(const float* __restrict__ x,
                                    const uint16_t* __restrict__ w_bf16,
                                    float* __restrict__ ring,
                                    float* __restrict__ out,
                                    uint32_t batch,
                                    uint32_t width,
                                    uint32_t start_pos) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;

    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_bf16);
    const float wc0 = __bfloat162float(w[c * 4u + 0u]);
    const float wc1 = __bfloat162float(w[c * 4u + 1u]);
    const float wc2 = __bfloat162float(w[c * 4u + 2u]);
    const float wc3 = __bfloat162float(w[c * 4u + 3u]);

    float h0 = (start_pos >= 3u) ? ring[((start_pos - 3u) & 15u) * width + c] : 0.0f;
    float h1 = (start_pos >= 2u) ? ring[((start_pos - 2u) & 15u) * width + c] : 0.0f;
    float h2 = (start_pos >= 1u) ? ring[((start_pos - 1u) & 15u) * width + c] : 0.0f;

    for (uint32_t b = 0; b < batch; ++b) {
        const float cur = x[static_cast<size_t>(b) * width + c];
        const uint32_t p = start_pos + b;
        ring[(p & 15u) * width + c] = cur;
        const float acc = wc0 * h0 + wc1 * h1 + wc2 * h2 + wc3 * cur;
        out[static_cast<size_t>(b) * width + c] = (acc + cur) * S::kInvSqrt5;
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
}

__global__ void dynamic_sconv_kernel(const float* __restrict__ x,
                                     const uint16_t* __restrict__ static_w_bf16,
                                     const float* __restrict__ dyn_taps,
                                     float* __restrict__ ring,
                                     float* __restrict__ out,
                                     uint32_t batch,
                                     uint32_t start_pos) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= S::kKvDim) return;

    const uint32_t head = c / S::kHeadDim;
    const auto* sw = reinterpret_cast<const __nv_bfloat16*>(static_w_bf16);
    const float sw0 = __bfloat162float(sw[0u * S::kKvDim + c]);
    const float sw1 = __bfloat162float(sw[1u * S::kKvDim + c]);
    const float sw2 = __bfloat162float(sw[2u * S::kKvDim + c]);
    const float sw3 = __bfloat162float(sw[3u * S::kKvDim + c]);

    float h1 = (start_pos >= 1u) ? ring[((start_pos - 1u) & 15u) * S::kKvDim + c] : 0.0f;
    float h2 = (start_pos >= 2u) ? ring[((start_pos - 2u) & 15u) * S::kKvDim + c] : 0.0f;
    float h3 = (start_pos >= 3u) ? ring[((start_pos - 3u) & 15u) * S::kKvDim + c] : 0.0f;

    for (uint32_t b = 0; b < batch; ++b) {
        const float cur = x[static_cast<size_t>(b) * S::kKvDim + c];
        const uint32_t p = start_pos + b;
        ring[(p & 15u) * S::kKvDim + c] = cur;
        const float* dt = dyn_taps + static_cast<size_t>(b) * 32u + head * 4u;
        const float acc = cur * (sw0 + dt[0])
                        + h1  * (sw1 + dt[1])
                        + h2  * (sw2 + dt[2])
                        + h3  * (sw3 + dt[3]);
        out[static_cast<size_t>(b) * S::kKvDim + c] = (acc + cur) * S::kInvSqrt9;
        h3 = h2;
        h2 = h1;
        h1 = cur;
    }
}

// 6. Attention prep + FP8 KV store
// Grid: (batch, 64), Block: 128 threads
// kind 0..23: Q[h], kind 24..47: R[h], kind 48..55: K[h] -> FP8 cache, kind 56..63: V[h] -> RMSNorm -> FP8 cache
__global__ void attn_prep_store_fp8_kernel(float* __restrict__ qrgs,
                                           const float* __restrict__ ck,
                                           const float* __restrict__ cv,
                                           const uint16_t* __restrict__ q_clip_bf16,
                                           const uint16_t* __restrict__ rel_clip_bf16,
                                           uint8_t* __restrict__ k_cache_fp8,
                                           uint8_t* __restrict__ v_cache_fp8,
                                           uint16_t* __restrict__ k_scale_f16,
                                           uint16_t* __restrict__ v_scale_f16,
                                           uint32_t kv_cap,
                                           bool is_global,
                                           uint32_t start_pos) {
    const uint32_t b = blockIdx.x;
    const uint32_t kind_id = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..127
    const uint32_t pos = start_pos + b;

    float tau = 1.0f;
    if (is_global) {
        const float ratio = fmaxf(static_cast<float>(pos + 1u) / static_cast<float>(S::kLogScaleFloor), 1.0f);
        tau = 1.0f + S::kLogScaleAlpha * logf(ratio);
    }

    __shared__ float sm[4];
    __shared__ float shared_sc;

    if (kind_id < 24u) {
        const uint32_t h = kind_id;
        float* qp = qrgs + static_cast<size_t>(b) * S::kQrgsPaddedDim + h * S::kHeadDim;
        const auto* qc = reinterpret_cast<const __nv_bfloat16*>(q_clip_bf16);
        const float val = qp[tid] * __bfloat162float(qc[h * S::kHeadDim + tid]);
        const float sq = warp_sum(val * val);
        if ((tid & 31u) == 0u) sm[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0u) {
            const float norm = sqrtf(sm[0] + sm[1] + sm[2] + sm[3]);
            shared_sc = fminf(S::kQkClip / (norm + 1e-6f), 1.0f) * tau;
        }
        __syncthreads();
        qp[tid] = val * shared_sc;
    } else if (kind_id < 48u) {
        if (tid >= S::kDRel) return;
        const uint32_t h = kind_id - 24u;
        float* rp = qrgs + static_cast<size_t>(b) * S::kQrgsPaddedDim + S::kQDim + h * S::kDRel;
        const auto* rc = reinterpret_cast<const __nv_bfloat16*>(rel_clip_bf16);
        const float val = rp[tid] * __bfloat162float(rc[h * S::kDRel + tid]);
        float sq = val * val;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFu, sq, off);
        }
        const float factor = fminf(S::kRelClip / (sqrtf(sq) + 1e-6f), 1.0f) * tau;
        rp[tid] = val * factor;
    } else if (kind_id < 56u) {
        const uint32_t h = kind_id - 48u;
        const float* kp = ck + static_cast<size_t>(b) * S::kKvDim + h * S::kHeadDim;
        const float raw = kp[tid];
        const float sq = warp_sum(raw * raw);
        if ((tid & 31u) == 0u) sm[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0u) {
            const float norm = sqrtf(sm[0] + sm[1] + sm[2] + sm[3]);
            shared_sc = fminf(S::kQkClip / (norm + 1e-6f), 1.0f);
        }
        __syncthreads();
        const float val = raw * shared_sc;

        const float wmax = warp_max(fabsf(val));
        if ((tid & 31u) == 0u) sm[tid >> 5] = wmax;
        __syncthreads();
        const uint32_t slot = pos % kv_cap;
        if (tid == 0u) {
            const float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            const float sc = fmaxf(amax / 448.0f, 1e-12f);
            shared_sc = 1.0f / sc;
            reinterpret_cast<__half*>(k_scale_f16)[static_cast<size_t>(slot) * S::kNumKvHeads + h] = __float2half(sc);
        }
        __syncthreads();
        k_cache_fp8[static_cast<size_t>(slot) * S::kKvDim + h * S::kHeadDim + tid] = f32_to_fp8_e4m3(val * shared_sc);
    } else {
        const uint32_t h = kind_id - 56u;
        const float* vp = cv + static_cast<size_t>(b) * S::kKvDim + h * S::kHeadDim;
        const float raw = vp[tid];
        const float sq = warp_sum(raw * raw);
        if ((tid & 31u) == 0u) sm[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0u) {
            shared_sc = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(S::kHeadDim) + S::kRmsEps);
        }
        __syncthreads();
        const float val = raw * shared_sc;

        const float wmax = warp_max(fabsf(val));
        if ((tid & 31u) == 0u) sm[tid >> 5] = wmax;
        __syncthreads();
        const uint32_t slot = pos % kv_cap;
        if (tid == 0u) {
            const float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            const float sc = fmaxf(amax / 448.0f, 1e-12f);
            shared_sc = 1.0f / sc;
            reinterpret_cast<__half*>(v_scale_f16)[static_cast<size_t>(slot) * S::kNumKvHeads + h] = __float2half(sc);
        }
        __syncthreads();
        v_cache_fp8[static_cast<size_t>(slot) * S::kKvDim + h * S::kHeadDim + tid] = f32_to_fp8_e4m3(val * shared_sc);
    }
}

// 7. Relative positional GQA attention + sink + sigmoid output gate (FP8 KV cache)
// Grid: (kNumHeads=24, batch), Block: 256 (8 warps)
__global__ void __launch_bounds__(256)
relative_attention_gated_fp8_kernel(const float* __restrict__ qrgs,
                                    const uint16_t* __restrict__ rel_proj_bf16,
                                    const uint8_t* __restrict__ k_cache_fp8,
                                    const uint8_t* __restrict__ v_cache_fp8,
                                    const uint16_t* __restrict__ k_scale_f16,
                                    const uint16_t* __restrict__ v_scale_f16,
                                    float* __restrict__ out_gated,
                                    uint32_t kv_cap,
                                    uint32_t window,
                                    uint32_t start_pos) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* qrgs_b = qrgs + static_cast<size_t>(b) * S::kQrgsPaddedDim;
    const float* qp = qrgs_b + h * S::kHeadDim;
    const float* rp = qrgs_b + S::kQDim + h * S::kDRel;
    const float* gate_p = qrgs_b + S::kQDim + S::kRDim + h * S::kHeadDim;
    const float sink_logit = qrgs_b[S::kQDim + S::kRDim + S::kQDim + h];

    const uint32_t pos = start_pos + b;
    const uint32_t max_d = (pos + 1u < S::kRelExtent) ? (pos + 1u) : S::kRelExtent;

    __shared__ float s_r[S::kDRel];
    __shared__ float s_bias[S::kRelExtent];
    if (tid < S::kDRel) s_r[tid] = rp[tid];
    __syncthreads();

    const auto* rel_proj = reinterpret_cast<const __nv_bfloat16*>(rel_proj_bf16);
    for (uint32_t d = tid; d < max_d; d += 256u) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < S::kDRel; ++k) {
            sum = fmaf(s_r[k], __bfloat162float(__ldg(&rel_proj[k * S::kRelExtent + d])), sum);
        }
        s_bias[d] = sum;
    }
    __syncthreads();

    const uint32_t first = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
    const uint32_t kvh = h / S::kGqaRatio;
    const uint32_t d_off = lane * 4u;

    const float4 qv = *reinterpret_cast<const float4*>(qp + d_off);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_val = (warp == 0u) ? sink_logit : -1e30f;
    float d_val = (warp == 0u) ? 1.0f : 0.0f;

    const auto* ks_h = reinterpret_cast<const __half*>(k_scale_f16);
    const auto* vs_h = reinterpret_cast<const __half*>(v_scale_f16);

    for (uint32_t t = first + warp; t <= pos; t += 8u) {
        const uint32_t slot = t % kv_cap;
        const size_t kv_off = static_cast<size_t>(slot) * S::kKvDim + kvh * S::kHeadDim + d_off;
        const uint32_t k4 = *reinterpret_cast<const uint32_t*>(k_cache_fp8 + kv_off);
        const uint32_t v4 = *reinterpret_cast<const uint32_t*>(v_cache_fp8 + kv_off);
        const float ks = __half2float(__ldg(&ks_h[static_cast<size_t>(slot) * S::kNumKvHeads + kvh]));
        const float vs = __half2float(__ldg(&vs_h[static_cast<size_t>(slot) * S::kNumKvHeads + kvh]));

        const float k0 = fp8_e4m3_to_f32(static_cast<uint8_t>(k4 & 0xFFu)) * ks;
        const float k1 = fp8_e4m3_to_f32(static_cast<uint8_t>((k4 >> 8) & 0xFFu)) * ks;
        const float k2 = fp8_e4m3_to_f32(static_cast<uint8_t>((k4 >> 16) & 0xFFu)) * ks;
        const float k3 = fp8_e4m3_to_f32(static_cast<uint8_t>((k4 >> 24) & 0xFFu)) * ks;

        float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
        dot = warp_sum(dot);

        const uint32_t dist = pos - t;
        const float rel = (dist < S::kRelExtent) ? s_bias[dist] : 0.0f;
        const float score = dot * S::kInvSqrtHeadDim + rel;

        const float m_new = fmaxf(m_val, score);
        const float alpha = __expf(m_val - m_new);
        const float p_w = __expf(score - m_new);
        d_val = d_val * alpha + p_w;

        const float v0 = fp8_e4m3_to_f32(static_cast<uint8_t>(v4 & 0xFFu)) * vs;
        const float v1 = fp8_e4m3_to_f32(static_cast<uint8_t>((v4 >> 8) & 0xFFu)) * vs;
        const float v2 = fp8_e4m3_to_f32(static_cast<uint8_t>((v4 >> 16) & 0xFFu)) * vs;
        const float v3 = fp8_e4m3_to_f32(static_cast<uint8_t>((v4 >> 24) & 0xFFu)) * vs;

        acc0 = fmaf(p_w, v0, acc0 * alpha);
        acc1 = fmaf(p_w, v1, acc1 * alpha);
        acc2 = fmaf(p_w, v2, acc2 * alpha);
        acc3 = fmaf(p_w, v3, acc3 * alpha);
        m_val = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_d[8];
    __shared__ float sm_acc[8][S::kHeadDim];
    if (lane == 0u) {
        sm_m[warp] = m_val;
        sm_d[warp] = d_val;
    }
    sm_acc[warp][d_off + 0u] = acc0;
    sm_acc[warp][d_off + 1u] = acc1;
    sm_acc[warp][d_off + 2u] = acc2;
    sm_acc[warp][d_off + 3u] = acc3;
    __syncthreads();

    if (tid < S::kHeadDim) {
        float g_m = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) g_m = fmaxf(g_m, sm_m[w]);

        float g_d = 0.0f;
        float g_o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_d[w] > 0.0f) {
                const float sc = __expf(sm_m[w] - g_m);
                g_d += sm_d[w] * sc;
                g_o += sm_acc[w][tid] * sc;
            }
        }
        const float val = (g_o / g_d) * sigmoid_f(gate_p[tid]);
        out_gated[static_cast<size_t>(b) * S::kQDim + h * S::kHeadDim + tid] = val;
    }
}

__global__ void vec_add_kernel(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ out,
                               uint32_t numel) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) out[i] = a[i] + b[i];
}

// 8. MoE router top-8 selection (1 warp per token b)
__global__ void route_topk_bias_kernel(const float* __restrict__ logits,
                                       const float* __restrict__ bias,
                                       int32_t* __restrict__ out_ids,
                                       float* __restrict__ out_weights,
                                       float route_scale) {
    const uint32_t b = blockIdx.x;
    const uint32_t lane = threadIdx.x;  // 0..31

    float sc[4], bi[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t e = lane + 32u * i;
        const float raw = sigmoid_f(logits[static_cast<size_t>(b) * S::kNumExperts + e]);
        sc[i] = raw;
        bi[i] = raw + bias[e];
    }

    int32_t winners[S::kTopK];
    float chosen[S::kTopK];
    for (uint32_t k = 0; k < S::kTopK; ++k) {
        float best = -1e30f;
        int32_t best_e = static_cast<int32_t>(S::kNumExperts);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int32_t e = static_cast<int32_t>(lane + 32u * i);
            if (bi[i] > best || (bi[i] == best && e < best_e)) {
                best = bi[i];
                best_e = e;
            }
        }
        const float top = warp_max(best);
        int32_t cand = (best == top) ? best_e : static_cast<int32_t>(S::kNumExperts);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            cand = min(cand, __shfl_xor_sync(0xFFFFFFFFu, cand, off));
        }
        cand = min(cand, static_cast<int32_t>(S::kNumExperts - 1u));
        float sel = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (static_cast<int32_t>(lane + 32u * i) == cand) {
                sel = sc[i];
                bi[i] = -1e30f;
            }
        }
        chosen[k] = warp_sum(sel);
        winners[k] = cand;
    }

    if (lane == 0u) {
        float total = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < S::kTopK; ++k) total += chosen[k];
        const float inv = route_scale / (total + 1e-20f);
#pragma unroll
        for (uint32_t k = 0; k < S::kTopK; ++k) {
            out_ids[static_cast<size_t>(b) * S::kTopK + k] = winners[k];
            out_weights[static_cast<size_t>(b) * S::kTopK + k] = chosen[k] * inv;
        }
    }
}

// 9. Final logit softcap + padded vocab masking
__global__ void final_logit_softcap_kernel(float* __restrict__ logits,
                                           uint32_t unpadded_vocab,
                                           uint32_t padded_vocab,
                                           float softcap,
                                           float inv_softcap) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= padded_vocab) return;
    if (i < unpadded_vocab) {
        logits[i] = tanhf(logits[i] * inv_softcap) * softcap;
    } else {
        logits[i] = -1e30f;
    }
}

// 10. Single-CTA deterministic argmax over logits[0..n-1]
__global__ void argmax_logits_kernel(const float* __restrict__ logits,
                                     uint32_t n,
                                     int32_t* __restrict__ out_id) {
    const uint32_t tid = threadIdx.x;  // 0..1023
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < n; i += 1024u) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
    __shared__ float s_v[1024];
    __shared__ int32_t s_i[1024];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    for (uint32_t stride = 512u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_v[tid + stride];
            const int32_t oi = s_i[tid + stride];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) *out_id = s_i[0];
}

// 11. MXFP8 -> NVFP4 on-load expert converter (for physical layers 20..23)
__global__ void mxfp8_expert_amax_kernel(const uint8_t* __restrict__ src_w,
                                         const uint8_t* __restrict__ src_s,
                                         float* __restrict__ dst_expert_scale,
                                         uint32_t rows,
                                         uint32_t cols) {
    const uint32_t e = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const size_t elems_per_expert = static_cast<size_t>(rows) * cols;
    const uint8_t* ew = src_w + static_cast<size_t>(e) * elems_per_expert;
    const uint8_t* es = src_s + static_cast<size_t>(e) * (elems_per_expert >> 5);

    float mx = 0.0f;
    for (size_t i = tid; i < elems_per_expert; i += 256u) {
        const float val = fabsf(fp8_e4m3_to_f32(ew[i])) * ue8m0_to_f32(es[i >> 5]);
        mx = fmaxf(mx, val);
    }
    mx = warp_max(mx);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot = fmaxf(tot, sm[i]);
        dst_expert_scale[e] = fmaxf(tot, 1e-12f) / (6.0f * 448.0f);
    }
}

__global__ void mxfp8_to_nvfp4_expert_kernel(const uint8_t* __restrict__ src_w,
                                             const uint8_t* __restrict__ src_s,
                                             const float* __restrict__ exp_global_scale,
                                             uint8_t* __restrict__ dst_w,
                                             uint8_t* __restrict__ dst_s,
                                             uint32_t num_experts,
                                             uint32_t rows,
                                             uint32_t cols) {
    const size_t blocks_per_expert = static_cast<size_t>(rows) * (cols >> 4);
    const size_t total_blocks = static_cast<size_t>(num_experts) * blocks_per_expert;
    const size_t bidx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bidx >= total_blocks) return;

    const uint32_t e = static_cast<uint32_t>(bidx / blocks_per_expert);
    const float gscale = exp_global_scale[e];
    const size_t elem_off = bidx * 16u;
    const float mx_scale = ue8m0_to_f32(src_s[elem_off >> 5]);

    float vals[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = fp8_e4m3_to_f32(src_w[elem_off + i]) * mx_scale;
        bmax = fmaxf(bmax, fabsf(vals[i]));
    }
    __nv_fp8_e4m3 s_fp8(fminf(bmax / (6.0f * gscale), 448.0f));
    dst_s[bidx] = s_fp8.__x;
    const float s_eff = static_cast<float>(s_fp8) * gscale;
    const float inv_s = (s_eff > 1e-30f) ? (1.0f / s_eff) : 0.0f;
    uint8_t* out_w = dst_w + bidx * 8u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_w[i] = static_cast<uint8_t>(quantize_e2m1(vals[2 * i] * inv_s) |
                                        (quantize_e2m1(vals[2 * i + 1] * inv_s) << 4));
    }
}

bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch failed: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

bool embed_norm_batch(const uint16_t* emb_bf16_dev,
                      const uint16_t* norm_w_bf16_dev,
                      float* out_f32_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err) {
    if (batch == 0) return true;
    embed_norm_kernel<<<batch, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        emb_bf16_dev, norm_w_bf16_dev, out_f32_dev, S::kHiddenSize);
    return check_launch("embed_norm_batch", err);
}

bool rmsnorm_batch(const float* x_dev,
                   const uint16_t* weight_bf16_dev,
                   float* out_dev,
                   uint32_t batch,
                   uint32_t width,
                   uint32_t group_size,
                   float eps,
                   void* stream,
                   std::string& err) {
    if (batch == 0) return true;
    const uint32_t groups = batch * (width / group_size);
    const uint32_t threads = (group_size >= 256u) ? 256u : 128u;
    rmsnorm_kernel<<<groups, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, weight_bf16_dev, out_dev, width, group_size, eps);
    return check_launch("rmsnorm_batch", err);
}

bool depth_attn_batch(const float* blocks_dev,
                      uint32_t n_blocks,
                      const float* partial_dev,
                      const float* query_f32_dev,
                      float* out_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err) {
    if (batch == 0) return true;
    depth_attn_kernel<<<batch, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        blocks_dev, n_blocks, partial_dev, query_f32_dev, out_dev);
    return check_launch("depth_attn_batch", err);
}

bool store_block_batch(const float* src_dev,
                       float* blocks_dev,
                       uint32_t slot_idx,
                       uint32_t batch,
                       void* stream,
                       std::string& err) {
    if (batch == 0) return true;
    store_block_kernel<<<batch, 256u, 0, static_cast<cudaStream_t>(stream)>>>(src_dev, blocks_dev, slot_idx);
    return check_launch("store_block_batch", err);
}

bool extract_block_batch(const float* blocks_dev,
                         uint32_t slot_idx,
                         float* dst_dev,
                         uint32_t batch,
                         void* stream,
                         std::string& err) {
    if (batch == 0) return true;
    extract_block_kernel<<<batch, 256u, 0, static_cast<cudaStream_t>(stream)>>>(blocks_dev, slot_idx, dst_dev);
    return check_launch("extract_block_batch", err);
}

bool controller_prep_batch(const float* x_dev,
                           const float* saved_dev,
                           const float* prior_last_dev,
                           const float* cp_query_f32_dev,
                           float* out_msg_dev,
                           float* out_cat_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err) {
    if (batch == 0) return true;
    controller_prep_kernel<<<batch, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, saved_dev, prior_last_dev, cp_query_f32_dev, out_msg_dev, out_cat_dev);
    return check_launch("controller_prep_batch", err);
}

bool controller_merge_batch(const float* x_dev,
                            const float* msg_dev,
                            const float* forget_dev,
                            const float* gain_dev,
                            float* out_dev,
                            uint32_t batch,
                            void* stream,
                            std::string& err) {
    if (batch == 0) return true;
    const uint32_t numel = batch * S::kHiddenSize;
    controller_merge_kernel<<<(numel + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, msg_dev, forget_dev, gain_dev, out_dev, numel);
    return check_launch("controller_merge_batch", err);
}

bool static_sconv_batch(const float* x_dev,
                        const uint16_t* w_bf16_dev,
                        float* ring_dev,
                        float* out_dev,
                        uint32_t batch,
                        uint32_t width,
                        uint32_t start_pos,
                        void* stream,
                        std::string& err) {
    if (batch == 0) return true;
    static_sconv_kernel<<<(width + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, w_bf16_dev, ring_dev, out_dev, batch, width, start_pos);
    return check_launch("static_sconv_batch", err);
}

bool dynamic_sconv_batch(const float* x_dev,
                         const uint16_t* static_w_bf16_dev,
                         const float* dyn_taps_dev,
                         float* ring_dev,
                         float* out_dev,
                         uint32_t batch,
                         uint32_t start_pos,
                         void* stream,
                         std::string& err) {
    if (batch == 0) return true;
    dynamic_sconv_kernel<<<(S::kKvDim + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        x_dev, static_w_bf16_dev, dyn_taps_dev, ring_dev, out_dev, batch, start_pos);
    return check_launch("dynamic_sconv_batch", err);
}

bool attn_prep_store_fp8_batch(float* qrgs_dev,
                               const float* ck_dev,
                               const float* cv_dev,
                               const uint16_t* q_clip_dev,
                               const uint16_t* rel_clip_dev,
                               uint8_t* k_cache_fp8_dev,
                               uint8_t* v_cache_fp8_dev,
                               uint16_t* k_scale_f16_dev,
                               uint16_t* v_scale_f16_dev,
                               uint32_t kv_cap,
                               bool is_global,
                               uint32_t batch,
                               uint32_t start_pos,
                               void* stream,
                               std::string& err) {
    if (batch == 0) return true;
    const dim3 grid(batch, 64u);
    attn_prep_store_fp8_kernel<<<grid, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        qrgs_dev, ck_dev, cv_dev, q_clip_dev, rel_clip_dev,
        k_cache_fp8_dev, v_cache_fp8_dev, k_scale_f16_dev, v_scale_f16_dev,
        kv_cap, is_global, start_pos);
    return check_launch("attn_prep_store_fp8_batch", err);
}

bool relative_attention_gated_fp8_batch(const float* qrgs_dev,
                                        const uint16_t* rel_proj_dev,
                                        const uint8_t* k_cache_fp8,
                                        const uint8_t* v_cache_fp8,
                                        const uint16_t* k_scale_f16,
                                        const uint16_t* v_scale_f16,
                                        float* out_gated_dev,
                                        uint32_t kv_cap,
                                        uint32_t window,
                                        uint32_t batch,
                                        uint32_t start_pos,
                                        void* stream,
                                        std::string& err) {
    if (batch == 0) return true;
    const dim3 grid(S::kNumHeads, batch);
    relative_attention_gated_fp8_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        qrgs_dev, rel_proj_dev, k_cache_fp8, v_cache_fp8, k_scale_f16, v_scale_f16,
        out_gated_dev, kv_cap, window, start_pos);
    return check_launch("relative_attention_gated_fp8_batch", err);
}

bool vec_add(const float* a_dev, const float* b_dev, float* out_dev, uint32_t numel, void* stream, std::string& err) {
    if (numel == 0) return true;
    vec_add_kernel<<<(numel + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(a_dev, b_dev, out_dev, numel);
    return check_launch("vec_add", err);
}

bool route_topk_bias_batch(const float* logits_dev,
                           const float* bias_dev,
                           int32_t* out_ids_dev,
                           float* out_weights_dev,
                           uint32_t batch,
                           float route_scale,
                           void* stream,
                           std::string& err) {
    if (batch == 0) return true;
    route_topk_bias_kernel<<<batch, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        logits_dev, bias_dev, out_ids_dev, out_weights_dev, route_scale);
    return check_launch("route_topk_bias_batch", err);
}

bool final_logit_softcap(float* logits_dev,
                         uint32_t unpadded_vocab,
                         uint32_t padded_vocab,
                         float softcap,
                         void* stream,
                         std::string& err) {
    if (padded_vocab == 0) return true;
    final_logit_softcap_kernel<<<(padded_vocab + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        logits_dev, unpadded_vocab, padded_vocab, softcap, 1.0f / softcap);
    return check_launch("final_logit_softcap", err);
}

bool argmax_logits(const float* logits_dev,
                   uint32_t unpadded_vocab,
                   int32_t* out_id_dev,
                   void* stream,
                   std::string& err) {
    argmax_logits_kernel<<<1u, 1024u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, unpadded_vocab, out_id_dev);
    return check_launch("argmax_logits", err);
}

bool convert_mxfp8_to_nvfp4_experts(const uint8_t* src_w_fp8_dev,
                                    const uint8_t* src_s_ue8m0_dev,
                                    uint8_t* dst_w_nvfp4_dev,
                                    uint8_t* dst_s_fp8_dev,
                                    float* dst_expert_scale_dev,
                                    uint32_t num_experts,
                                    uint32_t rows,
                                    uint32_t cols,
                                    void* stream,
                                    std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    mxfp8_expert_amax_kernel<<<num_experts, 256u, 0, cs>>>(
        src_w_fp8_dev, src_s_ue8m0_dev, dst_expert_scale_dev, rows, cols);
    if (!check_launch("mxfp8_expert_amax", err)) return false;

    const size_t total_blocks = static_cast<size_t>(num_experts) * rows * (cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_blocks + 255u) / 256u);
    mxfp8_to_nvfp4_expert_kernel<<<grid, 256u, 0, cs>>>(
        src_w_fp8_dev, src_s_ue8m0_dev, dst_expert_scale_dev, dst_w_nvfp4_dev, dst_s_fp8_dev,
        num_experts, rows, cols);
    return check_launch("mxfp8_to_nvfp4_expert", err);
}

}  // namespace extensa::models::inkling2_mini::kernels
