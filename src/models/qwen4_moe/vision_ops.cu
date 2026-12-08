#include "extensa/models/qwen4_moe/vision.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace extensa::models::qwen4_moe::vision_kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// Decode spatial-merge-block patch index `within` (0 .. grid_h*grid_w - 1) to (row, col).
__device__ __forceinline__ void decode_patch_rc(uint32_t within,
                                                uint32_t grid_w,
                                                uint32_t merge_size,
                                                uint32_t& out_row,
                                                uint32_t& out_col) {
    const uint32_t blocks_w = grid_w / merge_size;
    const uint32_t m2 = merge_size * merge_size;
    const uint32_t in_col = within % merge_size;
    const uint32_t in_row = (within / merge_size) % merge_size;
    const uint32_t block_col = (within / m2) % blocks_w;
    const uint32_t block_row = within / (m2 * blocks_w);
    out_row = block_row * merge_size + in_row;
    out_col = block_col * merge_size + in_col;
}

// 1 block of 256 threads per row: standard LayerNorm (mean + variance, weight + bias).
__global__ void layernorm_f32_kernel(const float* __restrict__ in,
                                     const float* __restrict__ w,
                                     const float* __restrict__ b,
                                     float* __restrict__ out,
                                     uint32_t dim,
                                     float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const size_t base = static_cast<size_t>(row) * dim;

    float sum = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        sum += in[base + d];
    }
    __shared__ float smem[8];
    sum = warp_sum(sum);
    if ((tid & 31u) == 0u) smem[tid >> 5] = sum;
    __syncthreads();
    float tot = (tid < 8u) ? smem[tid] : 0.0f;
    tot = warp_sum(tot);
    __shared__ float s_mean;
    if (tid == 0u) s_mean = tot / static_cast<float>(dim);
    __syncthreads();
    const float mean = s_mean;

    float var_sum = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        const float diff = in[base + d] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    var_sum = warp_sum(var_sum);
    if ((tid & 31u) == 0u) smem[tid >> 5] = var_sum;
    __syncthreads();
    float vtot = (tid < 8u) ? smem[tid] : 0.0f;
    vtot = warp_sum(vtot);
    __shared__ float s_inv_std;
    if (tid == 0u) s_inv_std = rsqrtf(vtot / static_cast<float>(dim) + eps);
    __syncthreads();
    const float inv_std = s_inv_std;

    for (uint32_t d = tid; d < dim; d += 256u) {
        out[base + d] = fmaf((in[base + d] - mean) * inv_std, w[d], b[d]);
    }
}

__global__ void add_bias_f32_kernel(float* __restrict__ y,
                                    const float* __restrict__ bias,
                                    uint32_t rows,
                                    uint32_t dim) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (idx >= total) return;
    y[idx] += bias[idx % dim];
}

__global__ void residual_add_bias_f32_kernel(float* __restrict__ residual,
                                             const float* __restrict__ y,
                                             const float* __restrict__ bias,
                                             uint32_t rows,
                                             uint32_t dim) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (idx >= total) return;
    residual[idx] += y[idx] + bias[idx % dim];
}

// Bilinear align_corners=True pos_embed interpolation matching transformers vision_utils.py.
// Grid: (num_patches), Block: 256.
__global__ void add_pos_embed_bilinear_kernel(float* __restrict__ hidden,
                                              const uint16_t* __restrict__ pos_embed,
                                              uint32_t pos_side,
                                              uint32_t grid_h,
                                              uint32_t grid_w,
                                              uint32_t merge_size,
                                              uint32_t hidden_size) {
    const uint32_t patch_idx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t hw = grid_h * grid_w;
    const uint32_t within = patch_idx % hw;

    uint32_t row = 0, col = 0;
    decode_patch_rc(within, grid_w, merge_size, row, col);

    const float denom_h = static_cast<float>(grid_h > 1u ? (grid_h - 1u) : 1u);
    const float denom_w = static_cast<float>(grid_w > 1u ? (grid_w - 1u) : 1u);
    const float src_h = static_cast<float>(row) * static_cast<float>(pos_side - 1u) / denom_h;
    const float src_w = static_cast<float>(col) * static_cast<float>(pos_side - 1u) / denom_w;

    const int32_t h0_raw = static_cast<int32_t>(floorf(src_h));
    const int32_t w0_raw = static_cast<int32_t>(floorf(src_w));
    const float dh = src_h - static_cast<float>(h0_raw);
    const float dw = src_w - static_cast<float>(w0_raw);

    const int32_t max_i = static_cast<int32_t>(pos_side - 1u);
    const uint32_t h0 = static_cast<uint32_t>(max(0, min(h0_raw, max_i)));
    const uint32_t h1 = static_cast<uint32_t>(max(0, min(h0_raw + 1, max_i)));
    const uint32_t w0 = static_cast<uint32_t>(max(0, min(w0_raw, max_i)));
    const uint32_t w1 = static_cast<uint32_t>(max(0, min(w0_raw + 1, max_i)));

    const float wt00 = (1.0f - dh) * (1.0f - dw);
    const float wt01 = (1.0f - dh) * dw;
    const float wt10 = dh * (1.0f - dw);
    const float wt11 = dh * dw;

    const uint16_t* p00 = pos_embed + static_cast<size_t>(h0 * pos_side + w0) * hidden_size;
    const uint16_t* p01 = pos_embed + static_cast<size_t>(h0 * pos_side + w1) * hidden_size;
    const uint16_t* p10 = pos_embed + static_cast<size_t>(h1 * pos_side + w0) * hidden_size;
    const uint16_t* p11 = pos_embed + static_cast<size_t>(h1 * pos_side + w1) * hidden_size;
    float* dst = hidden + static_cast<size_t>(patch_idx) * hidden_size;

    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        const float pe = wt00 * bf16_to_f32(p00[d]) + wt01 * bf16_to_f32(p01[d]) +
                         wt10 * bf16_to_f32(p10[d]) + wt11 * bf16_to_f32(p11[d]);
        dst[d] += pe;
    }
}

// Add QKV bias to Q, K, V and apply exact Qwen4 2D axial RoPE to Q and K in-place.
// qkv layout: [N, 3, num_heads, head_dim].
// Grid: (num_patches), Block: 256.
__global__ void apply_rope_2d_qkv_kernel(float* __restrict__ qkv,
                                         const float* __restrict__ bias_qkv,
                                         uint32_t grid_h,
                                         uint32_t grid_w,
                                         uint32_t merge_size,
                                         uint32_t num_heads,
                                         uint32_t head_dim,
                                         float rope_theta) {
    const uint32_t patch_idx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t hw = grid_h * grid_w;
    const uint32_t within = patch_idx % hw;

    uint32_t row = 0, col = 0;
    decode_patch_rc(within, grid_w, merge_size, row, col);

    const uint32_t half_d = head_dim >> 1;    // 36
    const uint32_t quarter_d = head_dim >> 2; // 18
    const uint32_t hidden = num_heads * head_dim;

    __shared__ float s_cos[64];
    __shared__ float s_sin[64];
    if (tid < half_d) {
        const bool is_w = (tid >= quarter_d);
        const uint32_t k = is_w ? (tid - quarter_d) : tid;
        const float inv_freq = 1.0f / powf(rope_theta, static_cast<float>(2u * k) / static_cast<float>(half_d));
        const float angle = static_cast<float>(is_w ? col : row) * inv_freq;
        float sv = 0.0f, cv = 1.0f;
        sincosf(angle, &sv, &cv);
        s_cos[tid] = cv;
        s_sin[tid] = sv;
    }
    __syncthreads();

    float* base = qkv + static_cast<size_t>(patch_idx) * (3u * hidden);
    float* q_ptr = base;
    float* k_ptr = base + hidden;
    float* v_ptr = base + 2u * hidden;

    // 1. Add bias to V
    if (bias_qkv != nullptr) {
        const float* bv = bias_qkv + 2u * hidden;
        for (uint32_t i = tid; i < hidden; i += 256u) {
            v_ptr[i] += bv[i];
        }
    }

    // 2. Add bias + apply 2D axial RoPE (rotate_half) to Q and K simultaneously over pairs (h, j in 0..half_d-1)
    const uint32_t total_pairs = num_heads * half_d;
    for (uint32_t idx = tid; idx < total_pairs; idx += 256u) {
        const uint32_t h = idx / half_d;
        const uint32_t j = idx % half_d;
        const uint32_t i0 = h * head_dim + j;
        const uint32_t i1 = i0 + half_d;
        const float c = s_cos[j];
        const float s = s_sin[j];

        float q0 = q_ptr[i0];
        float q1 = q_ptr[i1];
        float k0 = k_ptr[i0];
        float k1 = k_ptr[i1];
        if (bias_qkv != nullptr) {
            q0 += bias_qkv[i0];
            q1 += bias_qkv[i1];
            k0 += bias_qkv[hidden + i0];
            k1 += bias_qkv[hidden + i1];
        }
        q_ptr[i0] = q0 * c - q1 * s;
        q_ptr[i1] = q1 * c + q0 * s;
        k_ptr[i0] = k0 * c - k1 * s;
        k_ptr[i1] = k1 * c + k0 * s;
    }
}

// Tiled bidirectional Flash-style self-attention (O(N) VRAM, exact FP32 online softmax).
// Supports any seq_len and any head_dim <= 128 (Qwen4 Vision uses head_dim=72, num_heads=16).
// Grid: ((seq_len + 3) / 4, num_heads), Block: 128 (4 warps = 4 query tokens per CTA).
__global__ void flash_attn_bidir_f32_kernel(const float* __restrict__ qkv,
                                            float* __restrict__ attn_out,
                                            uint32_t seq_len,
                                            uint32_t num_heads,
                                            uint32_t head_dim) {
    constexpr uint32_t kTileK = 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h = blockIdx.y;
    const uint32_t qi = blockIdx.x * 4u + wid;

    const uint32_t hidden = num_heads * head_dim;
    const uint32_t qkv_stride = 3u * hidden;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 32u;
    const uint32_t d2 = lane + 64u;
    const uint32_t d3 = lane + 96u;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (qi < seq_len) {
        const float* qp = qkv + static_cast<size_t>(qi) * qkv_stride + static_cast<size_t>(h) * head_dim;
        if (d0 < head_dim) q0 = qp[d0] * scale;
        if (d1 < head_dim) q1 = qp[d1] * scale;
        if (d2 < head_dim) q2 = qp[d2] * scale;
        if (d3 < head_dim) q3 = qp[d3] * scale;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float s_k[kTileK][128];
    __shared__ float s_v[kTileK][128];

    for (uint32_t k0 = 0u; k0 < seq_len; k0 += kTileK) {
        const uint32_t tile_len = (seq_len - k0 < kTileK) ? (seq_len - k0) : kTileK;
        for (uint32_t r = wid; r < tile_len; r += 4u) {
            const uint32_t kn = k0 + r;
            const float* kp = qkv + static_cast<size_t>(kn) * qkv_stride + hidden + static_cast<size_t>(h) * head_dim;
            const float* vp = qkv + static_cast<size_t>(kn) * qkv_stride + 2u * hidden + static_cast<size_t>(h) * head_dim;
            if (d0 < head_dim) { s_k[r][d0] = kp[d0]; s_v[r][d0] = vp[d0]; }
            if (d1 < head_dim) { s_k[r][d1] = kp[d1]; s_v[r][d1] = vp[d1]; }
            if (d2 < head_dim) { s_k[r][d2] = kp[d2]; s_v[r][d2] = vp[d2]; }
            if (d3 < head_dim) { s_k[r][d3] = kp[d3]; s_v[r][d3] = vp[d3]; }
        }
        __syncthreads();

        if (qi < seq_len) {
            for (uint32_t r = 0u; r < tile_len; ++r) {
                float dot = 0.0f;
                if (d0 < head_dim) dot = fmaf(q0, s_k[r][d0], dot);
                if (d1 < head_dim) dot = fmaf(q1, s_k[r][d1], dot);
                if (d2 < head_dim) dot = fmaf(q2, s_k[r][d2], dot);
                if (d3 < head_dim) dot = fmaf(q3, s_k[r][d3], dot);
                dot = warp_sum(dot);

                const float m_new = fmaxf(m_i, dot);
                const float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
                const float p = expf(dot - m_new);
                l_i = fmaf(l_i, alpha, p);
                if (d0 < head_dim) acc0 = fmaf(p, s_v[r][d0], acc0 * alpha);
                if (d1 < head_dim) acc1 = fmaf(p, s_v[r][d1], acc1 * alpha);
                if (d2 < head_dim) acc2 = fmaf(p, s_v[r][d2], acc2 * alpha);
                if (d3 < head_dim) acc3 = fmaf(p, s_v[r][d3], acc3 * alpha);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < seq_len) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* op = attn_out + static_cast<size_t>(qi) * hidden + static_cast<size_t>(h) * head_dim;
        if (d0 < head_dim) op[d0] = acc0 * inv_l;
        if (d1 < head_dim) op[d1] = acc1 * inv_l;
        if (d2 < head_dim) op[d2] = acc2 * inv_l;
        if (d3 < head_dim) op[d3] = acc3 * inv_l;
    }
}

__global__ void bias_gelu_tanh_f32_kernel(float* __restrict__ x,
                                          const float* __restrict__ bias,
                                          uint32_t rows,
                                          uint32_t dim) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (idx >= total) return;
    const float v = x[idx] + bias[idx % dim];
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    x[idx] = 0.5f * v * (1.0f + tanhf(inner));
}

__global__ void bias_gelu_exact_f32_kernel(float* __restrict__ x,
                                           const float* __restrict__ bias,
                                           uint32_t rows,
                                           uint32_t dim) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (idx >= total) return;
    const float v = x[idx] + bias[idx % dim];
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    x[idx] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
}

__global__ void add_bias_f32_to_bf16_kernel(const float* __restrict__ in,
                                            const float* __restrict__ bias,
                                            uint16_t* __restrict__ out,
                                            uint32_t rows,
                                            uint32_t dim) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (idx >= total) return;
    out[idx] = f32_to_bf16(in[idx] + bias[idx % dim]);
}

// Pack qkv[N, 3, H, D] FP32 -> Q_h[H, N, D] BF16 (scaled), K_h[H, N, D] BF16, V_h_T[H, D, N] BF16.
__global__ void pack_qkv_heads_bf16_kernel(const float* __restrict__ qkv,
                                           uint16_t* __restrict__ q_h,
                                           uint16_t* __restrict__ k_h,
                                           uint16_t* __restrict__ v_ht,
                                           uint32_t seq_len,
                                           uint32_t num_heads,
                                           uint32_t head_dim,
                                           float scale) {
    const uint64_t hidden = static_cast<uint64_t>(num_heads) * head_dim;
    const uint64_t total = static_cast<uint64_t>(seq_len) * hidden;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const uint32_t n = static_cast<uint32_t>(idx / hidden);
    const uint32_t rem = static_cast<uint32_t>(idx - static_cast<uint64_t>(n) * hidden);
    const uint32_t h = rem / head_dim;
    const uint32_t d = rem - h * head_dim;

    const size_t qkv_base = static_cast<size_t>(n) * (3u * hidden) + rem;
    const size_t qk_dst = (static_cast<size_t>(h) * seq_len + n) * head_dim + d;
    const size_t vt_dst = (static_cast<size_t>(h) * head_dim + d) * seq_len + n;

    q_h[qk_dst] = f32_to_bf16(qkv[qkv_base] * scale);
    k_h[qk_dst] = f32_to_bf16(qkv[qkv_base + hidden]);
    v_ht[vt_dst] = f32_to_bf16(qkv[qkv_base + 2u * hidden]);
}

// 1 block of 256 threads per row: exact FP32 row softmax -> BF16.
__global__ void softmax_rows_f32_to_bf16_kernel(const float* __restrict__ scores,
                                                uint16_t* __restrict__ probs,
                                                uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* srow = scores + static_cast<size_t>(row) * cols;
    uint16_t* prow = probs + static_cast<size_t>(row) * cols;

    float mx = -1e30f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        mx = fmaxf(mx, srow[c]);
    }
    __shared__ float smem[8];
    mx = warp_max(mx);
    if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
    __syncthreads();
    float gmx = (tid < 8u) ? smem[tid] : -1e30f;
    gmx = warp_max(gmx);
    __shared__ float s_mx;
    if (tid == 0u) s_mx = gmx;
    __syncthreads();
    const float row_max = s_mx;

    float sum = 0.0f;
    for (uint32_t c = tid; c < cols; c += 256u) {
        sum += expf(srow[c] - row_max);
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0u) smem[tid >> 5] = sum;
    __syncthreads();
    float gsum = (tid < 8u) ? smem[tid] : 0.0f;
    gsum = warp_sum(gsum);
    __shared__ float s_inv;
    if (tid == 0u) s_inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    __syncthreads();
    const float inv_sum = s_inv;

    for (uint32_t c = tid; c < cols; c += 256u) {
        prow[c] = f32_to_bf16(expf(srow[c] - row_max) * inv_sum);
    }
}

__global__ void scatter_head_out_f32_kernel(const float* __restrict__ head_tile,
                                            float* __restrict__ attn_out,
                                            uint32_t q0,
                                            uint32_t bq,
                                            uint32_t head_idx,
                                            uint32_t num_heads,
                                            uint32_t head_dim) {
    const uint64_t total = static_cast<uint64_t>(bq) * head_dim;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t r = static_cast<uint32_t>(idx / head_dim);
    const uint32_t d = static_cast<uint32_t>(idx - static_cast<uint64_t>(r) * head_dim);
    const size_t hidden = static_cast<size_t>(num_heads) * head_dim;
    attn_out[static_cast<size_t>(q0 + r) * hidden + static_cast<size_t>(head_idx) * head_dim + d] = head_tile[idx];
}

}  // namespace

bool layernorm_f32(const float* in_dev,
                   const float* w_dev,
                   const float* b_dev,
                   float* out_dev,
                   uint32_t rows,
                   uint32_t dim,
                   float eps,
                   void* stream,
                   std::string& err) {
    if (rows == 0u || dim == 0u) return true;
    layernorm_f32_kernel<<<rows, 256u, 0, static_cast<cudaStream_t>(stream)>>>(in_dev, w_dev, b_dev, out_dev, dim, eps);
    return check_launch("vision::layernorm_f32", err);
}

bool add_bias_f32(float* y_dev,
                  const float* bias_dev,
                  uint32_t rows,
                  uint32_t dim,
                  void* stream,
                  std::string& err) {
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (total == 0u) return true;
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    add_bias_f32_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(y_dev, bias_dev, rows, dim);
    return check_launch("vision::add_bias_f32", err);
}

bool residual_add_bias_f32(float* residual_dev,
                           const float* y_dev,
                           const float* bias_dev,
                           uint32_t rows,
                           uint32_t dim,
                           void* stream,
                           std::string& err) {
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (total == 0u) return true;
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    residual_add_bias_f32_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        residual_dev, y_dev, bias_dev, rows, dim);
    return check_launch("vision::residual_add_bias_f32", err);
}

bool add_pos_embed_bilinear(float* hidden_dev,
                            const uint16_t* pos_embed_bf16_dev,
                            uint32_t pos_side,
                            uint32_t grid_t,
                            uint32_t grid_h,
                            uint32_t grid_w,
                            uint32_t merge_size,
                            uint32_t hidden_size,
                            void* stream,
                            std::string& err) {
    const uint32_t n = grid_t * grid_h * grid_w;
    if (n == 0u) return true;
    add_pos_embed_bilinear_kernel<<<n, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        hidden_dev, pos_embed_bf16_dev, pos_side, grid_h, grid_w, merge_size, hidden_size);
    return check_launch("vision::add_pos_embed_bilinear", err);
}

bool apply_rope_2d_qkv(float* qkv_dev,
                       const float* bias_qkv_dev,
                       uint32_t grid_t,
                       uint32_t grid_h,
                       uint32_t grid_w,
                       uint32_t merge_size,
                       uint32_t num_heads,
                       uint32_t head_dim,
                       float rope_theta,
                       void* stream,
                       std::string& err) {
    const uint32_t n = grid_t * grid_h * grid_w;
    if (n == 0u) return true;
    if (head_dim == 0u || head_dim > 128u || (head_dim & 3u) != 0u) {
        err = "vision::apply_rope_2d_qkv invalid head_dim";
        return false;
    }
    apply_rope_2d_qkv_kernel<<<n, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_dev, bias_qkv_dev, grid_h, grid_w, merge_size, num_heads, head_dim, rope_theta);
    return check_launch("vision::apply_rope_2d_qkv", err);
}

bool flash_attn_bidir_f32(const float* qkv_dev,
                          float* attn_out_dev,
                          uint32_t seq_len,
                          uint32_t num_heads,
                          uint32_t head_dim,
                          void* stream,
                          std::string& err) {
    if (seq_len == 0u) return true;
    if (head_dim == 0u || head_dim > 128u) {
        err = "vision::flash_attn_bidir_f32 invalid head_dim";
        return false;
    }
    const dim3 grid((seq_len + 3u) / 4u, num_heads);
    flash_attn_bidir_f32_kernel<<<grid, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_dev, attn_out_dev, seq_len, num_heads, head_dim);
    return check_launch("vision::flash_attn_bidir_f32", err);
}

bool bias_gelu_tanh_f32(float* x_dev,
                        const float* bias_dev,
                        uint32_t rows,
                        uint32_t dim,
                        void* stream,
                        std::string& err) {
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (total == 0u) return true;
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    bias_gelu_tanh_f32_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(x_dev, bias_dev, rows, dim);
    return check_launch("vision::bias_gelu_tanh_f32", err);
}

bool bias_gelu_exact_f32(float* x_dev,
                         const float* bias_dev,
                         uint32_t rows,
                         uint32_t dim,
                         void* stream,
                         std::string& err) {
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (total == 0u) return true;
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    bias_gelu_exact_f32_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(x_dev, bias_dev, rows, dim);
    return check_launch("vision::bias_gelu_exact_f32", err);
}

bool add_bias_f32_to_bf16(const float* in_dev,
                          const float* bias_dev,
                          uint16_t* out_bf16_dev,
                          uint32_t rows,
                          uint32_t dim,
                          void* stream,
                          std::string& err) {
    const uint64_t total = static_cast<uint64_t>(rows) * dim;
    if (total == 0u) return true;
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    add_bias_f32_to_bf16_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        in_dev, bias_dev, out_bf16_dev, rows, dim);
    return check_launch("vision::add_bias_f32_to_bf16", err);
}

bool pack_qkv_heads_bf16(const float* qkv_dev,
                         uint16_t* q_h_bf16_dev,
                         uint16_t* k_h_bf16_dev,
                         uint16_t* v_ht_bf16_dev,
                         uint32_t seq_len,
                         uint32_t num_heads,
                         uint32_t head_dim,
                         void* stream,
                         std::string& err) {
    const uint64_t total = static_cast<uint64_t>(seq_len) * num_heads * head_dim;
    if (total == 0u) return true;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    pack_qkv_heads_bf16_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_dev, q_h_bf16_dev, k_h_bf16_dev, v_ht_bf16_dev, seq_len, num_heads, head_dim, scale);
    return check_launch("vision::pack_qkv_heads_bf16", err);
}

bool softmax_rows_f32_to_bf16(const float* scores_f32_dev,
                              uint16_t* probs_bf16_dev,
                              uint32_t rows,
                              uint32_t cols,
                              void* stream,
                              std::string& err) {
    if (rows == 0u || cols == 0u) return true;
    softmax_rows_f32_to_bf16_kernel<<<rows, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        scores_f32_dev, probs_bf16_dev, cols);
    return check_launch("vision::softmax_rows_f32_to_bf16", err);
}

bool scatter_head_out_f32(const float* head_tile_dev,
                          float* attn_out_dev,
                          uint32_t q0,
                          uint32_t bq,
                          uint32_t head_idx,
                          uint32_t num_heads,
                          uint32_t head_dim,
                          void* stream,
                          std::string& err) {
    const uint64_t total = static_cast<uint64_t>(bq) * head_dim;
    if (total == 0u) return true;
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    scatter_head_out_f32_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        head_tile_dev, attn_out_dev, q0, bq, head_idx, num_heads, head_dim);
    return check_launch("vision::scatter_head_out_f32", err);
}

}  // namespace extensa::models::qwen4_moe::vision_kernels
