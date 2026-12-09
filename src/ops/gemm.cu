#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace extensa::ops {
namespace {

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // GP104: branchless exact decode (see fp_unpack.cuh; NaN codes never occur in quantized data).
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
    return __half22float2(__half2(fp8x2_e4m3_to_halfraw2(pair)));
#endif
}

__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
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
    return __half22float2(__half2(fp4x2_e2m1_to_halfraw2(byte)));
#endif
}

// Fast vectorized NVFP4 (group=16 FP8 scales + per-row scale) -> BF16 dequantizer for cuBLAS prefill.
__global__ void dequant_nvfp4_to_bf16_kernel(const uint8_t* __restrict__ src_data,
                                             const uint8_t* __restrict__ src_gscales,
                                             const float* __restrict__ row_scales,
                                             uint16_t* __restrict__ dst,
                                             uint32_t rows,
                                             uint32_t cols) {
    const uint32_t ngroups = cols >> 4;
    const size_t total_g = static_cast<size_t>(rows) * ngroups;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_g) return;

    const uint32_t row = static_cast<uint32_t>(idx / ngroups);
    const float sc = row_scales[row] * ue4m3_to_f32_fast(src_gscales[idx] & 0x7Fu);
    const uint2 wb = reinterpret_cast<const uint2*>(src_data)[idx];

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

    auto pack4 = [&](uint32_t word, uint32_t* o32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = fp4x2_to_f32x2(static_cast<uint8_t>((word >> (j * 8)) & 0xFFu));
            const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            o32[j] = *reinterpret_cast<const uint32_t*>(&b);
        }
    };
    pack4(wb.x, o32_0);
    pack4(wb.y, o32_1);

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

// Fast vectorized FP8-E4M3 (with per-row scale) -> BF16 dequantizer for cuBLAS Tensor Core GEMM.
// Each thread converts 16 FP8 weights -> 16 BF16 weights (32 bytes = 2 x uint4) per iteration.
__global__ void dequant_fp8_to_bf16_kernel(const uint8_t* __restrict__ src,
                                           const float* __restrict__ row_scales,
                                           uint16_t* __restrict__ dst,
                                           uint32_t rows,
                                           uint32_t cols) {
    const uint32_t nvec = cols >> 4;  // cols / 16
    const size_t total_vecs = static_cast<size_t>(rows) * nvec;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const uint32_t row = static_cast<uint32_t>(idx / nvec);
    const float sc = row_scales[row];
    const uint4 wb = reinterpret_cast<const uint4*>(src)[idx];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_0[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_0[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j + 2] >> 16));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        o32_1[j * 2] = *reinterpret_cast<const uint32_t*>(&b01);
        o32_1[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b23);
    }

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

struct Q6Block1024Pod {
    uint2 lo[64];
    uint2 hi_pair[32];
    uint8_t gs[32];
};

// Fast vectorized Q6Block1024 (group=32 FP8 scales + per-row scale) -> BF16 dequantizer for cuBLAS prefill.
__global__ void dequant_q6_to_bf16_kernel(const uint8_t* __restrict__ src_blocks,
                                          const float* __restrict__ row_scales,
                                          uint16_t* __restrict__ dst,
                                          uint32_t rows,
                                          uint32_t cols) {
    const uint32_t n16 = cols >> 4;
    const uint32_t nblk = cols >> 10;
    const size_t total_16 = static_cast<size_t>(rows) * n16;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_16) return;

    const uint32_t row = static_cast<uint32_t>(idx / n16);
    const uint32_t c16 = static_cast<uint32_t>(idx - static_cast<size_t>(row) * n16);
    const uint32_t blk = c16 >> 6;
    const uint32_t chk = c16 & 63u;
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 800ull);

    const float sc = row_scales[row] * ue4m3_to_f32_fast(bp->gs[chk >> 1] & 0x7Fu);
    const uint2 lo = bp->lo[chk];
    const uint32_t p = chk >> 3;
    const uint32_t half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 hp = bp->hi_pair[p * 4u + c];
    const uint32_t hi = half ? hp.y : hp.x;

    uint4 out0, out1;
    uint32_t* o32_0 = reinterpret_cast<uint32_t*>(&out0);
    uint32_t* o32_1 = reinterpret_cast<uint32_t*>(&out1);

    auto pack8 = [&](uint32_t lo_w, uint32_t hi_shift, uint32_t* o32) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e_lo = (lo_w >> (j * 4)) & 0xFu;
            const uint32_t o_lo = (lo_w >> (16 + j * 4)) & 0xFu;
            const uint32_t e_hi = (hi >> (hi_shift + j * 2)) & 3u;
            const uint32_t o_hi = (hi >> (16 + hi_shift + j * 2)) & 3u;
            const int q0 = static_cast<int>(e_lo | (e_hi << 4)) - 32;
            const int q1 = static_cast<int>(o_lo | (o_hi << 4)) - 32;
            const __nv_bfloat162 b = __floats2bfloat162_rn(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc);
            o32[j] = *reinterpret_cast<const uint32_t*>(&b);
        }
    };
    pack8(lo.x, 0u, o32_0);
    pack8(lo.y, 8u, o32_1);

    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[idx * 2u] = out0;
    dst4[idx * 2u + 1u] = out1;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, uint32_t n) {
    const uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (i >= n) return;
    if (i + 3u < n) {
        const float4 f = *reinterpret_cast<const float4*>(src + i);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x, f.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f.z, f.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst + i) = u;
    } else {
        for (uint32_t k = i; k < n; ++k) {
            const __nv_bfloat16 b = __float2bfloat16(src[k]);
            dst[k] = *reinterpret_cast<const uint16_t*>(&b);
        }
    }
}

// sm_61 direct-to-FP32 tile unpackers for native 8.9 TFLOPS FP32 cublasSgemm prefill!
__global__ void bf16_to_f32_vec_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t numel) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ull;
    if (i >= numel) return;
    if (i + 3ull < numel) {
        const uint2 u = *reinterpret_cast<const uint2*>(src + i);
        float4 f;
        f.x = __uint_as_float((u.x & 0xFFFFu) << 16);
        f.y = __uint_as_float(u.x & 0xFFFF0000u);
        f.z = __uint_as_float((u.y & 0xFFFFu) << 16);
        f.w = __uint_as_float(u.y & 0xFFFF0000u);
        *reinterpret_cast<float4*>(dst + i) = f;
    } else {
        for (size_t k = i; k < numel; ++k) {
            dst[k] = __uint_as_float(static_cast<uint32_t>(src[k]) << 16);
        }
    }
}

__global__ void dequant_fp8_rows_to_f32_kernel(const uint8_t* __restrict__ src,
                                               const float* __restrict__ row_scales,
                                               float* __restrict__ dst,
                                               uint32_t r0,
                                               uint32_t r_cur,
                                               uint32_t cols) {
    const uint32_t nvec = cols >> 4;
    const size_t total_vecs = static_cast<size_t>(r_cur) * nvec;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const uint32_t loc_row = static_cast<uint32_t>(idx / nvec);
    const uint32_t col_vec = static_cast<uint32_t>(idx - static_cast<size_t>(loc_row) * nvec);
    const uint32_t row = r0 + loc_row;
    const float sc = row_scales[row];
    const uint4 wb = reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * cols)[col_vec];
    const uint32_t words[4] = {wb.x, wb.y, wb.z, wb.w};
    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f01 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] & 0xFFFFu));
        const float2 f23 = fp8x2_to_f32x2(static_cast<uint16_t>(words[j] >> 16));
        dst4[j] = make_float4(f01.x * sc, f01.y * sc, f23.x * sc, f23.y * sc);
    }
}

__global__ void dequant_nvfp4_rows_to_f32_kernel(const uint8_t* __restrict__ src_data,
                                                 const uint8_t* __restrict__ src_gscales,
                                                 const float* __restrict__ row_scales,
                                                 float* __restrict__ dst,
                                                 uint32_t r0,
                                                 uint32_t r_cur,
                                                 uint32_t cols) {
    const uint32_t ngroups = cols >> 4;
    const size_t total_g = static_cast<size_t>(r_cur) * ngroups;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_g) return;

    const uint32_t loc_row = static_cast<uint32_t>(idx / ngroups);
    const uint32_t g = static_cast<uint32_t>(idx - static_cast<size_t>(loc_row) * ngroups);
    const uint32_t row = r0 + loc_row;
    const size_t g_idx = static_cast<size_t>(row) * ngroups + g;
    const float sc = row_scales[row] * ue4m3_to_f32_fast(src_gscales[g_idx] & 0x7Fu);
    const uint2 wb = reinterpret_cast<const uint2*>(src_data)[g_idx];
    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
    const float2 p0 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.x & 0xFFu));
    const float2 p1 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.x >> 8) & 0xFFu));
    const float2 p2 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.x >> 16) & 0xFFu));
    const float2 p3 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.x >> 24));
    const float2 p4 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.y & 0xFFu));
    const float2 p5 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.y >> 8) & 0xFFu));
    const float2 p6 = fp4x2_to_f32x2(static_cast<uint8_t>((wb.y >> 16) & 0xFFu));
    const float2 p7 = fp4x2_to_f32x2(static_cast<uint8_t>(wb.y >> 24));
    dst4[0] = make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc);
    dst4[1] = make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc);
    dst4[2] = make_float4(p4.x * sc, p4.y * sc, p5.x * sc, p5.y * sc);
    dst4[3] = make_float4(p6.x * sc, p6.y * sc, p7.x * sc, p7.y * sc);
}

__global__ void dequant_q6_rows_to_f32_kernel(const uint8_t* __restrict__ src_blocks,
                                              const float* __restrict__ row_scales,
                                              float* __restrict__ dst,
                                              uint32_t r0,
                                              uint32_t r_cur,
                                              uint32_t cols) {
    const uint32_t n16 = cols >> 4;
    const uint32_t nblk = cols >> 10;
    const size_t total_16 = static_cast<size_t>(r_cur) * n16;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_16) return;

    const uint32_t loc_row = static_cast<uint32_t>(idx / n16);
    const uint32_t c16 = static_cast<uint32_t>(idx - static_cast<size_t>(loc_row) * n16);
    const uint32_t row = r0 + loc_row;
    const uint32_t blk = c16 >> 6;
    const uint32_t chk = c16 & 63u;
    const auto* bp = reinterpret_cast<const Q6Block1024Pod*>(
        src_blocks + (static_cast<size_t>(row) * nblk + blk) * 800ull);

    const float sc = row_scales[row] * ue4m3_to_f32_fast(bp->gs[chk >> 1] & 0x7Fu);
    const uint2 lo = bp->lo[chk];
    const uint32_t p = chk >> 3;
    const uint32_t half = (chk >> 2) & 1u;
    const uint32_t c = chk & 3u;
    const uint2 hp = bp->hi_pair[p * 4u + c];
    const uint32_t hi = half ? hp.y : hp.x;

    float4* dst4 = reinterpret_cast<float4*>(dst) + idx * 4ull;
    auto unpack8 = [&](uint32_t lo_w, uint32_t hi_shift, float4* out4) {
        float vals[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e_lo = (lo_w >> (j * 4)) & 0xFu;
            const uint32_t o_lo = (lo_w >> (16 + j * 4)) & 0xFu;
            const uint32_t e_hi = (hi >> (hi_shift + j * 2)) & 3u;
            const uint32_t o_hi = (hi >> (16 + hi_shift + j * 2)) & 3u;
            vals[j * 2 + 0] = static_cast<float>(static_cast<int>(e_lo | (e_hi << 4)) - 32) * sc;
            vals[j * 2 + 1] = static_cast<float>(static_cast<int>(o_lo | (o_hi << 4)) - 32) * sc;
        }
        out4[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
        out4[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
    };
    unpack8(lo.x, 0u, dst4);
    unpack8(lo.y, 8u, dst4 + 2);
}

}  // namespace

BlasContext::~BlasContext() { release(); }

bool BlasContext::init(void* stream, std::string& err) {
    release();
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        is_sm61_ = (prop.major < 7);
    }
    // sm_61: eagerly allocate the dp4a x-quantization slab BEFORE any CUDA graph capture
    // (draft graphs would otherwise hit cudaMalloc-inside-capture failures).
    if (is_sm61_ && !ensure_sm61_q8_scratch(err)) return false;
    cublasHandle_t h = nullptr;
    cublasStatus_t st = cublasCreate(&h);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasCreate failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    st = cublasSetStream(h, static_cast<cudaStream_t>(stream));
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        err = "cublasSetStream failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    // Stage 4 R7: Disable cuBLAS's persistent 32 MiB default workspace; forward_prefill_gpu binds
    // a borrowed 32-36 MiB tail-slot workspace via set_workspace() only during GPU prefill!
    (void) cublasSetWorkspace(h, nullptr, 0);
    handle_ = static_cast<void*>(h);
    return true;
}

bool BlasContext::set_workspace(void* ws_dev, uint64_t bytes, std::string& err) {
    ws_dev_ = ws_dev;
    ws_bytes_ = bytes;
    if (!handle_) return true;
    if (is_sm61_) {
        // FP32 cublasSgemm needs 0 bytes of cuBLAS workspace; reserve ws_dev_ for FP32 weight/activation tiles!
        return true;
    }
    cublasStatus_t st = cublasSetWorkspace(static_cast<cublasHandle_t>(handle_), ws_dev, static_cast<size_t>(bytes));
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasSetWorkspace failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::ensure_sm61_ws(void*& ws_ptr, uint64_t& ws_cap, std::string& err) {
    if (ws_dev_ != nullptr && ws_bytes_ >= (1ull << 20)) {
        ws_ptr = ws_dev_;
        ws_cap = ws_bytes_;
        return true;
    }
    if (fallback_ws_dev_ == nullptr) {
        constexpr uint64_t kFallbackBytes = 16ull << 20;
        const cudaError_t ce = cudaMalloc(&fallback_ws_dev_, static_cast<size_t>(kFallbackBytes));
        if (ce != cudaSuccess) {
            err = std::string("BlasContext sm61 fallback workspace alloc: ") + cudaGetErrorString(ce);
            return false;
        }
        fallback_ws_bytes_ = kFallbackBytes;
    }
    ws_ptr = fallback_ws_dev_;
    ws_cap = fallback_ws_bytes_;
    return true;
}

void BlasContext::release() {
    if (fallback_ws_dev_) {
        cudaFree(fallback_ws_dev_);
        fallback_ws_dev_ = nullptr;
        fallback_ws_bytes_ = 0;
    }
    ws_dev_ = nullptr;
    ws_bytes_ = 0;
    is_sm61_ = false;
    if (handle_) {
        cublasDestroy(static_cast<cublasHandle_t>(handle_));
        handle_ = nullptr;
    }
}

bool BlasContext::gemm_bf16_batch(const uint16_t* w_bf16_dev,
                                  const float* x_f32_dev,
                                  float* y_f32_dev,
                                  uint32_t batch,
                                  uint32_t rows,
                                  uint32_t cols,
                                  uint16_t* x_bf16_scratch,
                                  void* stream,
                                  std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
            const size_t numel = static_cast<size_t>(r_cur) * cols;
            bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                w_bf16_dev + static_cast<size_t>(r0) * cols, w_f32, numel);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f32_vec_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(cols),
                &alpha,
                w_f32, static_cast<int>(cols),
                x_f32_dev, static_cast<int>(cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(bf16_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const uint32_t x_numel = batch * cols;
    f32_to_bf16_kernel<<<(x_numel + 1023u) / 1024u, 256u, 0, cs>>>(x_f32_dev, x_bf16_scratch, x_numel);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("f32_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }

    // Row-major: Y[B, rows] = X[B, cols] @ W[rows, cols]^T
    // Equivalent Col-major: Y^T[rows, B] = W^T^T(=W_cm^T)[rows, cols] @ X^T[cols, B]
    // Specifically: A = W (stored row-major [rows, cols] -> col-major [cols, rows]), opA = T -> [rows, cols]
    //               B = X (stored row-major [B, cols]    -> col-major [cols, B]),    opB = N -> [cols, B]
    //               C = Y (stored row-major [B, rows]    -> col-major [rows, B]),    m = rows, n = B, k = cols!
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        x_bf16_scratch, CUDA_R_16BF, static_cast<int>(cols),
        &beta,
        y_f32_dev, CUDA_R_32F, static_cast<int>(rows),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasGemmEx(bf16) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::gemm_fp8_batch(const Fp8Matrix& w,
                                 const float* x_f32_dev,
                                 float* y_f32_dev,
                                 uint32_t batch,
                                 uint16_t* w_bf16_scratch,
                                 uint16_t* x_bf16_scratch,
                                 void* stream,
                                 std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemm_fp8_batch requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_vecs = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_fp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
                w.data, w.row_scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_fp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(fp8_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    dequant_fp8_to_bf16_kernel<<<static_cast<uint32_t>((total_vecs + 255u) / 256u), 256u, 0, cs>>>(
        w.data, w.row_scales, w_bf16_scratch, w.rows, w.cols);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_fp8_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::gemm_nvfp4_batch(const Nvfp4Matrix& w,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   uint16_t* w_bf16_scratch,
                                   uint16_t* x_bf16_scratch,
                                   void* stream,
                                   std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "gemm_nvfp4_batch requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_g = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_nvfp4_rows_to_f32_kernel<<<static_cast<uint32_t>((total_g + 255ull) / 256ull), 256u, 0, cs>>>(
                w.data, w.group_scales, w.row_scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_nvfp4_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(nvfp4_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const size_t total_g = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_g + 255u) / 256u);
    dequant_nvfp4_to_bf16_kernel<<<grid, 256u, 0, cs>>>(
        w.data, w.group_scales, w.row_scales, w_bf16_scratch, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_nvfp4_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::gemm_q6_batch(const Q6Matrix& w,
                                const float* x_f32_dev,
                                float* y_f32_dev,
                                uint32_t batch,
                                uint16_t* w_bf16_scratch,
                                uint16_t* x_bf16_scratch,
                                void* stream,
                                std::string& err) {
    if ((w.cols & 1023u) != 0) {
        err = "gemm_q6_batch requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (is_sm61_) {
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        auto* w_f32 = static_cast<float*>(ws_ptr);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(ws_cap / (static_cast<uint64_t>(w.cols) * sizeof(float))));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t r0 = 0; r0 < w.rows; r0 += r_tile) {
            const uint32_t r_cur = std::min<uint32_t>(r_tile, w.rows - r0);
            const size_t total_16 = static_cast<size_t>(r_cur) * (w.cols >> 4);
            dequant_q6_rows_to_f32_kernel<<<static_cast<uint32_t>((total_16 + 255ull) / 256ull), 256u, 0, cs>>>(
                w.blocks, w.row_scales, w_f32, r0, r_cur, w.cols);
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("dequant_q6_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
                return false;
            }
            const cublasStatus_t st = cublasSgemm(
                static_cast<cublasHandle_t>(handle_),
                CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(r_cur), static_cast<int>(batch), static_cast<int>(w.cols),
                &alpha,
                w_f32, static_cast<int>(w.cols),
                x_f32_dev, static_cast<int>(w.cols),
                &beta,
                y_f32_dev + r0, static_cast<int>(w.rows));
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "cublasSgemm(q6_batch) failed: status " + std::to_string(static_cast<int>(st));
                return false;
            }
        }
        return true;
    }
    const size_t total_16 = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_16 + 255u) / 256u);
    dequant_q6_to_bf16_kernel<<<grid, 256u, 0, cs>>>(
        w.blocks, w.row_scales, w_bf16_scratch, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return gemm_bf16_batch(w_bf16_scratch, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
}

bool BlasContext::dequant_q6_to_bf16(const Q6Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err) {
    if ((w.cols & 1023u) != 0) {
        err = "dequant_q6_to_bf16 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t total_16 = static_cast<size_t>(w.rows) * (w.cols >> 4);
    const uint32_t grid = static_cast<uint32_t>((total_16 + 255u) / 256u);
    dequant_q6_to_bf16_kernel<<<grid, 256u, 0, cs>>>(w.blocks, w.row_scales, dst_bf16, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_fp8_to_bf16(const Fp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "dequant_fp8_to_bf16 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    dequant_fp8_to_bf16_kernel<<<static_cast<uint32_t>((total_vecs + 255u) / 256u), 256u, 0, cs>>>(
        w.data, w.row_scales, dst_bf16, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_fp8_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::convert_f32_to_bf16(const float* src_f32, uint16_t* dst_bf16, uint32_t numel, void* stream, std::string& err) {
    if (numel == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    f32_to_bf16_kernel<<<(numel + 1023u) / 1024u, 256u, 0, cs>>>(src_f32, dst_bf16, numel);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("f32_to_bf16_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_bf16_raw(const uint16_t* w_bf16_dev,
                                const uint16_t* x_bf16_dev,
                                float* y_f32_dev,
                                uint32_t batch,
                                uint32_t rows,
                                uint32_t cols,
                                void* stream,
                                std::string& err) {
    if (is_sm61_) {
        auto cs = static_cast<cudaStream_t>(stream);
        void* ws_ptr = nullptr;
        uint64_t ws_cap = 0;
        if (!ensure_sm61_ws(ws_ptr, ws_cap, err)) return false;
        const uint64_t row_bytes_f32 = static_cast<uint64_t>(cols) * sizeof(float);
        const uint64_t x_need = ((static_cast<uint64_t>(batch) * row_bytes_f32) + 255ull) & ~255ull;
        const uint64_t x_cap = std::min<uint64_t>(x_need, std::max<uint64_t>(row_bytes_f32, ws_cap / 4ull));
        const uint32_t b_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(x_cap / row_bytes_f32));
        const uint64_t x_used = ((static_cast<uint64_t>(b_tile) * row_bytes_f32) + 255ull) & ~255ull;
        const uint64_t w_cap = (ws_cap > x_used) ? (ws_cap - x_used) : 0ull;
        if (w_cap < row_bytes_f32) {
            err = "BlasContext sm61 workspace too small for gemm_bf16_raw";
            return false;
        }
        auto* x_f32 = static_cast<float*>(ws_ptr);
        auto* w_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + x_used);
        const uint32_t r_tile = std::max<uint32_t>(1u, static_cast<uint32_t>(w_cap / row_bytes_f32));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        for (uint32_t b0 = 0; b0 < batch; b0 += b_tile) {
            const uint32_t b_cur = std::min<uint32_t>(b_tile, batch - b0);
            const size_t x_numel = static_cast<size_t>(b_cur) * cols;
            bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((x_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                x_bf16_dev + static_cast<size_t>(b0) * cols, x_f32, x_numel);
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                err = std::string("bf16_to_f32_vec_kernel(x): ") + cudaGetErrorString(ce);
                return false;
            }
            for (uint32_t r0 = 0; r0 < rows; r0 += r_tile) {
                const uint32_t r_cur = std::min<uint32_t>(r_tile, rows - r0);
                const size_t w_numel = static_cast<size_t>(r_cur) * cols;
                bf16_to_f32_vec_kernel<<<static_cast<uint32_t>((w_numel + 1023ull) / 1024ull), 256u, 0, cs>>>(
                    w_bf16_dev + static_cast<size_t>(r0) * cols, w_f32, w_numel);
                ce = cudaGetLastError();
                if (ce != cudaSuccess) {
                    err = std::string("bf16_to_f32_vec_kernel(w): ") + cudaGetErrorString(ce);
                    return false;
                }
                const cublasStatus_t st = cublasSgemm(
                    static_cast<cublasHandle_t>(handle_),
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(r_cur), static_cast<int>(b_cur), static_cast<int>(cols),
                    &alpha,
                    w_f32, static_cast<int>(cols),
                    x_f32, static_cast<int>(cols),
                    &beta,
                    y_f32_dev + static_cast<size_t>(b0) * rows + r0, static_cast<int>(rows));
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = "cublasSgemm(bf16_raw) failed: status " + std::to_string(static_cast<int>(st));
                    return false;
                }
            }
        }
        return true;
    }
    (void) stream;  // handle_ is bound to stream_ in init()
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        x_bf16_dev, CUDA_R_16BF, static_cast<int>(cols),
        &beta,
        y_f32_dev, CUDA_R_32F, static_cast<int>(rows),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasGemmEx(bf16_raw) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::dequant_q6_to_f32(const Q6Matrix& w, float* dst_f32, void* stream, std::string& err) {
    if ((w.cols & 1023u) != 0) {
        err = "dequant_q6_to_f32 requires cols % 1024 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n16 = w.cols >> 4;
    const size_t total_16 = static_cast<size_t>(w.rows) * n16;
    dequant_q6_rows_to_f32_kernel<<<static_cast<uint32_t>((total_16 + 255ull) / 256ull), 256u, 0, cs>>>(
        w.blocks, w.row_scales, dst_f32, 0u, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_q6_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::dequant_fp8_to_f32(const Fp8Matrix& w, float* dst_f32, void* stream, std::string& err) {
    if ((w.cols & 15u) != 0) {
        err = "dequant_fp8_to_f32 requires cols % 16 == 0";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    dequant_fp8_rows_to_f32_kernel<<<static_cast<uint32_t>((total_vecs + 255ull) / 256ull), 256u, 0, cs>>>(
        w.data, w.row_scales, dst_f32, 0u, w.rows, w.cols);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_fp8_rows_to_f32_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::convert_bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, uint32_t numel, void* stream, std::string& err) {
    if (numel == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    bf16_to_f32_vec_kernel<<<(numel + 1023u) / 1024u, 256u, 0, cs>>>(src_bf16, dst_f32, numel);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("bf16_to_f32_vec_kernel: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool BlasContext::gemm_f32_raw(const float* w_f32_dev,
                               const float* x_f32_dev,
                               float* y_f32_dev,
                               uint32_t batch,
                               uint32_t rows,
                               uint32_t cols,
                               void* stream,
                               std::string& err) {
    (void) stream;  // handle_ is bound to the engine stream in init()
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasSgemm(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(rows), static_cast<int>(batch), static_cast<int>(cols),
        &alpha,
        w_f32_dev, static_cast<int>(cols),
        x_f32_dev, static_cast<int>(cols),
        &beta,
        y_f32_dev, static_cast<int>(rows));
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasSgemm(f32_raw) failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

}  // namespace extensa::ops
