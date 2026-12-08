#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/gemm.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace extensa::ops {
namespace {

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t pair) {
    return __half22float2(__half2(fp8x2_e4m3_to_halfraw2(pair)));
}

__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
    return __half22float2(__half2(fp4x2_e2m1_to_halfraw2(byte)));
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
    const float sc = row_scales[row] * __half2float(fp8_e4m3_to_halfraw(src_gscales[idx]));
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

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Fast vectorized Block-32 MXFP8 (FP8-E4M3 + UE8M0 scale per 32 K elems) -> BF16 dequantizer for cuBLAS prefill.
// Each thread converts 16 contiguous FP8 weights (half of one 32-element block) -> 16 BF16 weights (2 x uint4).
// Requires cols % 32 == 0 so (idx >> 1) is the exact 32-element block index across all rows with zero divisions!
__global__ void dequant_mxfp8_to_bf16_kernel(const uint8_t* __restrict__ src,
                                             const uint8_t* __restrict__ scales,
                                             uint16_t* __restrict__ dst,
                                             size_t total_vecs) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vecs) return;

    const float sc = ue8m0_to_f32(scales[idx >> 1]);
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

    const float sc = row_scales[row] * __half2float(fp8_e4m3_to_halfraw(bp->gs[chk >> 1]));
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

}  // namespace

BlasContext::~BlasContext() { release(); }

bool BlasContext::init(void* stream, std::string& err) {
    release();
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
    // a borrowed 32 MiB tail-slot workspace via set_workspace() only during GPU prefill!
    (void) cublasSetWorkspace(h, nullptr, 0);
    handle_ = static_cast<void*>(h);
    return true;
}

bool BlasContext::set_workspace(void* ws_dev, uint64_t bytes, std::string& err) {
    if (!handle_) return true;
    cublasStatus_t st = cublasSetWorkspace(static_cast<cublasHandle_t>(handle_), ws_dev, static_cast<size_t>(bytes));
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "cublasSetWorkspace failed: status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

void BlasContext::release() {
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

bool BlasContext::gemm_mxfp8_batch(const MxFp8Matrix& w,
                                   const float* x_f32_dev,
                                   float* y_f32_dev,
                                   uint32_t batch,
                                   uint16_t* w_bf16_scratch,
                                   uint16_t* x_bf16_scratch,
                                   void* stream,
                                   std::string& err) {
    if (w.bf16_ref != nullptr) {
        return gemm_bf16_batch(w.bf16_ref, x_f32_dev, y_f32_dev, batch, w.rows, w.cols, x_bf16_scratch, stream, err);
    }
    if (!dequant_mxfp8_to_bf16(w, w_bf16_scratch, stream, err)) return false;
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

bool BlasContext::dequant_mxfp8_to_bf16(const MxFp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (w.bf16_ref != nullptr) {
        const cudaError_t ce = cudaMemcpyAsync(dst_bf16, w.bf16_ref, w.data_bytes() * 2ull, cudaMemcpyDeviceToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("dequant_mxfp8_to_bf16(bf16_ref): ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
    if ((w.cols & 31u) != 0) {
        err = "dequant_mxfp8_to_bf16 requires cols % 32 == 0";
        return false;
    }
    const size_t total_vecs = static_cast<size_t>(w.rows) * (w.cols >> 4);
    if (total_vecs == 0) return true;
    dequant_mxfp8_to_bf16_kernel<<<static_cast<uint32_t>((total_vecs + 255u) / 256u), 256u, 0, cs>>>(
        w.data, w.scales, dst_bf16, total_vecs);
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dequant_mxfp8_to_bf16_kernel: ") + cudaGetErrorString(ce);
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

}  // namespace extensa::ops
