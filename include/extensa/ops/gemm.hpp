#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Lightweight cuBLAS Tensor Core wrapper for batched prefill GEMMs (B >= 2).
class BlasContext {
public:
    BlasContext() = default;
    ~BlasContext();

    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    bool init(void* stream, std::string& err);
    bool set_workspace(void* ws_dev, uint64_t bytes, std::string& err);
    void release();
    bool is_sm61() const { return is_sm61_; }

    // Y[B, rows] = X[B, cols] @ (W_fp8[rows, cols] * row_scales[rows])^T
    // Uses `w_bf16_scratch` (at least rows * cols * 2 bytes) and `x_bf16_scratch` (at least B * cols * 2 bytes)
    // to execute on Blackwell BF16 Tensor Cores with FP32 accumulation!
    bool gemm_fp8_batch(const Fp8Matrix& w,
                        const float* x_f32_dev,
                        float* y_f32_dev,
                        uint32_t batch,
                        uint16_t* w_bf16_scratch,
                        uint16_t* x_bf16_scratch,
                        void* stream,
                        std::string& err);

    // Y[B, rows] = X[B, cols] @ (e2m1(W) * fp8(group_scales) * row_scales)^T
    bool gemm_nvfp4_batch(const Nvfp4Matrix& w,
                          const float* x_f32_dev,
                          float* y_f32_dev,
                          uint32_t batch,
                          uint16_t* w_bf16_scratch,
                          uint16_t* x_bf16_scratch,
                          void* stream,
                          std::string& err);

    // Y[B, rows] = X[B, cols] @ (Q6_32(W) * fp8(group_scales) * row_scales)^T
    bool gemm_q6_batch(const Q6Matrix& w,
                       const float* x_f32_dev,
                       float* y_f32_dev,
                       uint32_t batch,
                       uint16_t* w_bf16_scratch,
                       uint16_t* x_bf16_scratch,
                       void* stream,
                       std::string& err);

    // Y[B, rows] = X[B, cols] @ W_bf16[rows, cols]^T
    bool gemm_bf16_batch(const uint16_t* w_bf16_dev,
                         const float* x_f32_dev,
                         float* y_f32_dev,
                         uint32_t batch,
                         uint32_t rows,
                         uint32_t cols,
                         uint16_t* x_bf16_scratch,
                         void* stream,
                         std::string& err);

    // Dequant-once / pre-converted BF16 Tensor Core helpers (eliminates 11x redundant per-tile weight unpacks in prefill!):
    bool dequant_q6_to_bf16(const Q6Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err);
    bool dequant_fp8_to_bf16(const Fp8Matrix& w, uint16_t* dst_bf16, void* stream, std::string& err);
    bool convert_f32_to_bf16(const float* src_f32, uint16_t* dst_bf16, uint32_t numel, void* stream, std::string& err);
    bool gemm_bf16_raw(const uint16_t* w_bf16_dev,
                       const uint16_t* x_bf16_dev,
                       float* y_f32_dev,
                       uint32_t batch,
                       uint32_t rows,
                       uint32_t cols,
                       void* stream,
                       std::string& err);

    // sm_61 FP32 prefill hoist: dequant ONCE per layer into a big borrowed buffer, then per-tile
    // raw FP32 Sgemm — skips the per-tile BF16 re-staging of weights+activations entirely
    // (Pascal has no BF16 tensor cores; cublasSgemm on FP32 is the fast path).
    bool dequant_q6_to_f32(const Q6Matrix& w, float* dst_f32, void* stream, std::string& err);
    bool dequant_fp8_to_f32(const Fp8Matrix& w, float* dst_f32, void* stream, std::string& err);
    bool convert_bf16_to_f32(const uint16_t* src_bf16, float* dst_f32, uint32_t numel, void* stream, std::string& err);
    bool gemm_f32_raw(const float* w_f32_dev,
                      const float* x_f32_dev,
                      float* y_f32_dev,
                      uint32_t batch,
                      uint32_t rows,
                      uint32_t cols,
                      void* stream,
                      std::string& err);

private:
    bool ensure_sm61_ws(void*& ws_ptr, uint64_t& ws_cap, std::string& err);
    void* handle_{nullptr};
    bool is_sm61_{false};
    void* ws_dev_{nullptr};
    uint64_t ws_bytes_{0};
    void* fallback_ws_dev_{nullptr};
    uint64_t fallback_ws_bytes_{0};
};

}  // namespace extensa::ops
