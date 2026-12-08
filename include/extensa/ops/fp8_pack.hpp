#pragma once

#include <cstdint>
#include <string>

namespace extensa::ops {

// Per-row FP8-E4M3 tensor quantized on load from BF16.
// Original value ≈ float(data[r, c]) * row_scales[r].
struct Fp8Matrix {
    uint8_t* data{nullptr};      // [rows, cols] FP8 E4M3 on device
    float* row_scales{nullptr};  // [rows] F32 scale on device (max_abs / 448.0f)
    uint32_t rows{0};
    uint32_t cols{0};
    uint16_t* bf16_ref{nullptr}; // optional unquantized BF16 reference (EXTENSA_DENSE_BF16=1 for KLD measurement)

    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * cols; }
    uint64_t scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
};

// Quantize a [rows, cols] BF16 matrix on device into FP8-E4M3 with per-row scales.
bool quantize_bf16_to_fp8_rowwise(const void* src_bf16_dev,
                                  uint8_t* dst_fp8_dev,
                                  float* dst_scales_dev,
                                  uint32_t rows,
                                  uint32_t cols,
                                  std::string& err);

// Block-32 OCP MXFP8-E4M3 tensor quantized on load from BF16.
// Original value ≈ float(data[r, c]) * 2^(int(scales[r, c / 32]) - 127).
// Memory: 33/32 = 1.03125 bytes/weight (FP8-E4M3 data + 1-byte UE8M0 scale per 32 K elements).
struct MxFp8Matrix {
    uint8_t* data{nullptr};      // [rows, cols] FP8 E4M3 on device (row-major)
    uint8_t* scales{nullptr};    // [rows, cols / 32] UE8M0 power-of-two scales on device (row-major)
    uint32_t rows{0};
    uint32_t cols{0};
    uint16_t* bf16_ref{nullptr}; // optional unquantized BF16 reference (EXTENSA_DENSE_BF16=1 for KLD measurement)

    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * cols; }
    uint64_t scale_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 5); }
};

// Quantize a [rows, cols] BF16 matrix on device into Block-32 OCP MXFP8 (FP8-E4M3 + UE8M0 scales).
// Requires cols % 32 == 0.
bool quantize_bf16_to_mxfp8_block32(const void* src_bf16_dev,
                                    uint8_t* dst_fp8_dev,
                                    uint8_t* dst_scales_dev,
                                    uint32_t rows,
                                    uint32_t cols,
                                    std::string& err);

// NVFP4 (E2M1, group=16 FP8-E4M3 scales, per-row F32 scale) quantized on load with Four-over-Six scale search.
// Value ≈ e2m1(data) * fp8(group_scales[r, c/16]) * row_scales[r].
// Memory: 0.5625 bytes/weight (4.5 bits/weight) — 1.78x smaller & faster than FP8!
struct Nvfp4Matrix {
    uint8_t* data{nullptr};         // [rows, cols / 2] packed E2M1 (low nibble even, high nibble odd)
    uint8_t* group_scales{nullptr}; // [rows, cols / 16] FP8-E4M3
    float* row_scales{nullptr};     // [rows] F32 (row_amax / (6.0f * 240.0f))
    uint32_t rows{0};
    uint32_t cols{0};

    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 1); }
    uint64_t group_scale_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 4); }
    uint64_t row_scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
};

// Quantize a [rows, cols] BF16 matrix on device into NVFP4 using Four-over-Six per-group MSE search.
// Requires cols % 16 == 0.
bool quantize_bf16_to_nvfp4_46(const void* src_bf16_dev,
                               uint8_t* dst_data_dev,
                               uint8_t* dst_group_scales_dev,
                               float* dst_row_scales_dev,
                               uint32_t rows,
                               uint32_t cols,
                               std::string& err);

// 2-bit Lloyd-Max screening index for large vocab lm_head [rows, cols] (e.g. 248320 x 2048 = 121.25 MiB).
// Packed stride-4 bit-interleaved for single-instruction __dp4a unpacking:
//   q ∈ {0,1,2,3} represents {-3, -1, +1, +3} * row_scales[r], so w ≈ (2*q - 3) * row_scales[r].
struct Screen2BitMatrix {
    uint32_t* data{nullptr};     // [rows, cols / 16] stride-4 packed 2-bit codes
    float* row_scales{nullptr};  // [rows] F32 (0.5f * rms * fp8_row_scale)
    uint32_t rows{0};
    uint32_t cols{0};

    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 2); }
    uint64_t scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
};

// Pack an existing FP8-E4M3 matrix on device into a 2-bit Lloyd-Max screening matrix.
// Requires cols % 16 == 0.
bool pack_fp8_to_screen2bit(const Fp8Matrix& src,
                            uint32_t* dst_data_dev,
                            float* dst_row_scales_dev,
                            std::string& err);

// Q6_32 (6-bit uniform signed [-31..+31], group=32 FP8-E4M3 scales, per-row F32 scale):
// Sector-aligned Q6Block1024 layout: 800 bytes = EXACTLY 25 x 32-byte GDDR7 sectors (0% sector amplification!).
// Each 800-byte block (1024 weights) stores:
//   [0..511]   64 x uint2  lo      (16 exact 32-B sectors: half2-interleaved low-4-bits)
//   [512..767] 32 x uint2  hi_pair (8 exact 32-B sectors: paired K=64 even/odd high-2-bits)
//   [768..799] 32 x uint8  gs      (1 exact 32-B sector: 32 FP8-E4M3 group scales in [0, 256])
struct Q6Matrix {
    uint8_t* blocks{nullptr};    // [rows, (cols / 1024) * 800] sector-aligned Q6Block1024
    float* row_scales{nullptr};  // [rows] F32 (row_amax / (31.0f * 256.0f))
    uint32_t rows{0};
    uint32_t cols{0};
    uint16_t* bf16_ref{nullptr}; // optional unquantized BF16 reference (EXTENSA_DENSE_BF16=1 for KLD measurement)

    uint64_t row_bytes() const { return static_cast<uint64_t>(cols >> 10) * 800ull; }
    uint64_t data_bytes() const { return static_cast<uint64_t>(rows) * row_bytes(); }
    uint64_t row_scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
};

// Quantize a [rows, cols] BF16 matrix on device into sector-aligned Q6Block1024 (requires cols % 1024 == 0).
bool quantize_bf16_to_q6_32(const void* src_bf16_dev,
                            uint8_t* dst_blocks_dev,
                            float* dst_row_scales_dev,
                            uint32_t rows,
                            uint32_t cols,
                            std::string& err);

}  // namespace extensa::ops
