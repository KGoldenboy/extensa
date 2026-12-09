#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#define EXTENSA_HAVE_CUDA_FP4 1
#else
#define EXTENSA_HAVE_CUDA_FP4 0
#endif

#include <cstdint>

namespace extensa::ops {

// Branchless exact UE4M3 (unsigned E4M3 group scales, bit 7 == 0, finite codes 0..126) -> FP32.
// 4 ALU ops, 0 branches, 0 __clz — replaces the 2-branch + clz path that burned ~282M decode
// unpacks per verify round on sm_61. Bit-exact for all finite codes: normals are
// (u<<20)+(120<<23) = ((e+120)<<23)|m<<20; subnormals (u<8) are u * 2^-9, exact in FP32.
__device__ __forceinline__ float ue4m3_to_f32_fast(uint32_t u) {
    const float norm = __uint_as_float((u << 20) + (120u << 23));
    const float sub = __uint2float_rn(u) * (1.0f / 512.0f);
    return (u < 8u) ? sub : norm;
}

// Branchless exact signed E4M3 (finite packed weights; 0x7F/0xFF NaN codes never occur in this
// engine's quantized data) -> FP32. 5 ALU ops, 0 branches, 0 __clz.
__device__ __forceinline__ float fp8_e4m3_to_f32_fast(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const float mag = ue4m3_to_f32_fast(b & 0x7Fu);
    return __uint_as_float(__float_as_uint(mag) | sign);
}

// Architecture-portable, bit-exact FP8 (E4M3) & FP4 (E2M1) -> FP16 unpackers:
//   - sm_120a / sm_121a (__CUDA_ARCH__ >= 1000): native Blackwell hardware PTX
//     (cvt.rn.f16x2.e2m1x2 and cvt.rn.f16x2.e4m3x2 — zero regression).
//   - sm_89 Ada Lovelace (__CUDA_ARCH__ >= 890): native FP8 hardware PTX
//     (cvt.rn.f16x2.e4m3x2, PTX 8.1+ / CUDA 12.1+) + branchless register-only
//     SWAR FP4 e2m1x2 -> f16x2 unpack (zero LUT, zero shared memory).
//   - sm_86 Ampere (__CUDA_ARCH__ < 890): branchless register-only SWAR unpack
//     for both e2m1x2 -> f16x2 and e4m3 / e4m3x2 -> f16 / f16x2 using explicit
//     non-FTZ PTX mul.rn.f16 / mul.rn.f16x2 (immune to --use_fast_math -ftz=true).

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
// Pascal: exact E4M3 -> fp16 bits with integer ALU only (GP104 runs fp16 math at 1/64 rate).
__device__ __forceinline__ uint32_t e4m3_to_f16_bits(uint32_t u) {
    const uint32_t s = (u & 0x80u) << 8;
    const uint32_t e = (u >> 3) & 0xFu;
    const uint32_t m = u & 0x7u;
    if (e == 0u) {
        const uint32_t p = 31u - __clz(m | 1u);
        return s | ((m == 0u) ? 0u : (((6u + p) << 10) | ((m - (1u << p)) << (10u - p))));
    }
    if (e == 15u && m == 7u) return s | 0x7E00u;
    return s | (((e + 8u) << 10) | (m << 7));
}
#endif

__device__ __forceinline__ __half_raw fp8_e4m3_to_halfraw(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __half_raw res;
    res.x = static_cast<unsigned short>(e4m3_to_f16_bits(static_cast<uint32_t>(b)));
    return res;
#else
    const uint32_t u = static_cast<uint32_t>(b);
    const uint32_t sgn = (u << 8) & 0x8000u;
    const uint32_t mag = (u << 7) & 0x3F80u;
    // E4M3 NaN is 0x7F / 0xFF (mag == 0x3F80). Adding 0x0080 sets bit 14 (0x4000) iff NaN.
    const uint32_t nan_flag = (mag + 0x0080u) & 0x4000u;
    // Finite values encode value * 2^-8 (normal or subnormal FP16); NaNs map to canonical 0x7E00.
    const unsigned short raw = static_cast<unsigned short>(
        (sgn | mag | nan_flag) & ~((nan_flag << 1) | (nan_flag >> 6) | (nan_flag >> 7)));
    const unsigned short scale_256 = 0x5C00u;  // exact 2^8 = 256.0 in IEEE-754 binary16
    unsigned short out;
    asm("mul.rn.f16 %0, %1, %2;" : "=h"(out) : "h"(raw), "h"(scale_256));
    __half_raw res;
    res.x = out;
    return res;
#endif
}

__device__ __forceinline__ __half2_raw fp8x2_e4m3_to_halfraw2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    const uint32_t u = static_cast<uint32_t>(pair);
    __half2_raw out;
    out.x = static_cast<unsigned short>(e4m3_to_f16_bits(u & 0xFFu));
    out.y = static_cast<unsigned short>(e4m3_to_f16_bits((u >> 8) & 0xFFu));
    return out;
#else
    const uint32_t u = static_cast<uint32_t>(pair);
    // Spread low byte into bits [7:0] and high byte into bits [23:16].
    const uint32_t x = (u & 0x00FFu) | ((u & 0xFF00u) << 8);
    const uint32_t sgn = (x << 8) & 0x80008000u;
    const uint32_t mag = (x << 7) & 0x3F803F80u;
    // SWAR per-lane E4M3 NaN detection (0x7F / 0xFF -> mag == 0x3F80 -> carry into bit 14, no cross-lane carry).
    const uint32_t nan_flag = (mag + 0x00800080u) & 0x40004000u;
    const uint32_t raw =
        (sgn | mag | nan_flag) & ~((nan_flag << 1) | (nan_flag >> 6) | (nan_flag >> 7));
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x5C005C00u));
    return *reinterpret_cast<const __half2_raw*>(&out);
#endif
}

// Low nibble -> .x (even index), high nibble -> .y (odd index).
__device__ __forceinline__ __half2_raw fp4x2_e2m1_to_halfraw2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && EXTENSA_HAVE_CUDA_FP4
    return __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal: build the exact fp16 bits with integer ALU only. GP104 runs fp16
    // arithmetic at 1/64 rate, and E2M1 values are all exact in fp16.
    const uint32_t u = static_cast<uint32_t>(byte);
    const uint32_t lo = u & 0xFu;
    const uint32_t hi = (u >> 4) & 0xFu;
    const uint32_t e0 = (lo >> 1) & 3u, m0 = lo & 1u;
    const uint32_t e1 = (hi >> 1) & 3u, m1 = hi & 1u;
    const uint32_t exp0 = e0 ? (14u + e0) : (m0 ? 14u : 0u);
    const uint32_t exp1 = e1 ? (14u + e1) : (m1 ? 14u : 0u);
    const uint32_t mag0 = (exp0 << 10) | (e0 ? (m0 << 9) : 0u);
    const uint32_t mag1 = (exp1 << 10) | (e1 ? (m1 << 9) : 0u);
    const uint32_t raw = ((lo & 8u) << 12) | ((hi & 8u) << 28) | mag0 | (mag1 << 16);
    __half2_raw out;
    out.x = static_cast<unsigned short>(raw & 0xFFFFu);
    out.y = static_cast<unsigned short>(raw >> 16);
    return out;
#else
    const uint32_t u = static_cast<uint32_t>(byte);
    // Spread low nibble to [3:0] and high nibble to [19:16], then place sign at bit 15/31 and mag at [11:9]/[27:25].
    // Yields exact e2m1 * 2^-14 in IEEE-754 binary16 (subnormal 0x0200 = 2^-15 for mag=1 -> 0.5).
    const uint32_t x = u | (u << 12);
    const uint32_t raw = ((x << 12) & 0x80008000u) | ((x << 9) & 0x0E000E00u);
    uint32_t out;
    // Explicit non-FTZ mul.rn.f16x2 by 2^14 = 16384.0 (0x7400) normalizes subnormal 0.5 and preserves -0.0.
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x74007400u));
    return *reinterpret_cast<const __half2_raw*>(&out);
#endif
}

}  // namespace extensa::ops
