#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/core/win_compat.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace extensa::ops {
namespace {

struct ExpertMetaPod {
    float gate_input_scale;
    float gate_weight_scale2;
    float up_input_scale;
    float up_weight_scale2;
    float down_input_scale;
    float down_weight_scale2;
};

// Exact FP8-E4M3 -> FP32 table (used only for rare tail groups when num_groups % 8 != 0).
struct Fp8E4M3Lut {
    float v[256]{};
    Fp8E4M3Lut() {
        for (int i = 0; i < 256; ++i) {
            const int sign = (i >> 7) & 1;
            const int exp = (i >> 3) & 0xF;
            const int man = i & 0x7;
            float val = 0.0f;
            if (exp == 0) {
                val = std::ldexp(static_cast<float>(man), -9);
            } else if (exp == 15 && man == 7) {
                val = 0.0f;
            } else {
                val = std::ldexp(static_cast<float>(8 + man), exp - 10);
            }
            v[i] = sign ? -val : val;
        }
    }
};

inline const float* fp8_lut() {
    static const Fp8E4M3Lut lut;
    return lut.v;
}

#ifndef _WIN32
// Parse Linux sysfs CPU list file (e.g. "0-5" or "0,2-5,8") into vector of CPU IDs.
void parse_cpu_list_file(const char* path, std::vector<uint32_t>& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return;
    std::string line;
    std::getline(ifs, line);
    std::vector<uint32_t> parsed = parse_cpu_list_string(line);
    out.insert(out.end(), parsed.begin(), parsed.end());
}
#endif

// Stage 5A: Branchless 8-wide AVX2 UE4M3 -> FP32 scale decode (0 LUT loads, 100% bit-exact for all 128 UE4M3 codes!)
EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_from_m128i(__m128i raw8) {
    const __m256i u = _mm256_and_si256(_mm256_cvtepu8_epi32(raw8), _mm256_set1_epi32(0x7F));
    const __m256i norm_bits = _mm256_add_epi32(_mm256_slli_epi32(u, 20), _mm256_set1_epi32(120 << 23));
    const __m256 norm = _mm256_castsi256_ps(norm_bits);
    const __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(u), _mm256_set1_ps(1.0f / 512.0f));
    const __m256i is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), u);
    __m256 res = _mm256_blendv_ps(norm, sub, _mm256_castsi256_ps(is_sub));
    const __m256i is_nan = _mm256_cmpeq_epi32(u, _mm256_set1_epi32(127));
    return _mm256_andnot_ps(_mm256_castsi256_ps(is_nan), res);
}

EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_avx2(const uint8_t* EXTENSA_RESTRICT p) {
    return decode_ue4m3_x8_from_m128i(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}

#ifndef __AVXVNNI__
// Interleaved lane order [0, 4, 1, 5, 2, 6, 3, 7] matching zero-Port-5 Skylake AVX2 dot8_avx2_interleaved!
EXTENSA_FORCEINLINE __m256 decode_ue4m3_x8_interleaved_avx2(const uint8_t* EXTENSA_RESTRICT p) {
    const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i inter = _mm_unpacklo_epi8(raw8, _mm_srli_si128(raw8, 4));
    return decode_ue4m3_x8_from_m128i(inter);
}

// Skylake/AVX2 zero-Port-5 8-group dot: replaces vphaddd (2 Port-5) + vpermq (1 Port-5) with shift+add+blend!
// Output lane order is [g0, g4, g1, g5, g2, g6, g3, g7]; caller passes pre-permuted bias8_perm.
EXTENSA_FORCEINLINE __m256i dot8_avx2_interleaved(
    __m256i u0_ev, __m256i u0_od, __m256i u1_ev, __m256i u1_od,
    __m256i xe0, __m256i xo0, __m256i xe1, __m256i xo1, __m256i bias8_perm) {
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i s0 = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(u0_ev, xe0), _mm256_maddubs_epi16(u0_od, xo0)), kOnes16);
    const __m256i s1 = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(u1_ev, xe1), _mm256_maddubs_epi16(u1_od, xo1)), kOnes16);
    const __m256i p0 = _mm256_add_epi32(s0, _mm256_srli_epi64(s0, 32));
    const __m256i p1 = _mm256_add_epi32(_mm256_slli_epi64(s1, 32), s1);
    const __m256i dots8 = _mm256_blend_epi32(p0, p1, 0xAA);
    return _mm256_sub_epi32(dots8, bias8_perm);
}
#endif

// Stage 5A: Fast 8-wide AVX2 SiLU(x) = x / (1 + exp(-x)) using degree-5 minimax exp2f (max err < 1e-6, ~20x faster than libm!)
EXTENSA_FORCEINLINE __m256 fast_silu_x8_avx2(__m256 x) {
    const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    const __m256 clamped = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(87.0f), neg_x));
    const __m256 t = _mm256_mul_ps(clamped, _mm256_set1_ps(1.4426950408889634f));  // log2(e)
    const __m256 k_f = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(t, k_f);  // in [-0.5, 0.5]
    // Minimax polynomial for 2^f on [-0.5, 0.5]
    __m256 p = _mm256_set1_ps(1.89428209e-3f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.61812911e-3f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.55041087e-2f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.40226507e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.93147181e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k_f), _mm256_set1_epi32(127)), 23);
    const __m256 exp_neg_x = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), exp_neg_x));
}

inline float apply_gated_swiglu_scalar(float gv, float uv, float gate_softcap, float up_softcap) {
    const float sig = 1.0f / (1.0f + std::exp(-gv));
    const float g_eff = (gate_softcap > 0.0f) ? (std::tanh(gv / gate_softcap) * gate_softcap) : gv;
    const float u_eff = (up_softcap > 0.0f) ? (std::tanh(uv / up_softcap) * up_softcap) : uv;
    return (g_eff * sig) * u_eff;
}

// Storage slot for the interleaved [0,4,1,5,2,6,3,7] lane order of dot8_avx2_interleaved:
// quantizers store bias12/scales at this slot so every hot dot loop drops BOTH
// _mm256_permutevar8x32_* (Port-5 saved 2x per 8-group step). Partial (<8) tail blocks
// stay linear so scalar tails keep reading them in order. Identity under AVX-VNNI.
static inline uint32_t avx2_group_slot(uint32_t g, uint32_t total_groups) {
#ifdef __AVXVNNI__
    (void)total_groups;
    return g;
#else
    const uint32_t base = g & ~7u;
    if (base + 8u > total_groups) return g;
    return base | ((g & 3u) << 1) | ((g >> 2) & 1u);
#endif
}

// Inline single-group (16-element) q8_16 quantization: used both for x_batch and fused inline inside Stage 56!
EXTENSA_FORCEINLINE void quantize_one_group_q8_16(const float* EXTENSA_RESTRICT xg,
                                                                    int8_t* EXTENSA_RESTRICT q_even,
                                                                    int8_t* EXTENSA_RESTRICT q_odd,
                                                                    int32_t& bias12_out,
                                                                    float& scale_out) {
    const __m256 kSignMask = _mm256_set1_ps(-0.0f);
    const __m256 kMin127 = _mm256_set1_ps(-127.0f);
    const __m256 kMax127 = _mm256_set1_ps(127.0f);
    const __m128i kDeinterleave = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);

    const __m256 v0 = _mm256_loadu_ps(xg);
    const __m256 v1 = _mm256_loadu_ps(xg + 8u);
    const __m256 a = _mm256_max_ps(_mm256_andnot_ps(kSignMask, v0), _mm256_andnot_ps(kSignMask, v1));
    __m128 a128 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    a128 = _mm_max_ps(a128, _mm_movehl_ps(a128, a128));
    a128 = _mm_max_ss(a128, _mm_movehdup_ps(a128));
    const float amax = _mm_cvtss_f32(a128);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    scale_out = sc * 0.5f;

    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v0, vinv))));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(kMax127, _mm256_max_ps(kMin127, _mm256_mul_ps(v1, vinv))));
    const __m256i sum8 = _mm256_add_epi32(i0, i1);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum8), _mm256_extracti128_si256(sum8, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
    bias12_out = _mm_cvtsi128_si32(s4) * 12;

    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    const __m128i packed = _mm_packs_epi16(p0, p1);
    const __m128i split = _mm_shuffle_epi8(packed, kDeinterleave);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q_even), split);
    _mm_storeh_pi(reinterpret_cast<__m64*>(q_odd), _mm_castsi128_ps(split));
}

void quantize_split_q8_16(const float* EXTENSA_RESTRICT x,
                          uint32_t n,
                          int8_t* EXTENSA_RESTRICT q_even,
                          int8_t* EXTENSA_RESTRICT q_odd,
                          int32_t* EXTENSA_RESTRICT bias12,
                          float* EXTENSA_RESTRICT scales) {
    const uint32_t ng = n >> 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t slot = avx2_group_slot(g, ng);
        quantize_one_group_q8_16(x + g * 16u, q_even + g * 8u, q_odd + g * 8u, bias12[slot], scales[slot]);
    }
}

// Stage 5A: 256-bit 8-group Bias-12 Unsigned-LUT AVX-VNNI dot (1 full 64B cache line / 128 weights per call!)
EXTENSA_FORCEINLINE __m256i dot8_vnni_u8(
    __m256i u0_ev, __m256i u0_od, __m256i u1_ev, __m256i u1_od,
    __m256i xe0, __m256i xo0, __m256i xe1, __m256i xo1, __m256i bias8) {
#ifdef __AVXVNNI__
    __m256i a0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u0_ev, xe0);
    a0 = _mm256_dpbusd_epi32(a0, u0_od, xo0);
    __m256i a1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u1_ev, xe1);
    a1 = _mm256_dpbusd_epi32(a1, u1_od, xo1);
    const __m256i h = _mm256_hadd_epi32(a0, a1);
    const __m256i dots8 = _mm256_permute4x64_epi64(h, _MM_SHUFFLE(3, 1, 2, 0));
    return _mm256_sub_epi32(dots8, bias8);
#else
    const __m256i kOnes16 = _mm256_set1_epi16(1);
    const __m256i s0 = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(u0_ev, xe0), _mm256_maddubs_epi16(u0_od, xo0)), kOnes16);
    const __m256i s1 = _mm256_madd_epi16(
        _mm256_add_epi16(_mm256_maddubs_epi16(u1_ev, xe1), _mm256_maddubs_epi16(u1_od, xo1)), kOnes16);
    const __m256i h = _mm256_hadd_epi32(s0, s1);
    const __m256i dots8 = _mm256_permute4x64_epi64(h, _MM_SHUFFLE(3, 1, 2, 0));
    return _mm256_sub_epi32(dots8, bias8);
#endif
}

EXTENSA_FORCEINLINE float hsum_m128(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

EXTENSA_FORCEINLINE float hsum_m256(__m256 v) {
    return hsum_m128(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}

// 1-Row 8-group 256-bit AVX-VNNI dot product (with clean tail for num_groups % 8 != 0)
inline float nvfp4_row_dot_avx2(const uint8_t* EXTENSA_RESTRICT w_data,
                                const uint8_t* EXTENSA_RESTRICT w_scales,
                                const int8_t* EXTENSA_RESTRICT x_even,
                                const int8_t* EXTENSA_RESTRICT x_odd,
                                const int32_t* EXTENSA_RESTRICT x_bias12,
                                const float* EXTENSA_RESTRICT x_scales,
                                uint32_t num_groups) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);

    __m256 acc8 = _mm256_setzero_ps();
    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u));
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_data + g * 8u + 32u));
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F));
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F));
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F));
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F));
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u + 32u));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u + 32u));
#ifdef __AVXVNNI__
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256i d8 = dot8_vnni_u8(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8);
        const __m256 wsc = decode_ue4m3_x8_avx2(w_scales + g);
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);
#else
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256i d8 = dot8_avx2_interleaved(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8);
        const __m256 wsc = decode_ue4m3_x8_interleaved_avx2(w_scales + g);
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);
#endif
        acc8 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), acc8);
    }
    float total = hsum_m256(acc8);
    static constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12};
    const float* f8 = fp8_lut();
    for (; g < num_groups; ++g) {
        int32_t dot = 0;
        const uint8_t* wd = w_data + g * 8u;
        const int8_t* xe = x_even + g * 8u;
        const int8_t* xo = x_odd + g * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t b = wd[j];
            dot += static_cast<int32_t>(kE2M1x2[b & 0xFu]) * static_cast<int32_t>(xe[j]);
            dot += static_cast<int32_t>(kE2M1x2[b >> 4]) * static_cast<int32_t>(xo[j]);
        }
        total += static_cast<float>(dot) * (f8[w_scales[g]] * x_scales[g]);
    }
    return total;
}

// 4-Row ILP 8-group 256-bit AVX-VNNI dot: loads x ONCE across 4 weight rows (zero spills, 256-bit FMA, branchless UE4M3!)
inline void nvfp4_row_dot4_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                const uint8_t* EXTENSA_RESTRICT w2, const uint8_t* EXTENSA_RESTRICT s2,
                                const uint8_t* EXTENSA_RESTRICT w3, const uint8_t* EXTENSA_RESTRICT s3,
                                const int8_t* EXTENSA_RESTRICT x_even,
                                const int8_t* EXTENSA_RESTRICT x_odd,
                                const int32_t* EXTENSA_RESTRICT x_bias12,
                                const float* EXTENSA_RESTRICT x_scales,
                                uint32_t num_groups,
                                float out[4]) {
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u));
        const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u));
        const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_even + g * 8u + 32u));
        const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_odd + g * 8u + 32u));
#ifdef __AVXVNNI__
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);

#define DOT8_STEP(W, S, ACC) do { \
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F)); \
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F)); \
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F)); \
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F)); \
        const __m256i d8 = dot8_vnni_u8(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8); \
        const __m256 wsc = decode_ue4m3_x8_avx2((S) + g); \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), (ACC)); \
    } while (0)
#else
        const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_bias12 + g));
        const __m256 xsc = _mm256_loadu_ps(x_scales + g);

#define DOT8_STEP(W, S, ACC) do { \
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u)); \
        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((W) + g * 8u + 32u)); \
        const __m256i u0_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0, kMask0F)); \
        const __m256i u0_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0, 4), kMask0F)); \
        const __m256i u1_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1, kMask0F)); \
        const __m256i u1_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1, 4), kMask0F)); \
        const __m256i d8 = dot8_avx2_interleaved(u0_ev, u0_od, u1_ev, u1_od, xe0, xo0, xe1, xo1, b8); \
        const __m256 wsc = decode_ue4m3_x8_interleaved_avx2((S) + g); \
        (ACC) = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc, xsc), (ACC)); \
    } while (0)
#endif
        DOT8_STEP(w0, s0, a0);
        DOT8_STEP(w1, s1, a1);
        DOT8_STEP(w2, s2, a2);
        DOT8_STEP(w3, s3, a3);
#undef DOT8_STEP
    }
    out[0] = hsum_m256(a0);
    out[1] = hsum_m256(a1);
    out[2] = hsum_m256(a2);
    out[3] = hsum_m256(a3);
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        out[0] += nvfp4_row_dot_avx2(w0 + g * 8u, s0 + g, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem);
        out[1] += nvfp4_row_dot_avx2(w1 + g * 8u, s1 + g, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem);
        out[2] += nvfp4_row_dot_avx2(w2 + g * 8u, s2 + g, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem);
        out[3] += nvfp4_row_dot_avx2(w3 + g * 8u, s3 + g, x_even + g * 8u, x_odd + g * 8u, x_bias12 + g, x_scales + g, rem);
    }
}

// Stage 5A: Templated Zero-Spill 2-Row x K-Token (K in {1,2,3,4}) 8-group 256-bit AVX-VNNI microkernel!
// Holds all 2*K <= 8 YMM accumulators strictly in registers (zero stack spills!), unpacks weights ONCE per K tokens!
template <uint32_t K>
inline void nvfp4_row_dot2_k_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                  const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                  const int8_t* EXTENSA_RESTRICT x_even_base,
                                  const int8_t* EXTENSA_RESTRICT x_odd_base,
                                  const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                  const float* EXTENSA_RESTRICT x_scales_base,
                                  const uint32_t* EXTENSA_RESTRICT tok_ids,
                                  uint32_t num_groups,
                                  float* EXTENSA_RESTRICT out0,
                                  float* EXTENSA_RESTRICT out1) {
    static_assert(K >= 1u && K <= 4u);
    const __m256i kLut256 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10, 9, 8, 6, 4, 0));
    const __m256i kMask0F = _mm256_set1_epi8(0x0F);
    const uint32_t x_stride_b = num_groups * 8u;

    const int8_t* xe_p[K];
    const int8_t* xo_p[K];
    const int32_t* xb_p[K];
    const float* xs_p[K];
    __m256 a0[K], a1[K];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t tok = tok_ids[k];
        xe_p[k] = x_even_base + static_cast<size_t>(tok) * x_stride_b;
        xo_p[k] = x_odd_base + static_cast<size_t>(tok) * x_stride_b;
        xb_p[k] = x_bias12_base + static_cast<size_t>(tok) * num_groups;
        xs_p[k] = x_scales_base + static_cast<size_t>(tok) * num_groups;
        a0[k] = _mm256_setzero_ps();
        a1[k] = _mm256_setzero_ps();
    }

    uint32_t g = 0;
    for (; g + 7u < num_groups; g += 8u) {
        // Unpack row 0 weights (1 cache line = 64B = 8 groups) ONCE and dot against all K tokens
        const __m256i r0a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u));
        const __m256i r0b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 8u + 32u));
        const __m256i u0a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0a, kMask0F));
        const __m256i u0a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0a, 4), kMask0F));
        const __m256i u0b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r0b, kMask0F));
        const __m256i u0b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r0b, 4), kMask0F));
#ifdef __AVXVNNI__
        const __m256 wsc0 = decode_ue4m3_x8_avx2(s0 + g);
#else
        const __m256 wsc0 = decode_ue4m3_x8_interleaved_avx2(s0 + g);
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
#ifdef __AVXVNNI__
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_vnni_u8(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
#else
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_avx2_interleaved(u0a_ev, u0a_od, u0b_ev, u0b_od, xe0, xo0, xe1, xo1, b8);
#endif
            a0[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc0, xsc), a0[k]);
        }

        // Unpack row 1 weights (1 cache line = 64B = 8 groups) ONCE and dot against all K tokens (x hot in L1!)
        const __m256i r1a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u));
        const __m256i r1b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 8u + 32u));
        const __m256i u1a_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1a, kMask0F));
        const __m256i u1a_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1a, 4), kMask0F));
        const __m256i u1b_ev = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(r1b, kMask0F));
        const __m256i u1b_od = _mm256_shuffle_epi8(kLut256, _mm256_and_si256(_mm256_srli_epi16(r1b, 4), kMask0F));
#ifdef __AVXVNNI__
        const __m256 wsc1 = decode_ue4m3_x8_avx2(s1 + g);
#else
        const __m256 wsc1 = decode_ue4m3_x8_interleaved_avx2(s1 + g);
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
        for (uint32_t k = 0; k < K; ++k) {
            const __m256i xe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u));
            const __m256i xo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u));
            const __m256i xe1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe_p[k] + g * 8u + 32u));
            const __m256i xo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo_p[k] + g * 8u + 32u));
#ifdef __AVXVNNI__
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_vnni_u8(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
#else
            const __m256i b8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb_p[k] + g));
            const __m256 xsc = _mm256_loadu_ps(xs_p[k] + g);
            const __m256i d8 = dot8_avx2_interleaved(u1a_ev, u1a_od, u1b_ev, u1b_od, xe0, xo0, xe1, xo1, b8);
#endif
            a1[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d8), _mm256_mul_ps(wsc1, xsc), a1[k]);
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (uint32_t k = 0; k < K; ++k) {
        out0[k] = hsum_m256(a0[k]);
        out1[k] = hsum_m256(a1[k]);
    }
    if (g < num_groups) {
        const uint32_t rem = num_groups - g;
        for (uint32_t k = 0; k < K; ++k) {
            out0[k] += nvfp4_row_dot_avx2(w0 + g * 8u, s0 + g, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                          xb_p[k] + g, xs_p[k] + g, rem);
            out1[k] += nvfp4_row_dot_avx2(w1 + g * 8u, s1 + g, xe_p[k] + g * 8u, xo_p[k] + g * 8u,
                                          xb_p[k] + g, xs_p[k] + g, rem);
        }
    }
}

// Dispatch wrapper for arbitrary cnt >= 1 using zero-spill K in {1,2,3,4} tiles!
inline void nvfp4_row_dot2_multi_avx2(const uint8_t* EXTENSA_RESTRICT w0, const uint8_t* EXTENSA_RESTRICT s0,
                                      const uint8_t* EXTENSA_RESTRICT w1, const uint8_t* EXTENSA_RESTRICT s1,
                                      const int8_t* EXTENSA_RESTRICT x_even_base,
                                      const int8_t* EXTENSA_RESTRICT x_odd_base,
                                      const int32_t* EXTENSA_RESTRICT x_bias12_base,
                                      const float* EXTENSA_RESTRICT x_scales_base,
                                      const uint32_t* EXTENSA_RESTRICT tok_ids,
                                      uint32_t cnt,
                                      uint32_t num_groups,
                                      float* EXTENSA_RESTRICT out0,
                                      float* EXTENSA_RESTRICT out1) {
    uint32_t k = 0;
    while (k + 4u <= cnt) {
        nvfp4_row_dot2_k_avx2<4u>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                  tok_ids + k, num_groups, out0 + k, out1 + k);
        k += 4u;
    }
    const uint32_t rem = cnt - k;
    if (rem == 3u) {
        nvfp4_row_dot2_k_avx2<3u>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                  tok_ids + k, num_groups, out0 + k, out1 + k);
    } else if (rem == 2u) {
        nvfp4_row_dot2_k_avx2<2u>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                  tok_ids + k, num_groups, out0 + k, out1 + k);
    } else if (rem == 1u) {
        nvfp4_row_dot2_k_avx2<1u>(w0, s0, w1, s1, x_even_base, x_odd_base, x_bias12_base, x_scales_base,
                                  tok_ids + k, num_groups, out0 + k, out1 + k);
    }
}

// Fused Gate + Up 8-group 256-bit AVX-VNNI dot (1 token, loads x ONCE for gate + up!)
inline void nvfp4_gate_up_dot_avx2(const uint8_t* EXTENSA_RESTRICT g_data,
                                   const uint8_t* EXTENSA_RESTRICT g_scales,
                                   const uint8_t* EXTENSA_RESTRICT u_data,
                                   const uint8_t* EXTENSA_RESTRICT u_scales,
                                   const int8_t* EXTENSA_RESTRICT x_even,
                                   const int8_t* EXTENSA_RESTRICT x_odd,
                                   const int32_t* EXTENSA_RESTRICT x_bias12,
                                   const float* EXTENSA_RESTRICT x_scales,
                                   uint32_t num_groups,
                                   float& out_g,
                                   float& out_u) {
    const uint32_t tok0 = 0u;
    nvfp4_row_dot2_k_avx2<1u>(g_data, g_scales, u_data, u_scales,
                              x_even, x_odd, x_bias12, x_scales,
                              &tok0, num_groups, &out_g, &out_u);
}

void pin_thread_to_cpu(uint32_t cpu_idx) {
    extensa::compat::pin_thread_to_cpu(cpu_idx);
}

}  // namespace

std::vector<uint32_t> parse_cpu_list_string(const std::string& text) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() &&
               (text[i] == ',' || text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) {
            ++i;
        }
        if (i >= text.size()) break;
        size_t j = i;
        while (j < text.size() && text[j] >= '0' && text[j] <= '9') ++j;
        if (j == i) break;
        const uint32_t a = static_cast<uint32_t>(std::stoul(text.substr(i, j - i)));
        if (j < text.size() && text[j] == '-') {
            const size_t k = j + 1;
            size_t m = k;
            while (m < text.size() && text[m] >= '0' && text[m] <= '9') ++m;
            if (m > k) {
                const uint32_t b = static_cast<uint32_t>(std::stoul(text.substr(k, m - k)));
                if (b >= a && (b - a) <= 4096u) {
                    for (uint32_t c = a; c <= b; ++c) out.push_back(c);
                } else {
                    out.push_back(a);
                }
                i = m;
                continue;
            }
        }
        out.push_back(a);
        i = j;
    }
    return out;
}

std::vector<uint32_t> select_one_per_physical_core(const std::vector<uint32_t>& candidates,
                                                   const std::vector<std::vector<uint32_t>>& siblings_by_cpu) {
    uint32_t max_id = 0;
    for (uint32_t c : candidates) max_id = std::max(max_id, c);
    for (const auto& sibs : siblings_by_cpu) {
        for (uint32_t s : sibs) max_id = std::max(max_id, s);
    }

    std::vector<uint8_t> claimed(static_cast<size_t>(max_id) + 1u, 0u);
    std::vector<uint32_t> selected;
    selected.reserve(candidates.size());

    for (uint32_t c : candidates) {
        if (claimed[c]) continue;
        selected.push_back(c);
        claimed[c] = 1u;
        if (c < siblings_by_cpu.size()) {
            for (uint32_t sib : siblings_by_cpu[c]) {
                claimed[sib] = 1u;
            }
        }
    }
    return selected;
}

CpuTopologyPlan build_cpu_topology_plan(uint32_t hw,
                                        const std::vector<uint32_t>& p_cores,
                                        const std::vector<uint32_t>& e_cores,
                                        const std::vector<std::vector<uint32_t>>& siblings_by_cpu) {
    hw = std::max<uint32_t>(1u, hw);
    CpuTopologyPlan plan;

    std::vector<uint32_t> candidates;
    if (!p_cores.empty()) {
        candidates.reserve(p_cores.size() + e_cores.size());
        candidates.insert(candidates.end(), p_cores.begin(), p_cores.end());
        candidates.insert(candidates.end(), e_cores.begin(), e_cores.end());
    } else {
        candidates.reserve(hw);
        for (uint32_t c = 0; c < hw; ++c) candidates.push_back(c);
    }

    plan.physical_cpus = select_one_per_physical_core(candidates, siblings_by_cpu);
    if (plan.physical_cpus.empty()) {
        for (uint32_t c = 0; c < hw; ++c) plan.physical_cpus.push_back(c);
    }

    uint32_t max_id = hw - 1u;
    for (uint32_t c : plan.physical_cpus) max_id = std::max(max_id, c);
    for (uint32_t c : candidates) max_id = std::max(max_id, c);

    std::vector<uint8_t> added(static_cast<size_t>(max_id) + 1u, 0u);
    plan.all_cpus.reserve(std::max<size_t>(hw, plan.physical_cpus.size()));
    auto push_unique = [&](uint32_t c) {
        if (c < added.size() && !added[c]) {
            added[c] = 1u;
            plan.all_cpus.push_back(c);
        }
    };
    for (uint32_t c : plan.physical_cpus) push_unique(c);
    for (uint32_t c : candidates) push_unique(c);
    for (uint32_t c = 0; c < hw; ++c) push_unique(c);

    constexpr uint32_t kMaxDefaultThreads = 16u;
    const uint32_t phys = static_cast<uint32_t>(plan.physical_cpus.size());
    if (phys >= hw && hw >= 4u) {
        // Non-SMT, non-hybrid (or sysfs topology unavailable): leave 1 core for OS/CUDA headroom.
        plan.default_threads = std::min<uint32_t>(phys - 1u, kMaxDefaultThreads);
    } else {
        // Intel hybrid (LP-E cores provide headroom) or SMT (idle siblings provide headroom): 1 worker per physical core.
        plan.default_threads = std::clamp(phys, 1u, kMaxDefaultThreads);
    }
    return plan;
}

CpuTopologyPlan discover_cpu_topology() {
    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    std::vector<uint32_t> p_cores, e_cores;
    std::vector<std::vector<uint32_t>> siblings_by_cpu;
#ifdef _WIN32
    extensa::compat::query_windows_cpu_topology(hw, p_cores, e_cores, siblings_by_cpu);
#else
    parse_cpu_list_file("/sys/devices/cpu_core/cpus", p_cores);
    parse_cpu_list_file("/sys/devices/cpu_atom/cpus", e_cores);

    uint32_t max_cpu = hw;
    for (uint32_t c : p_cores) max_cpu = std::max(max_cpu, c + 1u);
    for (uint32_t c : e_cores) max_cpu = std::max(max_cpu, c + 1u);

    siblings_by_cpu.resize(max_cpu);
    for (uint32_t c = 0; c < max_cpu; ++c) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
        parse_cpu_list_file(path.c_str(), siblings_by_cpu[c]);
    }
#endif
    return build_cpu_topology_plan(hw, p_cores, e_cores, siblings_by_cpu);
}

CpuNvfp4Pool::~CpuNvfp4Pool() { shutdown(); }

void CpuNvfp4Pool::init(uint32_t num_threads) {
    shutdown();
    const CpuTopologyPlan topo = discover_cpu_topology();
    const uint32_t hw = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.all_cpus.size()));
    worker_cpus_ = topo.all_cpus;
    num_threads_ = (num_threads == 0u) ? topo.default_threads : std::clamp(num_threads, 1u, hw);
    stop_.store(false, std::memory_order_relaxed);
    epoch_.store(0, std::memory_order_relaxed);

    inter_f32_.assign(static_cast<size_t>(kMaxGroupedPairs) * 2048u, 0.0f);
    inter_q8_even_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u * 8u, 0);
    inter_q8_odd_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u * 8u, 0);
    inter_bias12_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u, 0);
    inter_scales_.assign(static_cast<size_t>(kMaxGroupedPairs) * 128u, 0.0f);

    // Pin calling thread (worker 0) to first fast P-core and spawn workers pinned to discovered P+E topology.
    if (worker_cpus_.size() >= num_threads_ && hw >= 4u) {
#ifndef _WIN32
        has_saved_affinity_ = (sched_getaffinity(0, sizeof(cpu_set_t), &saved_caller_affinity_) == 0);
#endif
        pin_thread_to_cpu(worker_cpus_[0]);
    }
    workers_.reserve(num_threads_ - 1);
    for (uint32_t tid = 1; tid < num_threads_; ++tid) {
        workers_.emplace_back(&CpuNvfp4Pool::worker_loop, this, tid);
    }
}

void CpuNvfp4Pool::shutdown() {
    if (!workers_.empty()) {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }
    num_threads_ = 0;
#ifndef _WIN32
    if (has_saved_affinity_) {
        (void) sched_setaffinity(0, sizeof(cpu_set_t), &saved_caller_affinity_);
        has_saved_affinity_ = false;
    }
#endif
}

void CpuNvfp4Pool::worker_loop(uint32_t tid) {
    if (tid < worker_cpus_.size() && std::thread::hardware_concurrency() >= 4u) {
        pin_thread_to_cpu(worker_cpus_[tid]);
    }
    uint64_t seen = 0;
    while (true) {
        // Stay hot in userspace spin for ~12 ms between layers & across draft/lm_head (~5 ms) so Linux
        // never puts workers into C-states or futex sleep mid-generation, then sleep at 0% CPU when idle!
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            for (int spin = 0; spin < 400000; ++spin) {
                _mm_pause();
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen) break;
            }
        }
        if (cur == seen) {
            std::unique_lock<std::mutex> lk(cv_mu_);
            sleeping_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, [&]() {
                return stop_.load(std::memory_order_seq_cst) ||
                       epoch_.load(std::memory_order_seq_cst) != seen;
            });
            sleeping_.fetch_sub(1, std::memory_order_seq_cst);
            cur = epoch_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;

        run_stage_slice(tid, cur_job_);
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void CpuNvfp4Pool::dispatch_stage(int stage) {
    cur_job_.stage = stage;
    next_work_.store(0, std::memory_order_relaxed);
    next_xq_.store(0, std::memory_order_relaxed);
    xq_done_.store(0, std::memory_order_relaxed);
    phase5_done_.store(0, std::memory_order_relaxed);
    next_work6_.store(0, std::memory_order_relaxed);
    if (num_threads_ <= 1) {
        run_stage_slice(0, cur_job_);
        return;
    }
    done_count_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(cv_mu_);
        cv_.notify_all();
    }

    run_stage_slice(0, cur_job_);

    const uint32_t expected = num_threads_ - 1u;
    while (done_count_.load(std::memory_order_acquire) < expected) {
        _mm_pause();
    }
}

void CpuNvfp4Pool::run_stage_slice(uint32_t /*tid*/, const Job& job) {
    if (job.stage == 1) {
        const uint32_t total_rows = job.num_experts * job.inter_size;
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        constexpr uint32_t kChunk = 16u;

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= total_rows) break;
            const uint32_t r1 = std::min(r0 + kChunk, total_rows);
            for (uint32_t flat = r0; flat < r1; ++flat) {
                const uint32_t k = flat / job.inter_size;
                const uint32_t row = flat % job.inter_size;
                const uint8_t* slot = job.host_slots[k];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* g_scale = slot + job.gate_scale_off + static_cast<size_t>(row) * num_groups;
                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* u_scale = slot + job.up_scale_off + static_cast<size_t>(row) * num_groups;
                float gv = 0.0f, uv = 0.0f;
                nvfp4_gate_up_dot_avx2(g_data, g_scale, u_data, u_scale,
                                       x_q8_even_, x_q8_odd_, x_bias12_, x_scales_, num_groups, gv, uv);
                gv *= meta->gate_weight_scale2;
                uv *= meta->up_weight_scale2;
                inter_f32_[k * job.inter_size + row] =
                    (job.gate_softcap > 0.0f || job.up_softcap > 0.0f)
                        ? apply_gated_swiglu_scalar(gv, uv, job.gate_softcap, job.up_softcap)
                        : ((gv / (1.0f + std::exp(-gv))) * uv);
            }
        }
    } else if (job.stage == 2) {
        const uint32_t num_groups = job.inter_size >> 4;
        const uint32_t row_data_bytes = job.inter_size >> 1;
        constexpr uint32_t kChunk = 64u;

        float ws[kMaxExperts];
        for (uint32_t k = 0; k < job.num_experts; ++k) {
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(job.host_slots[k] + job.meta_off);
            ws[k] = meta->down_weight_scale2 * job.weights[k];
        }

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.hidden_size);
            for (uint32_t row = r0; row < r1; ++row) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < job.num_experts; ++k) {
                    const uint8_t* slot = job.host_slots[k];
                    const uint8_t* d_data = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                    const uint8_t* d_scale = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups;
                    const float dv = nvfp4_row_dot_avx2(
                        d_data, d_scale,
                        inter_q8_even_.data() + k * num_groups * 8u,
                        inter_q8_odd_.data() + k * num_groups * 8u,
                        inter_bias12_.data() + k * num_groups,
                        inter_scales_.data() + k * num_groups,
                        num_groups);
                    acc += dv * ws[k];
                }
                job.out_f32[row] = acc;
            }
        }
    } else if (job.stage == 3) {
        const uint32_t num_groups = job.hidden_size >> 4;
        const uint32_t row_data_bytes = job.hidden_size >> 1;
        const uint8_t* slot = job.single_slot;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
        constexpr uint32_t kChunk = 16u;

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.inter_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.inter_size);
            for (uint32_t row = r0; row < r1; ++row) {
                const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* g_scale = slot + job.gate_scale_off + static_cast<size_t>(row) * num_groups;
                const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* u_scale = slot + job.up_scale_off + static_cast<size_t>(row) * num_groups;
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    float gv = 0.0f, uv = 0.0f;
                    nvfp4_gate_up_dot_avx2(g_data, g_scale, u_data, u_scale,
                                           x_q8_even_ + b * num_groups * 8u,
                                           x_q8_odd_ + b * num_groups * 8u,
                                           x_bias12_ + b * num_groups,
                                           x_scales_ + b * num_groups,
                                           num_groups, gv, uv);
                    gv *= meta->gate_weight_scale2;
                    uv *= meta->up_weight_scale2;
                    inter_f32_[b * job.inter_size + row] =
                        (job.gate_softcap > 0.0f || job.up_softcap > 0.0f)
                            ? apply_gated_swiglu_scalar(gv, uv, job.gate_softcap, job.up_softcap)
                            : ((gv / (1.0f + std::exp(-gv))) * uv);
                }
            }
        }
    } else if (job.stage == 4) {
        const uint32_t num_groups = job.inter_size >> 4;
        const uint32_t row_data_bytes = job.inter_size >> 1;
        const uint8_t* slot = job.single_slot;
        const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
        const float ds2 = meta->down_weight_scale2;
        constexpr uint32_t kChunk = 64u;

        while (true) {
            const uint32_t r0 = next_work_.fetch_add(kChunk, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk, job.hidden_size);
            for (uint32_t row = r0; row < r1; ++row) {
                const uint8_t* d_data = slot + job.down_data_off + static_cast<size_t>(row) * row_data_bytes;
                const uint8_t* d_scale = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups;
                for (uint32_t b = 0; b < job.batch_toks; ++b) {
                    const float dv = nvfp4_row_dot_avx2(
                        d_data, d_scale,
                        inter_q8_even_.data() + b * num_groups * 8u,
                        inter_q8_odd_.data() + b * num_groups * 8u,
                        inter_bias12_.data() + b * num_groups,
                        inter_scales_.data() + b * num_groups,
                        num_groups);
                    job.batch_out_ptrs[b][row] += dv * (ds2 * job.weights[b]);
                }
            }
        }
    } else if (job.stage == 56) {
        // Stage 5A: Single-Barrier Fused x_quant + Stage 5 (Gate+Up+AVX2-SiLU+Inline 16-row q8_16 quant!) -> Stage 6 (Down+Accum)!
        // Parallelizes x_batch quantization across all threads (~0.025 ms vs 0.17 ms serial), cuts 80->40 barriers/round!
        const uint32_t num_groups_in = job.hidden_size >> 4;
        if (job.x_batch_f32 != nullptr) {
            while (true) {
                const uint32_t b = next_xq_.fetch_add(1u, std::memory_order_relaxed);
                if (b >= job.batch_toks) break;
                quantize_split_q8_16(job.x_batch_f32 + static_cast<size_t>(b) * job.hidden_size, job.hidden_size,
                                     x_q8_even_ + static_cast<size_t>(b) * num_groups_in * 8u,
                                     x_q8_odd_ + static_cast<size_t>(b) * num_groups_in * 8u,
                                     x_bias12_ + static_cast<size_t>(b) * num_groups_in,
                                     x_scales_ + static_cast<size_t>(b) * num_groups_in);
                xq_done_.fetch_add(1u, std::memory_order_acq_rel);
            }
            while (xq_done_.load(std::memory_order_acquire) < job.batch_toks) {
                _mm_pause();
            }
        }

        const uint32_t inter_groups = job.inter_size >> 4;  // 512 / 16 = 32 groups per expert
        const uint32_t total_chunks5 = job.num_experts * inter_groups;
        const uint32_t row_bytes_in = job.hidden_size >> 1;

        while (true) {
            const uint32_t chunk_id = next_work_.fetch_add(1u, std::memory_order_relaxed);
            if (chunk_id >= total_chunks5) break;

            const uint32_t u = chunk_id / inter_groups;
            const uint32_t g_idx = chunk_id % inter_groups;
            const uint32_t r0 = g_idx * 16u;
            const uint8_t* slot = job.host_slots[u];
            const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
            const uint32_t off = job.unique_off[u];
            const uint32_t cnt = job.unique_cnt[u];
            const __m256 v_gsc = _mm256_set1_ps(meta->gate_weight_scale2);
            const __m256 v_usc = _mm256_set1_ps(meta->up_weight_scale2);

            if (cnt == 1u) {
                const uint32_t tok = job.pair_tok[off];
                const int8_t* xe = x_q8_even_ + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int8_t* xo = x_q8_odd_ + static_cast<size_t>(tok) * num_groups_in * 8u;
                const int32_t* xb = x_bias12_ + static_cast<size_t>(tok) * num_groups_in;
                const float* xs = x_scales_ + static_cast<size_t>(tok) * num_groups_in;

                alignas(32) float g16[16], u16[16], sw16[16];
                for (uint32_t dr = 0; dr < 16u; dr += 2u) {
                    const uint32_t r = r0 + dr;
                    const uint8_t* g0 = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                    const uint8_t* gs0 = slot + job.gate_scale_off + static_cast<size_t>(r) * num_groups_in;
                    const uint8_t* u0 = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                    const uint8_t* us0 = slot + job.up_scale_off + static_cast<size_t>(r) * num_groups_in;
                    if (dr + 2u < 16u) {
                        _mm_prefetch(reinterpret_cast<const char*>(g0 + 2u * row_bytes_in), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(u0 + 2u * row_bytes_in), _MM_HINT_T0);
                    }
                    float out4[4];
                    nvfp4_row_dot4_avx2(g0, gs0, u0, us0,
                                        g0 + row_bytes_in, gs0 + num_groups_in,
                                        u0 + row_bytes_in, us0 + num_groups_in,
                                        xe, xo, xb, xs, num_groups_in, out4);
                    g16[dr] = out4[0];
                    u16[dr] = out4[1];
                    g16[dr + 1u] = out4[2];
                    u16[dr + 1u] = out4[3];
                }
                if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                    const float gsc = meta->gate_weight_scale2;
                    const float usc = meta->up_weight_scale2;
                    for (uint32_t dr = 0; dr < 16u; ++dr) {
                        sw16[dr] = apply_gated_swiglu_scalar(g16[dr] * gsc, u16[dr] * usc, job.gate_softcap, job.up_softcap);
                    }
                } else {
                    const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16), v_gsc);
                    const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16), v_usc);
                    const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16 + 8u), v_gsc);
                    const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16 + 8u), v_usc);
                    _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                    _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                }
                const size_t p_g = static_cast<size_t>(off) * inter_groups + g_idx;
                const size_t p_s = static_cast<size_t>(off) * inter_groups + avx2_group_slot(g_idx, inter_groups);
                quantize_one_group_q8_16(sw16,
                                         inter_q8_even_.data() + p_g * 8u,
                                         inter_q8_odd_.data() + p_g * 8u,
                                         inter_bias12_[p_s],
                                         inter_scales_[p_s]);
            } else {
                alignas(32) float g16[kMaxBatchTok][16];
                alignas(32) float u16[kMaxBatchTok][16];
                for (uint32_t dr = 0; dr < 16u; ++dr) {
                    const uint32_t r = r0 + dr;
                    const uint8_t* g_data = slot + job.gate_data_off + static_cast<size_t>(r) * row_bytes_in;
                    const uint8_t* g_scale = slot + job.gate_scale_off + static_cast<size_t>(r) * num_groups_in;
                    const uint8_t* u_data = slot + job.up_data_off + static_cast<size_t>(r) * row_bytes_in;
                    const uint8_t* u_scale = slot + job.up_scale_off + static_cast<size_t>(r) * num_groups_in;
                    if (dr + 1u < 16u) {
                        _mm_prefetch(reinterpret_cast<const char*>(g_data + row_bytes_in), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(u_data + row_bytes_in), _MM_HINT_T0);
                    }
                    float gv[kMaxBatchTok], uv[kMaxBatchTok];
                    nvfp4_row_dot2_multi_avx2(g_data, g_scale, u_data, u_scale,
                                              x_q8_even_, x_q8_odd_, x_bias12_, x_scales_,
                                              job.pair_tok + off, cnt, num_groups_in, gv, uv);
                    for (uint32_t k = 0; k < cnt; ++k) {
                        g16[k][dr] = gv[k];
                        u16[k][dr] = uv[k];
                    }
                }
                alignas(32) float sw16[16];
                for (uint32_t k = 0; k < cnt; ++k) {
                    if (job.gate_softcap > 0.0f || job.up_softcap > 0.0f) {
                        const float gsc = meta->gate_weight_scale2;
                        const float usc = meta->up_weight_scale2;
                        for (uint32_t dr = 0; dr < 16u; ++dr) {
                            sw16[dr] = apply_gated_swiglu_scalar(g16[k][dr] * gsc, u16[k][dr] * usc, job.gate_softcap, job.up_softcap);
                        }
                    } else {
                        const __m256 gv0 = _mm256_mul_ps(_mm256_load_ps(g16[k]), v_gsc);
                        const __m256 uv0 = _mm256_mul_ps(_mm256_load_ps(u16[k]), v_usc);
                        const __m256 gv1 = _mm256_mul_ps(_mm256_load_ps(g16[k] + 8u), v_gsc);
                        const __m256 uv1 = _mm256_mul_ps(_mm256_load_ps(u16[k] + 8u), v_usc);
                        _mm256_store_ps(sw16, _mm256_mul_ps(fast_silu_x8_avx2(gv0), uv0));
                        _mm256_store_ps(sw16 + 8u, _mm256_mul_ps(fast_silu_x8_avx2(gv1), uv1));
                    }
                    const size_t p_g = static_cast<size_t>(off + k) * inter_groups + g_idx;
                    const size_t p_s = static_cast<size_t>(off + k) * inter_groups + avx2_group_slot(g_idx, inter_groups);
                    quantize_one_group_q8_16(sw16,
                                             inter_q8_even_.data() + p_g * 8u,
                                             inter_q8_odd_.data() + p_g * 8u,
                                             inter_bias12_[p_s],
                                             inter_scales_[p_s]);
                }
            }
            phase5_done_.fetch_add(1u, std::memory_order_acq_rel);
        }

        // Wait briefly for all Phase-5 chunks (no OS wakeup, pure L1-cached atomic acquire!)
        while (phase5_done_.load(std::memory_order_acquire) < total_chunks5) {
            _mm_pause();
        }

        // Phase B (Stage 6): Deterministic u=0..num_experts-1 Down + Weighted Accumulate!
        // Arrow Lake (14 P+E threads): kChunk6=16 gives 128 chunks, eliminating E-core straggler tails.
        // Small homogeneous pools: 64-row chunks keep DDR4 row-buffer + prefetchers warm per expert.
        const uint32_t num_groups_down = inter_groups;
        const uint32_t row_bytes_down = job.inter_size >> 1;
        const uint32_t kChunk6 = (num_threads_ <= 6u) ? 64u : 16u;

        while (true) {
            const uint32_t r0 = next_work6_.fetch_add(kChunk6, std::memory_order_relaxed);
            if (r0 >= job.hidden_size) break;
            const uint32_t r1 = std::min(r0 + kChunk6, job.hidden_size);
            for (uint32_t b = 0; b < job.batch_toks; ++b) {
                std::memset(job.out_f32 + static_cast<size_t>(b) * job.hidden_size + r0, 0, (r1 - r0) * sizeof(float));
            }
            for (uint32_t u = 0; u < job.num_experts; ++u) {
                const uint8_t* slot = job.host_slots[u];
                const auto* meta = reinterpret_cast<const ExpertMetaPod*>(slot + job.meta_off);
                const float ds2 = meta->down_weight_scale2;
                const uint32_t off = job.unique_off[u];
                const uint32_t cnt = job.unique_cnt[u];

                if (cnt == 1u) {
                    const uint32_t tok = job.pair_tok[off];
                    const float w = ds2 * job.pair_w[off];
                    float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                    const int8_t* ie = inter_q8_even_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int8_t* io = inter_q8_odd_.data() + static_cast<size_t>(off) * num_groups_down * 8u;
                    const int32_t* ib = inter_bias12_.data() + static_cast<size_t>(off) * num_groups_down;
                    const float* is = inter_scales_.data() + static_cast<size_t>(off) * num_groups_down;

                    uint32_t row = r0;
                    for (; row + 3u < r1; row += 4u) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                        const uint8_t* s0 = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups_down;
                        if (row + 4u < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(d0 + 4u * row_bytes_down), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(d0 + 5u * row_bytes_down), _MM_HINT_T0);
                        }
                        float out4[4];
                        nvfp4_row_dot4_avx2(d0, s0,
                                            d0 + row_bytes_down, s0 + num_groups_down,
                                            d0 + 2u * row_bytes_down, s0 + 2u * num_groups_down,
                                            d0 + 3u * row_bytes_down, s0 + 3u * num_groups_down,
                                            ie, io, ib, is, num_groups_down, out4);
                        dst[row + 0u] += out4[0] * w;
                        dst[row + 1u] += out4[1] * w;
                        dst[row + 2u] += out4[2] * w;
                        dst[row + 3u] += out4[3] * w;
                    }
                    for (; row < r1; ++row) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                        const uint8_t* s0 = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups_down;
                        dst[row] += nvfp4_row_dot_avx2(d0, s0, ie, io, ib, is, num_groups_down) * w;
                    }
                } else {
                    uint32_t pair_indices[kMaxBatchTok];
                    for (uint32_t k = 0; k < cnt; ++k) pair_indices[k] = off + k;
                    uint32_t row = r0;
                    for (; row + 1u < r1; row += 2u) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                        const uint8_t* s0 = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups_down;
                        if (row + 2u < r1) {
                            _mm_prefetch(reinterpret_cast<const char*>(d0 + 2u * row_bytes_down), _MM_HINT_T0);
                        }
                        float v0[kMaxBatchTok], v1[kMaxBatchTok];
                        nvfp4_row_dot2_multi_avx2(d0, s0, d0 + row_bytes_down, s0 + num_groups_down,
                                                  inter_q8_even_.data(), inter_q8_odd_.data(),
                                                  inter_bias12_.data(), inter_scales_.data(),
                                                  pair_indices, cnt, num_groups_down, v0, v1);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            const uint32_t tok = job.pair_tok[off + k];
                            const float w = ds2 * job.pair_w[off + k];
                            float* dst = job.out_f32 + static_cast<size_t>(tok) * job.hidden_size;
                            dst[row] += v0[k] * w;
                            dst[row + 1u] += v1[k] * w;
                        }
                    }
                    for (; row < r1; ++row) {
                        const uint8_t* d0 = slot + job.down_data_off + static_cast<size_t>(row) * row_bytes_down;
                        const uint8_t* s0 = slot + job.down_scale_off + static_cast<size_t>(row) * num_groups_down;
                        for (uint32_t k = 0; k < cnt; ++k) {
                            const uint32_t p = off + k;
                            const uint32_t tok = job.pair_tok[p];
                            const float dv = nvfp4_row_dot_avx2(
                                d0, s0,
                                inter_q8_even_.data() + static_cast<size_t>(p) * num_groups_down * 8u,
                                inter_q8_odd_.data() + static_cast<size_t>(p) * num_groups_down * 8u,
                                inter_bias12_.data() + static_cast<size_t>(p) * num_groups_down,
                                inter_scales_.data() + static_cast<size_t>(p) * num_groups_down,
                                num_groups_down);
                            job.out_f32[static_cast<size_t>(tok) * job.hidden_size + row] +=
                                dv * (ds2 * job.pair_w[p]);
                        }
                    }
                }
            }
        }
    }
}

void CpuNvfp4Pool::run_grouped_misses(const uint8_t* const* unique_slots,
                                      const uint32_t* unique_off,
                                      const uint32_t* unique_cnt,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok,
                                      const float* pair_w,
                                      const float* x_batch,
                                      float* out_batch,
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
                                      CpuStageProfile* prof,
                                      float gate_softcap,
                                      float up_softcap) {
    if (num_unique == 0 || batch == 0) return;
    if (num_threads_ == 0) init(14);

    using Clock = std::chrono::steady_clock;
    const auto t0 = prof ? Clock::now() : Clock::time_point{};

    // 1. Setup fused job (x_batch quantized in parallel by all workers at entry of Stage 56!)
    cur_job_.host_slots = unique_slots;
    cur_job_.unique_off = unique_off;
    cur_job_.unique_cnt = unique_cnt;
    cur_job_.pair_tok = pair_tok;
    cur_job_.pair_w = pair_w;
    cur_job_.x_batch_f32 = x_batch;
    cur_job_.out_f32 = out_batch;
    cur_job_.batch_toks = batch;
    cur_job_.num_experts = num_unique;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    // 2. Single-barrier fused x_quant + Stage 5 (Gate+Up+SiLU+inline q8_16 quant) -> Stage 6 (Down+Accum)!
    dispatch_stage(56);

    if (prof) {
        const auto t2 = Clock::now();
        prof->calls += 1;
        prof->stage5_ms += std::chrono::duration<double, std::milli>(t2 - t0).count();
    }
}

void CpuNvfp4Pool::run_single_expert_batched(const uint8_t* host_slot,
                                             const float* const* x_ptrs,
                                             const float* weights,
                                             float* const* out_ptrs,
                                             uint32_t n_tok,
                                             uint32_t hidden_size,
                                             uint32_t inter_size,
                                             uint64_t gate_data_off,
                                             uint64_t gate_scale_off,
                                             uint64_t up_data_off,
                                             uint64_t up_scale_off,
                                             uint64_t down_data_off,
                                             uint64_t down_scale_off,
                                             uint64_t meta_off,
                                             float gate_softcap,
                                             float up_softcap) {
    if (n_tok == 0) return;
    if (num_threads_ == 0) init(10);

    const uint32_t x_groups = hidden_size >> 4;
    for (uint32_t b = 0; b < n_tok; ++b) {
        quantize_split_q8_16(x_ptrs[b], hidden_size,
                             x_q8_even_ + b * x_groups * 8u,
                             x_q8_odd_ + b * x_groups * 8u,
                             x_bias12_ + b * x_groups,
                             x_scales_ + b * x_groups);
    }

    cur_job_.single_slot = host_slot;
    cur_job_.weights = weights;
    cur_job_.batch_out_ptrs = out_ptrs;
    cur_job_.batch_toks = n_tok;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(3);

    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t b = 0; b < n_tok; ++b) {
        quantize_split_q8_16(inter_f32_.data() + b * inter_size, inter_size,
                             inter_q8_even_.data() + b * inter_groups * 8u,
                             inter_q8_odd_.data() + b * inter_groups * 8u,
                             inter_bias12_.data() + b * inter_groups,
                             inter_scales_.data() + b * inter_groups);
    }

    dispatch_stage(4);
}

void CpuNvfp4Pool::run_experts(const uint8_t* const* host_slots,
                               const float* weights,
                               uint32_t num_experts,
                               const float* x_f32,
                               float* out_f32,
                               uint32_t hidden_size,
                               uint32_t inter_size,
                               uint64_t gate_data_off,
                               uint64_t gate_scale_off,
                               uint64_t up_data_off,
                               uint64_t up_scale_off,
                               uint64_t down_data_off,
                               uint64_t down_scale_off,
                               uint64_t meta_off,
                               float gate_softcap,
                               float up_softcap) {
    if (num_experts == 0) {
        std::memset(out_f32, 0, static_cast<size_t>(hidden_size) * sizeof(float));
        return;
    }
    if (num_threads_ == 0) init(8);

    quantize_split_q8_16(x_f32, hidden_size, x_q8_even_, x_q8_odd_, x_bias12_, x_scales_);

    cur_job_.host_slots = host_slots;
    cur_job_.weights = weights;
    cur_job_.out_f32 = out_f32;
    cur_job_.num_experts = num_experts;
    cur_job_.hidden_size = hidden_size;
    cur_job_.inter_size = inter_size;
    cur_job_.gate_data_off = gate_data_off;
    cur_job_.gate_scale_off = gate_scale_off;
    cur_job_.up_data_off = up_data_off;
    cur_job_.up_scale_off = up_scale_off;
    cur_job_.down_data_off = down_data_off;
    cur_job_.down_scale_off = down_scale_off;
    cur_job_.meta_off = meta_off;
    cur_job_.gate_softcap = gate_softcap;
    cur_job_.up_softcap = up_softcap;

    dispatch_stage(1);

    const uint32_t inter_groups = inter_size >> 4;
    for (uint32_t k = 0; k < num_experts; ++k) {
        quantize_split_q8_16(inter_f32_.data() + k * inter_size, inter_size,
                             inter_q8_even_.data() + k * inter_groups * 8u,
                             inter_q8_odd_.data() + k * inter_groups * 8u,
                             inter_bias12_.data() + k * inter_groups,
                             inter_scales_.data() + k * inter_groups);
    }

    dispatch_stage(2);
}

}  // namespace extensa::ops
