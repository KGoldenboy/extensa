#pragma once

#include <cstdint>
#include <string>

namespace extensa::models::qwen4_moe {
struct DraftPosDist;
}  // namespace extensa::models::qwen4_moe

namespace extensa::models::qwen4_moe::kernels {

// Replicate BF16 token embeddings [batch, hidden] -> FP32 R[batch, hc, hidden].
bool replicate_embed_bf16_to_hc(const uint16_t* emb_bf16_dev,
                                float* R_dev,
                                uint32_t hidden,
                                uint32_t hc,
                                void* stream,
                                std::string& err,
                                uint32_t batch = 1);

// Per-stream RMSNorm (batched across `batch` tokens): xn[b, c, d] = RMSNorm(R[b, c], eps) * gamma[c, d].
bool rmsnorm_per_stream(const float* in_dev,
                        const float* gamma_dev,
                        float* out_dev,
                        uint32_t hidden,
                        uint32_t hc,
                        float eps,
                        void* stream,
                        std::string& err,
                        uint32_t batch = 1);

// Hyper-connection post-down SiLU: lo[i] = silu(lo[i] / hc).
bool gr_down_silu(float* lo_dev, uint32_t hc_lr, uint32_t hc, void* stream, std::string& err);

// Hyper-connection gated mix (batched): mixed[b, d] = (1/hc) * sum_c xn[b, c, d] * sigmoid(gate[b, c, d]).
bool gr_pre_gated_mix(const float* xn_dev,
                      const float* gate_dev,
                      float* mixed_dev,
                      uint32_t hidden,
                      uint32_t hc,
                      void* stream,
                      std::string& err,
                      uint32_t batch = 1);

// Hyper-connection residual write (batched): R[b, c, d] += block_out[b, d] * (2 * sigmoid(inject[b, c] / hc)).
bool gr_post_residual(float* R_dev,
                      const float* block_out_dev,
                      const float* inject_dev,
                      uint32_t hidden,
                      uint32_t hc,
                      void* stream,
                      std::string& err,
                      uint32_t batch = 1);

// Fused residual write + next per-stream RMSNorm (eliminates 79 launches & redundant R reads!):
//   R[b, c, d] += block_out[b, d] * (2 * sigmoid(inject[b, c] / hc))
//   xn[b, c, d] = RMSNorm(R[b, c], eps) * next_gamma[c, d]
bool gr_post_residual_rmsnorm(float* R_dev,
                              const float* block_out_dev,
                              const float* inject_dev,
                              const float* next_gamma_dev,
                              float* xn_out_dev,
                              uint32_t hidden,
                              uint32_t hc,
                              float eps,
                              void* stream,
                              std::string& err,
                              uint32_t batch = 1);

// Dequantize 2048 FP8-E4M3 bytes * weight_scale -> FP32 [2048].
bool ple_dequant_fp8(const uint8_t* raw_fp8_dev,
                     float weight_scale,
                     float* out_f32_dev,
                     uint32_t count,
                     void* stream,
                     std::string& err);

// PLE signed-sqrt gate + broadcast:
//   s_c = (1/sqrt(H)) * dot(key[c], query[c])
//   g_c = sigmoid(sign(s_c) * sqrt(max(|s_c|, 1e-6)))
//   gated[c, d] = val[d] * g_c
bool ple_gate_broadcast(const float* key_dev,
                        const float* query_dev,
                        const float* val_dev,
                        float* gated_dev,
                        uint32_t hidden,
                        uint32_t hc,
                        void* stream,
                        std::string& err,
                        uint32_t batch = 1);

// PLE dilated conv1d (kernel=4, dilation=3, 9-row history) + SiLU + in-place R residual + history shift.
// hist_dev layout: [hc_dim, 9] (channel-major, 9 oldest-to-newest normalized history slots).
bool ple_dilated_conv_residual(float* hist_dev,
                               const float* norm_dev,
                               const float* conv_w_dev,
                               const float* gated_dev,
                               float* R_dev,
                               uint32_t hc_dim,
                               void* stream,
                               std::string& err);

// Batched PLE dilated conv1d + residual across `batch` tokens in ONE launch (9-slot history held in registers!).
// If snap_base_dev != nullptr, writes post-step-t 9-slot history directly into
//   snap_base_dev + t * snap_stride_bytes + ple_small_off_bytes for t = 0..batch-2 (zero D2D copies!).
bool ple_dilated_conv_residual_window(float* hist_dev,
                                      const float* norm_dev,
                                      const float* conv_w_dev,
                                      const float* gated_dev,
                                      float* R_dev,
                                      uint32_t hc_dim,
                                      uint32_t batch,
                                      void* stream,
                                      std::string& err,
                                      uint8_t* snap_base_dev = nullptr,
                                      uint64_t snap_stride_bytes = 0,
                                      uint64_t ple_small_off_bytes = 0,
                                      bool write_hist = true,
                                      uint32_t branch_split = 0u);

// Stage 4 R4: Commit `accepted` pre-conv norm rows into immutable PLE 9-slot history in 1 launch (~1 us).
// When branch_b_start > 0, commits rows [0, branch_b_start .. branch_b_start + accepted - 2].
bool ple_commit_hist_window(float* hist_dev,
                            const float* verify_ple_norm_dev,
                            uint32_t accepted,
                            uint32_t hc_dim,
                            void* stream,
                            std::string& err,
                            uint32_t branch_b_start = 0u);

// GDN 4-tap causal conv1d + SiLU + 3-step history update.
// hist_dev layout: [channels, 3] (channel-major, oldest to newest).
bool gdn_conv_silu(float* hist_dev,
                   const float* qkv_in_dev,
                   const float* conv_w_dev,
                   float* qkv_out_dev,
                   uint32_t channels,
                   void* stream,
                   std::string& err);

// Batched GDN 4-tap causal conv1d + SiLU + 3-step history update across `batch` tokens in ONE launch.
// If snap_base_dev != nullptr, also writes post-step-t history directly into
//   snap_base_dev + t * snap_stride_bytes + conv_small_off_bytes for t = 0..batch-2 (zero D2D copies!).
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
                          bool write_hist = true,
                          uint32_t branch_split = 0u);

// 2D-parallel 4-tap causal conv1d + SiLU + 3-step history update for prefill (bit-exact with gdn_conv_silu_window).
// Requires qkv_in_dev != qkv_out_dev (falls back to gdn_conv_silu_window if in-place).
bool gdn_conv_silu_prefill_par(float* hist_dev,
                               const float* qkv_in_dev,
                               const float* conv_w_dev,
                               float* qkv_out_dev,
                               uint32_t batch,
                               uint32_t channels,
                               void* stream,
                               std::string& err,
                               bool write_hist = true);

// Stage 4 R4: Commit `accepted` pre-conv QKV rows into ALL 30 immutable GDN 3-slot conv histories in 1 launch (~3 us).
// When branch_b_start > 0, commits rows [0, branch_b_start .. branch_b_start + accepted - 2].
bool gdn_commit_conv_hist_all_layers(float* hist_base_dev,
                                     uint64_t hist_layer_stride_floats,
                                     const float* verify_conv_in_dev,
                                     uint32_t num_gdn_layers,
                                     uint32_t max_window,
                                     uint32_t accepted,
                                     uint32_t channels,
                                     void* stream,
                                     std::string& err,
                                     uint32_t branch_b_start = 0u);

// GDN preprocess: L2-norm Q [h_k, d] and K [h_k, d], beta = sigmoid(beta), gate = softplus(alpha + dt_bias) * a_negexp.
bool gdn_preprocess(float* q_dev,
                    float* k_dev,
                    const float* alpha_dev,
                    const float* beta_in_dev,
                    const float* dt_bias_dev,
                    const float* a_negexp_dev,
                    float* gate_out_dev,
                    float* beta_out_dev,
                    uint32_t h_k,
                    uint32_t h_v,
                    uint32_t head_dim,
                    float eps,
                    void* stream,
                    std::string& err);

// Batched GDN preprocess across `batch` tokens in ONE launch.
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
                           std::string& err);

// GDN recurrent state update (FP32 state [h_v, S, S] where S=128).
// Uses raw safetensors head pairing: qh = head / (h_v / h_k).
bool gdn_recurrent_step(float* state_dev,
                        const float* q_dev,
                        const float* k_dev,
                        const float* v_dev,
                        const float* gate_dev,
                        const float* beta_dev,
                        float* attn_out_dev,
                        uint32_t h_k,
                        uint32_t h_v,
                        void* stream,
                        std::string& err);

// Batched coalesced GDN recurrent window: 1 block/head (128x4 threads), keeps FP32 state [h_v, 128, 128]
// in registers with 100% coalesced 128B GDDR7 loads/stores across all `batch` tokens!
// qkv_dev: [batch, qkv_stride] (Q at +0, K at +key_dim, V at +2*key_dim), gate/beta: [batch, h_v].
// If out_dev == nullptr (rollback replay mode), skips writing attention outputs.
// If z_dev != nullptr && gamma_dev != nullptr, fuses RMSNorm(o) * gamma * sigmoid(z) directly into out_dev
// (supports in-place z_dev == out_dev!).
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
                          const float* z_dev = nullptr,
                          const float* gamma_dev = nullptr,
                          float eps = 1e-6f,
                          bool write_state = true,
                          float* raw_out_scratch_dev = nullptr,
                          uint32_t branch_split = 0u);

// Single-launch 4-CTA/head ReplaySSM deferred commit across ALL `num_gdn_layers` contiguous FP32 GDN states!
// Grid: (4 * h_v, num_gdn_layers) = 3,840 blocks of (32, 4) threads -> 100% coalesced 128B warp loads/stores,
// zero 26-SM wave tail, replaces 30 separate rollback launches + eliminates the 60 MiB verify GDN snapshot!
// When branch_b_start > 0, commits rows [0, branch_b_start .. branch_b_start + accepted - 2].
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
                           uint32_t branch_b_start = 0u);

// GDN output RMSNorm (gamma WITHOUT +1) * sigmoid(z), batched across `batch` tokens.
bool gdn_out_norm_gate(const float* attn_dev,
                       const float* z_dev,
                       const float* gamma_dev,
                       float* out_dev,
                       uint32_t h_v,
                       uint32_t head_dim,
                       float eps,
                       void* stream,
                       std::string& err,
                       uint32_t batch = 1);

// Required scratch buffer size (bytes, 256-byte aligned sub-buffers) for Chunk-64 WY GDN prefill.
// At batch=256, h_v=32: 9,437,696 bytes (~9.00 MiB), fitting inside forward_prefill_gpu's idle 16 MiB d_m_moe_inter.
uint64_t gdn_wy_prefill_scratch_bytes(uint32_t batch, uint32_t h_v = 32u);

// Chunk-64 32x32 Schur-Complement WY GDN prefill stage 1 (prep):
// Fuses L2-norm of Q/K, gate/beta calculation, intra-chunk causal M_qk, parallel 32x32 Schur-complement
// inversion T = (I + A)^-1, and WY factors W_chunk / U_tilde into `scratch_dev`.
// Inputs: post-conv FP32 qkv_dev [batch, qkv_stride], raw alpha_dev / beta_in_dev [batch, h_v],
//         dt_bias_dev / a_negexp_dev [h_v]. Head dim must be 128.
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
                 std::string& err);

// Chunk-64 WY GDN prefill stage 2 (state carry & output):
// Consumes `scratch_dev` produced by gdn_wy_prep, carries FP32 state_dev [h_v, 128(K), 128(V)] in registers
// across all chunks (coalesced SMEM transpose on load/store), and writes raw FP32 output [batch, h_v * 128].
// If out_dev == nullptr, skips writing output (state-only update); if write_state == false, leaves state_dev unmodified.
bool gdn_wy_state_and_out(float* state_dev,
                          const void* scratch_dev,
                          float* out_dev,
                          uint32_t batch,
                          uint32_t h_v,
                          void* stream,
                          std::string& err,
                          bool write_state = true);

// End-to-end Chunk-64 WY GDN prefill: gdn_wy_prep + gdn_wy_state_and_out + optional gdn_out_norm_gate.
// If z_dev != nullptr && gamma_dev != nullptr && out_dev != nullptr, applies RMSNorm(o) * gamma * sigmoid(z)
// into out_dev (supports in-place z_dev == out_dev when raw_out_scratch_dev != nullptr).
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
                    const float* z_dev = nullptr,
                    const float* gamma_dev = nullptr,
                    float eps = 1e-6f,
                    bool write_state = true,
                    float* raw_out_scratch_dev = nullptr);

#ifdef __CUDACC__
#define EXTENSA_QSA_HD __host__ __device__
#else
#define EXTENSA_QSA_HD
#endif

// QSA KV cache + Indexer Layout (1,024 tokens per page across all 10 QSA layers):
//   Mode 0 (legacy INT8 + FP32 idx, default for standalone unit tests when q4_kv=false, idx_fp8=false):
//     K_i8:       1024 * 2 * 256       =   524,288 B  (off 0)
//     K_scales:   1024 * 2 * 4 * 2     =    16,384 B  (off 524,288)
//     V_i8:       1024 * 2 * 256       =   524,288 B  (off 540,672)
//     V_scales:   1024 * 2 * 4 * 2     =    16,384 B  (off 1,064,960)
//     idx_pooled: 256 * 128 * 4        =   131,072 B  (off 1,081,344)
//     Per-layer stride: 1,212,416 B; 10 QSA layers = 12,124,160 B (11.56 MiB <= 7 expert slots).
//   Mode 1 (INT8 KV + group-4 FP8-E4M3 + FP16 scale K_idx, engine default --kv-mode int8):
//     K_i8/K_sc/V_i8/V_sc identical; idx_fp8 = 256 * (128 + 2) = 33,280 B (off 1,081,344)
//     Per-layer stride: 1,114,624 B; 10 QSA layers = 11,146,240 B (10.63 MiB <= 7 expert slots).
//   Mode 2 (Sign-Magnitude Group-32 INT4 KV + FP8-E4M3 K_idx, --kv-mode int4):
//     K_i4:       1024 * 2 * 128       =   262,144 B  (off 0)
//     K_scales:   1024 * 2 * 8 * 2     =    32,768 B  (off 262,144)
//     V_i4:       1024 * 2 * 128       =   262,144 B  (off 294,912)
//     V_scales:   1024 * 2 * 8 * 2     =    32,768 B  (off 557,056)
//     idx_fp8:    256 * (128 + 2)      =    33,280 B  (off 589,824)
//     Per-layer stride: 623,104 B; 10 QSA layers = 6,231,040 B (5.94 MiB <= 4 expert slots!).
// When kv.pages == nullptr, QSA kernels fall back to legacy flat buffers (used by standalone unit tests).
struct QsaKvView {
    static constexpr uint32_t kPageShift = 10u;
    static constexpr uint32_t kPageTokens = 1u << kPageShift;       // 1,024 tokens / page
    static constexpr uint32_t kPageMask = kPageTokens - 1u;         // 1,023
    static constexpr uint32_t kPageIdxShift = kPageShift - 2u;      // 8 (256 pooled-k blocks / page)
    static constexpr uint32_t kPageIdxMask = (1u << kPageIdxShift) - 1u;
    // Legacy INT8 + FP32 pooled-k page layout
    static constexpr uint64_t kKDataOff = 0ull;
    static constexpr uint64_t kKScaleOff = 524288ull;
    static constexpr uint64_t kVDataOff = 540672ull;
    static constexpr uint64_t kVScaleOff = 1064960ull;
    static constexpr uint64_t kIdxPoolOff = 1081344ull;
    static constexpr uint64_t kLayerStride = 1212416ull;
    static constexpr uint64_t kPageBytes = 10ull * kLayerStride;    // 12,124,160 B
    static constexpr uint32_t kSlotsPerPage = 7u;                   // 7 * 1,769,728 = 12,388,096 B
    // Legacy Stage 6B FP32 VRAM pooled-k page layout (1.25 MiB/page; 4 pages <= 3 expert slots)
    static constexpr uint64_t kIdxLayerStride = 131072ull;          // 256 * 128 * 4 B
    static constexpr uint64_t kIdxPageBytes = 10ull * kIdxLayerStride;  // 1,310,720 B
    static constexpr uint32_t kIdxPagesPerChunk = 4u;
    static constexpr uint32_t kIdxSlotsPerChunk = 3u;
    // Compressed group-4 FP8-E4M3 + FP16 scale pooled-k layout (~0.32 MiB/1K page; 5 pages <= 1 expert slot!)
    static constexpr uint64_t kIdxFp8DataBytes = 32768ull;          // 256 * 128 B
    static constexpr uint64_t kIdxFp8ScaleOff = 32768ull;           // 256 * 2 B (FP16)
    static constexpr uint64_t kIdxFp8LayerStride = 33280ull;        // 32,768 + 512 B (256B aligned)
    static constexpr uint64_t kIdxFp8PageBytes = 10ull * kIdxFp8LayerStride;  // 332,800 B (~0.32 MiB)
    static constexpr uint32_t kIdxFp8PagesPerChunk = 5u;            // 5 * 332,800 = 1,664,000 B <= 1 expert slot!
    static constexpr uint32_t kIdxFp8SlotsPerChunk = 1u;
    // INT8 KV + compressed FP8 pooled-k layout (10.63 MiB/1K page <= 7 expert slots)
    static constexpr uint64_t kI8Fp8LayerStride = 1114624ull;       // 1,081,344 + 33,280 B (256B aligned)
    static constexpr uint64_t kI8Fp8PageBytes = 10ull * kI8Fp8LayerStride;    // 11,146,240 B
    // Sign-Magnitude Group-32 INT4 KV + compressed FP8 pooled-k layout (5.94 MiB/1K page <= 4 expert slots!)
    static constexpr uint64_t kQ4KDataOff = 0ull;
    static constexpr uint64_t kQ4KScaleOff = 262144ull;             // 1024 * 2 * 128 B
    static constexpr uint64_t kQ4VDataOff = 294912ull;              // + 1024 * 2 * 8 * 2 B
    static constexpr uint64_t kQ4VScaleOff = 557056ull;             // + 1024 * 2 * 128 B
    static constexpr uint64_t kQ4IdxPoolOff = 589824ull;            // + 1024 * 2 * 8 * 2 B
    static constexpr uint64_t kQ4LayerStride = 623104ull;           // 589,824 + 33,280 B (256B aligned)
    static constexpr uint64_t kQ4PageBytes = 10ull * kQ4LayerStride;// 6,231,040 B (5.94 MiB <= 4 expert slots!)
    static constexpr uint32_t kQ4SlotsPerPage = 4u;                 // 4 * 1,769,728 = 7,078,912 B
    // Tuning constants for 26 SMs (RTX 5060)
    static constexpr uint32_t kIdxSplits = 26u;
    static constexpr uint32_t kSparseSplits = 16u;
    static constexpr uint32_t kSplitStrideFloats = 258u;            // (m, l, o[256]) per (step, qh, split)

    EXTENSA_QSA_HD inline constexpr uint64_t layer_stride() const {
        return q4_kv ? kQ4LayerStride : (idx_fp8 ? kI8Fp8LayerStride : kLayerStride);
    }
    EXTENSA_QSA_HD inline constexpr uint64_t page_bytes() const {
        return q4_kv ? kQ4PageBytes : (idx_fp8 ? kI8Fp8PageBytes : kPageBytes);
    }
    EXTENSA_QSA_HD inline constexpr uint32_t slots_per_page() const {
        return q4_kv ? kQ4SlotsPerPage : kSlotsPerPage;
    }
    EXTENSA_QSA_HD inline constexpr uint64_t idx_pool_off() const {
        return q4_kv ? kQ4IdxPoolOff : kIdxPoolOff;
    }
    EXTENSA_QSA_HD inline constexpr uint64_t idx_layer_stride() const {
        return idx_fp8 ? kIdxFp8LayerStride : kIdxLayerStride;
    }
    EXTENSA_QSA_HD inline constexpr uint64_t idx_page_bytes() const {
        return idx_fp8 ? kIdxFp8PageBytes : kIdxPageBytes;
    }
    EXTENSA_QSA_HD inline constexpr uint32_t idx_pages_per_chunk() const {
        return idx_fp8 ? kIdxFp8PagesPerChunk : kIdxPagesPerChunk;
    }
    EXTENSA_QSA_HD inline constexpr uint32_t idx_slots_per_chunk() const {
        return idx_fp8 ? kIdxFp8SlotsPerChunk : kIdxSlotsPerChunk;
    }

    uint8_t* const* pages{nullptr};
    uint32_t layer_idx{0};
    uint8_t* const* idx_pages{nullptr};  // Non-null entry -> compact VRAM pooled-k page for spilled host KV page!
    bool q4_kv{false};                   // True -> Sign-Magnitude Group-32 INT4 KV (4 expert slots/1K page)
    bool idx_fp8{false};                 // True -> Group-4 FP8-E4M3 + FP16 scale K_idx (~0.32 MiB/1K page)
};
#undef EXTENSA_QSA_HD

// QSA prep: extract Q from q_full [h_q, 2, head_dim], RMSNorm Q & K, apply partial RoPE (n_rot=64),
// quantize K and V to lossless INT8 (scale per 64) and write into KV cache at slot `pos`.
bool qsa_prep_qkv_rope_i8(const float* q_full_dev,
                          const float* k_in_dev,
                          const float* v_in_dev,
                          const float* q_norm_dev,
                          const float* k_norm_dev,
                          float* q_out_dev,
                          int8_t* k_cache_i8_dev,
                          uint16_t* k_scales_f16_dev,
                          int8_t* v_cache_i8_dev,
                          uint16_t* v_scales_f16_dev,
                          int32_t pos,
                          uint32_t h_q,
                          uint32_t h_kv,
                          uint32_t head_dim,
                          uint32_t n_rot,
                          float eps,
                          double rope_theta,
                          void* stream,
                          std::string& err,
                          QsaKvView kv = {},
                          int32_t rope_delta = 0);

// QSA MQA Indexer key append: pools every 4 raw indexer keys [128] -> mean -> RMSNorm -> RoPE(4*b) -> pooled_k[b, 128].
bool qsa_indexer_append_k(const float* idx_k_raw_dev,
                          const float* idx_k_ln_dev,
                          float* idx_tail_3x128_dev,
                          float* idx_pooled_k_dev,
                          int32_t pos,
                          uint32_t idx_dim,
                          uint32_t n_rot,
                          float eps,
                          double rope_theta,
                          void* stream,
                          std::string& err,
                          QsaKvView kv = {},
                          int32_t rope_delta = 0);

// QSA MQA Indexer score & select top-K blocks when seq_len > budget (2048):
//   Normalizes idx_q [4, 128] + RoPE(pos), computes ReLU-sum block scores over all n_blocks = seq_len / 4,
//   selects top blocks + tail cells -> writes selected cell indices into out_cells_dev[0..n_selected-1].
bool qsa_indexer_select(const float* idx_q_raw_dev,
                        const float* idx_q_ln_dev,
                        const float* idx_pooled_k_dev,
                        float* block_scores_dev,
                        int32_t* out_cells_dev,
                        int32_t pos,
                        int32_t budget,
                        uint32_t idx_heads,
                        uint32_t idx_dim,
                        uint32_t n_rot,
                        float eps,
                        double rope_theta,
                        void* stream,
                        std::string& err,
                        QsaKvView kv = {},
                        int32_t rope_delta = 0,
                        const int32_t* mrope_pos_3d_all_dev = nullptr);

// Exact causal GQA decode over INT8 KV cache + fused sigmoid output gate from q_full[h, 1, d].
// If selected_cells_dev == nullptr, attends to all cells [0, seq_len).
// Otherwise attends to the `n_selected` sparse cell indices in selected_cells_dev[0..n_selected-1].
bool qsa_gqa_decode_i8_gated(const float* q_dev,
                             const int8_t* k_cache_i8_dev,
                             const uint16_t* k_scales_f16_dev,
                             const int8_t* v_cache_i8_dev,
                             const uint16_t* v_scales_f16_dev,
                             const float* q_full_dev,
                             const int32_t* selected_cells_dev,
                             float* out_dev,
                             int32_t n_cells,
                             uint32_t h_q,
                             uint32_t h_kv,
                             uint32_t head_dim,
                             void* stream,
                             std::string& err,
                             QsaKvView kv = {},
                             float* split_scratch_dev = nullptr,
                             uint32_t split_scratch_floats = 0u);

// Batched QSA prep across `batch` tokens in ONE launch: writes q_out[t, h_q, head_dim] and appends K/V at base_pos+t.
bool qsa_prep_qkv_rope_i8_window(const float* q_full_dev,
                                 const float* k_in_dev,
                                 const float* v_in_dev,
                                 const float* q_norm_dev,
                                 const float* k_norm_dev,
                                 float* q_out_dev,
                                 int8_t* k_cache_i8_dev,
                                 uint16_t* k_scales_f16_dev,
                                 int8_t* v_cache_i8_dev,
                                 uint16_t* v_scales_f16_dev,
                                 int32_t base_pos,
                                 uint32_t batch,
                                 uint32_t h_q,
                                 uint32_t h_kv,
                                 uint32_t head_dim,
                                 uint32_t n_rot,
                                 float eps,
                                 double rope_theta,
                                 void* stream,
                                 std::string& err,
                                 QsaKvView kv = {},
                                 uint32_t branch_split = 0u,
                                 int32_t rope_delta = 0,
                                 const int32_t* mrope_pos_3d_all_dev = nullptr);

// Batched QSA MQA Indexer key append across `batch` tokens in ONE launch (+ inline verify idx_tail snapshot!).
// When branch_split > 0, only tokens [0..branch_split-1] write into pooled_k/tail during verify, while
// optional `save_k_raw_dev [batch, idx_dim]` stores raw keys so a winning Branch B commits cleanly!
bool qsa_indexer_append_k_window(const float* idx_qk_dev,
                                 uint32_t idx_qk_stride,
                                 uint32_t idx_k_off,
                                 const float* idx_k_ln_dev,
                                 float* idx_tail_3x128_dev,
                                 float* idx_pooled_k_dev,
                                 int32_t base_pos,
                                 uint32_t batch,
                                 uint32_t idx_dim,
                                 uint32_t n_rot,
                                 float eps,
                                 double rope_theta,
                                 uint8_t* snap_base_dev,
                                 uint64_t snap_stride_bytes,
                                 uint64_t idx_tail_small_off_bytes,
                                 void* stream,
                                 std::string& err,
                                 QsaKvView kv = {},
                                 uint32_t branch_split = 0u,
                                 float* save_k_raw_dev = nullptr,
                                 int32_t rope_delta = 0,
                                 const int32_t* mrope_pos_3d_all_dev = nullptr);

// Compact winning Branch B INT8 K/V + scales from physical slots [base_pos + branch_b_start + k] down to
// [base_pos + 1 + k] (k = 0..n_move-1) for one QSA layer (1 launch, <2 us!).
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
                             QsaKvView kv = {});

// Batched QSA MQA Indexer score & select top-K blocks across `batch` tokens in ONE launch!
// For each token t in [0..batch-1] with cur_pos = base_pos + t: if cur_pos + 1 > budget,
// writes exact selected cell indices into out_cells_batch[t * budget ..].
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
                               QsaKvView kv = {},
                               uint32_t branch_split = 0u,
                               int32_t rope_delta = 0,
                               const int32_t* mrope_pos_3d_all_dev = nullptr);

// Batched exact causal GQA decode over INT8 KV cache + fused sigmoid output gate across `batch` tokens.
// Supports both dense (selected_cells_batch == nullptr or seq_len <= budget) and sparse (seq_len > budget)!
bool qsa_gqa_decode_i8_gated_window(const float* q_dev,
                                    const int8_t* k_cache_i8_dev,
                                    const uint16_t* k_scales_f16_dev,
                                    const int8_t* v_cache_i8_dev,
                                    const uint16_t* v_scales_f16_dev,
                                    const float* q_full_dev,
                                    float* out_dev,
                                    int32_t base_pos,
                                    uint32_t batch,
                                    uint32_t h_q,
                                    uint32_t h_kv,
                                    uint32_t head_dim,
                                    void* stream,
                                    std::string& err,
                                    const int32_t* selected_cells_batch = nullptr,
                                    int32_t budget = 0,
                                    QsaKvView kv = {},
                                    float* split_scratch_dev = nullptr,
                                    uint32_t branch_split = 0u,
                                    uint32_t split_scratch_floats = 0u);

// MoE router (batched across `batch` tokens): softmax over 256 logits, top-8, renormalized to sum to 1.
bool moe_router_top8(const float* logits_dev,
                     int32_t* ids_dev,
                     float* weights_dev,
                     void* stream,
                     std::string& err,
                     uint32_t batch = 1);

// Stage 5B: Device-side MoE GPU-hit route planner (1 CTA x 256 threads, ~2 us, ZERO host sync!).
// Reads router_ids[batch, 8], router_weights[batch, 8], and layer_expert_to_slot[256] directly in VRAM,
// and populates grouped GPU hit metadata + *out_num_unique_hits_dev so nvfp4_experts_batch_grouped
// launches immediately behind shared_expert with zero ev_router_ host round-trip!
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
                          std::string& err);

// Shared expert SwiGLU: inter[i] = silu(gate[i]) * up[i].
bool swiglu(const float* gate_dev, const float* up_dev, float* out_dev, uint32_t n, void* stream, std::string& err);

// Combine GPU routed output (optional if has_gpu_hits=false), CPU routed output (optional if cpu_out_dev=nullptr),
// and sigmoid(shared_gate[0]) * shared_out[d] into routed_out_dev[d].
bool add_gated_shared(float* routed_out_dev,
                      const float* shared_out_dev,
                      const float* shared_gate_scalar_dev,
                      uint32_t hidden,
                      void* stream,
                      std::string& err,
                      const float* cpu_out_dev = nullptr,
                      bool has_gpu_hits = true);

// Batched combine GPU hits + CPU misses + gated shared expert across `batch <= 32` tokens in ONE launch!
bool add_gated_shared_batch(float* routed_out_dev,
                            const float* shared_out_dev,
                            const float* shared_gate_scalars_dev,
                            const float* cpu_out_dev,
                            uint32_t has_gpu_mask,
                            uint32_t has_cpu_mask,
                            uint32_t hidden,
                            uint32_t batch,
                            void* stream,
                            std::string& err);

// Fast GPU argmax over vocab logits -> single int32_t token ID on device.
bool argmax_f32(const float* logits_dev, uint32_t n, int32_t* out_idx_dev, void* stream, std::string& err);

// Multi-CTA batched GPU argmax over `batch` rows of `vocab` logits (64 tiles/row across all SMs).
// `scratch_dev` needs >= batch * 64 * 8 bytes (e.g., 4 KB for batch=8).
bool argmax_batch_f32(const float* logits_dev,
                      uint32_t batch,
                      uint32_t vocab,
                      void* scratch_dev,
                      int32_t* out_ids_dev,
                      void* stream,
                      std::string& err);

// Multi-CTA batched GPU top-K extraction (top_k <= 64, 64 tiles/row, warp ballot-filtered bitonic merge).
// Eliminates 8 MB pageable logits D2H + CPU nth_element on sampled (temp > 0) decode!
// `scratch_dev` needs >= batch * 64 * 64 * 8 bytes (256 KB for batch=8).
bool topk_batch_f32(const float* logits_dev,
                    uint32_t batch,
                    uint32_t vocab,
                    uint32_t top_k,
                    void* scratch_dev,
                    int32_t* out_ids_dev,
                    float* out_vals_dev,
                    void* stream,
                    std::string& err);

// SPEC-09 §3.2: On-GPU exact sequential-equivalent repetition penalty across `batch` verify rows!
// `pen_ids_dev[0..n_pen-1]` must contain UNIQUE token IDs in [0, vocab); `pen_counts_dev[i]` is the base occurrence
// count in recent_tokens (may be 0 for tokens appearing only in `draft_ids_dev`).
// For row r in [0..batch-1], adds occurrences in `draft_ids_dev[0..min(r, n_draft)-1]` and applies `/ rp` or `* rp`
// that many times, bit-exact with sequential host penalty application.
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
                                    std::string& err);

struct alignas(16) VerifyAcceptResult {
    uint32_t matched_drafts{0};
    uint32_t accepted{1};
    int32_t bonus_tok{-1};
    uint32_t stopped_on_eos{0};
    float pos0_entropy{0.0f};
    uint32_t has_ov_grid{0};
    float ov_grid[6]{};  // counterfactual sum min(p_0, q_0(beta_m)) for beta in {0.45,0.55,0.65,0.75,0.85,0.95}
    uint32_t pad[2]{};
};

// Stage 2 On-GPU Exact Stochastic Verification (Token-Level Leviathan-Chen OR Sun et al. Block Verification):
// Consumes GPU top-K target logits (`tk_ids_dev`, `tk_vals_dev`) and VRAM `draft_dists_dev` (or point-mass
// `draft_ids_dev` when `has_stoch_draft == false`), runs exact temperature + top-p + duplicate-ID-summed
// acceptance/residual/bonus + EOS stop + 6-grid counterfactual overlap telemetry in 1 CTA (~4 us)!
bool verify_accept_stochastic_batch(const int32_t* tk_ids_dev,
                                    const float* tk_vals_dev,
                                    uint32_t V,
                                    uint32_t eff_k,
                                    const int32_t* draft_ids_dev,
                                    const extensa::models::qwen4_moe::DraftPosDist* draft_dists_dev,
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
                                    std::string& err);

// Unit-test helper: evaluate device philox_u01 across N (seed, pos, purpose) tuples.
bool test_philox_u01_gpu(uint64_t seed,
                         const uint32_t* pos_dev,
                         const uint32_t* purpose_dev,
                         uint32_t count,
                         float* out_u01_dev,
                         void* stream,
                         std::string& err);

}  // namespace extensa::models::qwen4_moe::kernels
