#pragma once

#include "extensa/models/inkling2_mini/shape.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::inkling2_mini::kernels {

// Convert BF16 [batch, hidden] embedding rows -> RMSNorm(embed_norm) FP32 [batch, hidden].
bool embed_norm_batch(const uint16_t* emb_bf16_dev,
                      const uint16_t* norm_w_bf16_dev,
                      float* out_f32_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

// RMSNorm along last dim (`width`, in groups of `group_size`):
// If weight_bf16_dev == nullptr, performs RMSNorm without gamma.
bool rmsnorm_batch(const float* x_dev,
                   const uint16_t* weight_bf16_dev,
                   float* out_dev,
                   uint32_t batch,
                   uint32_t width,
                   uint32_t group_size,
                   float eps,
                   void* stream,
                   std::string& err);

// AttnRes depth attention over [blocks[0..n_blocks-1], partial] with F32 query[hidden].
// blocks layout: [batch, kMaxAttnResBlocks, hidden]
bool depth_attn_batch(const float* blocks_dev,
                      uint32_t n_blocks,
                      const float* partial_dev,
                      const float* query_f32_dev,
                      float* out_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

// Copy partial_dev [batch, hidden] into blocks_dev[b, slot_idx, :].
bool store_block_batch(const float* src_dev,
                       float* blocks_dev,
                       uint32_t slot_idx,
                       uint32_t batch,
                       void* stream,
                       std::string& err);

// Extract blocks_dev[b, slot_idx, :] into dst_dev [batch, hidden].
bool extract_block_batch(const float* blocks_dev,
                         uint32_t slot_idx,
                         float* dst_dev,
                         uint32_t batch,
                         void* stream,
                         std::string& err);

// Cross-pass controller prep:
//   msg = depth_attn([saved, prior_last], cp_query)
//   cat = [rmsnorm_nogamma(x), rmsnorm_nogamma(msg)]  (shape [batch, 2 * hidden])
bool controller_prep_batch(const float* x_dev,
                           const float* saved_dev,
                           const float* prior_last_dev,
                           const float* cp_query_f32_dev,
                           float* out_msg_dev,
                           float* out_cat_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err);

// Cross-pass controller merge:
//   out = (1 - tanh(f)) * x + tanh(g) * msg
bool controller_merge_batch(const float* x_dev,
                            const float* msg_dev,
                            const float* forget_dev,
                            const float* gain_dev,
                            float* out_dev,
                            uint32_t batch,
                            void* stream,
                            std::string& err);

// Static 4-tap short convolution with 16-slot ring buffer:
//   out[b, c] = (w0*h_{p-3} + w1*h_{p-2} + w2*h_{p-1} + w3*cur + cur) * (1 / sqrt(5))
bool static_sconv_batch(const float* x_dev,
                        const uint16_t* w_bf16_dev,  // [width, 4]
                        float* ring_dev,             // [16, width]
                        float* out_dev,
                        uint32_t batch,
                        uint32_t width,
                        uint32_t start_pos,
                        void* stream,
                        std::string& err);

// Dynamic 4-tap short convolution (global K/V, width=1024, 8 heads x 4 dynamic taps):
//   out[b, c] = (cur*(sw0+dt0) + h_{p-1}*(sw1+dt1) + h_{p-2}*(sw2+dt2) + h_{p-3}*(sw3+dt3) + cur) * (1 / sqrt(9))
bool dynamic_sconv_batch(const float* x_dev,
                         const uint16_t* static_w_bf16_dev,  // [4, 1024]
                         const float* dyn_taps_dev,          // [batch, 32]
                         float* ring_dev,                    // [16, 1024]
                         float* out_dev,
                         uint32_t batch,
                         uint32_t start_pos,
                         void* stream,
                         std::string& err);

// Attention prep + FP8 KV cache store:
// - Q[24, 128]: scale by q_clip_scale, L2 clip to kQkClip, multiply by global log-scale tau
// - R[24, 16]:  scale by rel_clip_scale, L2 clip to kRelClip, multiply by tau
// - K[8, 128]:  L2 clip to kQkClip, quantize to FP8 E4M3 + per-head FP16 scale, write to k_cache[slot]
// - V[8, 128]:  RMSNorm without gamma, quantize to FP8 E4M3 + per-head FP16 scale, write to v_cache[slot]
bool attn_prep_store_fp8_batch(float* qrgs_dev,              // [batch, kQrgsPaddedDim] (in-place Q & R)
                               const float* ck_dev,          // [batch, 1024]
                               const float* cv_dev,          // [batch, 1024]
                               const uint16_t* q_clip_dev,   // BF16 [24, 128]
                               const uint16_t* rel_clip_dev, // BF16 [24, 16]
                               uint8_t* k_cache_fp8_dev,     // [kv_cap, 1024]
                               uint8_t* v_cache_fp8_dev,     // [kv_cap, 1024]
                               uint16_t* k_scale_f16_dev,    // [kv_cap, 8]
                               uint16_t* v_scale_f16_dev,    // [kv_cap, 8]
                               uint32_t kv_cap,
                               bool is_global,
                               uint32_t batch,
                               uint32_t start_pos,
                               void* stream,
                               std::string& err);

// Relative positional GQA attention with attention sink + sigmoid output gate (FP8 KV cache).
// Handles both local SWA (window = 1024) and global full causal attention (window = 0).
bool relative_attention_gated_fp8_batch(const float* qrgs_dev,        // [batch, kQrgsPaddedDim]
                                        const uint16_t* rel_proj_dev, // BF16 [16, 1024]
                                        const uint8_t* k_cache_fp8,   // [kv_cap, 1024]
                                        const uint8_t* v_cache_fp8,   // [kv_cap, 1024]
                                        const uint16_t* k_scale_f16,  // [kv_cap, 8]
                                        const uint16_t* v_scale_f16,  // [kv_cap, 8]
                                        float* out_gated_dev,         // [batch, 3072]
                                        uint32_t kv_cap,
                                        uint32_t window,
                                        uint32_t batch,
                                        uint32_t start_pos,
                                        void* stream,
                                        std::string& err);

// Residual vector add: dst[i] = a[i] + b[i].
bool vec_add(const float* a_dev, const float* b_dev, float* out_dev, uint32_t numel, void* stream, std::string& err);

// MoE router top-8 selection:
//   score[e] = sigmoid(logits[e])
//   select top-8 by (score[e] + bias[e]), tie-break smaller expert id
//   weight[k] = score[e_k] * (route_scale / (sum(score[e_j]) + 1e-20))
bool route_topk_bias_batch(const float* logits_dev,   // [batch, 128]
                           const float* bias_dev,     // [128]
                           int32_t* out_ids_dev,      // [batch, 8]
                           float* out_weights_dev,    // [batch, 8]
                           uint32_t batch,
                           float route_scale,
                           void* stream,
                           std::string& err);

// Final logit softcap: logits[v] = softcap * tanh(logits[v] / softcap) for v < unpadded_vocab,
// and -1e30f for unpadded_vocab <= v < padded_vocab.
bool final_logit_softcap(float* logits_dev,
                         uint32_t unpadded_vocab,
                         uint32_t padded_vocab,
                         float softcap,
                         void* stream,
                         std::string& err);

// Device argmax over logits[0..unpadded_vocab-1].
bool argmax_logits(const float* logits_dev,
                   uint32_t unpadded_vocab,
                   int32_t* out_id_dev,
                   void* stream,
                   std::string& err);

// On-load converter: MXFP8 (F8_E4M3 weights + UE8M0 group-32 scales) -> NVFP4 (packed E2M1 + F8_E4M3 group-16 scales + per-expert global scale).
// Used for Inkling-2-Mini physical layers 20..23 so all 3,072 experts share one uniform NVFP4 slot format!
bool convert_mxfp8_to_nvfp4_experts(const uint8_t* src_w_fp8_dev,
                                    const uint8_t* src_s_ue8m0_dev,
                                    uint8_t* dst_w_nvfp4_dev,
                                    uint8_t* dst_s_fp8_dev,
                                    float* dst_expert_scale_dev,
                                    uint32_t num_experts,
                                    uint32_t rows,
                                    uint32_t cols,
                                    void* stream,
                                    std::string& err);

}  // namespace extensa::models::inkling2_mini::kernels
