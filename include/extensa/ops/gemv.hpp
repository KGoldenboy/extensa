#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// y[rows] = (W_fp8[rows, cols] * row_scales[rows]) @ x[cols]
// Requires cols % 16 == 0.
bool gemv_fp8(const Fp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);

// Batched weight-reuse FP8 GEMV for 1 <= batch <= 8:
//   y[b, rows] = (W_fp8[rows, cols] * row_scales[rows]) @ x[b, cols]
// Reads W_fp8 ONCE across all `batch` vectors (no BF16 dequant buffer, ~4x faster than cuBLAS at B<=8).
bool gemv_fp8_batch(const Fp8Matrix& w,
                    const float* x_dev,
                    float* y_dev,
                    uint32_t batch,
                    void* stream,
                    std::string& err);

// Block-32 OCP MXFP8 GEMV (FP8-E4M3 weights + UE8M0 scale per 32 contiguous K elements, FP32 activations):
//   y[b, rows] = (W_mxfp8[rows, cols] * ue8m0(scales[rows, cols/32])) @ x[b, cols]
// Requires cols % 32 == 0. Supports dense_bf16 fallback (w.bf16_ref != nullptr).
bool gemv_mxfp8(const MxFp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_mxfp8_batch(const MxFp8Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

// NVFP4 (Four-over-Six, group=16) single-token & batched Blackwell TC GEMV:
//   y[b, rows] = (e2m1(W) * fp8(group_scales) * row_scales) @ x[b, cols]
// Requires cols % 64 == 0.
bool gemv_nvfp4(const Nvfp4Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_nvfp4_batch(const Nvfp4Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

// Fused NVFP4 (4/6) Gate + Up + SwiGLU for 1 <= batch (DFlash2 MLP: eliminates 10 launches + 3.84 MB traffic/round):
//   out[b, r] = silu(W_gate[r] @ x[b]) * (W_up[r] @ x[b])
bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err);

// Q6_32 (6-bit uniform signed [-31..+31], group=32 FP8 scales, per-row F32 scale) Blackwell TC GEMV:
//   y[b, rows] = (q6(W) * fp8(group_scales) * row_scales) @ x[b, cols]
// Requires cols % 64 == 0.
bool gemv_q6(const Q6Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_q6_batch(const Q6Matrix& w,
                   const float* x_dev,
                   float* y_dev,
                   uint32_t batch,
                   void* stream,
                   std::string& err);

// CUDA-Graph-safe indirect-row batched Q6_32 GEMV for dynamic draft-head supplements:
//   y[b * max_rows + r] = W_q6[row_ids_dev[r], :] @ x[b, :]  for r < min(max_rows, *n_rows_dev).
bool gemv_q6_gather_batch(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          uint32_t max_rows,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err);

// Zero-loop 16-rows/CTA fused Q6_32 lm_head + exact argmax (1 <= batch <= 8, 16x less DRAM traffic than FP32 logits!).
// `scratch_dev` needs >= ceil(rows / 16) * batch * 8 bytes (~970 KB for 248K vocab, batch=8).
bool gemv_q6_lmhead_argmax_batch(const Q6Matrix& w,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 int32_t* out_ids_dev,
                                 void* stream,
                                 std::string& err);

// Persistent 104-CTA fused Q6_32 lm_head + exact top-K (1 <= batch <= 8, 1 <= top_k <= 64, zero logits round-trip!).
// `scratch_dev` needs >= batch * cols * 2 + 104 * batch * top_k * 8 bytes (~458 KB for batch=8, top_k=64, cols=2048).
bool gemv_q6_lmhead_topk_batch(const Q6Matrix& w,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t top_k,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               float* out_vals_dev,
                               void* stream,
                               std::string& err);

// 2-bit screened exact-FP8-rescored lm_head operations (for 248K vocab in ~0.45 ms!):
// Scratch buffer size needed in bytes for up to `max_batch <= 8` tokens.
uint64_t lm_head_screen_scratch_bytes(uint32_t max_batch, uint32_t cols);

// Greedy argmax over all vocab rows: 2-bit __dp4a screen -> 512 strided candidates -> exact FP8 rescore -> argmax!
bool lm_head_screen_argmax_batch(const Screen2BitMatrix& screen,
                                 const Fp8Matrix& exact_fp8,
                                 const float* x_dev,
                                 uint32_t batch,
                                 int32_t* out_ids_dev,
                                 void* scratch_dev,
                                 void* stream,
                                 std::string& err);

// Top-K log-probabilities over all vocab rows (for DFlash2):
// 2-bit __dp4a screen -> 1024 strided candidates -> exact FP8 rescore -> exact top-K (id, log_prob)!
bool lm_head_screen_topk_logprobs_batch(const Screen2BitMatrix& screen,
                                        const Fp8Matrix& exact_fp8,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        int32_t* out_ids_dev,
                                        float* out_lp_dev,
                                        void* scratch_dev,
                                        void* stream,
                                        std::string& err);

// Fused 4-way Split-K Q6_32 down + 2-tile 64-block FP8 up Hyper-Connection Read (batch <= 8):
//   1. hc_down_splitk_q6_tc_kernel: 4-way Split-K Q6_32 down[256, 8192] + fused block_inject (64+4=68 blocks, 2.6 waves on 26 SMs!).
//   2. hc_up_silu_mix_4sk_fp8_tc_kernel: 64 blocks (2 tiles of 16 hidden dims/block) -> 4x less partial reduction + expf overhead!
bool hc_read_fused_q6_fp8_batch(const Q6Matrix& down,
                                const Fp8Matrix& up,
                                const float* xn_dev,
                                float* partial_dev,
                                float* mixed_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err,
                                const uint16_t* block_inject_bf16 = nullptr,
                                float* inject_out_dev = nullptr);

// Fused Split-K Hyper-Connection Read (2 kernels total instead of 5: eliminates gr_down_silu, gr_pre_gated_mix,
// and fixes hc.down's 16-block SM under-utilization -> 128 blocks!):
//   1. hc_down_splitk_fp8_batch: computes 8-way Split-K partial of down[256, 8192] @ xn[B, 8192] into `partial_dev` (size >= 8*B*256 floats).
//   2. hc_up_silu_mix_fp8_batch: reduces partial -> silu(x/4) -> up[8192, 256] -> mixed[B, 2048] = 0.25 * sum_c xn[B,c] * sigmoid(gate[B,c]).
// Requires 1 <= batch <= 8, down.rows == 256, down.cols == 8192, up.rows == 8192, up.cols == 256.
bool hc_read_fused_fp8_batch(const Fp8Matrix& down,
                             const Fp8Matrix& up,
                             const float* xn_dev,
                             float* partial_dev,
                             float* mixed_dev,
                             uint32_t batch,
                             void* stream,
                             std::string& err,
                             const uint16_t* block_inject_bf16 = nullptr,
                             float* inject_out_dev = nullptr);
// y[rows] = W_bf16[rows, cols] @ x[cols]
// Requires cols % 8 == 0.
bool gemv_bf16(const uint16_t* w_bf16_dev,
               const float* x_dev,
               float* y_dev,
               uint32_t rows,
               uint32_t cols,
               void* stream,
               std::string& err);

// Batched weight-reuse BF16 GEMV for 1 <= batch <= 8:
//   y[b, rows] = W_bf16[rows, cols] @ x[b, cols]
bool gemv_bf16_batch(const uint16_t* w_bf16_dev,
                     const float* x_dev,
                     float* y_dev,
                     uint32_t batch,
                     uint32_t rows,
                     uint32_t cols,
                     void* stream,
                     std::string& err);

// Non-atomic paired BF16 GEMV for dual small-row matrices (e.g. gdn_in_a + gdn_in_b [32, 2048] -> 64 CTAs):
//   y_a[b, rows] = w_a[rows, cols] @ x[b, cols]
//   y_b[b, rows] = w_b[rows, cols] @ x[b, cols]
// Eliminates cudaMemsetAsync + split-K atomics and halves launch overhead.
bool gemv_bf16_pair_batch(const uint16_t* w_a_bf16_dev,
                          const uint16_t* w_b_bf16_dev,
                          const float* x_dev,
                          float* y_a_dev,
                          float* y_b_dev,
                          uint32_t batch,
                          uint32_t rows,
                          uint32_t cols,
                          void* stream,
                          std::string& err);

// Fused top-K NVFP4 routed experts (ModelOpt raw safetensors packed slot layout):
//   inter_dev[k, r] = silu(gate_k[r] @ x) * (up_k[r] @ x)    for k=0..topk-1, r=0..inter_dim-1
//   out_dev[r]      = sum_{k=0..topk-1} weights_dev[k] * (down_k[r] @ inter_dev[k])
// slot_ptrs_dev points to an array of `topk` device pointers, each pointing to a packed
// Qwen4A3BShape::kExpertSlotBytes slot in VRAM (either cache hit or staging slab).
bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
                        uint32_t hidden_size,
                        uint32_t inter_size,
                        uint64_t gate_data_off,
                        uint64_t gate_scale_off,
                        uint64_t up_data_off,
                        uint64_t up_scale_off,
                        uint64_t down_data_off,
                        uint64_t down_scale_off,
                        uint64_t meta_off,
                        void* stream,
                        std::string& err,
                        float gate_softcap = 0.0f,
                        float up_softcap = 0.0f);

// Fused Shared Expert for 1 <= batch <= 8: replaces 5 separate kernels (shared_gate, shared_up, swiglu,
// shared_down, shared_expert_gate) with 1 x->FP16 pre-convert (reusable by MoE!) + 2 zero-barrier TC kernels!
// Writes x_f16_dev [batch, hidden_size] (FP16), out_dev [batch, hidden_size], gate_scalar_dev [batch].
bool shared_expert_fused_fp8_batch(const Fp8Matrix& gate_w,
                                   const Fp8Matrix& up_w,
                                   const Fp8Matrix& down_w,
                                   const uint16_t* expert_gate_bf16,
                                   const float* x_dev,
                                   uint16_t* x_f16_dev,
                                   uint16_t* inter_f16_dev,
                                   float* out_dev,
                                   float* gate_scalar_dev,
                                   uint32_t batch,
                                   void* stream,
                                   std::string& err);

// Fused Block-32 MXFP8 Shared Expert for 1 <= batch <= 16:
//   W8A16 FP16 Tensor Core (mma.sync.aligned.m16n8k16) with per-32-K FP32 UE8M0 scaling
//   (zero activation quantization error, zero FP16 scale underflow, full sm_120a/121a/89/86 parity).
//   Supports dense_bf16 fallback when bf16_ref != nullptr.
// Writes x_f16_dev [batch, hidden_size] (FP16, reusable by MoE!), out_dev [batch, hidden_size], gate_scalar_dev [batch].
// inter_f16_dev needs >= batch * gate_w.rows * sizeof(uint16_t) bytes.
bool shared_expert_fused_mxfp8_batch(const MxFp8Matrix& gate_w,
                                     const MxFp8Matrix& up_w,
                                     const MxFp8Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err);

// Grouped batched NVFP4 routed experts for B <= 32 tokens (prefill & DFlash2 verification):
// Reads each unique hit expert's weights ONCE across up to 8 routed tokens!
// When x_f16_dev != nullptr, uses zero-barrier direct-FP16 TC kernels (~275+ GB/s, 87% GDDR7 roof!).
// If x_f16_ready is true, skips converting x_dev -> x_f16_dev (reusing shared_expert_fused's x_f16!).
bool nvfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
                                 const uint32_t* unique_off_dev,
                                 const uint32_t* unique_cnt_dev,
                                 uint32_t num_unique,
                                 const uint32_t* pair_tok_dev,
                                 const float* pair_w_dev,
                                 const float* x_dev,
                                 float* inter_dev,
                                 float* out_dev,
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
                                 void* stream,
                                 std::string& err,
                                 bool zero_out = true,
                                 uint16_t* x_f16_dev = nullptr,
                                 bool x_f16_ready = false,
                                 const uint32_t* num_unique_dev = nullptr,
                                 float gate_softcap = 0.0f,
                                 float up_softcap = 0.0f);

}  // namespace extensa::ops
