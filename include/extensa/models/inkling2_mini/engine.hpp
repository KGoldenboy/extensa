#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/models/inkling2_mini/ops.hpp"
#include "extensa/models/inkling2_mini/shape.hpp"
#include "extensa/models/inkling2_mini/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"

#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace extensa::server {
class JsonGrammarRunner;
class ToolChoiceRunner;
}

namespace extensa::models::inkling2_mini {

struct EngineStats {
    uint64_t tokens_processed{0};
    uint64_t expert_cache_hits{0};
    uint64_t expert_cache_misses{0};
    uint64_t decode_expert_hits{0};
    uint64_t decode_expert_misses{0};
    double miss_cpu_ms{0.0};
    // Speculative counters kept zero for uniform server metrics binding
    uint64_t spec_rounds{0};
    uint64_t spec_drafted{0};
    uint64_t spec_accepted{0};
    uint64_t spec_branch_b_wins{0};
    uint64_t grammar_forced_tokens{0};
};

class Inkling2Engine {
public:
    Inkling2Engine() = default;
    ~Inkling2Engine();

    Inkling2Engine(const Inkling2Engine&) = delete;
    Inkling2Engine& operator=(const Inkling2Engine&) = delete;

    bool init(Inkling2Weights* weights,
              uint32_t max_ctx,
              std::string& err,
              uint64_t vram_headroom_mib = 128);
    void release();

    bool reset(std::string& err);

    bool forward_token(int32_t token_id, bool compute_logits, std::string& err);

    bool forward_batch(const int32_t* token_ids,
                       uint32_t count,
                       bool compute_last_logits,
                       std::string& err,
                       CancelCheck cancel = {},
                       bool* out_cancelled = nullptr);

    bool prefill_cached(const std::vector<int32_t>& prompt_ids,
                        uint32_t& out_cached_tokens,
                        std::string& err,
                        uint32_t sys_prefix_hint = 0,
                        const std::vector<uint32_t>& extra_ckpt_hints = {},
                        CancelCheck cancel = {},
                        bool* out_cancelled = nullptr);

    bool sample_next(const SamplingParams& params,
                     const std::vector<int32_t>& recent_tokens,
                     int32_t& out_token,
                     std::string& err,
                     const server::JsonGrammarRunner* grammar = nullptr,
                     server::ToolChoiceRunner* tool_choice = nullptr);

    bool speculative_step(int32_t anchor_tok,
                          uint32_t max_new_tokens,
                          const SamplingParams& params,
                          const std::vector<int32_t>& recent_tokens,
                          std::vector<int32_t>& out_tokens,
                          std::string& err,
                          server::JsonGrammarRunner* grammar = nullptr,
                          server::ToolChoiceRunner* tool_choice = nullptr);

    bool copy_logits_to_host(std::vector<float>& out_logits, std::string& err);

    int32_t current_pos() const { return pos_; }
    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t active_expert_slots() const { return active_expert_slots_; }
    bool has_drafter() const { return false; }
    RadixCacheStats radix_cache_stats() const { return {}; }
    const EngineStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }

private:
    bool forward_chunk(const int32_t* token_ids,
                       uint32_t batch,
                       bool compute_last_logits,
                       std::string& err);
    bool run_controller_stream(const ControllerWeights& cw,
                               const float* x_in,
                               const float* cp_query,
                               const uint16_t* post_norm_w,
                               float* out_normed,
                               uint32_t batch,
                               std::string& err);
    bool resolve_and_run_moe(uint32_t physical_layer,
                             uint32_t batch,
                             bool is_decode,
                             std::string& err);
    bool prewarm_loop_experts(std::string& err);

    static constexpr uint32_t kMaxBatch = 8;

    Inkling2Weights* w_{nullptr};
    uint32_t max_ctx_{16384};
    int32_t pos_{0};
    uint32_t active_expert_slots_{0};
    std::array<VisitInfo, Inkling2MiniShape::kNumVisits> schedule_{};
    std::vector<int32_t> history_tokens_;

    void* stream_{nullptr};
    std::mt19937_64 rng_{42};
    EngineStats stats_{};
    ops::CpuNvfp4Pool cpu_pool_;

    VramArena runtime_vram_;

    // State region zeroed on reset(): KV caches + 48-visit sconv rings
    uint8_t* d_state_base_{nullptr};
    uint64_t state_zero_bytes_{0};
    std::array<uint8_t*, Inkling2MiniShape::kNumVisits> d_k_cache_{};
    std::array<uint8_t*, Inkling2MiniShape::kNumVisits> d_v_cache_{};
    std::array<uint16_t*, Inkling2MiniShape::kNumVisits> d_k_scale_{};
    std::array<uint16_t*, Inkling2MiniShape::kNumVisits> d_v_scale_{};
    std::array<uint32_t, Inkling2MiniShape::kNumVisits> kv_cap_{};

    std::array<float*, Inkling2MiniShape::kNumVisits> d_k_ring_{};
    std::array<float*, Inkling2MiniShape::kNumVisits> d_v_ring_{};
    std::array<float*, Inkling2MiniShape::kNumVisits> d_attn_ring_{};
    std::array<float*, Inkling2MiniShape::kNumVisits> d_mlp_ring_{};

    // Scratch activation buffers (sized for kMaxBatch = 8)
    uint16_t* d_emb_bf16_{nullptr};       // [8, 2304]
    float* d_hidden_{nullptr};            // [8, 2304]
    float* d_residual_{nullptr};          // [8, 2304]
    float* d_partial_{nullptr};           // [8, 2304]
    float* d_partial_prev_{nullptr};      // [8, 2304]
    float* d_blocks_{nullptr};            // [8, 4, 2304]
    float* d_prelude_{nullptr};           // [8, 2304]
    float* d_saved_{nullptr};             // [8, 2304]
    float* d_prior_last_{nullptr};        // [8, 2304]

    std::array<float*, 3> d_attn_in_{};   // 3 x [8, 2304]
    std::array<float*, 3> d_attn_raw_{};  // 3 x [8, 2304]
    float* d_ctrl_msg_{nullptr};          // [8, 2304]
    float* d_ctrl_cat_{nullptr};          // [8, 4608]
    float* d_ctrl_d_{nullptr};            // [8, 64]
    float* d_ctrl_f_{nullptr};            // [8, 2304]
    float* d_ctrl_g_{nullptr};            // [8, 2304]
    float* d_ctrl_merged_{nullptr};       // [8, 2304]

    float* d_qrgs_{nullptr};              // [8, 6560]
    float* d_k_proj_{nullptr};            // [8, 1024]
    float* d_v_proj_{nullptr};            // [8, 1024]
    float* d_ck_{nullptr};                // [8, 1024]
    float* d_cv_{nullptr};                // [8, 1024]
    float* d_dyn_k_{nullptr};             // [8, 32]
    float* d_dyn_v_{nullptr};             // [8, 32]
    float* d_attn_gated_{nullptr};        // [8, 3072]
    float* d_o_proj_{nullptr};            // [8, 2304]
    float* d_ao_{nullptr};                // [8, 2304]

    float* d_mlp_in_{nullptr};            // [8, 2304]
    float* d_mlp_normed_{nullptr};        // [8, 2304]
    uint16_t* d_mlp_x_f16_{nullptr};      // [8, 2304]
    float* d_router_logits_{nullptr};     // [8, 128]
    int32_t* d_router_ids_{nullptr};      // [8, 8]
    float* d_router_weights_{nullptr};    // [8, 8]
    float* d_moe_inter_{nullptr};         // [64, 1152]
    float* d_moe_out_{nullptr};           // [8, 2304]
    float* d_cpu_moe_out_{nullptr};       // [8, 2304]
    float* d_ff_{nullptr};                // [8, 2304]

    const uint8_t** d_g_unique_slots_{nullptr};
    uint32_t* d_g_unique_off_{nullptr};
    uint32_t* d_g_unique_cnt_{nullptr};
    uint32_t* d_g_pair_tok_{nullptr};
    float* d_g_pair_w_{nullptr};

    float* d_logits_{nullptr};            // [201024]
    int32_t* d_argmax_id_{nullptr};       // [1]

    // Pinned host staging buffers
    void* h_pinned_{nullptr};
    uint16_t* h_emb_bf16_{nullptr};
    int32_t* h_router_ids_{nullptr};
    float* h_router_weights_{nullptr};
    float* h_mlp_normed_{nullptr};
    float* h_cpu_moe_out_{nullptr};
    const uint8_t** h_g_unique_slots_{nullptr};
    uint32_t* h_g_unique_off_{nullptr};
    uint32_t* h_g_unique_cnt_{nullptr};
    uint32_t* h_g_pair_tok_{nullptr};
    float* h_g_pair_w_{nullptr};
    int32_t* h_argmax_id_{nullptr};

    // Expert VRAM cache mapping & pre-allocated sampling buffers (zero hot-path heap allocations!)
    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<float> h_logits_;
    std::vector<uint32_t> sample_idx_;
    std::vector<float> sample_probs_;
};

}  // namespace extensa::models::inkling2_mini
