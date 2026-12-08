#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/inkling2_mini/shape.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::inkling2_mini {

struct Inkling2Config {
    std::string model_type;
    uint32_t hidden_size{0};
    uint32_t num_hidden_layers{0};
    uint32_t vocab_size{0};
    uint32_t unpadded_vocab_size{0};
    uint32_t num_attention_heads{0};
    uint32_t num_key_value_heads{0};
    uint32_t head_dim{0};
    uint32_t d_rel{0};
    uint32_t rel_extent{0};
    uint32_t sliding_window_size{0};
    uint32_t sconv_kernel_size{0};
    uint32_t n_layers_per_attn_res_block{0};
    uint32_t n_routed_experts{0};
    uint32_t num_experts_per_tok{0};
    uint32_t intermediate_size{0};
    uint32_t loop_core_start{0};
    uint32_t loop_core_end{0};
    uint32_t loop_num_passes{0};
    uint32_t loop_gate_rank{0};
    float rms_norm_eps{1e-6f};
    float mlp_gate_softcap{4.0f};
    float mlp_up_softcap{25.0f};
    float final_logit_softcapping{30.0f};
    float route_scale{8.0f};

    bool matches_mini_shape(std::string& mismatch) const;
};

struct MemoryPlan {
    uint64_t dense_vram_bytes{0};
    uint64_t kv_vram_bytes{0};
    uint64_t workspace_vram_bytes{0};
    uint64_t headroom_vram_bytes{0};
    uint64_t expert_cache_vram_bytes{0};
    uint32_t expert_cache_slots{0};
    uint64_t pinned_experts_ram_bytes{0};
    uint64_t host_embed_ram_bytes{0};
    uint32_t ctx_tokens{16384};
};

bool load_config(const std::string& model_dir, Inkling2Config& out, std::string& err);

MemoryPlan compute_memory_plan(const Inkling2Config& cfg,
                               const DeviceInfo& dev,
                               uint32_t ctx_tokens,
                               uint64_t headroom_mib = 192);

void print_memory_plan(const MemoryPlan& plan, const DeviceInfo& dev);

}  // namespace extensa::models::inkling2_mini
