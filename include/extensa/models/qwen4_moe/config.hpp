#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

struct Qwen4Config {
    std::string model_type;
    uint32_t hidden_size{0};
    uint32_t num_hidden_layers{0};
    uint32_t num_attention_heads{0};
    uint32_t num_key_value_heads{0};
    uint32_t head_dim{0};
    uint32_t num_experts{0};
    uint32_t num_experts_per_tok{0};
    uint32_t moe_intermediate_size{0};
    uint32_t shared_expert_intermediate_size{0};
    uint32_t vocab_size{0};
    uint32_t hc_count{0};
    uint32_t hc_lowrank{0};
    uint32_t max_position_embeddings{0};
    float rms_norm_eps{1e-6f};
    double rope_theta{1e7};
    float partial_rotary_factor{0.25f};
    uint32_t indexer_budget{2048};
    uint32_t indexer_compress_ratio{4};
    uint32_t split_ngram_parts{128};
    std::vector<bool> is_full_attn;

    bool matches_a3b_shape(std::string& mismatch) const;
};

struct MemoryPlan {
    uint64_t dense_vram_bytes{0};
    uint64_t gdn_state_vram_bytes{0};
    uint64_t qsa_kv_vram_bytes{0};
    uint64_t workspace_vram_bytes{0};
    uint64_t headroom_vram_bytes{0};
    uint64_t expert_cache_vram_bytes{0};
    uint32_t expert_cache_slots{0};
    uint64_t pinned_experts_ram_bytes{0};
    uint64_t host_embed_ram_bytes{0};
    uint64_t ple_ssd_bytes{0};
    uint32_t ctx_tokens{32768};
    bool fp8_dense{true};
    bool q4_kv{false};
};

bool load_config(const std::string& model_dir, Qwen4Config& out, std::string& err);
MemoryPlan compute_memory_plan(const Qwen4Config& cfg,
                               const DeviceInfo& dev,
                               uint32_t ctx_tokens,
                               bool fp8_dense,
                               bool q4_kv,
                               uint64_t headroom_mib = 256);

void print_memory_plan(const MemoryPlan& plan, const DeviceInfo& dev);

}  // namespace extensa::models::qwen4_moe
