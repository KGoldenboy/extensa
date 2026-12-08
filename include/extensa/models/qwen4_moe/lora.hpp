#pragma once

#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/safetensors.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace extensa::models::qwen4_moe {

struct LoraConfig {
    std::string peft_type;
    std::string base_model_name_or_path;
    std::string peft_version;
    uint32_t r{0};
    float lora_alpha{0.0f};
    bool use_rslora{false};
    std::map<std::string, uint32_t, std::less<>> rank_pattern;
    std::map<std::string, float, std::less<>> alpha_pattern;
};

struct LoraPair {
    std::string target_weight_name;  // e.g. "model.language_model.layers.0.self_attn.q_proj.weight"
    std::string target_module_name;  // e.g. "model.language_model.layers.0.self_attn.q_proj"
    const TensorInfo* a{nullptr};    // [rank, cols], dtype in {F32, BF16, F16}
    const TensorInfo* b{nullptr};    // [rows, rank], dtype in {F32, BF16, F16}
    uint32_t rank{0};
    uint32_t rows{0};
    uint32_t cols{0};
    float alpha{0.0f};
    float scale{0.0f};               // (use_rslora ? alpha / sqrt(r) : alpha / r) * lora_scale
    bool applied{false};
};

// Parse and validate PEFT adapter_config.json object.
bool parse_lora_config(const json::Value& root, LoraConfig& out, std::string& err);

// Fast in-place GPU merge of a dense BF16 weight matrix W [rows, cols]:
//   W[i, j] = __float2bfloat16_rn(bf16_to_f32(W[i, j]) + scale * sum_{k=0..rank-1} B[i, k] * A[k, j])
// Supports dtype_A and dtype_B in {DType::F32, DType::BF16, DType::F16}.
bool lora_merge_bf16_inplace(uint16_t* d_W,
                             const void* d_A,
                             DType dtype_A,
                             const void* d_B,
                             DType dtype_B,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t rank,
                             float scale,
                             void* stream,
                             std::string& err);

// In-place CPU merge for host-resident BF16 weights (e.g. embed_tokens.weight).
bool lora_merge_bf16_cpu_inplace(uint16_t* h_W,
                                 const void* h_A,
                                 DType dtype_A,
                                 const void* h_B,
                                 DType dtype_B,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint32_t rank,
                                 float scale,
                                 std::string& err);

// On-load dense PEFT LoRA adapter reader & merger (zero persistent VRAM or host RAM after load).
class LoraAdapter {
public:
    LoraAdapter() = default;
    ~LoraAdapter() { close(); }

    LoraAdapter(const LoraAdapter&) = delete;
    LoraAdapter& operator=(const LoraAdapter&) = delete;

    // Parse adapter_config.json and open/validate adapter_model.safetensors in `lora_dir`.
    bool load(const std::string& lora_dir, float lora_scale, std::string& err);
    void close();

    bool is_loaded() const { return loaded_; }
    const std::string& dir() const { return dir_; }
    const LoraConfig& config() const { return cfg_; }
    float lora_scale() const { return lora_scale_; }
    float default_effective_scale() const;

    size_t pair_count() const { return pairs_.size(); }
    size_t applied_count() const { return applied_count_; }
    uint64_t max_ab_bytes() const { return max_ab_bytes_; }
    double merge_sec() const { return merge_sec_; }

    const LoraPair* find(std::string_view weight_name) const;
    const std::map<std::string, LoraPair, std::less<>>& pairs() const { return pairs_; }

    // If `weight_name` is targeted by this adapter, uploads A & B into transient `staging` VRAM,
    // merges in-place into `d_W` [rows, cols] in FP32 -> BF16, and marks the pair applied.
    // Returns true (no-op) when `weight_name` is not targeted.
    bool maybe_merge_gpu(uint16_t* d_W,
                         std::string_view weight_name,
                         uint32_t rows,
                         uint32_t cols,
                         VramArena& staging,
                         void* stream,
                         std::string& err);

    // Same as maybe_merge_gpu, for host-resident BF16 tensors (e.g. embed_tokens.weight).
    bool maybe_merge_cpu(uint16_t* h_W,
                         std::string_view weight_name,
                         uint32_t rows,
                         uint32_t cols,
                         std::string& err);

    // Verify all LoRA pairs in the adapter were applied; fails fast with a clear error listing
    // unapplied target tensor names (e.g. routed-expert or mismatched-architecture adapters).
    bool verify_all_applied(std::string& err) const;

    // Reset applied flags and timing (primarily for unit tests).
    void reset_applied();

private:
    std::string dir_;
    LoraConfig cfg_;
    float lora_scale_{1.0f};
    SafeTensorsArchive archive_;
    std::map<std::string, LoraPair, std::less<>> pairs_;
    size_t applied_count_{0};
    uint64_t max_ab_bytes_{0};
    double merge_sec_{0.0};
    bool loaded_{false};
};

}  // namespace extensa::models::qwen4_moe
