#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/models/inkling2_mini/config.hpp"
#include "extensa/models/inkling2_mini/shape.hpp"
#include "extensa/ops/fp8_pack.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace extensa::models::inkling2_mini {

// Packed per-expert NVFP4 global scale metadata (256 bytes at end of each slot).
// Matches Extensa's model-agnostic ExpertMetaPod layout in ops/gemv.cu & ops/cpu_nvfp4.cpp!
struct alignas(256) ExpertMeta {
    float gate_input_scale{1.0f};
    float gate_weight_scale2{1.0f};
    float up_input_scale{1.0f};
    float up_weight_scale2{1.0f};
    float down_input_scale{1.0f};
    float down_weight_scale2{1.0f};
    uint32_t pad[58]{};
};
static_assert(sizeof(ExpertMeta) == Inkling2MiniShape::kScalesMetaBytes);

struct ControllerWeights {
    uint16_t* down_w{nullptr};    // BF16 [64, 4608]
    uint16_t* forget_w{nullptr};  // BF16 [2304, 64]
    uint16_t* gain_w{nullptr};    // BF16 [2304, 64]
};

struct LayerWeights {
    bool is_global{false};
    bool has_controllers{false};

    // Input norms (BF16 [2304])
    uint16_t* attn_norm{nullptr};  // local layers
    uint16_t* q_in_norm{nullptr};  // global layers
    uint16_t* k_in_norm{nullptr};  // global layers
    uint16_t* v_in_norm{nullptr};  // global layers
    uint16_t* mlp_norm{nullptr};

    // Dense attention projections (Four-over-Six NVFP4)
    ops::Nvfp4Matrix w_qrgs;  // [6560, 2304] (Q=3072, R=384, Gate=3072, Sink=24, pad=8)
    ops::Nvfp4Matrix w_k;     // [1024, 2304]
    ops::Nvfp4Matrix w_v;     // [1024, 2304]
    ops::Nvfp4Matrix w_o;     // [2304, 3072]

    // Short convolutions (BF16)
    uint16_t* k_sconv_w{nullptr};     // local: [1024, 4], global static_w: [4, 1024]
    uint16_t* v_sconv_w{nullptr};     // local: [1024, 4], global static_w: [4, 1024]
    uint16_t* k_sconv_proj{nullptr};  // global only: [32, 2304]
    uint16_t* v_sconv_proj{nullptr};  // global only: [32, 2304]
    uint16_t* attn_sconv_w{nullptr};  // [2304, 4]
    uint16_t* mlp_sconv_w{nullptr};   // [2304, 4]

    // Clipping & relative positional bias (BF16)
    uint16_t* q_clip_scale{nullptr};     // [24, 128]
    uint16_t* rel_clip_scale{nullptr};   // [24, 16]
    uint16_t* rel_logits_proj{nullptr};  // [16, 1024]

    // Cross-pass loop controllers (layers 6..17 only: 0=attn, 1=k, 2=v, 3=mlp)
    std::array<ControllerWeights, 4> ctrl{};

    // MoE router
    uint16_t* router_w{nullptr};   // BF16 [128, 2304]
    float* router_bias{nullptr};   // F32 [128]
};

struct Inkling2Weights {
    Inkling2Config config;
    VramArena dense_vram;
    VramArena expert_cache_vram;
    PinnedArena pinned_experts;
    std::vector<uint16_t> host_embed_tokens;  // BF16 [201024, 2304] (0 MiB VRAM!)

    uint16_t* embed_norm{nullptr};  // BF16 [2304]
    uint16_t* final_norm{nullptr};  // BF16 [2304]
    ops::Nvfp4Matrix unembed;       // [201024, 2304] NVFP4

    // AttnRes & cross-pass F32 queries
    std::array<float*, Inkling2MiniShape::kNumLayers - 1> attn_queries{};  // l=1..23 at index l-1
    std::array<float*, Inkling2MiniShape::kNumLayers> mlp_queries{};       // l=0..23
    float* output_query{nullptr};             // F32 [2304]
    float* cross_pass_queries{nullptr};       // F32 [24, 2304]
    float* cross_pass_kv_queries{nullptr};    // F32 [24, 2304]

    std::array<LayerWeights, Inkling2MiniShape::kNumLayers> layers{};

    uint32_t expert_cache_slots{0};
    double dense_load_sec{0.0};
    double experts_load_sec{0.0};

    bool load(const std::string& model_dir,
              const DeviceInfo& dev,
              uint32_t ctx_tokens,
              std::string& err,
              bool defer_expert_cache = false);

    // Allocate Unified VRAM Expert Cache AFTER runtime_vram_ and blas_ are allocated,
    // using live free VRAM minus `headroom_bytes`.
    bool allocate_expert_cache(uint64_t headroom_bytes, std::string& err);
};

}  // namespace extensa::models::inkling2_mini
