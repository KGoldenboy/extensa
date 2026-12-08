#include "extensa/models/inkling2_mini/config.hpp"

#include "extensa/core/json.hpp"

#include <cstdio>

namespace extensa::models::inkling2_mini {
namespace {

uint32_t get_u32(const json::Value& obj, const char* key, uint32_t def = 0) {
    if (const auto* v = obj.get(key); v && v->is_number()) return static_cast<uint32_t>(v->as_i64());
    return def;
}

float get_f32(const json::Value& obj, const char* key, float def = 0.0f) {
    if (const auto* v = obj.get(key); v && v->is_number()) return static_cast<float>(v->as_f64());
    return def;
}

}  // namespace

bool Inkling2Config::matches_mini_shape(std::string& mismatch) const {
    using S = Inkling2MiniShape;
    auto chk = [&](const char* name, uint64_t got, uint64_t exp) -> bool {
        if (got != exp) {
            mismatch = std::string(name) + " got=" + std::to_string(got) + " expected=" + std::to_string(exp);
            return false;
        }
        return true;
    };
    return chk("hidden_size", hidden_size, S::kHiddenSize) &&
           chk("num_hidden_layers", num_hidden_layers, S::kNumLayers) &&
           chk("vocab_size", vocab_size, S::kVocabPadded) &&
           chk("unpadded_vocab_size", unpadded_vocab_size, S::kVocabUnpadded) &&
           chk("num_attention_heads", num_attention_heads, S::kNumHeads) &&
           chk("num_key_value_heads", num_key_value_heads, S::kNumKvHeads) &&
           chk("head_dim", head_dim, S::kHeadDim) &&
           chk("d_rel", d_rel, S::kDRel) &&
           chk("rel_extent", rel_extent, S::kRelExtent) &&
           chk("sliding_window_size", sliding_window_size, S::kSwaWindow) &&
           chk("sconv_kernel_size", sconv_kernel_size, S::kConvTaps) &&
           chk("n_layers_per_attn_res_block", n_layers_per_attn_res_block, S::kBlockLayers) &&
           chk("n_routed_experts", n_routed_experts, S::kNumExperts) &&
           chk("num_experts_per_tok", num_experts_per_tok, S::kTopK) &&
           chk("intermediate_size", intermediate_size, S::kMoeInter) &&
           chk("loop.core_start", loop_core_start, S::kLoopStart) &&
           chk("loop.core_end", loop_core_end, S::kLoopEnd) &&
           chk("loop.num_passes", loop_num_passes, S::kLoopPasses) &&
           chk("loop.gate_rank", loop_gate_rank, S::kGateRank);
}

bool load_config(const std::string& model_dir, Inkling2Config& out, std::string& err) {
    const auto parsed = json::parse_file(model_dir + "/config.json");
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "failed to parse config.json: " + parsed.error;
        return false;
    }
    const auto& root = parsed.value;
    const json::Value* tc = root.get("text_config");
    const json::Value& cfg = (tc && tc->is_object()) ? *tc : root;

    if (const auto* mt = root.get("model_type"); mt && mt->is_string()) {
        out.model_type = mt->as_string();
    } else if (const auto* tmt = cfg.get("model_type"); tmt && tmt->is_string()) {
        out.model_type = tmt->as_string();
    }

    out.hidden_size = get_u32(cfg, "hidden_size");
    out.num_hidden_layers = get_u32(cfg, "num_hidden_layers");
    out.vocab_size = get_u32(cfg, "vocab_size");
    out.unpadded_vocab_size = get_u32(cfg, "unpadded_vocab_size", out.vocab_size);
    out.num_attention_heads = get_u32(cfg, "num_attention_heads");
    out.num_key_value_heads = get_u32(cfg, "num_key_value_heads");
    out.head_dim = get_u32(cfg, "head_dim");
    out.d_rel = get_u32(cfg, "d_rel");
    out.rel_extent = get_u32(cfg, "rel_extent");
    out.sliding_window_size = get_u32(cfg, "sliding_window_size");
    out.sconv_kernel_size = get_u32(cfg, "sconv_kernel_size");
    out.n_layers_per_attn_res_block = get_u32(cfg, "n_layers_per_attn_res_block");
    out.n_routed_experts = get_u32(cfg, "n_routed_experts");
    out.num_experts_per_tok = get_u32(cfg, "num_experts_per_tok");
    out.intermediate_size = get_u32(cfg, "intermediate_size");
    out.rms_norm_eps = get_f32(cfg, "rms_norm_eps", 1e-6f);
    out.mlp_gate_softcap = get_f32(cfg, "mlp_gate_softcap", 4.0f);
    out.mlp_up_softcap = get_f32(cfg, "mlp_up_softcap", 25.0f);
    out.final_logit_softcapping = get_f32(cfg, "final_logit_softcapping", 30.0f);
    out.route_scale = get_f32(cfg, "route_scale", 8.0f);

    if (const auto* lc = cfg.get("loop_config"); lc && lc->is_object()) {
        out.loop_core_start = get_u32(*lc, "core_start");
        out.loop_core_end = get_u32(*lc, "core_end");
        out.loop_num_passes = get_u32(*lc, "num_passes");
        out.loop_gate_rank = get_u32(*lc, "gate_rank");
    }
    return true;
}

MemoryPlan compute_memory_plan(const Inkling2Config& /*cfg*/,
                               const DeviceInfo& dev,
                               uint32_t ctx_tokens,
                               uint64_t headroom_mib) {
    using S = Inkling2MiniShape;
    MemoryPlan p;
    p.ctx_tokens = ctx_tokens;

    auto nvfp4_mat = [](uint64_t rows, uint64_t cols) -> uint64_t {
        return align_up(rows * (cols / 2), 256) + align_up(rows * (cols / 16), 256) + align_up(rows * 4, 256);
    };

    // Dense NVFP4 (Four-over-Six): w_qrgs, w_k, w_v, w_o across 24 layers + unembed
    uint64_t dense = 0;
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        dense += nvfp4_mat(S::kQrgsPaddedDim, S::kHiddenSize);
        dense += nvfp4_mat(S::kKvDim, S::kHiddenSize) * 2;
        dense += nvfp4_mat(S::kHiddenSize, S::kQDim);
        // BF16 router + norms + sconv + clip + rel_proj
        dense += align_up(static_cast<uint64_t>(S::kNumExperts) * S::kHiddenSize * 2, 256);
        dense += align_up(static_cast<uint64_t>(S::kNumExperts) * 4, 256);
        dense += 512ull * 1024ull;  // norms, sconv, clip, rel_proj per layer
        if (l >= S::kLoopStart && l < S::kLoopEnd) {
            // 4 controllers x (down [64, 4608] + forget [2304, 64] + gain [2304, 64]) BF16
            dense += 4ull * align_up(static_cast<uint64_t>(S::kGateRank) * 2 * S::kHiddenSize * 2, 256);
            dense += 8ull * align_up(static_cast<uint64_t>(S::kHiddenSize) * S::kGateRank * 2, 256);
        }
    }
    dense += nvfp4_mat(S::kVocabPadded, S::kHiddenSize);
    dense += 8ull << 20;  // AttnRes queries + final/embed norms + alignment margin
    p.dense_vram_bytes = dense;

    // FP8 KV caches: 40 local SWA (1024 slots) + 8 global (ctx_tokens)
    // Per token per visit: K(1024 B) + V(1024 B) + K_scale(8 * 2 B) + V_scale(8 * 2 B) = 2080 B
    const uint64_t per_tok_kv = 2ull * S::kKvDim + 2ull * S::kNumKvHeads * sizeof(uint16_t);
    const uint64_t local_kv = static_cast<uint64_t>(S::kNumLocalVisits) * S::kSwaWindow * per_tok_kv;
    const uint64_t global_kv = static_cast<uint64_t>(S::kNumGlobalVisits) * ctx_tokens * per_tok_kv;
    p.kv_vram_bytes = align_up(local_kv + global_kv, 1ull << 20);

    // Conv rings (48 visits x 4 rings x 16 slots) + activations + cuBLAS scratch
    p.workspace_vram_bytes = 96ull << 20;
    p.headroom_vram_bytes = headroom_mib << 20;

    const uint64_t avail = dev.vram_free_bytes > 0 ? dev.vram_free_bytes : dev.vram_total_bytes;
    const uint64_t fixed = p.dense_vram_bytes + p.kv_vram_bytes + p.workspace_vram_bytes + p.headroom_vram_bytes;
    if (avail > fixed) {
        const uint64_t rem = avail - fixed;
        uint32_t slots = static_cast<uint32_t>(rem / S::kExpertSlotBytes);
        if (slots > S::kTotalExperts) slots = S::kTotalExperts;
        p.expert_cache_slots = slots;
        p.expert_cache_vram_bytes = static_cast<uint64_t>(slots) * S::kExpertSlotBytes;
    }

    p.pinned_experts_ram_bytes = static_cast<uint64_t>(S::kTotalExperts) * S::kExpertSlotBytes;
    p.host_embed_ram_bytes = static_cast<uint64_t>(S::kVocabPadded) * S::kHiddenSize * sizeof(uint16_t);
    return p;
}

void print_memory_plan(const MemoryPlan& plan, const DeviceInfo& dev) {
    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    std::printf("=== Extensa Memory Plan (Inkling-2-Mini, ctx=%u) ===\n", plan.ctx_tokens);
    std::printf("  GPU:                    %s (sm_%d%d, %d SMs, %.2f GiB total / %.2f GiB free)\n",
                dev.name.c_str(), dev.cc_major, dev.cc_minor, dev.sm_count,
                gib(dev.vram_total_bytes), gib(dev.vram_free_bytes));
    std::printf("  Dense NVFP4 + Ctrl/Rtr: %.2f GiB (%.1f MiB)\n",
                gib(plan.dense_vram_bytes), mib(plan.dense_vram_bytes));
    std::printf("  KV Cache (FP8 40L+8G):  %.2f GiB (%.1f MiB)\n",
                gib(plan.kv_vram_bytes), mib(plan.kv_vram_bytes));
    std::printf("  Runtime Workspace:      %.1f MiB (+ %.1f MiB desktop headroom)\n",
                mib(plan.workspace_vram_bytes), mib(plan.headroom_vram_bytes));
    std::printf("  VRAM Expert Cache:      %u / %u slots (%.2f GiB, %.1f%% of physical experts)\n",
                plan.expert_cache_slots, Inkling2MiniShape::kTotalExperts,
                gib(plan.expert_cache_vram_bytes),
                100.0 * plan.expert_cache_slots / Inkling2MiniShape::kTotalExperts);
    std::printf("  Host Pinned Experts:    %.2f GiB (3,072 x 4.27 MiB NVFP4 slots)\n",
                gib(plan.pinned_experts_ram_bytes));
    std::printf("  Host Embed Table:       %.2f GiB (BF16, 0 MiB VRAM)\n",
                gib(plan.host_embed_ram_bytes));
}

}  // namespace extensa::models::inkling2_mini
