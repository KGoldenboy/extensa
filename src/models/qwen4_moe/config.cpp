#include "extensa/models/qwen4_moe/config.hpp"

#include "extensa/core/json.hpp"

#include <cstdio>

namespace extensa::models::qwen4_moe {

bool load_config(const std::string& model_dir, Qwen4Config& out, std::string& err) {
    const auto parsed = json::parse_file(model_dir + "/config.json");
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "failed to parse config.json: " + parsed.error;
        return false;
    }
    const auto& root = parsed.value;
    out.model_type = root.get("model_type") ? root.get("model_type")->as_string_or("") : "";
    const auto* tc = root.get("text_config");
    if (!tc || !tc->is_object()) {
        err = "config.json missing text_config object";
        return false;
    }

    auto u32 = [&](std::string_view k, uint32_t def = 0) -> uint32_t {
        const auto* v = tc->get(k);
        return v ? static_cast<uint32_t>(v->as_i64(def)) : def;
    };

    out.hidden_size = u32("hidden_size");
    out.num_hidden_layers = u32("num_hidden_layers");
    out.num_attention_heads = u32("num_attention_heads");
    out.num_key_value_heads = u32("num_key_value_heads");
    out.head_dim = u32("head_dim");
    out.num_experts = u32("num_experts");
    out.num_experts_per_tok = u32("num_experts_per_tok");
    out.moe_intermediate_size = u32("moe_intermediate_size");
    out.shared_expert_intermediate_size = u32("shared_expert_intermediate_size");
    out.vocab_size = u32("vocab_size");
    out.hc_count = u32("hc_count", 4);
    out.hc_lowrank = u32("hc_lowrank", 256);
    out.max_position_embeddings = u32("max_position_embeddings", 1048576);
    out.indexer_budget = u32("indexer_budget", 2048);
    out.indexer_compress_ratio = u32("indexer_compress_ratio", 4);
    out.split_ngram_parts = u32("split_ngram_parts", 128);
    if (const auto* v = tc->get("rms_norm_eps")) out.rms_norm_eps = static_cast<float>(v->as_f64(1e-6));
    if (const auto* v = tc->get("partial_rotary_factor")) out.partial_rotary_factor = static_cast<float>(v->as_f64(0.25));
    if (const auto* rp = tc->get("rope_parameters")) {
        if (const auto* rt = rp->get("rope_theta")) out.rope_theta = rt->as_f64(1e7);
    }

    out.is_full_attn.clear();
    if (const auto* lt = tc->get("layer_types"); lt && lt->is_array()) {
        for (const auto& item : lt->as_array()) {
            out.is_full_attn.push_back(item.as_string_or("") == "full_attention");
        }
    }
    return true;
}

bool Qwen4Config::matches_a3b_shape(std::string& mismatch) const {
    using S = Qwen4A3BShape;
    if (model_type != "qwen4_moe") { mismatch = "model_type != qwen4_moe"; return false; }
    if (hidden_size != S::kHiddenSize) { mismatch = "hidden_size mismatch"; return false; }
    if (num_hidden_layers != S::kNumLayers) { mismatch = "num_hidden_layers mismatch"; return false; }
    if (num_attention_heads != S::kQsaQHeads) { mismatch = "num_attention_heads mismatch"; return false; }
    if (num_key_value_heads != S::kQsaKvHeads) { mismatch = "num_key_value_heads mismatch"; return false; }
    if (head_dim != S::kQsaHeadDim) { mismatch = "head_dim mismatch"; return false; }
    if (num_experts != S::kNumExperts) { mismatch = "num_experts mismatch"; return false; }
    if (num_experts_per_tok != S::kTopK) { mismatch = "num_experts_per_tok mismatch"; return false; }
    if (moe_intermediate_size != S::kMoeInter) { mismatch = "moe_intermediate_size mismatch"; return false; }
    if (vocab_size != S::kVocabSize) { mismatch = "vocab_size mismatch"; return false; }
    if (hc_count != S::kHcCount || hc_lowrank != S::kHcLowRank) { mismatch = "hc shape mismatch"; return false; }
    if (is_full_attn.size() != S::kNumLayers) { mismatch = "layer_types count mismatch"; return false; }
    for (uint32_t i = 0; i < S::kNumLayers; ++i) {
        if (is_full_attn[i] != S::is_qsa_layer(i)) {
            mismatch = "layer_types pattern mismatch at layer " + std::to_string(i);
            return false;
        }
    }
    return true;
}

MemoryPlan compute_memory_plan(const Qwen4Config& /*cfg*/,
                               const DeviceInfo& dev,
                               uint32_t ctx_tokens,
                               bool fp8_dense,
                               bool q4_kv,
                               uint64_t headroom_mib) {
    using S = Qwen4A3BShape;
    MemoryPlan p;
    p.ctx_tokens = ctx_tokens;
    p.fp8_dense = fp8_dense;
    p.q4_kv = q4_kv;
    p.headroom_vram_bytes = headroom_mib << 20;

    // Exact dense weight bytes: GDN, QSA, PLE & lm_head in Q6_32 (25/32 B/w = 0.78125 B/w, lower MSE than FP8!),
    // shared experts in Block-32 MXFP8 (33/32 B/w = 1.03125 B/w, +3.75 MiB vs per-row FP8),
    // and HC up projections in FP8 for fused zero-barrier TC kernels.
    const uint64_t q6_num = fp8_dense ? 25ull : 64ull;
    const uint64_t q6_den = 32ull;
    const uint64_t mxfp8_num = fp8_dense ? 33ull : 64ull;
    const uint64_t mxfp8_den = 32ull;
    const uint64_t q_mult = fp8_dense ? 1 : 2;
    const uint64_t gdn_mat = (static_cast<uint64_t>(S::kNumGdnLayers) *
                             (S::kGdnQkvDim + S::kGdnValDim + S::kGdnValDim) * S::kHiddenSize * q6_num) / q6_den;
    const uint64_t qsa_mat = (static_cast<uint64_t>(S::kNumQsaLayers) *
                             (S::kQsaQProjOut + 2 * S::kQsaKvDim + S::kQsaQDim + S::kIdxProjOut) * S::kHiddenSize * q6_num) / q6_den;
    const uint64_t hc_mat = static_cast<uint64_t>(S::kNumLayers * 2 + 1) *
                            ((S::kHcLowRank * S::kHcStreamDim * q6_num) / q6_den +
                             (S::kHcLowRank * S::kHcStreamDim * q_mult));
    const uint64_t shared_mat = (static_cast<uint64_t>(S::kNumLayers) *
                                 (3 * S::kSharedInter * S::kHiddenSize) * mxfp8_num) / mxfp8_den;
    const uint64_t lm_head_mat = (static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * q6_num) / q6_den;
    // Tightened small BF16/F32 tensors (actual used 81.00 MiB -> 82 MiB, Stage 4 R3 reclaims 6 MiB!)
    const uint64_t small_bf16_and_scales = fp8_dense ? (82ull << 20) : (128ull << 20);
    p.dense_vram_bytes = gdn_mat + qsa_mat + hc_mat + shared_mat + lm_head_mat + small_bf16_and_scales;

    // GDN recurrent state: FP32 (60 MiB across 30 layers) + conv ring (3 MiB)
    p.gdn_state_vram_bytes = static_cast<uint64_t>(S::kNumGdnLayers) * S::kGdnValHeads * S::kGdnHeadDim * S::kGdnHeadDim * 4 +
                             (4ull << 20);

    // Phase 8 Elastic Demand-Paged QSA KV + Compressed FP8 Indexer: 0 MiB static reservation!
    // Pages (1,024 tokens: INT8 = 10.63 MiB = 7 slots; INT4 = 5.94 MiB = 4 slots) are borrowed lazily from tail
    // expert slots and spill seamlessly to GPU-mapped pinned host RAM past the hot VRAM KV cap.
    p.qsa_kv_vram_bytes = 2ull << 20;

    // Runtime activations + scratch (with headroom for batched prefill)
    p.workspace_vram_bytes = 48ull << 20;

    const uint64_t fixed_vram = p.dense_vram_bytes + p.gdn_state_vram_bytes + p.qsa_kv_vram_bytes +
                                p.workspace_vram_bytes + p.headroom_vram_bytes;
    const uint64_t avail_vram = dev.vram_free_bytes > 0 ? dev.vram_free_bytes : dev.vram_total_bytes;
    if (avail_vram > fixed_vram) {
        const uint64_t pool = avail_vram - fixed_vram;
        const uint64_t max_kv_pages = (static_cast<uint64_t>(ctx_tokens) + 1023ull) / 1024ull;
        const uint64_t slots_per_kv_page = q4_kv ? 4ull : 7ull;
        const uint64_t max_pool_slots = S::kTotalExperts + max_kv_pages * slots_per_kv_page;
        const uint32_t slots = static_cast<uint32_t>(std::min<uint64_t>(pool / S::kExpertSlotBytes, max_pool_slots));
        p.expert_cache_slots = slots;
        p.expert_cache_vram_bytes = static_cast<uint64_t>(slots) * S::kExpertSlotBytes;
    }

    p.pinned_experts_ram_bytes = static_cast<uint64_t>(S::kTotalExperts) * S::kExpertSlotBytes;
    p.host_embed_ram_bytes = static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * 2;
    p.ple_ssd_bytes = 20480500000ull;  // ~19.07 GiB (exact value updated from archive in inspect/load)
    return p;
}

void print_memory_plan(const MemoryPlan& p, const DeviceInfo& dev) {
    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    const uint64_t total_vram_used = p.dense_vram_bytes + p.gdn_state_vram_bytes + p.qsa_kv_vram_bytes +
                                     p.workspace_vram_bytes + p.expert_cache_vram_bytes;
    std::printf("\n=== Extensa Memory Plan (Qwen4-35B-A3B on %s) ===\n", dev.name.c_str());
    std::printf("  GPU: sm_%d%d, %d SMs, %.2f GiB total / %.2f GiB free, L2 %.1f MiB (persist %.1f MiB)\n",
                dev.cc_major, dev.cc_minor, dev.sm_count,
                gib(dev.vram_total_bytes), gib(dev.vram_free_bytes),
                mib(dev.l2_cache_bytes), mib(dev.max_persisting_l2_bytes));
    std::printf("  [VRAM] Dense weights (%s): %6.2f GiB\n", p.fp8_dense ? "Q6/MXFP8" : "BF16", gib(p.dense_vram_bytes));
    std::printf("  [VRAM] GDN state (FP32, L2-fit):  %6.1f MiB (constant at any ctx)\n", mib(p.gdn_state_vram_bytes));
    std::printf("  [VRAM] QSA KV @ %uK (%s):    %6.1f MiB static (%u slots/1K page + 0.32 MiB/1K FP8 idx)\n",
                p.ctx_tokens / 1024, p.q4_kv ? "INT4 elastic" : "INT8 elastic", mib(p.qsa_kv_vram_bytes),
                p.q4_kv ? 4u : 7u);
    std::printf("  [VRAM] Workspace / scratch:       %6.1f MiB\n", mib(p.workspace_vram_bytes));
    std::printf("  [VRAM] Unified Expert Cache:      %6.2f GiB (%u / %u slots = %.1f%%)\n",
                gib(p.expert_cache_vram_bytes), p.expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                100.0 * p.expert_cache_slots / Qwen4A3BShape::kTotalExperts);
    std::printf("  [VRAM] Planned Total / Headroom:  %6.2f GiB / %.0f MiB\n", gib(total_vram_used), mib(p.headroom_vram_bytes));
    std::printf("  [RAM ] Pinned NVFP4 Experts:      %6.2f GiB (GPU-mapped for dual-bus CPU+PCIe)\n", gib(p.pinned_experts_ram_bytes));
    std::printf("  [RAM ] Host embed_tokens (BF16):  %6.2f GiB\n", gib(p.host_embed_ram_bytes));
    std::printf("  [NVMe] PLE N-gram table (FP8):    %6.2f GiB (io_uring O_DIRECT, 0 GiB pinned RAM)\n", gib(p.ple_ssd_bytes));
}

}  // namespace extensa::models::qwen4_moe
