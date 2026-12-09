#include "extensa/models/qwen4_moe/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>

namespace extensa::models::qwen4_moe {

void compute_ple_row_ids(int32_t tok,
                         int32_t prev1,
                         int32_t prev2,
                         const PleTableStore& ple,
                         uint64_t out_rows[Qwen4A3BShape::kPleNumHeads]) {
    constexpr int32_t kEos = Qwen4A3BShape::kEotTokenId;  // 248044 (<|endoftext|>)
    int64_t ctx[3];
    ctx[0] = tok;
    bool cut = (prev1 < 0 || prev1 == kEos);
    ctx[1] = cut ? kEos : prev1;
    cut = cut || (prev2 < 0 || prev2 == kEos);
    ctx[2] = cut ? kEos : prev2;

    const uint64_t m0 = static_cast<uint64_t>(ple.layer_multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(ple.layer_multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(ple.layer_multipliers[2]);

    const uint64_t mix2 = (static_cast<uint64_t>(ctx[0]) * m0) ^ (static_cast<uint64_t>(ctx[1]) * m1);
    const uint64_t mix3 = mix2 ^ (static_cast<uint64_t>(ctx[2]) * m2);

    for (uint32_t g = 0; g < 8; ++g) {
        const uint64_t v2 = static_cast<uint64_t>(ple.head_vocab_sizes[g]);
        const uint64_t o2 = static_cast<uint64_t>(ple.head_offsets[g]);
        out_rows[g] = (mix2 % v2) + o2;

        const uint64_t v3 = static_cast<uint64_t>(ple.head_vocab_sizes[8 + g]);
        const uint64_t o3 = static_cast<uint64_t>(ple.head_offsets[8 + g]);
        out_rows[8 + g] = (mix3 % v3) + o3;
    }
}

PleCacheLayout compute_ple_cache_layout(uint32_t requested_mb) {
    const uint32_t clamped = std::clamp(requested_mb, PleCacheLayout::kMinMb, PleCacheLayout::kMaxMb);
    uint32_t pow2_mb = 1u;
    while ((pow2_mb << 1) <= clamped) pow2_mb <<= 1;

    constexpr uint32_t kRowsPerMib = (1024u * 1024u) / Qwen4A3BShape::kPleRowDim;
    const uint32_t entries = pow2_mb * kRowsPerMib;
    uint32_t log2_entries = 0u;
    for (uint32_t v = entries; v > 1u; v >>= 1) ++log2_entries;

    PleCacheLayout layout;
    layout.cache_mb = pow2_mb;
    layout.entries = entries;
    layout.mask = entries - 1u;
    layout.hash_shift = 64u - log2_entries;
    return layout;
}

Qwen4Engine::~Qwen4Engine() { release(); }

void Qwen4Engine::release() {
    vision_.release();
    cpu_pool_.shutdown();
    blas_.release();
    deferred_active_slots_ = 0xFFFFFFFFu;
    if (ev_a_) { cuda_event_destroy(ev_a_); ev_a_ = nullptr; }
    if (ev_b_) { cuda_event_destroy(ev_b_); ev_b_ = nullptr; }
    if (ev_gpu_done_) { cuda_event_destroy(ev_gpu_done_); ev_gpu_done_ = nullptr; }
    if (ev_pre_h2d_) { cuda_event_destroy(ev_pre_h2d_); ev_pre_h2d_ = nullptr; }
    if (ev_combine_done_) { cuda_event_destroy(ev_combine_done_); ev_combine_done_ = nullptr; }
    if (ev_promo_wait_) { cuda_event_destroy(ev_promo_wait_); ev_promo_wait_ = nullptr; }
    if (ev_promo_batch_done_) { cuda_event_destroy(ev_promo_batch_done_); ev_promo_batch_done_ = nullptr; }
    if (ev_router_) { cuda_event_destroy(ev_router_); ev_router_ = nullptr; }
    for (auto& ps : promo_ring_) {
        if (ps.ev_wait) { cuda_event_destroy(ps.ev_wait); ps.ev_wait = nullptr; }
        if (ps.ev_done) { cuda_event_destroy(ps.ev_done); ps.ev_done = nullptr; }
        ps.active = false;
    }
    if (copy_stream_) { cuda_stream_destroy(copy_stream_); copy_stream_ = nullptr; }
    if (stream_) {
        cuda_stream_destroy(stream_);
        stream_ = nullptr;
    }
    if (h_pinned_block_) {
        cuda_free_pinned_small(h_pinned_block_);
        h_pinned_block_ = nullptr;
    }
    if (h_mega_pinned_) {
        cuda_free_pinned_small(h_mega_pinned_);
        h_mega_pinned_ = nullptr;
    }
    for (auto& pm : kv_pages_) {
        if (pm.host_ptr) {
            cuda_free_pinned_small(pm.host_ptr);
            pm.host_ptr = nullptr;
        }
    }
    kv_pages_.clear();
    for (auto& pr : free_host_kv_pool_) {
        if (pr.first) cuda_free_pinned_small(pr.first);
    }
    free_host_kv_pool_.clear();
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    active_expert_slots_ = 0;
    radix_cache_.clear();
    runtime_vram_.release();
    vk_igpu_.release();
    w_ = nullptr;
    drafter_ = nullptr;
}

bool Qwen4Engine::init(Qwen4Weights* weights,
                       uint32_t max_ctx,
                       std::string& err,
                       DFlash2Drafter* drafter,
                       uint64_t vram_headroom_mib,
                       uint32_t ple_cache_mb) {
    using S = Qwen4A3BShape;
    release();
    w_ = weights;
    drafter_ = (drafter && drafter->is_loaded()) ? drafter : nullptr;
    max_ctx_ = max_ctx;

    if (!cuda_stream_create(stream_, err)) return false;
    if (!cuda_stream_create(copy_stream_, err)) return false;
    if (!cuda_event_create(ev_router_, err)) return false;
    if (!cuda_event_create(ev_a_, err)) return false;
    if (!cuda_event_create(ev_b_, err)) return false;
    if (!cuda_event_create(ev_gpu_done_, err)) return false;
    if (!cuda_event_create(ev_pre_h2d_, err)) return false;
    if (!cuda_event_create(ev_combine_done_, err)) return false;
    if (!cuda_event_create(ev_promo_wait_, err)) return false;
    if (!cuda_event_create(ev_promo_batch_done_, err)) return false;
    if (!blas_.init(stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (!cuda_event_create(ps.ev_wait, err)) return false;
        if (!cuda_event_create(ps.ev_done, err)) return false;
        ps.active = false;
    }
    const uint32_t hw_threads = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    uint32_t cpu_threads = 0u;  // 0 = auto physical-core default via discover_cpu_topology()
    if (const char* env_t = std::getenv("EXTENSA_CPU_THREADS")) {
        const int v = std::atoi(env_t);
        if (v >= 1) {
            cpu_threads = std::clamp(static_cast<uint32_t>(v), 1u, hw_threads);
        }
    }
    cpu_pool_.init(cpu_threads);

    // Compute exact runtime VRAM requirement (Stage 4 R2+R3+R4+R5: ~93.8 MiB @ 128K vs 151.0 MiB!).
    const uint64_t gdn_state_per_layer =
        static_cast<uint64_t>(S::kGdnValHeads) * S::kGdnHeadDim * S::kGdnHeadDim * sizeof(float);
    const uint64_t gdn_hist_per_layer = static_cast<uint64_t>(S::kGdnQkvDim) * 3u * sizeof(float);
    const uint64_t ple_hist_bytes = static_cast<uint64_t>(S::kHcStreamDim) * 9u * sizeof(float);
    const uint64_t idx_tail_per_layer = 3ull * S::kIdxHeadDim * sizeof(float);

    const uint64_t max_blocks = (static_cast<uint64_t>(max_ctx_) + S::kIdxCompressRatio - 1u) / S::kIdxCompressRatio + 2u;
    max_kv_pages_ = std::max<uint32_t>(1u, (max_ctx_ + kernels::QsaKvView::kPageTokens - 1u) / kernels::QsaKvView::kPageTokens);
    if (max_kv_pages_ > 480u) {
        err = "max_ctx exceeds elastic page table capacity (max 480K tokens)";
        return false;
    }

    const uint64_t gdn_state_total = S::kNumGdnLayers * align_up(gdn_state_per_layer, 256);
    const uint64_t idx_tail_total = S::kNumQsaLayers * align_up(idx_tail_per_layer, 256);
    const uint64_t small_state_total =
        S::kNumGdnLayers * align_up(gdn_hist_per_layer, 256) +
        align_up(ple_hist_bytes, 256) +
        idx_tail_total;
    const uint64_t total_state_bytes = gdn_state_total + small_state_total;
    const uint64_t idx_scores_bytes =
        align_up(static_cast<uint64_t>(kMaxLogitsRows) * (max_blocks + 1024u) * sizeof(float), 256);
    // Stage 4 R4 + Stage 6A: Immutable conv/PLE verify replay allows V=16 without 46.6 MiB snapshot blowup,
    // and SAM V=9..16 uses fused argmax so d_logits_ stays capped at kMaxLogitsRows=8 rows!
    const uint64_t verify_extra_bytes = drafter_ ? (
        (kMaxVerifyWindow - 1u) * align_up(idx_tail_total, 256) +
        align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim * sizeof(float), 256) +
        align_up(static_cast<uint64_t>(kMaxVerifyWindow) * S::kHcStreamDim * sizeof(float), 256) +
        align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim * sizeof(float), 256) +
        2u * align_up(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads * sizeof(float), 256) +
        align_up(static_cast<uint64_t>(kMaxLogitsRows) * S::kVocabSize * sizeof(float), 256) +
        (512ull << 10)) : align_up(static_cast<uint64_t>(S::kVocabSize) * sizeof(float), 256);
    // Stage 4 R2+R3+R5: Exact scratch sizing (no permanent 32 MiB d_w_bf16_scratch_, B=16 d_b_* -> ~4.6 MiB used, 6.5 MiB cap)
    const uint64_t scratch_bytes = (6656ull << 10) + idx_scores_bytes + verify_extra_bytes;
    const uint64_t total_runtime = total_state_bytes + scratch_bytes;

    if (!runtime_vram_.init(total_runtime, err)) return false;

    // 1. Recurrent states: contiguous GDN states, then contiguous small states (conv_hist[0..29], ple_hist, idx_tail[0..9]).
    d_state_base_ = runtime_vram_.base();
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        d_gdn_state_[i] = static_cast<float*>(runtime_vram_.alloc(gdn_state_per_layer, 256));
    }
    gdn_state_layer_stride_floats_ = (S::kNumGdnLayers > 1u)
        ? static_cast<uint64_t>(d_gdn_state_[1] - d_gdn_state_[0])
        : (gdn_state_per_layer / sizeof(float));
    gdn_state_total_bytes_ = align_up(runtime_vram_.used(), 256);
    d_small_state_base_ = d_state_base_ + gdn_state_total_bytes_;
    for (uint32_t i = 0; i < S::kNumGdnLayers; ++i) {
        d_gdn_conv_hist_[i] = static_cast<float*>(runtime_vram_.alloc(gdn_hist_per_layer, 256));
    }
    gdn_conv_layer_stride_floats_ = (S::kNumGdnLayers > 1u)
        ? static_cast<uint64_t>(d_gdn_conv_hist_[1] - d_gdn_conv_hist_[0])
        : (gdn_hist_per_layer / sizeof(float));
    d_ple_hist_ = static_cast<float*>(runtime_vram_.alloc(ple_hist_bytes, 256));
    const uint64_t idx_tail_begin = align_up(runtime_vram_.used(), 256);
    d_idx_tail_base_ = d_state_base_ + idx_tail_begin;
    for (uint32_t i = 0; i < S::kNumQsaLayers; ++i) {
        d_idx_tail_[i] = static_cast<float*>(runtime_vram_.alloc(idx_tail_per_layer, 256));
        idx_tail_off_[i] = reinterpret_cast<uint8_t*>(d_idx_tail_[i]) - d_idx_tail_base_;
    }
    state_zero_bytes_ = align_up(runtime_vram_.used(), 256);
    small_state_bytes_ = state_zero_bytes_ - gdn_state_total_bytes_;
    idx_tail_total_bytes_ = state_zero_bytes_ - idx_tail_begin;

    // 2. Stage 4 R1: Allocate Unified VRAM Expert Cache AFTER runtime_vram_ and blas_ are allocated!
    if (w_->expert_cache_vram.base() == nullptr && w_->pinned_experts.host_base() != nullptr) {
        uint64_t hm_mib = vram_headroom_mib;
        if (const char* env_hm = std::getenv("EXTENSA_VRAM_HEADROOM_MIB")) {
            const int v = std::atoi(env_hm);
            if (v >= 16 && v <= 1024) hm_mib = static_cast<uint64_t>(v);
        }
        if (!w_->allocate_expert_cache(max_ctx_, hm_mib << 20, err)) return false;
    }

    // 2b. Elastic Demand-Paged QSA KV + Stage 6B VRAM-resident pooled-indexer page tables
    d_kv_page_ptrs_ = static_cast<uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(max_kv_pages_) * sizeof(uint8_t*), 256));
    d_idx_page_ptrs_ = static_cast<uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(max_kv_pages_) * sizeof(uint8_t*), 256));
    kv_pages_.assign(max_kv_pages_, KvPageMeta{});
    free_idx_vram_pool_.clear();
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    active_expert_slots_ = w_->expert_cache_slots;
    {
        // Universal multi-GPU hot VRAM KV cap:
        // - Surplus slots above kTotalExperts (e.g. 24-32 GB RTX 5090) give 100% free VRAM KV with 0 expert evictions.
        // - On 8-16 GB cards, allow ~10% of expert pool (~38K on 8 GB, ~90K on 16 GB) for hot VRAM KV
        //   (preserving 2K attention sinks + most recent tokens), spilling cold middle pages to mapped pinned RAM.
        const uint32_t surplus_pages = (w_->expert_cache_slots > S::kTotalExperts)
            ? ((w_->expert_cache_slots - S::kTotalExperts) / kernels::QsaKvView::kSlotsPerPage)
            : 0u;
        const uint32_t borrow_cap_pages = std::max<uint32_t>(
            4u, std::min<uint32_t>(w_->expert_cache_slots, S::kTotalExperts) / 80u);
        vram_kv_page_cap_ = std::min<uint32_t>(max_kv_pages_, surplus_pages + borrow_cap_pages);
        if (const char* env_vp = std::getenv("EXTENSA_VRAM_KV_PAGES")) {
            const int v = std::atoi(env_vp);
            if (v >= 0) vram_kv_page_cap_ = std::min<uint32_t>(max_kv_pages_, static_cast<uint32_t>(v));
        }
    }

    // 3. Activation & logits scratch
    auto alloc_f32 = [&](uint64_t n) -> float* {
        return static_cast<float*>(runtime_vram_.alloc(n * sizeof(float), 256));
    };
    d_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(S::kHiddenSize * sizeof(uint16_t), 256));
    d_R_ = alloc_f32(S::kHcStreamDim);
    d_xn_ = alloc_f32(S::kHcStreamDim);
    d_hc_lo_ = alloc_f32(S::kHcLowRank);
    d_hc_gate_ = alloc_f32(S::kHcStreamDim);
    d_hc_inject_ = alloc_f32(S::kHcCount);
    d_mixed_ = alloc_f32(S::kHiddenSize);
    d_block_out_ = alloc_f32(S::kHiddenSize);

    d_ple_raw_fp8_ = static_cast<uint8_t*>(runtime_vram_.alloc(S::kPleEmbedDim, 256));
    d_ple_emb_ = alloc_f32(S::kPleEmbedDim);
    d_ple_key_raw_ = alloc_f32(S::kHcStreamDim);
    d_ple_key_ = alloc_f32(S::kHcStreamDim);
    d_ple_val_ = alloc_f32(S::kHiddenSize);
    d_ple_query_ = alloc_f32(S::kHcStreamDim);
    d_ple_gated_ = alloc_f32(S::kHcStreamDim);
    d_ple_norm_ = alloc_f32(S::kHcStreamDim);

    d_gdn_qkv_in_ = alloc_f32(S::kGdnQkvDim);
    d_gdn_qkv_ = alloc_f32(S::kGdnQkvDim);
    d_gdn_z_ = alloc_f32(S::kGdnValDim);
    d_gdn_alpha_ = alloc_f32(S::kGdnValHeads);
    d_gdn_beta_in_ = alloc_f32(S::kGdnValHeads);
    d_gdn_gate_ = alloc_f32(S::kGdnValHeads);
    d_gdn_beta_ = alloc_f32(S::kGdnValHeads);
    d_gdn_attn_ = alloc_f32(S::kGdnValDim);
    d_gdn_out_ = alloc_f32(S::kGdnValDim);

    d_qsa_qfull_ = alloc_f32(S::kQsaQProjOut);
    d_qsa_k_ = alloc_f32(S::kQsaKvDim);
    d_qsa_v_ = alloc_f32(S::kQsaKvDim);
    d_qsa_q_ = alloc_f32(S::kQsaQDim);
    d_qsa_attn_ = alloc_f32(S::kQsaQDim);
    d_idx_qk_ = alloc_f32(S::kIdxProjOut);
    d_idx_scores_ = alloc_f32(static_cast<uint64_t>(kMaxLogitsRows) * (max_blocks + 1024u));
    d_idx_cells_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxVerifyWindow) * (S::kIdxBudget + 16u) * sizeof(int32_t), 256));

    d_router_logits_ = alloc_f32(S::kNumExperts);
    d_router_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(S::kTopK * sizeof(int32_t), 256));
    d_router_weights_ = alloc_f32(S::kTopK);
    d_shared_gate_ = alloc_f32(S::kSharedInter);
    d_shared_up_ = alloc_f32(S::kSharedInter);
    d_shared_inter_ = alloc_f32(S::kSharedInter);
    d_shared_out_ = alloc_f32(S::kHiddenSize);
    d_shared_gate_scalar_ = alloc_f32(4);
    d_moe_inter_ = alloc_f32(S::kTopK * S::kMoeInter);
    d_slot_ptrs_ = static_cast<const uint8_t**>(runtime_vram_.alloc(S::kTopK * sizeof(const uint8_t*), 256));
    d_hit_weights_ = alloc_f32(S::kTopK);
    d_cpu_moe_out_ = alloc_f32(S::kHiddenSize);
    d_miss_staging_ = nullptr;

    d_logits_ = alloc_f32(static_cast<uint64_t>(drafter_ ? kMaxLogitsRows : 1u) * S::kVocabSize);
    d_argmax_id_ = static_cast<int32_t*>(runtime_vram_.alloc(sizeof(int32_t), 256));

    // Grouped GPU MoE scratch (B <= 16, topk=8 -> max 128 pairs).
    // Pack all 5 metadata arrays contiguously (6,144 B) + Stage 5B device expert map (40 KB) & hit count!
    d_b_moe_inter_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * S::kMoeInter);
    auto* d_g_meta = static_cast<uint8_t*>(runtime_vram_.alloc(6144u, 256));
    d_g_unique_slots_ = reinterpret_cast<const uint8_t**>(d_g_meta);
    d_g_unique_off_ = reinterpret_cast<uint32_t*>(d_g_meta + 2048u);
    d_g_unique_cnt_ = reinterpret_cast<uint32_t*>(d_g_meta + 3072u);
    d_g_pair_tok_ = reinterpret_cast<uint32_t*>(d_g_meta + 4096u);
    d_g_pair_w_ = reinterpret_cast<float*>(d_g_meta + 5120u);
    auto* d_gm_meta = static_cast<uint8_t*>(runtime_vram_.alloc(6144u, 256));
    d_gm_unique_slots_ = reinterpret_cast<const uint8_t**>(d_gm_meta);
    d_gm_unique_off_ = reinterpret_cast<uint32_t*>(d_gm_meta + 2048u);
    d_gm_unique_cnt_ = reinterpret_cast<uint32_t*>(d_gm_meta + 3072u);
    d_gm_pair_tok_ = reinterpret_cast<uint32_t*>(d_gm_meta + 4096u);
    d_gm_pair_w_ = reinterpret_cast<float*>(d_gm_meta + 5120u);
    d_expert_to_slot_ = static_cast<int32_t*>(runtime_vram_.alloc(S::kTotalExperts * sizeof(int32_t), 256));
    d_num_unique_hits_ = static_cast<uint32_t*>(runtime_vram_.alloc(sizeof(uint32_t), 256));
    device_expert_map_dirty_ = true;

    // DFlash2 verify rollback buffers (Stage 4 R4: immutable GDN state + immutable conv_hist + immutable ple_hist!)
    if (drafter_) {
        idx_tail_snap_stride_bytes_ = (idx_tail_total_bytes_ + 255ull) & ~255ull;
        auto* idx_snap_base = static_cast<uint8_t*>(
            runtime_vram_.alloc(idx_tail_snap_stride_bytes_ * (kMaxVerifyWindow - 1u), 256));
        for (uint32_t t = 0; t < kMaxVerifyWindow - 1u; ++t) {
            d_verify_idx_tail_snaps_[t] = idx_snap_base + static_cast<size_t>(t) * idx_tail_snap_stride_bytes_;
        }
        d_verify_gdn_conv_in_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim);
        d_verify_ple_norm_ = alloc_f32(static_cast<uint64_t>(kMaxVerifyWindow) * S::kHcStreamDim);
        d_verify_gdn_qkv_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnQkvDim);
        d_verify_gdn_gate_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads);
        d_verify_gdn_beta_ = alloc_f32(static_cast<uint64_t>(S::kNumGdnLayers) * kMaxVerifyWindow * S::kGdnValHeads);
        d_verify_qsa_idx_k_ = alloc_f32(static_cast<uint64_t>(S::kNumQsaLayers) * kMaxVerifyWindow * S::kIdxHeadDim);
        d_verify_argmax_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(kMaxVerifyWindow * sizeof(int32_t), 256));
        d_verify_res_ = static_cast<kernels::VerifyAcceptResult*>(runtime_vram_.alloc(sizeof(kernels::VerifyAcceptResult), 256));
        d_verify_draft_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(kMaxDraftRows * sizeof(int32_t), 256));
        d_pen_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(16384ull * sizeof(int32_t), 256));
        d_pen_counts_ = static_cast<uint32_t*>(runtime_vram_.alloc(16384ull * sizeof(uint32_t), 256));
    } else {
        idx_tail_snap_stride_bytes_ = 0;
        d_verify_idx_tail_snaps_.fill(nullptr);
        d_verify_gdn_conv_in_ = nullptr;
        d_verify_ple_norm_ = nullptr;
        d_verify_gdn_qkv_ = nullptr;
        d_verify_gdn_gate_ = nullptr;
        d_verify_gdn_beta_ = nullptr;
        d_verify_qsa_idx_k_ = nullptr;
        d_verify_argmax_ids_ = nullptr;
        d_verify_res_ = nullptr;
        d_verify_draft_ids_ = nullptr;
        d_pen_ids_ = nullptr;
        d_pen_counts_ = nullptr;
    }

    // Batched chunk/verify scratch (Stage 4 R2+R5: NO permanent 32 MiB d_w_bf16_scratch_; B=16 activations!)
    d_x_bf16_scratch_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim * 2u, 256));
    d_b_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize * 2u, 256));
    d_b_ple_fp8_ = static_cast<uint8_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kPleEmbedDim, 256));
    d_b_R_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_xn_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_lo_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcLowRank);
    d_b_hc_gate_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    d_b_hc_inject_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcCount);
    d_b_mixed_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    d_b_block_out_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    // Keep >= 1 MiB for gemv_q6_lmhead_argmax_batch (970 KB) and topk_batch_f32 (256 KB)!
    d_b_tmp8192_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim, 262144ull));
    d_b_tmp4096_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kGdnValDim);
    d_b_tmp2048_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHiddenSize);
    // Keep >= 16,384 floats (64 KB) each for GPU repetition penalty scratch!
    d_b_tmp512_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kIdxProjOut, 16384ull));
    d_b_tmp512_b_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kQsaKvDim, 16384ull));
    d_b_tmp512_c_ = alloc_f32(std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kSharedInter, 16384ull));
    d_b_small_a_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kNumExperts);
    d_b_small_b_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kGdnValHeads);
    d_b_router_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * sizeof(int32_t), 256));
    d_b_router_weights_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK);
    d_b_slot_ptrs_ = static_cast<const uint8_t**>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK * sizeof(const uint8_t*), 256));
    d_b_hit_weights_ = alloc_f32(static_cast<uint64_t>(kMaxPrefillBatch) * S::kTopK);
    if (!d_b_hit_weights_) {
        err = "runtime_vram_ arena exhausted during init (used=" + std::to_string(runtime_vram_.used()) +
              ", cap=" + std::to_string(runtime_vram_.capacity()) + ")";
        return false;
    }

    // 4. Small pinned host block (decode + B=32 batch buffers + 4-slot async LRFU promo ring = ~7.8 MiB)
    const uint64_t pinned_total = (1ull << 20) + kPromoRing * S::kExpertSlotBytes;
    if (!cuda_alloc_pinned_small(h_pinned_block_, pinned_total, err)) return false;
    auto* hb = static_cast<uint8_t*>(h_pinned_block_);
    h_router_ids_ = reinterpret_cast<int32_t*>(hb);
    h_router_weights_ = reinterpret_cast<float*>(hb + 256);
    h_argmax_id_ = reinterpret_cast<int32_t*>(hb + 512);
    h_slot_ptrs_ = reinterpret_cast<const uint8_t**>(hb + 768);
    h_hit_weights_ = reinterpret_cast<float*>(hb + 1024);
    h_ple_fp8_ = hb + 2048;
    h_mixed_ = reinterpret_cast<float*>(hb + 4096);
    h_cpu_moe_out_ = reinterpret_cast<float*>(hb + 4096 + S::kHiddenSize * 4u);

    h_b_ids_ = reinterpret_cast<int32_t*>(hb + 32768);
    h_b_weights_ = reinterpret_cast<float*>(hb + 36864);
    h_b_slot_ptrs_ = reinterpret_cast<const uint8_t**>(hb + 40960);
    h_b_hit_weights_ = reinterpret_cast<float*>(hb + 45056);
    // Contiguous 6,144 B layout matching d_g_meta (1 single H2D copy per layer!)
    h_g_unique_slots_ = reinterpret_cast<const uint8_t**>(hb + 49152);                  // +0    (2048 B)
    h_g_unique_off_ = reinterpret_cast<uint32_t*>(hb + 51200);                          // +2048 (1024 B)
    h_g_unique_cnt_ = reinterpret_cast<uint32_t*>(hb + 52224);                          // +3072 (1024 B)
    h_g_pair_tok_ = reinterpret_cast<uint32_t*>(hb + 53248);                            // +4096 (1024 B)
    h_g_pair_w_ = reinterpret_cast<float*>(hb + 54272);                                 // +5120 (1024 B)
    h_verify_res_ = reinterpret_cast<kernels::VerifyAcceptResult*>(hb + 61184);          // 256 B
    h_verify_argmax_ids_ = reinterpret_cast<int32_t*>(hb + 61440);                      // 64 B
    h_verify_draft_ids_ = reinterpret_cast<int32_t*>(hb + 61568);                       // 64 B
    h_kv_page_ptrs_ = reinterpret_cast<uint8_t**>(hb + 61696);                          // up to 480 page ptrs (3840 B)
    h_b_ple_fp8_ = hb + 65536;                                                          // 32 KB (16 * 2048)
    h_idx_page_ptrs_ = reinterpret_cast<uint8_t**>(hb + 102400);                        // up to 480 idx ptrs (3840 B)
    h_b_emb_ = reinterpret_cast<uint16_t*>(hb + 131072);                                // 128 KB
    h_b_mixed_ = reinterpret_cast<float*>(hb + 262144);                                 // 256 KB
    h_b_cpu_out_ = reinterpret_cast<float*>(hb + 524288);                               // 256 KB
    // Contiguous 6,144 B pinned layout for PCIe GPU-offloaded misses (fits in unused gap before 1 MiB)
    h_gm_unique_slots_ = reinterpret_cast<const uint8_t**>(hb + 786432);                // +0    (2048 B)
    h_gm_unique_off_ = reinterpret_cast<uint32_t*>(hb + 788480);                        // +2048 (1024 B)
    h_gm_unique_cnt_ = reinterpret_cast<uint32_t*>(hb + 789504);                        // +3072 (1024 B)
    h_gm_pair_tok_ = reinterpret_cast<uint32_t*>(hb + 790528);                          // +4096 (1024 B)
    h_gm_pair_w_ = reinterpret_cast<float*>(hb + 791552);                               // +5120 (1024 B)

    h_promo_bounce_ = hb + (1ull << 20);
    for (uint32_t p = 0; p < kPromoRing; ++p) {
        promo_ring_[p].h_bounce = h_promo_bounce_ + static_cast<uint64_t>(p) * S::kExpertSlotBytes;
    }

    // 5. Initialize VRAM expert cache (Stage 4 C1+C5+C6: indexed binary min-heap + idle-DDR5 burst, no dead slot_ref_bit_)
    expert_to_slot_.assign(S::kTotalExperts, -1);
    slot_to_expert_.assign(w_->expert_cache_slots, -1);
    miss_seen_bit_.assign(S::kTotalExperts, 0);
    expert_lrfu_.assign(S::kTotalExperts, 0.0f);
    expert_session_hits_.assign(S::kTotalExperts, 0.0);
    lrfu_inv_decay_ = 1.0;
    lrfu_step_counter_ = 0;
    free_slot_cursor_ = 0;
    rounds_since_prefill_ = 0;
    slot_heap_pos_.assign(w_->expert_cache_slots, -1);
    heap_slot_.clear();
    heap_slot_.reserve(w_->expert_cache_slots);
    promo_queue_.clear();
    promo_queue_.reserve(64);
    promo_queued_bit_.assign(S::kTotalExperts, 0);
    pending_round_promos_.clear();

    if (w_->expert_cache_slots >= S::kTotalExperts && w_->pinned_experts.host_base() != nullptr) {
        const uint64_t total_exp_bytes = static_cast<uint64_t>(S::kTotalExperts) * S::kExpertSlotBytes;
        if (w_->pinned_experts.is_file_backed()) {
            // Chunked readahead + upload so a 24+ GB GPU + 16 GB RAM host avoids 4 KiB MADV_RANDOM faults.
            const uint64_t chunk_bytes = 32ull * S::kExpertSlotBytes;
            for (uint64_t off = 0; off < total_exp_bytes; off += chunk_bytes) {
                const uint64_t cur = std::min(chunk_bytes, total_exp_bytes - off);
                w_->pinned_experts.advise_willneed(off, cur);
                if (off + cur < total_exp_bytes) {
                    w_->pinned_experts.advise_willneed(off + cur, std::min(chunk_bytes, total_exp_bytes - (off + cur)));
                }
                if (!cuda_copy_h2d(w_->expert_cache_vram.base() + off, w_->pinned_experts.host_base() + off, cur, err)) {
                    return false;
                }
            }
        } else if (!cuda_copy_h2d(w_->expert_cache_vram.base(), w_->pinned_experts.host_base(), total_exp_bytes, err)) {
            return false;
        }
        for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
            expert_to_slot_[gid] = static_cast<int32_t>(gid);
            slot_to_expert_[gid] = static_cast<int32_t>(gid);
        }
        free_slot_cursor_ = S::kTotalExperts;
        heap_rebuild();
    }

    // 5b. Initialize Stage 6A Zero-VRAM O(1) Online Suffix Automaton (SAM)
    ngram_clear();

    // 5c. Opt-in zero-copy Vulkan iGPU co-processor (EXTENSA_IGPU=1) sharing pinned_experts DDR5.
    //     Default OFF: on Arrow Lake 255H + 2 MiB THP, Stage 5 14-core AVX-VNNI runs ~178 us/layer
    //     vs Vulkan's ~158 us submit RTT + shared package TDP + 16.88 GiB iGPU TLB walk; kept opt-in
    //     for low-CPU-load mode (EXTENSA_IGPU=1 EXTENSA_IGPU_FRAC=1.0) and larger unified iGPUs (e.g. Strix Halo).
    igpu_enabled_ = false;
    igpu_min_u_ = 8u;
    igpu_frac_ = 0.45f;
    {
        bool want_igpu = false;
        if (const char* env_ig = std::getenv("EXTENSA_IGPU")) {
            want_igpu = (std::atoi(env_ig) != 0);
        }
        if (const char* env_mu = std::getenv("EXTENSA_IGPU_MIN_U")) {
            const int v = std::atoi(env_mu);
            if (v >= 2 && v <= 64) igpu_min_u_ = static_cast<uint32_t>(v);
        }
        if (const char* env_fr = std::getenv("EXTENSA_IGPU_FRAC")) {
            const float f = static_cast<float>(std::atof(env_fr));
            if (f > 0.05f && f <= 1.0f) igpu_frac_ = f;
        }
        // VK_EXT_external_memory_host imports anonymous host RAM; a file-backed expert store cannot be imported.
        if (want_igpu && w_->pinned_experts.is_file_backed()) {
            std::fprintf(stderr, "[extensa] iGPU MoE co-processor disabled: not supported with --expert-store mmap\n");
            want_igpu = false;
        }
        if (want_igpu && w_->pinned_experts.host_base() != nullptr && w_->expert_cache_slots < S::kTotalExperts) {
            std::string igpu_info;
            if (vk_igpu_.init(w_->pinned_experts.host_base(), w_->pinned_experts.capacity(), igpu_info)) {
                igpu_enabled_ = true;
                std::fprintf(stderr, "[extensa] iGPU MoE co-processor: %s (min_u=%u, frac=%.2f)\n",
                             igpu_info.c_str(), igpu_min_u_, igpu_frac_);
            }
        }
    }

    // 5d. Stage 3b: Opt-in dual-bus PCIe GPU+CPU missed-expert co-processing (EXTENSA_PCIE_MOE=1).
    //     Default OFF: empirically on GTX 1080 + dual-channel DDR4-2400, zero-copy PCIe reads contend
    //     with the 4-core CPU over the shared DDR4 memory controller; kept opt-in for wider-bus hosts.
    pcie_moe_enabled_ = false;
    pcie_moe_min_u_ = 4u;
    pcie_moe_frac_ = 0.35f;
    {
        bool want_pcie = false;
        if (const char* env_pm = std::getenv("EXTENSA_PCIE_MOE")) {
            want_pcie = (std::atoi(env_pm) != 0);
        }
        if (const char* env_mu = std::getenv("EXTENSA_PCIE_MOE_MIN_U")) {
            const int v = std::atoi(env_mu);
            if (v >= 1 && v <= 64) pcie_moe_min_u_ = static_cast<uint32_t>(v);
        }
        if (const char* env_fr = std::getenv("EXTENSA_PCIE_MOE_FRAC")) {
            const float f = static_cast<float>(std::atof(env_fr));
            if (f >= 0.0f && f <= 1.0f) pcie_moe_frac_ = f;
        }
        if (want_pcie && pcie_moe_frac_ > 0.01f && !igpu_enabled_ &&
            w_->pinned_experts.dev_base() != nullptr && w_->expert_cache_slots < S::kTotalExperts) {
            pcie_moe_enabled_ = true;
        }
    }

    // 6. Initialize direct-mapped in-RAM PLE row cache (default 8 MiB, configurable 1..256 MiB power-of-2)
    uint32_t req_ple_mb = ple_cache_mb;
    if (req_ple_mb == 0u) {
        req_ple_mb = PleCacheLayout::kDefaultMb;
        if (const char* env_ple = std::getenv("EXTENSA_PLE_CACHE_MB"); env_ple && env_ple[0] != '\0') {
            char* end = nullptr;
            const unsigned long v = std::strtoul(env_ple, &end, 10);
            if (end != env_ple && *end == '\0' && v >= 1ul) {
                req_ple_mb = static_cast<uint32_t>(std::min<unsigned long>(v, PleCacheLayout::kMaxMb));
            }
        }
    }
    ple_cache_layout_ = compute_ple_cache_layout(req_ple_mb);
    ple_cache_tags_.assign(ple_cache_layout_.entries, UINT64_MAX);
    ple_cache_data_.resize(static_cast<size_t>(ple_cache_layout_.entries) * S::kPleRowDim);

    // 7. Initialize Vision config metadata (0 VRAM / 0 weight RAM until first image is processed)
    if (!w_->model_dir.empty()) {
        std::string verr;
        if (!vision_.init(w_->model_dir, verr)) {
            std::fprintf(stderr, "[extensa] vision config warning: %s\n", verr.c_str());
        }
    }

    return reset(err);
}

bool Qwen4Engine::ensure_kv_pages(uint32_t needed_tokens, std::string& err) {
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    const uint32_t needed_pages = std::max<uint32_t>(1u, (needed_tokens + KV::kPageTokens - 1u) / KV::kPageTokens);
    if (needed_pages <= allocated_kv_pages_) return true;
    if (needed_pages > max_kv_pages_) {
        err = "KV page request exceeds max_ctx";
        return false;
    }

    // Drain any in-flight LRFU promotions before reclaiming tail expert slots!
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (ps.active) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
            }
            ps.active = false;
        }
    }

    uint8_t* cache_base = w_->expert_cache_vram.base();
    // Stage 6B (SPEC-16 12A): Demand-paged compact VRAM pooled-indexer page allocator (3 slots -> 4 x 1.25 MiB pages!).
    // Only carves VRAM when a cold KV page spills past vram_kv_page_cap_, keeping 100% of 128K-256K indexer scans in GDDR7!
    auto alloc_vram_idx_page = [&]() -> uint8_t* {
        if (!free_idx_vram_pool_.empty()) {
            uint8_t* ptr = free_idx_vram_pool_.back();
            free_idx_vram_pool_.pop_back();
            return ptr;
        }
        const uint32_t min_keep = (w_->expert_cache_slots >= 2600u) ? 2400u : 64u;
        if (active_expert_slots_ < min_keep + KV::kIdxSlotsPerChunk) return nullptr;
        const uint32_t new_active = active_expert_slots_ - KV::kIdxSlotsPerChunk;
        for (uint32_t s = new_active; s < active_expert_slots_; ++s) {
            heap_remove(s);
            const int32_t old_gid = slot_to_expert_[s];
            if (old_gid >= 0) {
                expert_to_slot_[old_gid] = -1;
                slot_to_expert_[s] = -1;
                device_expert_map_dirty_ = true;
            }
        }
        active_expert_slots_ = new_active;
        if (free_slot_cursor_ > active_expert_slots_) free_slot_cursor_ = active_expert_slots_;
        uint8_t* chunk_base = cache_base + static_cast<uint64_t>(new_active) * S::kExpertSlotBytes;
        for (uint32_t k = KV::kIdxPagesPerChunk - 1u; k >= 1u; --k) {
            free_idx_vram_pool_.push_back(chunk_base + static_cast<uint64_t>(k) * KV::kIdxPageBytes);
        }
        return chunk_base;
    };

    while (allocated_kv_pages_ < needed_pages) {
        const uint32_t p = allocated_kv_pages_;
        if (vram_kv_pages_ < vram_kv_page_cap_ && active_expert_slots_ >= KV::kSlotsPerPage + 16u) {
            const uint32_t new_active = active_expert_slots_ - KV::kSlotsPerPage;
            for (uint32_t s = new_active; s < active_expert_slots_; ++s) {
                heap_remove(s);
                const int32_t old_gid = slot_to_expert_[s];
                if (old_gid >= 0) {
                    expert_to_slot_[old_gid] = -1;
                    slot_to_expert_[s] = -1;
                    device_expert_map_dirty_ = true;
                }
            }
            active_expert_slots_ = new_active;
            if (free_slot_cursor_ > active_expert_slots_) free_slot_cursor_ = active_expert_slots_;

            uint8_t* dev_p = cache_base + static_cast<uint64_t>(new_active) * S::kExpertSlotBytes;
            kv_pages_[p] = KvPageMeta{true, vram_kv_pages_, nullptr, dev_p, nullptr};
            ++vram_kv_pages_;
            h_kv_page_ptrs_[p] = dev_p;
            h_idx_page_ptrs_[p] = nullptr;
        } else {
            // Sliding hot VRAM KV window: spill the oldest non-sink VRAM page (preserving pages 0..1 = first 2K
            // attention sinks + most recent tokens in GDDR7!) to GPU-mapped pinned host RAM and reuse its VRAM slab,
            // while keeping its 1.25 MiB pooled QSA indexer keys resident in GDDR7 VRAM (SPEC-16 12A)!
            int32_t cold = -1;
            const uint32_t start_idx = (vram_kv_page_cap_ > 2u) ? 2u : 0u;
            for (uint32_t i = start_idx; i < allocated_kv_pages_; ++i) {
                if (kv_pages_[i].in_vram) {
                    cold = static_cast<int32_t>(i);
                    break;
                }
            }

            void* host_p = nullptr;
            uint8_t* host_dev_p = nullptr;
            if (!free_host_kv_pool_.empty()) {
                host_p = free_host_kv_pool_.back().first;
                host_dev_p = free_host_kv_pool_.back().second;
                free_host_kv_pool_.pop_back();
            } else {
                void* dp = nullptr;
                if (!cuda_alloc_pinned_mapped(host_p, dp, KV::kPageBytes, err)) return false;
                host_dev_p = static_cast<uint8_t*>(dp);
            }

            if (cold >= 0) {
                if (!cuda_stream_sync(stream_, err)) {
                    free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                    return false;
                }
                uint8_t* idx_vp = alloc_vram_idx_page();
                if (idx_vp != nullptr) {
                    for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                        const uint8_t* src_idx = kv_pages_[cold].dev_ptr +
                                                 static_cast<size_t>(ql) * KV::kLayerStride + KV::kIdxPoolOff;
                        uint8_t* dst_idx = idx_vp + static_cast<size_t>(ql) * KV::kIdxLayerStride;
                        if (!cuda_copy_d2d_async(dst_idx, src_idx, KV::kIdxLayerStride, stream_, err)) {
                            free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                            return false;
                        }
                    }
                }
                if (!cuda_copy_d2h_async(host_p, kv_pages_[cold].dev_ptr, KV::kPageBytes, stream_, err) ||
                    !cuda_stream_sync(stream_, err)) {
                    free_host_kv_pool_.emplace_back(host_p, host_dev_p);
                    return false;
                }
                uint8_t* reused_vram = kv_pages_[cold].dev_ptr;
                const uint32_t reused_slab = kv_pages_[cold].vram_slab;
                kv_pages_[cold] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp};
                h_kv_page_ptrs_[cold] = host_dev_p;
                h_idx_page_ptrs_[cold] = idx_vp;
                kv_pages_[p] = KvPageMeta{true, reused_slab, nullptr, reused_vram, nullptr};
                h_kv_page_ptrs_[p] = reused_vram;
                h_idx_page_ptrs_[p] = nullptr;
            } else {
                uint8_t* idx_vp = alloc_vram_idx_page();
                kv_pages_[p] = KvPageMeta{false, 0u, host_p, host_dev_p, idx_vp};
                h_kv_page_ptrs_[p] = host_dev_p;
                h_idx_page_ptrs_[p] = idx_vp;
            }
        }
        ++allocated_kv_pages_;
    }

    if (!cuda_copy_h2d_async(d_idx_page_ptrs_, h_idx_page_ptrs_,
                             static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err)) {
        return false;
    }
    return cuda_copy_h2d_async(d_kv_page_ptrs_, h_kv_page_ptrs_,
                               static_cast<uint64_t>(allocated_kv_pages_) * sizeof(uint8_t*), stream_, err);
}

bool Qwen4Engine::release_kv_pages(std::string& err) {
    if (allocated_kv_pages_ == 0u) return true;
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(stream_, err)) return false;
    for (uint32_t i = 0; i < allocated_kv_pages_; ++i) {
        if (kv_pages_[i].host_ptr) {
            free_host_kv_pool_.emplace_back(kv_pages_[i].host_ptr, kv_pages_[i].dev_ptr);
        }
        kv_pages_[i] = KvPageMeta{};
        h_kv_page_ptrs_[i] = nullptr;
        h_idx_page_ptrs_[i] = nullptr;
    }
    free_idx_vram_pool_.clear();
    allocated_kv_pages_ = 0;
    vram_kv_pages_ = 0;
    active_expert_slots_ = w_->expert_cache_slots;
    device_expert_map_dirty_ = true;
    heap_rebuild();
    return true;
}

int32_t Qwen4Engine::sam_find_edge(int32_t state, int32_t tok) const {
    const auto& st = sam_nodes_[static_cast<size_t>(state)];
    if (st.k0 == tok) return st.v0;
    if (st.k1 == tok) return st.v1;
    if (st.overflow >= 0) {
        for (const auto& kv : sam_overflow_[static_cast<size_t>(st.overflow)]) {
            if (kv.first == tok) return kv.second;
        }
    }
    return -1;
}

void Qwen4Engine::sam_set_edge(int32_t state, int32_t tok, int32_t dst) {
    auto& st = sam_nodes_[static_cast<size_t>(state)];
    if (st.k0 == tok || st.k0 < 0) {
        st.k0 = tok;
        st.v0 = dst;
        return;
    }
    if (st.k1 == tok || st.k1 < 0) {
        st.k1 = tok;
        st.v1 = dst;
        return;
    }
    if (st.overflow < 0) {
        st.overflow = static_cast<int32_t>(sam_overflow_.size());
        sam_overflow_.emplace_back();
    }
    auto& ov = sam_overflow_[static_cast<size_t>(st.overflow)];
    for (auto& kv : ov) {
        if (kv.first == tok) {
            kv.second = dst;
            return;
        }
    }
    ov.emplace_back(tok, dst);
}

void Qwen4Engine::sam_extend(int32_t tok, int32_t pos) {
    const int32_t cur = static_cast<int32_t>(sam_nodes_.size());
    sam_nodes_.emplace_back();
    sam_nodes_[static_cast<size_t>(cur)].len = sam_nodes_[static_cast<size_t>(sam_last_)].len + 1;
    sam_nodes_[static_cast<size_t>(cur)].last_pos = pos;

    int32_t p = sam_last_;
    while (p >= 0 && sam_find_edge(p, tok) < 0) {
        sam_set_edge(p, tok, cur);
        p = sam_nodes_[static_cast<size_t>(p)].link;
    }
    if (p < 0) {
        sam_nodes_[static_cast<size_t>(cur)].link = 0;
    } else {
        const int32_t q = sam_find_edge(p, tok);
        if (sam_nodes_[static_cast<size_t>(p)].len + 1 == sam_nodes_[static_cast<size_t>(q)].len) {
            sam_nodes_[static_cast<size_t>(cur)].link = q;
        } else {
            const int32_t clone = static_cast<int32_t>(sam_nodes_.size());
            SamState cl = sam_nodes_[static_cast<size_t>(q)];
            cl.len = sam_nodes_[static_cast<size_t>(p)].len + 1;
            if (cl.overflow >= 0) {
                const int32_t new_ov = static_cast<int32_t>(sam_overflow_.size());
                sam_overflow_.push_back(sam_overflow_[static_cast<size_t>(cl.overflow)]);
                cl.overflow = new_ov;
            }
            sam_nodes_.push_back(cl);
            while (p >= 0 && sam_find_edge(p, tok) == q) {
                sam_set_edge(p, tok, clone);
                p = sam_nodes_[static_cast<size_t>(p)].link;
            }
            sam_nodes_[static_cast<size_t>(q)].link = clone;
            sam_nodes_[static_cast<size_t>(cur)].link = clone;
        }
    }
    // Propagate most-recent occurrence `pos` up the top 16 suffix links (O(1) bounded) so recency stays fresh!
    int32_t up = sam_nodes_[static_cast<size_t>(cur)].link;
    for (int hop = 0; hop < 16 && up > 0; ++hop) {
        auto& ust = sam_nodes_[static_cast<size_t>(up)];
        if (ust.last_pos == pos) break;
        ust.last_pos = pos;
        up = ust.link;
    }
    sam_last_ = cur;
}

bool Qwen4Engine::sam_query_longest_suffix(int32_t anchor_tok, int32_t& out_match_pos, uint32_t& out_match_len) const {
    out_match_pos = -1;
    out_match_len = 0u;
    if (sam_nodes_.size() <= 1u) return false;
    int32_t q = sam_last_;
    while (q >= 0) {
        const int32_t nxt = sam_find_edge(q, anchor_tok);
        if (nxt >= 0) {
            const auto& ns = sam_nodes_[static_cast<size_t>(nxt)];
            out_match_pos = ns.last_pos;
            out_match_len = static_cast<uint32_t>(sam_nodes_[static_cast<size_t>(q)].len + 1);
            return (out_match_pos >= 0 && out_match_len > 0u);
        }
        q = sam_nodes_[static_cast<size_t>(q)].link;
    }
    return false;
}

bool Qwen4Engine::sam_query_suffix_after(int32_t anchor_tok, int32_t next_tok,
                                         int32_t& out_match_pos, uint32_t& out_match_len) const {
    out_match_pos = -1;
    out_match_len = 0u;
    if (sam_nodes_.size() <= 1u) return false;
    int32_t q = sam_last_;
    while (q >= 0) {
        const int32_t nxt = sam_find_edge(q, anchor_tok);
        if (nxt >= 0) {
            int32_t u = nxt;
            while (u >= 0) {
                const int32_t nxt2 = sam_find_edge(u, next_tok);
                if (nxt2 >= 0) {
                    const auto& ns = sam_nodes_[static_cast<size_t>(nxt2)];
                    out_match_pos = ns.last_pos;
                    out_match_len = static_cast<uint32_t>(sam_nodes_[static_cast<size_t>(u)].len + 1);
                    return (out_match_pos >= 0 && out_match_len >= 2u);
                }
                u = sam_nodes_[static_cast<size_t>(u)].link;
            }
            return false;
        }
        q = sam_nodes_[static_cast<size_t>(q)].link;
    }
    return false;
}

void Qwen4Engine::ngram_clear() {
    sam_nodes_.clear();
    sam_overflow_.clear();
    sam_nodes_.emplace_back();  // root state 0: link=-1, len=0
    sam_last_ = 0;
}

void Qwen4Engine::ngram_index_range(size_t begin_idx, size_t end_idx) {
    if (sam_nodes_.empty()) ngram_clear();
    const size_t n = std::min(end_idx, history_tokens_.size());
    for (size_t i = begin_idx; i < n; ++i) {
        sam_extend(history_tokens_[i], static_cast<int32_t>(i));
    }
}

void Qwen4Engine::ngram_rebuild() {
    ngram_clear();
    sam_nodes_.reserve(history_tokens_.size() * 2u + 16u);
    ngram_index_range(0u, history_tokens_.size());
}

bool Qwen4Engine::reset(std::string& err) {
    pos_ = 0;
    rope_delta_ = 0;
    has_multimodal_history_ = false;
    prev_tok1_ = -1;
    prev_tok2_ = -1;
    draft_oov_rej_ = 0;
    draft_oov_rounds_ = 0;
    accept_rate_ema_ = 0.60f;
    stoch_beta_ema_[0].fill(0.0f);
    stoch_beta_ema_[1].fill(0.0f);
    stoch_beta_low_ = 0.45f;
    stoch_beta_high_ = 0.45f;
    history_tokens_.clear();
    ngram_clear();
    if (!release_kv_pages(err)) return false;
    if (!cuda_memset_zero_async(d_state_base_, state_zero_bytes_, stream_, err)) return false;
    if (drafter_) {
        if (!drafter_->reset(stream_, err)) return false;
    }
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::save_checkpoint_entry(std::string& err) {
    using KV = kernels::QsaKvView;
    if (history_tokens_.empty() || pos_ <= 0) return true;
    if (!cuda_stream_sync(stream_, err)) return false;

    const uint32_t n_pages = (static_cast<uint32_t>(pos_) + KV::kPageTokens - 1u) / KV::kPageTokens;
    if (n_pages > allocated_kv_pages_) return true;

    // If this exact token sequence is already checkpointed in the Radix Tree, just bump its LRU!
    if (PrefixCheckpoint* existing = radix_cache_.find_exact(history_tokens_)) {
        existing->last_used_seq = radix_cache_.next_lru();
        return true;
    }

    // Deduplicate all completed 1,024-token KV pages against the deepest ancestor checkpoint in the Radix Tree!
    // Every full page p with (p + 1) * 1024 <= parent->pos is 100% immutable -> zero PCIe D2H and zero extra RAM!
    PrefixCheckpoint* parent_cp = radix_cache_.find_longest_prefix(history_tokens_, /*allow_exact=*/false);
    uint32_t shared_full_pages = 0u;
    if (parent_cp && parent_cp->pos > 0) {
        shared_full_pages = std::min<uint32_t>(
            n_pages, std::min<uint32_t>(static_cast<uint32_t>(parent_cp->pos) / KV::kPageTokens,
                                        static_cast<uint32_t>(parent_cp->kv_page_data.size())));
    }
    const uint32_t new_pages = n_pages - shared_full_pages;
    const uint64_t new_bytes = state_zero_bytes_ + static_cast<uint64_t>(new_pages) * KV::kPageBytes;

    const HostMemInfo hmem = query_host_mem_info();
    const uint64_t ram_cap =
        (hmem.available_bytes > 0 && hmem.available_bytes < (4ull << 30)) ? (384ull << 20) : kMaxCheckpointRamBytes;
    if (new_bytes > ram_cap) return true;

    // Evict stale leaf checkpoints upfront so peak unique RAM stays bounded on 32 GB laptops!
    if (ram_cap > new_bytes) {
        radix_cache_.evict_to_budget(kMaxCheckpoints - 1u, ram_cap - new_bytes, parent_cp);
    }
    if (hmem.total_bytes > 0 && hmem.available_bytes + hmem.swap_free_bytes < new_bytes + (512ull << 20)) {
        return true;  // Avoid OOM when both RAM and swap are nearly exhausted
    }

    auto cp = std::make_unique<PrefixCheckpoint>();
    cp->tokens = history_tokens_;
    cp->pos = pos_;
    cp->prev_tok1 = prev_tok1_;
    cp->prev_tok2 = prev_tok2_;
    cp->last_used_seq = radix_cache_.next_lru();
    cp->state_bytes.resize(state_zero_bytes_);
    if (!cuda_copy_d2h_async(cp->state_bytes.data(), d_state_base_, state_zero_bytes_, stream_, err)) return false;
    if (drafter_) {
        if (!drafter_->save_ring_checkpoint(cp->dflash_ring_bytes, stream_, err)) return false;
    }
    cp->kv_pages = n_pages;
    cp->kv_page_data.resize(n_pages);
    for (uint32_t p = 0; p < shared_full_pages; ++p) {
        cp->kv_page_data[p] = parent_cp->kv_page_data[p];  // ZERO copy, ZERO extra RAM!
    }
    for (uint32_t p = shared_full_pages; p < n_pages; ++p) {
        auto pg = std::make_shared<std::vector<uint8_t>>(KV::kPageBytes);
        if (kv_pages_[p].in_vram) {
            if (!cuda_copy_d2h_async(pg->data(), kv_pages_[p].dev_ptr, KV::kPageBytes, stream_, err))
                return false;
        } else if (kv_pages_[p].host_ptr) {
            std::memcpy(pg->data(), kv_pages_[p].host_ptr, KV::kPageBytes);
        }
        cp->kv_page_data[p] = std::move(pg);
    }
    if (!cuda_stream_sync(stream_, err)) return false;

    PrefixCheckpoint* stored = radix_cache_.insert(std::move(cp));
    radix_cache_.evict_to_budget(kMaxCheckpoints, ram_cap, stored);
    return true;
}

bool Qwen4Engine::restore_checkpoint_entry(PrefixCheckpoint& cp, std::string& err) {
    using KV = kernels::QsaKvView;
    if (cp.state_bytes.size() != state_zero_bytes_ || cp.kv_page_data.size() != cp.kv_pages) {
        err = "invalid checkpoint entry";
        return false;
    }
    if (!release_kv_pages(err)) return false;
    if (cp.pos > 0) {
        if (!ensure_kv_pages(static_cast<uint32_t>(cp.pos), err)) return false;
    }
    history_tokens_ = cp.tokens;
    ngram_rebuild();
    pos_ = cp.pos;
    rope_delta_ = 0;
    has_multimodal_history_ = false;
    prev_tok1_ = cp.prev_tok1;
    prev_tok2_ = cp.prev_tok2;
    cp.last_used_seq = radix_cache_.next_lru();

    if (!cuda_copy_h2d_async(d_state_base_, cp.state_bytes.data(), state_zero_bytes_, stream_, err)) return false;
    if (drafter_) {
        if (!drafter_->restore_ring_checkpoint(cp.dflash_ring_bytes, stream_, err)) return false;
        drafter_->reset_supplement();
        drafter_->add_supplement_tokens(history_tokens_.data(), static_cast<uint32_t>(history_tokens_.size()));
    }
    draft_oov_rej_ = 0;
    draft_oov_rounds_ = 0;
    accept_rate_ema_ = 0.60f;
    stoch_beta_ema_[0].fill(0.0f);
    stoch_beta_ema_[1].fill(0.0f);
    stoch_beta_low_ = 0.45f;
    stoch_beta_high_ = 0.45f;
    for (uint32_t p = 0; p < cp.kv_pages; ++p) {
        if (!cp.kv_page_data[p] || cp.kv_page_data[p]->size() != KV::kPageBytes) {
            err = "corrupted checkpoint KV page";
            return false;
        }
        const uint8_t* page_src = cp.kv_page_data[p]->data();
        if (kv_pages_[p].in_vram) {
            if (!cuda_copy_h2d_async(kv_pages_[p].dev_ptr, page_src, KV::kPageBytes, stream_, err))
                return false;
        } else if (kv_pages_[p].host_ptr) {
            std::memcpy(kv_pages_[p].host_ptr, page_src, KV::kPageBytes);
            if (kv_pages_[p].idx_vram_ptr != nullptr) {
                for (uint32_t ql = 0u; ql < Qwen4A3BShape::kNumQsaLayers; ++ql) {
                    const uint8_t* src_idx = page_src +
                                             static_cast<size_t>(ql) * KV::kLayerStride + KV::kIdxPoolOff;
                    uint8_t* dst_idx = kv_pages_[p].idx_vram_ptr + static_cast<size_t>(ql) * KV::kIdxLayerStride;
                    if (!cuda_copy_h2d_async(dst_idx, src_idx, KV::kIdxLayerStride, stream_, err)) return false;
                }
            }
        }
    }
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::save_checkpoint(std::string& err) {
    return save_checkpoint_entry(err);
}

bool Qwen4Engine::restore_checkpoint(std::string& err) {
    PrefixCheckpoint* newest = radix_cache_.find_most_recent();
    if (!newest) {
        err = "no valid checkpoint saved";
        return false;
    }
    return restore_checkpoint_entry(*newest, err);
}

bool Qwen4Engine::load_warm_profile(const std::string& path, std::string& err, uint32_t* out_loaded) {
    using S = Qwen4A3BShape;
    if (out_loaded) *out_loaded = 0;
    if (path.empty() || !w_ || w_->expert_cache_slots == 0) return true;
    if (free_slot_cursor_ >= S::kTotalExperts) {
        if (out_loaded) *out_loaded = S::kTotalExperts;
        return true;  // All 10,240 experts already resident in VRAM (24-128 GB GPU fast path!)
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return true;  // No saved profile yet -> cold start gracefully

    char magic[8]{};
    uint32_t n_exp = 0;
    uint64_t total_samples = 0;
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&n_exp), sizeof(n_exp));
    ifs.read(reinterpret_cast<char*>(&total_samples), sizeof(total_samples));
    if (!ifs || std::memcmp(magic, "EXWP0001", 8) != 0 || n_exp != S::kTotalExperts) {
        return true;  // Ignore corrupted/stale profile gracefully
    }
    std::vector<float> scores(S::kTotalExperts, 0.0f);
    ifs.read(reinterpret_cast<char*>(scores.data()), static_cast<std::streamsize>(scores.size() * sizeof(float)));
    if (!ifs) return true;

    // Sort all 10,240 experts by descending historical frequency
    std::vector<uint32_t> order(S::kTotalExperts);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });

    const uint32_t n_slots = active_expert_slots_;
    uint32_t to_load = 0;
    while (to_load < n_slots && to_load < S::kTotalExperts && scores[order[to_load]] > 0.0f) ++to_load;
    if (to_load == 0) return true;

    const float max_sc = scores[order[0]];
    if (max_sc > 0.0f) {
        // Seed warm LRFU priors (capped at 12.0 to match per-token hit-count LRFU scale:
        // protects the hot global core while letting genuine domain experts beat the cold tail in 1-2 rounds!)
        for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
            expert_lrfu_[gid] = 12.0f * (scores[gid] / max_sc);
        }
    }

    // Drain any active promotions first
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (auto& ps : promo_ring_) ps.active = false;

    lrfu_inv_decay_ = 1.0;
    lrfu_step_counter_ = 0;
    rounds_since_prefill_ = 0;
    std::fill(expert_to_slot_.begin(), expert_to_slot_.end(), -1);
    std::fill(slot_to_expert_.begin(), slot_to_expert_.end(), -1);
    free_slot_cursor_ = 0;

    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();
    const bool pinned = w_->pinned_experts.is_pinned();

    // --expert-store mmap (MADV_RANDOM): pipeline readahead with a bounded sliding window (~54 MiB)
    // so large warm caches do not over-prefetch and evict early pages before the copy loop reaches them.
    const bool file_backed = w_->pinned_experts.is_file_backed();
    constexpr uint32_t kWarmLookahead = 32u;
    if (file_backed) {
        const uint32_t init_n = std::min(to_load, kWarmLookahead);
        for (uint32_t slot = 0; slot < init_n; ++slot) {
            w_->pinned_experts.advise_willneed(static_cast<uint64_t>(order[slot]) * S::kExpertSlotBytes,
                                               S::kExpertSlotBytes);
        }
    }

    // Bulk-DMA top `to_load` hot experts over copy_stream_ (~0.25s for 3,200+ experts on PCIe Gen4!)
    for (uint32_t slot = 0; slot < to_load; ++slot) {
        if (file_backed && slot + kWarmLookahead < to_load) {
            w_->pinned_experts.advise_willneed(static_cast<uint64_t>(order[slot + kWarmLookahead]) * S::kExpertSlotBytes,
                                               S::kExpertSlotBytes);
        }
        const uint32_t gid = order[slot];
        const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
        uint8_t* dst_vram = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
        if (pinned) {
            if (!cuda_copy_h2d_async(dst_vram, src_host, S::kExpertSlotBytes, copy_stream_, err)) return false;
        } else {
            auto& ps = promo_ring_[slot % kPromoRing];
            if (slot >= kPromoRing) {
                if (!cuda_event_sync(ps.ev_done, err)) return false;
            }
            std::memcpy(ps.h_bounce, src_host, S::kExpertSlotBytes);
            if (!cuda_copy_h2d_async(dst_vram, ps.h_bounce, S::kExpertSlotBytes, copy_stream_, err)) return false;
            if (!cuda_event_record(ps.ev_done, copy_stream_, err)) return false;
        }
        expert_to_slot_[gid] = static_cast<int32_t>(slot);
        slot_to_expert_[slot] = static_cast<int32_t>(gid);
    }
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    free_slot_cursor_ = to_load;
    device_expert_map_dirty_ = true;
    heap_rebuild();
    if (out_loaded) *out_loaded = to_load;
    return true;
}

// -----------------------------------------------------------------------------
// Stage 4 C1 + C5: L1-Resident Indexed Binary Min-Heap & Idle-DDR5 Round Burst
// -----------------------------------------------------------------------------
void Qwen4Engine::heap_clear() {
    heap_slot_.clear();
    std::fill(slot_heap_pos_.begin(), slot_heap_pos_.end(), -1);
}

void Qwen4Engine::heap_sift_up(size_t pos) {
    while (pos > 0u) {
        const size_t parent = (pos - 1u) >> 1;
        const uint32_t s_cur = heap_slot_[pos];
        const uint32_t s_par = heap_slot_[parent];
        const int32_t g_cur = slot_to_expert_[s_cur];
        const int32_t g_par = slot_to_expert_[s_par];
        const float k_cur = (g_cur >= 0) ? expert_lrfu_[g_cur] : -1.0f;
        const float k_par = (g_par >= 0) ? expert_lrfu_[g_par] : -1.0f;
        if (k_cur >= k_par) break;
        heap_slot_[pos] = s_par;
        heap_slot_[parent] = s_cur;
        slot_heap_pos_[s_par] = static_cast<int32_t>(pos);
        slot_heap_pos_[s_cur] = static_cast<int32_t>(parent);
        pos = parent;
    }
}

void Qwen4Engine::heap_sift_down(size_t pos) {
    const size_t n = heap_slot_.size();
    while (true) {
        const size_t left = (pos << 1) + 1u;
        if (left >= n) break;
        size_t best = left;
        const size_t right = left + 1u;
        const int32_t gl = slot_to_expert_[heap_slot_[left]];
        float kl = (gl >= 0) ? expert_lrfu_[gl] : -1.0f;
        if (right < n) {
            const int32_t gr = slot_to_expert_[heap_slot_[right]];
            const float kr = (gr >= 0) ? expert_lrfu_[gr] : -1.0f;
            if (kr < kl) {
                best = right;
                kl = kr;
            }
        }
        const uint32_t s_cur = heap_slot_[pos];
        const int32_t g_cur = slot_to_expert_[s_cur];
        const float k_cur = (g_cur >= 0) ? expert_lrfu_[g_cur] : -1.0f;
        if (k_cur <= kl) break;
        const uint32_t s_best = heap_slot_[best];
        heap_slot_[pos] = s_best;
        heap_slot_[best] = s_cur;
        slot_heap_pos_[s_best] = static_cast<int32_t>(pos);
        slot_heap_pos_[s_cur] = static_cast<int32_t>(best);
        pos = best;
    }
}

void Qwen4Engine::heap_push(uint32_t slot) {
    if (slot >= slot_heap_pos_.size()) return;
    if (slot_heap_pos_[slot] >= 0) {
        heap_update(slot);
        return;
    }
    const size_t pos = heap_slot_.size();
    heap_slot_.push_back(slot);
    slot_heap_pos_[slot] = static_cast<int32_t>(pos);
    heap_sift_up(pos);
}

void Qwen4Engine::heap_remove(uint32_t slot) {
    if (slot >= slot_heap_pos_.size()) return;
    const int32_t ipos = slot_heap_pos_[slot];
    if (ipos < 0) return;
    const size_t pos = static_cast<size_t>(ipos);
    const size_t last = heap_slot_.size() - 1u;
    slot_heap_pos_[slot] = -1;
    if (pos == last) {
        heap_slot_.pop_back();
        return;
    }
    const uint32_t moved = heap_slot_[last];
    heap_slot_[pos] = moved;
    slot_heap_pos_[moved] = static_cast<int32_t>(pos);
    heap_slot_.pop_back();
    heap_sift_up(pos);
    heap_sift_down(static_cast<size_t>(slot_heap_pos_[moved]));
}

void Qwen4Engine::heap_update(uint32_t slot) {
    if (slot >= slot_heap_pos_.size()) return;
    const int32_t ipos = slot_heap_pos_[slot];
    if (ipos < 0) return;
    heap_sift_up(static_cast<size_t>(ipos));
    heap_sift_down(static_cast<size_t>(slot_heap_pos_[slot]));
}

int32_t Qwen4Engine::heap_pop_min() {
    if (heap_slot_.empty()) return -1;
    const uint32_t s = heap_slot_[0];
    heap_remove(s);
    return static_cast<int32_t>(s);
}

float Qwen4Engine::heap_min_score() const {
    if (heap_slot_.empty()) return 1e30f;
    const int32_t g = slot_to_expert_[heap_slot_[0]];
    return (g >= 0) ? expert_lrfu_[g] : -1.0f;
}

void Qwen4Engine::heap_rebuild() {
    heap_clear();
    for (uint32_t s = 0; s < active_expert_slots_; ++s) {
        if (slot_to_expert_[s] >= 0) {
            slot_heap_pos_[s] = static_cast<int32_t>(heap_slot_.size());
            heap_slot_.push_back(s);
        }
    }
    for (size_t i = heap_slot_.size() / 2u; i > 0u; --i) {
        heap_sift_down(i - 1u);
    }
}

void Qwen4Engine::maybe_rescale_lrfu() {
    if (lrfu_inv_decay_ > 1e12) {
        const float inv = static_cast<float>(1.0 / lrfu_inv_decay_);
        for (float& s : expert_lrfu_) s *= inv;
        lrfu_inv_decay_ = 1.0;
    }
}

bool Qwen4Engine::drain_round_promotions(bool blocking, std::string& err) {
    if (pending_round_promos_.empty()) return true;
    if (blocking) {
        if (!cuda_event_sync(ev_promo_batch_done_, err)) return false;
    } else if (!cuda_event_query_ready(ev_promo_batch_done_)) {
        return true;
    }
    for (const auto& pp : pending_round_promos_) {
        if (pp.vram_slot < active_expert_slots_) {
            slot_to_expert_[pp.vram_slot] = static_cast<int32_t>(pp.expert_gid);
            expert_to_slot_[pp.expert_gid] = static_cast<int32_t>(pp.vram_slot);
            heap_push(pp.vram_slot);
            device_expert_map_dirty_ = true;
        }
    }
    pending_round_promos_.clear();
    return true;
}

bool Qwen4Engine::flush_round_promotions(std::string& err) {
    using S = Qwen4A3BShape;
    ++rounds_since_prefill_;
    if (promo_queue_.empty()) return true;
    auto clear_queue = [&]() {
        for (uint32_t gid : promo_queue_) promo_queued_bit_[gid] = 0;
        promo_queue_.clear();
    };
    if (!drain_round_promotions(/*blocking=*/false, err)) {
        clear_queue();
        return false;
    }
    if (!pending_round_promos_.empty() || active_expert_slots_ < S::kTopK || !w_ ||
        !w_->expert_cache_vram.base() || !w_->pinned_experts.host_base()) {
        clear_queue();
        return true;
    }

    std::sort(promo_queue_.begin(), promo_queue_.end(), [&](uint32_t a, uint32_t b) {
        return expert_lrfu_[a] > expert_lrfu_[b];
    });

    const bool pinned = w_->pinned_experts.is_pinned();
    // Idle-DDR5 burst: promote up to 18 highest-LRFU per-layer candidates at round boundary (~2.1 ms DMA,
    // fitting completely inside the ~2.9 ms lm_head + DFlash2::draft() window with 0 CPU DDR5 contention!)
    const uint32_t max_burst = pinned ? 18u : 2u;
    const float hyst = 1.05f;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    bool waited_stream = false;
    uint32_t launched = 0u;
    for (uint32_t gid : promo_queue_) {
        if (launched >= max_burst) break;
        if (!pinned && launched >= kPromoRing) break;
        if (expert_to_slot_[gid] >= 0) continue;

        int32_t victim = -1;
        if (free_slot_cursor_ < active_expert_slots_) {
            victim = static_cast<int32_t>(free_slot_cursor_++);
        } else if (!heap_slot_.empty()) {
            const float min_sc = heap_min_score();
            if (expert_lrfu_[gid] < min_sc * hyst) {
                break;
            }
            victim = heap_pop_min();
            if (victim >= 0) {
                const int32_t old_exp = slot_to_expert_[victim];
                if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
                slot_to_expert_[victim] = -1;
                device_expert_map_dirty_ = true;
            }
        }
        if (victim < 0) break;

        if (!waited_stream) {
            if (!cuda_event_record(ev_promo_wait_, stream_, err)) { clear_queue(); return false; }
            if (!cuda_stream_wait_event(copy_stream_, ev_promo_wait_, err)) { clear_queue(); return false; }
            waited_stream = true;
        }
        const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
        const void* h2d_src = src_host;
        if (!pinned) {
            std::memcpy(promo_ring_[launched].h_bounce, src_host, S::kExpertSlotBytes);
            h2d_src = promo_ring_[launched].h_bounce;
        }
        uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
        if (!cuda_copy_h2d_async(dst_vram, h2d_src, S::kExpertSlotBytes, copy_stream_, err)) {
            clear_queue();
            return false;
        }
        miss_seen_bit_[gid] = 0;
        pending_round_promos_.push_back(PendingPromo{static_cast<uint32_t>(victim), gid});
        ++launched;
    }
    if (!pending_round_promos_.empty()) {
        if (!cuda_event_record(ev_promo_batch_done_, copy_stream_, err)) { clear_queue(); return false; }
    }
    clear_queue();
    return true;
}

bool Qwen4Engine::save_warm_profile(const std::string& path, std::string& err) const {
    using S = Qwen4A3BShape;
    if (path.empty() || expert_session_hits_.size() != S::kTotalExperts) return true;

    double session_sum = 0.0;
    for (double h : expert_session_hits_) session_sum += h;
    if (session_sum < 100.0) return true;  // Too few samples to bother writing

    std::vector<float> scores(S::kTotalExperts, 0.0f);
    uint64_t total_samples = 0;
    {
        std::ifstream ifs(path, std::ios::binary);
        char magic[8]{};
        uint32_t n_exp = 0;
        if (ifs.is_open()) {
            ifs.read(magic, 8);
            ifs.read(reinterpret_cast<char*>(&n_exp), sizeof(n_exp));
            ifs.read(reinterpret_cast<char*>(&total_samples), sizeof(total_samples));
            if (ifs && std::memcmp(magic, "EXWP0001", 8) == 0 && n_exp == S::kTotalExperts) {
                ifs.read(reinterpret_cast<char*>(scores.data()),
                         static_cast<std::streamsize>(scores.size() * sizeof(float)));
            } else {
                total_samples = 0;
            }
        }
    }

    // Exponentially decay old history slightly (0.90x) so long-term hot profile stays fresh across workloads
    const float decay = (total_samples > 0) ? 0.90f : 0.0f;
    for (uint32_t gid = 0; gid < S::kTotalExperts; ++gid) {
        scores[gid] = scores[gid] * decay + static_cast<float>(expert_session_hits_[gid]);
    }
    total_samples += static_cast<uint64_t>(session_sum);

    const std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        err = "failed to open warm profile for write: " + tmp_path;
        return false;
    }
    const char magic[8] = {'E', 'X', 'W', 'P', '0', '0', '0', '1'};
    const uint32_t n_exp = S::kTotalExperts;
    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&n_exp), sizeof(n_exp));
    ofs.write(reinterpret_cast<const char*>(&total_samples), sizeof(total_samples));
    ofs.write(reinterpret_cast<const char*>(scores.data()),
              static_cast<std::streamsize>(scores.size() * sizeof(float)));
    ofs.close();
    if (!ofs) {
        err = "failed to write warm profile: " + tmp_path;
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        err = "failed to rename warm profile into place: " + path;
        return false;
    }
    return true;
}

bool Qwen4Engine::fetch_ple_batch_with_cache(const uint64_t* row_ids,
                                             uint32_t n_tok,
                                             uint8_t* dst_fp8,
                                             std::string& err) {
    using S = Qwen4A3BShape;
    const uint32_t total = n_tok * S::kPleNumHeads;
    std::vector<uint64_t> miss_rows;
    std::vector<uint32_t> miss_pos;
    miss_rows.reserve(total);
    miss_pos.reserve(total);

    for (uint32_t i = 0; i < total; ++i) {
        const uint64_t gid = row_ids[i];
        const uint32_t idx = ple_cache_layout_.index(gid);
        if (ple_cache_tags_[idx] == gid) {
            std::memcpy(dst_fp8 + static_cast<size_t>(i) * S::kPleRowDim,
                        ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim,
                        S::kPleRowDim);
            ++stats_.ple_ram_hits;
        } else {
            miss_rows.push_back(gid);
            miss_pos.push_back(i);
        }
    }

    if (!miss_rows.empty()) {
        // Deduplicate miss_rows by global row ID so repeated tokens/words only trigger ONE 4 KiB NVMe O_DIRECT read!
        std::vector<std::pair<uint64_t, uint32_t>> sorted_misses(miss_rows.size());
        for (size_t i = 0; i < miss_rows.size(); ++i) {
            sorted_misses[i] = {miss_rows[i], miss_pos[i]};
        }
        std::sort(sorted_misses.begin(), sorted_misses.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<uint64_t> uniq_rows;
        uniq_rows.reserve(sorted_misses.size());
        for (const auto& kv : sorted_misses) {
            if (uniq_rows.empty() || uniq_rows.back() != kv.first) uniq_rows.push_back(kv.first);
        }

        std::vector<uint8_t> tmp(uniq_rows.size() * S::kPleRowDim);
        const auto t0 = std::chrono::steady_clock::now();
        // Submit in batches of up to 128 unique rows (matches IoUringStore queue_depth=128)
        for (size_t off = 0; off < uniq_rows.size(); off += 128u) {
            const size_t cnt = std::min<size_t>(128u, uniq_rows.size() - off);
            if (!w_->ple.fetch_rows(uniq_rows.data() + off, cnt, tmp.data() + off * S::kPleRowDim, err)) return false;
        }
        stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.ple_ssd_reads += uniq_rows.size();

        size_t u_idx = 0;
        for (size_t i = 0; i < sorted_misses.size(); ++i) {
            const uint64_t gid = sorted_misses[i].first;
            while (uniq_rows[u_idx] != gid) ++u_idx;
            const uint32_t dst_idx = sorted_misses[i].second;
            const uint8_t* src = tmp.data() + u_idx * S::kPleRowDim;
            std::memcpy(dst_fp8 + static_cast<size_t>(dst_idx) * S::kPleRowDim, src, S::kPleRowDim);
            if (i == 0 || sorted_misses[i - 1].first != gid) {
                const uint32_t idx = ple_cache_layout_.index(gid);
                ple_cache_tags_[idx] = gid;
                std::memcpy(ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim, src, S::kPleRowDim);
            }
        }
    }
    return true;
}

bool Qwen4Engine::fetch_ple_with_cache(const uint64_t row_ids[Qwen4A3BShape::kPleNumHeads],
                                       uint8_t* dst_2048,
                                       std::string& err) {
    using S = Qwen4A3BShape;
    uint64_t miss_rows[S::kPleNumHeads];
    uint32_t miss_heads[S::kPleNumHeads];
    uint32_t n_miss = 0;

    for (uint32_t h = 0; h < S::kPleNumHeads; ++h) {
        const uint64_t gid = row_ids[h];
        const uint32_t idx = ple_cache_layout_.index(gid);
        if (ple_cache_tags_[idx] == gid) {
            std::memcpy(dst_2048 + h * S::kPleRowDim, ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim,
                        S::kPleRowDim);
            ++stats_.ple_ram_hits;
        } else {
            miss_rows[n_miss] = gid;
            miss_heads[n_miss] = h;
            ++n_miss;
        }
    }

    if (n_miss > 0) {
        uint8_t tmp[S::kPleNumHeads * S::kPleRowDim];
        const auto t0 = std::chrono::steady_clock::now();
        if (!w_->ple.fetch_rows(miss_rows, n_miss, tmp, err)) return false;
        stats_.ple_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.ple_ssd_reads += n_miss;

        for (uint32_t i = 0; i < n_miss; ++i) {
            const uint64_t gid = miss_rows[i];
            const uint32_t h = miss_heads[i];
            const uint8_t* src = tmp + i * S::kPleRowDim;
            std::memcpy(dst_2048 + h * S::kPleRowDim, src, S::kPleRowDim);
            const uint32_t idx = ple_cache_layout_.index(gid);
            ple_cache_tags_[idx] = gid;
            std::memcpy(ple_cache_data_.data() + static_cast<size_t>(idx) * S::kPleRowDim, src, S::kPleRowDim);
        }
    }
    return true;
}

bool Qwen4Engine::run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err) {
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    if (!kernels::rmsnorm_per_stream(d_R_, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return false;
    if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err)) return false;
    if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return false;
    if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return false;
    if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
    if (has_inject) {
        if (!ops::gemv_bf16(hc.block_inject, d_xn_, d_hc_inject_, S::kHcCount, S::kHcStreamDim, stream_, err)) return false;
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe(uint32_t layer_idx, std::string& err) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    // 1. Router logits -> top-8 IDs & weights, start async D2H of IDs, weights, and mixed[2048] (8 KB).
    //    Record ev_router_ BEFORE shared_expert so CPU wakes up while shared_expert runs on GPU!
    prof_start();
    if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, stream_, err)) return false;
    if (!kernels::moe_router_top8(d_router_logits_, d_router_ids_, d_router_weights_, stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_ids_, d_router_ids_, S::kTopK * sizeof(int32_t), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_weights_, d_router_weights_, S::kTopK * sizeof(float), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_mixed_, d_mixed_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    if (!cuda_event_record(ev_router_, stream_, err)) return false;

    // 2. Queue shared expert on GPU immediately (overlaps with CPU router classification + AVX2 misses!).
    if (!ops::gemv_fp8(lw.shared_gate, d_mixed_, d_shared_gate_, stream_, err)) return false;
    if (!ops::gemv_fp8(lw.shared_up, d_mixed_, d_shared_up_, stream_, err)) return false;
    if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, stream_, err)) return false;
    if (!ops::gemv_fp8(lw.shared_down, d_shared_inter_, d_shared_out_, stream_, err)) return false;
    if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, stream_, err)) return false;
    prof_end(stats_.prof_router_shared_ms);

    // Wait ONLY for router D2H (shared_expert continues executing on GPU!).
    if (!profile_) {
        if (!cuda_event_sync(ev_router_, err)) return false;
    }

    // Complete any finished background LRFU VRAM promotions (race-free).
    if (!drain_round_promotions(/*blocking=*/false, err)) return false;
    for (auto& ps : promo_ring_) {
        if (ps.active && cuda_event_query_ready(ps.ev_done)) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
            }
            ps.active = false;
        }
    }

    // 3. Classify the 8 experts into VRAM hits (GPU) vs host RAM misses (parallel AVX2 CPU!).
    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    uint32_t n_hit = 0;
    uint32_t n_miss = 0;
    const uint8_t* miss_slots[S::kTopK];
    float miss_weights[S::kTopK];
    uint32_t miss_gids[S::kTopK];
    int32_t used_vram_slots[S::kTopK];

    if (layer_idx == 0 && (++lrfu_step_counter_ & 15ull) == 0) {
        lrfu_inv_decay_ /= 0.96;
        maybe_rescale_lrfu();
    }
    const float tok_inc = static_cast<float>(lrfu_inv_decay_);

    for (uint32_t k = 0; k < S::kTopK; ++k) {
        const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(h_router_ids_[k]);
        expert_lrfu_[gid] += tok_inc;
        expert_session_hits_[gid] += 1.0;
        const int32_t slot = expert_to_slot_[gid];
        if (slot >= 0) {
            heap_update(static_cast<uint32_t>(slot));
            h_slot_ptrs_[n_hit] = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
            h_hit_weights_[n_hit] = h_router_weights_[k];
            used_vram_slots[n_hit] = slot;
            ++n_hit;
            ++stats_.expert_cache_hits;
            ++stats_.decode_expert_hits;
        } else {
            miss_slots[n_miss] = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
            miss_weights[n_miss] = h_router_weights_[k];
            miss_gids[n_miss] = gid;
            ++n_miss;
            ++stats_.expert_cache_misses;
            ++stats_.decode_expert_misses;
        }
    }

    // 4. Launch GPU hits IMMEDIATELY so GPU executes VRAM hits while CPU executes host misses in parallel!
    prof_start();
    if (n_hit > 0) {
        if (!cuda_copy_h2d_async(d_slot_ptrs_, h_slot_ptrs_, n_hit * sizeof(const uint8_t*), stream_, err)) return false;
        if (!cuda_copy_h2d_async(d_hit_weights_, h_hit_weights_, n_hit * sizeof(float), stream_, err)) return false;
        if (!ops::nvfp4_experts_topk(d_slot_ptrs_, d_hit_weights_, d_mixed_, d_moe_inter_, d_block_out_,
                                     n_hit, S::kHiddenSize, S::kMoeInter,
                                     S::kGateDataOff, S::kGateScaleOff,
                                     S::kUpDataOff, S::kUpScaleOff,
                                     S::kDownDataOff, S::kDownScaleOff,
                                     S::kMetaOff, stream_, err)) {
            return false;
        }
    }

    // 5. Simultaneously compute any cold misses on 8-thread AVX2 CPU pool (zero weight PCIe traffic!).
    if (n_miss > 0) {
        const auto t_cpu0 = std::chrono::steady_clock::now();
        cpu_pool_.run_experts(miss_slots, miss_weights, n_miss, h_mixed_, h_cpu_moe_out_,
                              S::kHiddenSize, S::kMoeInter,
                              S::kGateDataOff, S::kGateScaleOff,
                              S::kUpDataOff, S::kUpScaleOff,
                              S::kDownDataOff, S::kDownScaleOff,
                              S::kMetaOff);
        stats_.miss_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();

        // Upload only 8 KB result vector!
        if (!cuda_copy_h2d_async(d_cpu_moe_out_, h_cpu_moe_out_, S::kHiddenSize * sizeof(float), stream_, err)) return false;
    }

    // 6. Fuse GPU hits + CPU misses + gated shared expert in one kernel.
    if (!kernels::add_gated_shared(d_block_out_, d_shared_out_, d_shared_gate_scalar_, S::kHiddenSize,
                                   stream_, err, n_miss > 0 ? d_cpu_moe_out_ : nullptr, n_hit > 0)) {
        return false;
    }
    prof_end(stats_.prof_moe_gpu_ms);

    // 7. Race-free async Second-Chance Clock promotion on copy_stream_ (8-slot ring, tracks live working set!).
    if (n_miss > 0 && n_slots >= S::kTopK) {
        auto is_in_flight = [&](uint32_t gid) {
            for (const auto& ps : promo_ring_) {
                if (ps.active && ps.expert_gid == gid) return true;
            }
            return false;
        };
        auto is_used_slot = [&](int32_t s) {
            for (uint32_t i = 0; i < n_hit; ++i) {
                if (used_vram_slots[i] == s) return true;
            }
            for (const auto& ps : promo_ring_) {
                if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
            }
            return false;
        };

        for (uint32_t m = 0; m < n_miss; ++m) {
            const uint32_t gid = miss_gids[m];
            if (is_in_flight(gid)) continue;

            // Once all VRAM slots are full, require a 2nd miss before promoting (prevents one-hit-wonder memcpy thrash!)
            if (free_slot_cursor_ >= n_slots) {
                if (miss_seen_bit_[gid] == 0) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }
                miss_seen_bit_[gid] = 0;
            }

            PromoSlot* free_ps = nullptr;
            for (auto& ps : promo_ring_) {
                if (!ps.active) { free_ps = &ps; break; }
            }
            if (!free_ps) break;

            int32_t victim = -1;
            if (free_slot_cursor_ < n_slots) {
                victim = static_cast<int32_t>(free_slot_cursor_++);
            } else if (!heap_slot_.empty()) {
                // Stage 4 C1: Exact O(log N) global minimum victim from indexed binary min-heap!
                const uint32_t cand = heap_slot_[0];
                if (!is_used_slot(static_cast<int32_t>(cand)) && expert_lrfu_[gid] >= heap_min_score() * 1.05f) {
                    victim = heap_pop_min();
                }
            }
            if (victim < 0) continue;

            const int32_t old_exp = slot_to_expert_[victim];
            if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
            slot_to_expert_[victim] = -1;

            if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
            if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;

            const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
            const void* h2d_src = src_host;
            if (!w_->pinned_experts.is_pinned()) {
                std::memcpy(free_ps->h_bounce, src_host, S::kExpertSlotBytes);
                h2d_src = free_ps->h_bounce;
            }
            uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
            if (!cuda_copy_h2d_async(dst_vram, h2d_src, S::kExpertSlotBytes, copy_stream_, err)) return false;
            if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
            free_ps->vram_slot = static_cast<uint32_t>(victim);
            free_ps->expert_gid = gid;
            free_ps->active = true;
        }
    }
    return true;
}

bool Qwen4Engine::forward_token(int32_t token_id, bool compute_logits, std::string& err) {
    using S = Qwen4A3BShape;
    if (pos_ < 0 || static_cast<uint32_t>(pos_) >= max_ctx_) {
        err = "context length exceeded (max_ctx=" + std::to_string(max_ctx_) + ")";
        return false;
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= S::kVocabSize) {
        err = "token_id out of vocab range: " + std::to_string(token_id);
        return false;
    }
    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + 1u, err)) return false;

    const float eps = w_->config.rms_norm_eps;

    // Compute PLE row IDs now and update n-gram predecessor window.
    uint64_t ple_rows[S::kPleNumHeads];
    compute_ple_row_ids(token_id, prev_tok1_, prev_tok2_, w_->ple, ple_rows);
    prev_tok2_ = prev_tok1_;
    prev_tok1_ = token_id;

    // 1. Upload BF16 embedding row and replicate across 4 hyper-connection streams.
    const uint16_t* emb_row = w_->host_embed_tokens.data() + static_cast<size_t>(token_id) * S::kHiddenSize;
    if (!cuda_copy_h2d_async(d_emb_bf16_, emb_row, S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    if (!kernels::replicate_embed_bf16_to_hc(d_emb_bf16_, d_R_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;

    bool ple_fetched = false;
    auto ensure_ple_ready = [&]() -> bool {
        if (ple_fetched) return true;
        ple_fetched = true;
        if (!fetch_ple_with_cache(ple_rows, h_ple_fp8_, err)) return false;
        return cuda_copy_h2d_async(d_ple_raw_fp8_, h_ple_fp8_, S::kPleEmbedDim, stream_, err);
    };

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Layer 1 PLE block runs in-place on R BEFORE layer 1's attn_hyper_connection.
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_ready()) return false;
            prof_start();
            if (!kernels::ple_dequant_fp8(d_ple_raw_fp8_, w_->ple.weight_scale, d_ple_emb_, S::kPleEmbedDim, stream_, err))
                return false;
            if (!ops::gemv_q6(w_->ple_key_proj, d_ple_emb_, d_ple_key_raw_, stream_, err)) return false;
            if (!kernels::rmsnorm_per_stream(d_ple_key_raw_, w_->ple_norm_key, d_ple_key_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!ops::gemv_q6(w_->ple_val_proj, d_ple_emb_, d_ple_val_, stream_, err)) return false;
            if (!kernels::rmsnorm_per_stream(d_R_, w_->ple_norm_query, d_ple_query_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_gate_broadcast(d_ple_key_, d_ple_query_, d_ple_val_, d_ple_gated_, S::kHiddenSize, S::kHcCount, stream_, err))
                return false;
            if (!kernels::rmsnorm_per_stream(d_ple_gated_, w_->ple_norm_conv, d_ple_norm_, S::kHiddenSize, S::kHcCount, eps, stream_, err))
                return false;
            if (!kernels::ple_dilated_conv_residual(d_ple_hist_, d_ple_norm_, w_->ple_conv1d, d_ple_gated_, d_R_, S::kHcStreamDim, stream_, err))
                return false;
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        prof_start();
        if (!run_hyper_conn_read(lw.attn_hc, /*has_inject=*/true, err)) return false;
        prof_end(stats_.prof_hc_ms);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (drafter_ && l > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_mixed_, 1, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }

        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            if (!ops::gemv_q6(lw.gdn_qkv, d_mixed_, d_gdn_qkv_in_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.gdn_z, d_mixed_, d_gdn_z_, stream_, err)) return false;
            if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b, d_mixed_, d_gdn_alpha_, d_gdn_beta_in_,
                                           1u, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                return false;
            if (!kernels::gdn_conv_silu(d_gdn_conv_hist_[gdn_idx], d_gdn_qkv_in_, lw.gdn_conv1d, d_gdn_qkv_, S::kGdnQkvDim, stream_, err))
                return false;
            float* d_q = d_gdn_qkv_;
            float* d_k = d_gdn_qkv_ + S::kGdnKeyDim;
            if (!kernels::gdn_preprocess(d_q, d_k, d_gdn_alpha_, d_gdn_beta_in_, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                         d_gdn_gate_, d_gdn_beta_, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                         eps, stream_, err)) {
                return false;
            }
            if (!kernels::gdn_recurrent_window(d_gdn_state_[gdn_idx], d_gdn_qkv_, d_gdn_gate_, d_gdn_beta_,
                                               d_gdn_out_, 1u, S::kGdnQkvDim, S::kGdnKeyDim,
                                               S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                               d_gdn_z_, lw.gdn_norm, eps, /*write_state=*/true, d_b_hc_gate_)) {
                return false;
            }
            if (!ops::gemv_q6(lw.gdn_out, d_gdn_out_, d_block_out_, stream_, err)) return false;
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (lossless INT8 KV cache + exact MQA sparse indexer past 2048 tokens)
            prof_start();
            if (!ops::gemv_q6(lw.qsa_q, d_mixed_, d_qsa_qfull_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.qsa_k, d_mixed_, d_qsa_k_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.qsa_v, d_mixed_, d_qsa_v_, stream_, err)) return false;
            if (!ops::gemv_q6(lw.idx_qk, d_mixed_, d_idx_qk_, stream_, err)) return false;

            const auto kv = kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8(d_qsa_qfull_, d_qsa_k_, d_qsa_v_, lw.qsa_q_norm, lw.qsa_k_norm,
                                               d_qsa_q_, nullptr, nullptr, nullptr, nullptr, pos_,
                                               S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, S::kQsaRopeDim,
                                               eps, w_->config.rope_theta, stream_, err, kv, rope_delta_)) {
                return false;
            }
            if (!kernels::qsa_indexer_append_k(d_idx_qk_ + S::kIdxQHeads * S::kIdxHeadDim, lw.idx_k_ln,
                                               d_idx_tail_[qsa_idx], nullptr, pos_,
                                               S::kIdxHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                               stream_, err, kv, rope_delta_)) {
                return false;
            }

            const int32_t seq_len = pos_ + 1;
            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            const int32_t* sel_ptr = nullptr;
            int32_t n_cells = seq_len;
            if (seq_len > budget) {
                if (!kernels::qsa_indexer_select(d_idx_qk_, lw.idx_q_ln, nullptr,
                                                 d_idx_scores_, d_idx_cells_, pos_, budget,
                                                 S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                 eps, w_->config.rope_theta, stream_, err, kv, rope_delta_)) {
                    return false;
                }
                const int32_t tail_len = seq_len & 3;
                const int32_t need_blocks = (budget - tail_len) >> 2;
                n_cells = (need_blocks << 2) + tail_len;
                sel_ptr = d_idx_cells_;
            }
            if (!kernels::qsa_gqa_decode_i8_gated(d_qsa_q_, nullptr, nullptr, nullptr, nullptr,
                                                  d_qsa_qfull_, sel_ptr, d_qsa_attn_, n_cells,
                                                  S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err, kv)) {
                return false;
            }
            if (!ops::gemv_q6(lw.qsa_o, d_qsa_attn_, d_block_out_, stream_, err)) return false;
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Attention Hyper-Connection Write + MLP Hyper-Connection Read
        prof_start();
        if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
        if (!run_hyper_conn_read(lw.mlp_hc, /*has_inject=*/true, err)) return false;
        prof_end(stats_.prof_hc_ms);

        // Overlap PLE NVMe io_uring fetch with Layer 0's GPU attention + hyper-connection work!
        if (l == 0) {
            if (!ensure_ple_ready()) return false;
        }

        // MoE (Router + Shared Expert + Top-8 Routed NVFP4 Experts)
        if (!resolve_and_run_moe(l, err)) return false;

        // MLP Hyper-Connection Write
        prof_start();
        if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
        prof_end(stats_.prof_hc_ms);

        if (drafter_ && l + 1u == S::kNumLayers) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                if (!drafter_->record_tap(d_R_, 1, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }
    }

    if (drafter_) {
        if (!drafter_->commit(1, pos_, stream_, err)) return false;
    }

    if (compute_logits) {
        prof_start();
        if (!run_hyper_conn_read(w_->final_hc_mixer, /*has_inject=*/false, err)) return false;
        if (!ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
        prof_end(stats_.prof_lm_head_ms);
    }

    ++pos_;
    const size_t old_hist = history_tokens_.size();
    history_tokens_.push_back(token_id);
    ngram_index_range(old_hist, history_tokens_.size());
    ++stats_.tokens_processed;
    return true;
}

bool Qwen4Engine::run_hyper_conn_read_batch(const HyperConnWeights& hc, uint32_t batch, bool has_inject, std::string& err, bool xn_ready) {
    using S = Qwen4A3BShape;
    const float eps = w_->config.rms_norm_eps;
    if (!xn_ready) {
        if (!kernels::rmsnorm_per_stream(d_b_R_, hc.hc_norm, d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err, batch)) {
            return false;
        }
    }
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = std::min<uint32_t>(8u, batch - off);
        // Fused 4-way Split-K Q6 hc.down + block_inject (68 blocks) + 2-tile 64-block hc.up + silu + pre_gated_mix -> 2 kernels!
        // Uses d_b_hc_gate_ (completely free here!) for the 32 KB split-K partial. Zero d_w_bf16_scratch_ needed!
        if (!ops::hc_read_fused_q6_fp8_batch(hc.down, hc.up,
                                             d_b_xn_ + static_cast<size_t>(off) * S::kHcStreamDim,
                                             d_b_hc_gate_,
                                             d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                             b, stream_, err,
                                             has_inject ? hc.block_inject : nullptr,
                                             has_inject ? (d_b_hc_inject_ + static_cast<size_t>(off) * S::kHcCount) : nullptr)) {
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe_batch(uint32_t layer_idx, uint32_t batch, std::string& err, bool verify_mode) {
    using S = Qwen4A3BShape;
    const auto& lw = w_->layers[layer_idx];
    // sm_61 decode grouped-expert dp4a scratch: x q8 + scales inside the (now dead) f16 borrow,
    // inter q8 + scales inside the f16 inter region. Other archs keep the f16 TC path untouched.
    auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
    auto* d_x_sc = reinterpret_cast<float*>(d_x_q8 + static_cast<size_t>(batch) * S::kHiddenSize);
    auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
    auto* d_inter_sc = reinterpret_cast<float*>(d_inter_q8 + static_cast<size_t>(batch) * S::kTopK * S::kMoeInter);

    // 1. Batched Router + top-8 + ONE D2H of all batch router IDs, weights & mixed vectors!
    if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, stream_, err))
        return false;
    if (!kernels::moe_router_top8(d_b_small_a_, d_b_router_ids_, d_b_router_weights_, stream_, err, batch)) {
        return false;
    }
    const bool all_vram = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts);
    if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * sizeof(int32_t), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_b_weights_, d_b_router_weights_, batch * S::kTopK * sizeof(float), stream_, err)) return false;
    if (!all_vram) {
        if (!cuda_copy_d2h_async(h_b_mixed_, d_b_mixed_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
    }
    if (!cuda_event_record(ev_router_, stream_, err)) return false;

    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();
    const bool join_prof = (profile_ && verify_mode);
    static const bool disable_dev_plan = (std::getenv("EXTENSA_DISABLE_DEV_PLAN") != nullptr &&
                                          std::atoi(std::getenv("EXTENSA_DISABLE_DEV_PLAN")) != 0);
    static const bool force_midround = (std::getenv("EXTENSA_MIDROUND_PROMO") != nullptr &&
                                        std::atoi(std::getenv("EXTENSA_MIDROUND_PROMO")) != 0);
    const bool use_device_plan = (!disable_dev_plan && !force_midround && verify_mode && !all_vram &&
                                  batch <= kMaxVerifyWindow && d_expert_to_slot_ != nullptr && cache_base != nullptr &&
                                  free_slot_cursor_ >= n_slots && !device_expert_map_dirty_);

    // 2. Batched Shared Expert (overlaps with router D2H & CPU classification!)
    //    Stage 5B: When use_device_plan is active, moe_plan_route_batch + nvfp4_experts_batch_grouped
    //    launch IMMEDIATELY on stream_ right behind shared_expert with ZERO host ev_router_ sync!
    if (use_device_plan) {
        if (!kernels::moe_plan_route_batch(d_b_router_ids_, d_b_router_weights_,
                                           d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                                           cache_base, S::kExpertSlotBytes, batch,
                                           d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                           d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, stream_, err)) {
            return false;
        }
    }
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t b = std::min<uint32_t>(8u, batch - off);
        if (!ops::shared_expert_fused_fp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                lw.shared_expert_gate,
                                                d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                d_x_bf16_scratch_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                d_b_tmp2048_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                d_b_small_b_ + off, b, stream_, err)) {
            return false;
        }
    }
    if (use_device_plan) {
        if (blas_.is_sm61()) {
            if (!ops::nvfp4_experts_batch_grouped_q8(d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                                     batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                                                     d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc,
                                                     d_b_block_out_, batch, S::kHiddenSize, S::kMoeInter,
                                                     S::kGateDataOff, S::kGateScaleOff,
                                                     S::kUpDataOff, S::kUpScaleOff,
                                                     S::kDownDataOff, S::kDownScaleOff,
                                                     S::kMetaOff, stream_, err, /*zero_out=*/true,
                                                     /*x_q8_ready=*/false,
                                                     /*num_unique_dev=*/d_num_unique_hits_)) {
                return false;
            }
        } else if (!ops::nvfp4_experts_batch_grouped(d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                              batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                                              d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                                              batch, S::kHiddenSize, S::kMoeInter,
                                              S::kGateDataOff, S::kGateScaleOff,
                                              S::kUpDataOff, S::kUpScaleOff,
                                              S::kDownDataOff, S::kDownScaleOff,
                                              S::kMetaOff, stream_, err, /*zero_out=*/true,
                                              /*x_f16_dev=*/d_x_bf16_scratch_,
                                              /*x_f16_ready=*/true,
                                              /*num_unique_dev=*/d_num_unique_hits_)) {
            return false;
        }
        if (join_prof) {
            if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
        }
    }

    if (!cuda_event_sync(ev_router_, err)) return false;
    const auto t_rtr_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Drain completed inter-round and legacy ring promotions (when not frozen by use_device_plan)
    if (!use_device_plan) {
        if (!drain_round_promotions(/*blocking=*/false, err)) return false;
        for (auto& ps : promo_ring_) {
            if (ps.active && cuda_event_query_ready(ps.ev_done)) {
                if (ps.vram_slot < active_expert_slots_) {
                    slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                    expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                    heap_push(ps.vram_slot);
                    device_expert_map_dirty_ = true;
                }
                ps.active = false;
            }
        }
    }

    // 3. Group BOTH VRAM hits (GPU) AND host misses (CPU) by unique expert ID using zero-heap stack arrays!
    uint32_t tok_n_hit[kMaxPrefillBatch]{};
    int32_t layer_used_slots[kMaxPrefillBatch * S::kTopK]{};
    uint32_t n_used_slots = 0;

    uint32_t hit_tok[S::kNumExperts][kMaxPrefillBatch];
    float hit_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t hit_cnt[S::kNumExperts]{};
    uint32_t active_hit_exps[S::kNumExperts];
    uint32_t num_unique_hits = 0;

    uint32_t miss_tok[S::kNumExperts][kMaxPrefillBatch];
    float miss_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t miss_cnt[S::kNumExperts]{};
    uint32_t active_miss_exps[S::kNumExperts];
    uint32_t num_unique_misses = 0;

    // Stage 4 C1: O(1) lazy global LRFU decay (half-life ~173 rounds, zero 10,240-element scan!)
    if (layer_idx == 0) {
        ++lrfu_step_counter_;
        lrfu_inv_decay_ /= 0.996;
        maybe_rescale_lrfu();
    }

    for (uint32_t t = 0; t < batch; ++t) {
        uint32_t n_hit = 0;
        for (uint32_t k = 0; k < S::kTopK; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_b_ids_[t * S::kTopK + k]);
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_session_hits_[gid] += 1.0;
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) {
                const uint8_t c = hit_cnt[e];
                if (c == 0) {
                    active_hit_exps[num_unique_hits++] = e;
                    layer_used_slots[n_used_slots++] = slot;
                }
                hit_tok[e][c] = t;
                hit_w[e][c] = h_b_weights_[t * S::kTopK + k];
                hit_cnt[e] = c + 1u;
                ++n_hit;
                ++stats_.expert_cache_hits;
                if (verify_mode) ++stats_.decode_expert_hits;
            } else {
                const uint8_t c = miss_cnt[e];
                if (c == 0) active_miss_exps[num_unique_misses++] = e;
                miss_tok[e][c] = t;
                miss_w[e][c] = h_b_weights_[t * S::kTopK + k];
                miss_cnt[e] = c + 1u;
                ++stats_.expert_cache_misses;
                if (verify_mode) ++stats_.decode_expert_misses;
            }
        }
        tok_n_hit[t] = n_hit;
    }

    // Launch grouped GPU hits IMMEDIATELY (skipped when Stage 5B device moe_plan already launched them!)
    uint32_t total_hit_pairs = 0;
    if (!use_device_plan) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const int32_t slot = expert_to_slot_[gid];
            h_g_unique_slots_[u] = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
            h_g_unique_off_[u] = total_hit_pairs;
            const uint32_t cnt = hit_cnt[e];
            h_g_unique_cnt_[u] = cnt;
            for (uint32_t i = 0; i < cnt; ++i) {
                h_g_pair_tok_[total_hit_pairs] = hit_tok[e][i];
                h_g_pair_w_[total_hit_pairs] = hit_w[e][i];
                ++total_hit_pairs;
            }
        }

        if (num_unique_hits > 0) {
            // Single contiguous 6 KB H2D copy for all 5 grouped metadata arrays (replaces 5 separate CUDA calls!)
            if (!cuda_copy_h2d_async(d_g_unique_slots_, h_g_unique_slots_, 6144u, stream_, err)) return false;
            if (blas_.is_sm61()) {
                if (!ops::nvfp4_experts_batch_grouped_q8(d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                                                          d_g_pair_tok_, d_g_pair_w_,
                                                          d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc,
                                                          d_b_block_out_, batch, S::kHiddenSize, S::kMoeInter,
                                                          S::kGateDataOff, S::kGateScaleOff,
                                                          S::kUpDataOff, S::kUpScaleOff,
                                                          S::kDownDataOff, S::kDownScaleOff,
                                                          S::kMetaOff, stream_, err, /*zero_out=*/true)) {
                    return false;
                }
            } else if (!ops::nvfp4_experts_batch_grouped(d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                                                  d_g_pair_tok_, d_g_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                                                  batch, S::kHiddenSize, S::kMoeInter,
                                                  S::kGateDataOff, S::kGateScaleOff,
                                                  S::kUpDataOff, S::kUpScaleOff,
                                                  S::kDownDataOff, S::kDownScaleOff,
                                                  S::kMetaOff, stream_, err, /*zero_out=*/true,
                                                  /*x_f16_dev=*/d_x_bf16_scratch_,
                                                  /*x_f16_ready=*/true)) {
                return false;
            }
        }
        if (join_prof) {
            if (!cuda_event_record(ev_gpu_done_, stream_, err)) return false;
        }
    } else if (join_prof) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) total_hit_pairs += hit_cnt[active_hit_exps[u]];
    }

    // 4. Execute ALL unique missed experts via dual-bus PCIe GPU (top multi-hit) + CPU AVX2 pool!
    //    LPT-sort misses by descending token count BEFORE launch so multi-token experts run on GPU/first!
    double layer_cpu_compute_ms = 0.0;
    uint32_t total_miss_pairs_prof = 0;
    uint32_t gpu_miss_tok_mask = 0u;
    uint32_t cpu_miss_tok_mask = 0u;
    if (num_unique_misses > 0) {
        if (num_unique_misses > 1u) {
            std::sort(active_miss_exps, active_miss_exps + num_unique_misses, [&](uint32_t a, uint32_t b) {
                return miss_cnt[a] > miss_cnt[b];
            });
        }
        const auto t_cpu0 = std::chrono::steady_clock::now();
        const uint8_t* dev_miss_base = w_->pinned_experts.dev_base();
        uint32_t u_gpu = 0u;
        if (pcie_moe_enabled_ && dev_miss_base != nullptr && !igpu_enabled_ &&
            num_unique_misses >= pcie_moe_min_u_) {
            if (pcie_moe_frac_ >= 0.99f) {
                u_gpu = num_unique_misses;
            } else {
                u_gpu = std::clamp<uint32_t>(
                    static_cast<uint32_t>(std::lround(static_cast<float>(num_unique_misses) * pcie_moe_frac_)),
                    1u, std::max<uint32_t>(1u, num_unique_misses - 1u));
            }
            uint32_t gpu_miss_pairs = 0u;
            for (uint32_t u = 0; u < u_gpu; ++u) {
                const uint32_t e = active_miss_exps[u];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                h_gm_unique_slots_[u] = dev_miss_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
                h_gm_unique_off_[u] = gpu_miss_pairs;
                const uint32_t cnt = miss_cnt[e];
                h_gm_unique_cnt_[u] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    h_gm_pair_tok_[gpu_miss_pairs] = tok;
                    h_gm_pair_w_[gpu_miss_pairs] = miss_w[e][i];
                    gpu_miss_tok_mask |= (1u << tok);
                    ++gpu_miss_pairs;
                }
            }
            total_miss_pairs_prof += gpu_miss_pairs;
            const bool need_zero_block_out = (!use_device_plan && num_unique_hits == 0u);
            if (!cuda_copy_h2d_async(d_gm_unique_slots_, h_gm_unique_slots_, 6144u, stream_, err)) return false;
            if (blas_.is_sm61()) {
                if (!ops::nvfp4_experts_batch_grouped_q8(d_gm_unique_slots_, d_gm_unique_off_, d_gm_unique_cnt_, u_gpu,
                                                          d_gm_pair_tok_, d_gm_pair_w_,
                                                          d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc,
                                                          d_b_block_out_, batch, S::kHiddenSize, S::kMoeInter,
                                                          S::kGateDataOff, S::kGateScaleOff,
                                                          S::kUpDataOff, S::kUpScaleOff,
                                                          S::kDownDataOff, S::kDownScaleOff,
                                                          S::kMetaOff, stream_, err, /*zero_out=*/need_zero_block_out)) {
                    return false;
                }
            } else if (!ops::nvfp4_experts_batch_grouped(d_gm_unique_slots_, d_gm_unique_off_, d_gm_unique_cnt_, u_gpu,
                                                  d_gm_pair_tok_, d_gm_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                                                  batch, S::kHiddenSize, S::kMoeInter,
                                                  S::kGateDataOff, S::kGateScaleOff,
                                                  S::kUpDataOff, S::kUpScaleOff,
                                                  S::kDownDataOff, S::kDownScaleOff,
                                                  S::kMetaOff, stream_, err, /*zero_out=*/need_zero_block_out,
                                                  /*x_f16_dev=*/d_x_bf16_scratch_,
                                                  /*x_f16_ready=*/true)) {
                return false;
            }
        }

        const uint32_t rem_misses = num_unique_misses - u_gpu;
        if (rem_misses > 0u) {
            const uint8_t* m_slots[S::kNumExperts];
            uint32_t m_off[S::kNumExperts];
            uint32_t m_cnt[S::kNumExperts];
            uint32_t m_ptok[kMaxPrefillBatch * S::kTopK];
            float m_pw[kMaxPrefillBatch * S::kTopK];
            uint32_t total_miss_pairs = 0;
            for (uint32_t u = 0; u < rem_misses; ++u) {
                const uint32_t e = active_miss_exps[u_gpu + u];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                m_slots[u] = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
                m_off[u] = total_miss_pairs;
                const uint32_t cnt = miss_cnt[e];
                m_cnt[u] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    m_ptok[total_miss_pairs] = tok;
                    m_pw[total_miss_pairs] = miss_w[e][i];
                    cpu_miss_tok_mask |= (1u << tok);
                    ++total_miss_pairs;
                }
            }
            total_miss_pairs_prof += total_miss_pairs;
            bool igpu_dispatched = false;
            uint32_t u_igpu = 0u;
            if (igpu_enabled_ && vk_igpu_.is_ready() && rem_misses >= igpu_min_u_ &&
                batch <= ops::VkIgpuNvfp4::kMaxBatch) {
                if (igpu_frac_ >= 0.99f) {
                    u_igpu = std::min<uint32_t>(rem_misses, ops::VkIgpuNvfp4::kMaxUnique);
                } else {
                    u_igpu = std::clamp<uint32_t>(
                        static_cast<uint32_t>(std::lround(static_cast<float>(rem_misses) * igpu_frac_)),
                        1u, std::min<uint32_t>(rem_misses - 1u, ops::VkIgpuNvfp4::kMaxUnique));
                }
                igpu_dispatched = vk_igpu_.submit_grouped_misses(
                    m_slots, m_off, m_cnt, u_igpu, m_ptok, m_pw, h_b_mixed_, batch);
                if (!igpu_dispatched) u_igpu = 0u;
            }
            const uint32_t u_cpu = rem_misses - u_igpu;
            if (u_cpu > 0u) {
                cpu_pool_.run_grouped_misses(m_slots + u_igpu, m_off + u_igpu, m_cnt + u_igpu, u_cpu, m_ptok, m_pw,
                                             h_b_mixed_, h_b_cpu_out_, batch, S::kHiddenSize, S::kMoeInter,
                                             S::kGateDataOff, S::kGateScaleOff,
                                             S::kUpDataOff, S::kUpScaleOff,
                                             S::kDownDataOff, S::kDownScaleOff,
                                             S::kMetaOff,
                                             join_prof ? &stats_.cpu_prof : nullptr);
            }
            if (igpu_dispatched) {
                vk_igpu_.wait_and_accum(h_b_cpu_out_, batch, S::kHiddenSize, /*overwrite=*/(u_cpu == 0u));
            }
            const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
            layer_cpu_compute_ms = cpu_ms;
            stats_.miss_h2d_ms += cpu_ms;
            if (join_prof) {
                if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
            }
            if (!cuda_copy_h2d_async(d_b_tmp8192_, h_b_cpu_out_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
        } else {
            if (join_prof) {
                if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
            }
        }
    } else {
        if (join_prof) {
            if (!cuda_event_record(ev_pre_h2d_, stream_, err)) return false;
        }
    }
    const auto t_cpu_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Stage 4 C1+C3+C4: Mild exposed-criticality weighted LRFU + O(log N) exact min-heap updates!
    // Always weight resident hits >= 1.0x so 100%-hitting layers are NEVER cannibalized by the global min-heap!
    {
        const double est_gpu_ms = 0.023 + 0.00644 * static_cast<double>(num_unique_hits);
        const double exp_mult = (num_unique_misses > 0 && layer_cpu_compute_ms > est_gpu_ms) ? 1.25 : 1.00;
        const double scale = exp_mult * lrfu_inv_decay_;
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(hit_cnt[e]) * scale);
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) heap_update(static_cast<uint32_t>(slot));
        }
        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            const uint32_t e = active_miss_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(miss_cnt[e]) * scale);
        }
    }

    // 5. Fuse GPU hits + PCIe GPU misses + CPU misses + gated shared expert for ALL tokens in ONE launch!
    uint32_t has_gpu_mask = gpu_miss_tok_mask;
    uint32_t has_cpu_mask = cpu_miss_tok_mask;
    for (uint32_t t = 0; t < batch; ++t) {
        if (tok_n_hit[t] > 0) has_gpu_mask |= (1u << t);
    }
    if (!kernels::add_gated_shared_batch(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                         has_cpu_mask ? d_b_tmp8192_ : nullptr,
                                         has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, stream_, err)) {
        return false;
    }
    if (join_prof) {
        if (!cuda_event_record(ev_combine_done_, stream_, err)) return false;
        if (!cuda_event_sync(ev_combine_done_, err)) return false;
        const double g_ms = static_cast<double>(cuda_event_elapsed_ms(ev_router_, ev_gpu_done_));
        const double join_gpu_ms = static_cast<double>(cuda_event_elapsed_ms(ev_router_, ev_pre_h2d_));
        const double cpu_bubble_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(ev_gpu_done_, ev_pre_h2d_)));
        const double ret_comb_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(ev_pre_h2d_, ev_combine_done_)));
        const double c_ms = std::chrono::duration<double, std::milli>(t_cpu_ready - t_rtr_ready).count();
        auto& lj = stats_.layer_join[layer_idx];
        lj.calls += 1;
        lj.hit_pairs += total_hit_pairs;
        lj.miss_pairs += total_miss_pairs_prof;
        lj.unique_hits += num_unique_hits;
        lj.unique_misses += num_unique_misses;
        lj.gpu_arm_ms += g_ms;
        lj.cpu_arm_ms += c_ms;
        lj.cpu_compute_ms += layer_cpu_compute_ms;
        lj.join_max_ms += std::max(g_ms, c_ms);
        lj.join_gpu_ms += join_gpu_ms;
        lj.cpu_bubble_ms += cpu_bubble_ms;
        lj.gpu_excess_ms += std::max(0.0, g_ms - c_ms);
        lj.return_combine_ms += ret_comb_ms;
        if (c_ms > g_ms) lj.cpu_bound_calls += 1;
    }

    // 6. Stage 4 C1+C5: Defer full-cache verify promotions to idle-DDR5 round boundary (overlaps lm_head + draft!)
    if (num_unique_misses > 0 && n_slots >= S::kTopK) {
        const bool cache_full = (free_slot_cursor_ >= n_slots);
        if (cache_full && verify_mode && !force_midround) {
            // Pick the highest-LRFU qualifying miss in this layer that beats the global min-heap!
            const float thresh = heap_min_score() * 1.05f;
            int32_t best_gid = -1;
            float best_sc = thresh;
            for (uint32_t mi = 0; mi < num_unique_misses; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                if (miss_cnt[e] < 2u && miss_seen_bit_[gid] == 0) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }
                if (promo_queued_bit_[gid] == 0 && expert_lrfu_[gid] >= best_sc) {
                    best_sc = expert_lrfu_[gid];
                    best_gid = static_cast<int32_t>(gid);
                }
            }
            if (best_gid >= 0) {
                promo_queued_bit_[best_gid] = 1;
                promo_queue_.push_back(static_cast<uint32_t>(best_gid));
            }
        } else {
            auto is_used = [&](int32_t s) {
                for (uint32_t i = 0; i < n_used_slots; ++i) if (layer_used_slots[i] == s) return true;
                for (const auto& ps : promo_ring_) if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
                return false;
            };
            uint32_t promoted_this_layer = 0;
            const uint32_t max_promo = cache_full ? 1u : 8u;
            for (uint32_t mi = 0; mi < num_unique_misses && promoted_this_layer < max_promo; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                if (cache_full && miss_cnt[e] < 2u) {
                    if (miss_seen_bit_[gid] == 0) {
                        miss_seen_bit_[gid] = 1;
                        continue;
                    }
                    miss_seen_bit_[gid] = 0;
                }
                bool in_flight = false;
                PromoSlot* free_ps = nullptr;
                for (auto& ps : promo_ring_) {
                    if (ps.active && ps.expert_gid == gid) in_flight = true;
                    if (!ps.active && !free_ps) free_ps = &ps;
                }
                if (in_flight) continue;
                if (!free_ps) break;

                int32_t victim = -1;
                if (free_slot_cursor_ < n_slots) {
                    victim = static_cast<int32_t>(free_slot_cursor_++);
                } else if (!heap_slot_.empty()) {
                    const float min_sc = heap_min_score();
                    if (expert_lrfu_[gid] >= min_sc * 1.05f) {
                        std::vector<uint32_t> skipped;
                        while (!heap_slot_.empty()) {
                            const int32_t cand = heap_pop_min();
                            if (cand < 0) break;
                            if (!is_used(cand)) {
                                const int32_t eg = slot_to_expert_[cand];
                                const float sc = (eg >= 0) ? expert_lrfu_[eg] : -1.0f;
                                if (expert_lrfu_[gid] >= sc * 1.05f) {
                                    victim = cand;
                                } else {
                                    skipped.push_back(static_cast<uint32_t>(cand));
                                }
                                break;
                            }
                            skipped.push_back(static_cast<uint32_t>(cand));
                            if (skipped.size() >= 16u) break;
                        }
                        for (uint32_t s : skipped) heap_push(s);
                    }
                }
                if (victim < 0) continue;

                const int32_t old_exp = slot_to_expert_[victim];
                if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
                slot_to_expert_[victim] = -1;
                device_expert_map_dirty_ = true;
                if (!cuda_event_record(free_ps->ev_wait, stream_, err)) return false;
                if (!cuda_stream_wait_event(copy_stream_, free_ps->ev_wait, err)) return false;
                const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
                const void* h2d_src = src_host;
                if (!w_->pinned_experts.is_pinned()) {
                    std::memcpy(free_ps->h_bounce, src_host, S::kExpertSlotBytes);
                    h2d_src = free_ps->h_bounce;
                }
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * S::kExpertSlotBytes;
                if (!cuda_copy_h2d_async(dst_vram, h2d_src, S::kExpertSlotBytes, copy_stream_, err)) return false;
                if (!cuda_event_record(free_ps->ev_done, copy_stream_, err)) return false;
                free_ps->vram_slot = static_cast<uint32_t>(victim);
                free_ps->expert_gid = gid;
                free_ps->active = true;
                ++promoted_this_layer;
            }
        }
    }
    return true;
}

bool Qwen4Engine::forward_chunk(const int32_t* token_ids,
                                uint32_t batch,
                                bool compute_last_logits,
                                std::string& err,
                                bool verify_mode,
                                bool greedy_verify,
                                int32_t* verify_argmax_out_dev,
                                int32_t* verify_topk_ids_dev,
                                float* verify_topk_vals_dev,
                                uint32_t verify_topk_k,
                                uint32_t branch_split,
                                const uint16_t* vision_embs_bf16,
                                uint32_t* vision_cursor,
                                uint32_t vision_emb_count,
                                const int32_t* d_mrope_pos3d_all) {
    using S = Qwen4A3BShape;
    if (batch == 0) return true;
    if (batch == 1 && !verify_mode && vision_embs_bf16 == nullptr && d_mrope_pos3d_all == nullptr) {
        return forward_token(token_ids[0], compute_last_logits, err);
    }
    if (pos_ < 0 || static_cast<uint32_t>(pos_) + batch > max_ctx_) {
        err = "context length exceeded in forward_chunk";
        return false;
    }
    if (verify_mode && (!drafter_ || batch > kMaxVerifyWindow)) {
        err = "invalid verify_mode batch size";
        return false;
    }

    if (!drain_round_promotions(/*blocking=*/verify_mode, err)) return false;
    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + batch, err)) return false;
    // Stage 5B: Sync 40 KB expert_to_slot_ mirror to GPU ONCE per round when frozen mid-round!
    if (verify_mode && free_slot_cursor_ >= active_expert_slots_ && d_expert_to_slot_ != nullptr) {
        bool any_ring = false;
        for (const auto& ps : promo_ring_) {
            if (ps.active) { any_ring = true; break; }
        }
        if (any_ring) {
            if (!cuda_stream_sync(copy_stream_, err)) return false;
            for (auto& ps : promo_ring_) {
                if (ps.active) {
                    if (ps.vram_slot < active_expert_slots_) {
                        slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                        expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                        heap_push(ps.vram_slot);
                        device_expert_map_dirty_ = true;
                    }
                    ps.active = false;
                }
            }
        }
        if (device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), stream_, err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
    }
    const float eps = w_->config.rms_norm_eps;
    const int32_t base_pos = pos_;

    // Zero-copy immutable ReplaySSM + Stage 4 R4 immutable conv/PLE verify:
    // During verify_mode, d_gdn_state_, d_gdn_conv_hist_, and d_ple_hist_ are read-only;
    // exact commit runs once after accept for all 30 GDN layers + PLE!
    auto q6_proj = [&](const ops::Q6Matrix& m, const float* x, float* y) -> bool {
        if (batch <= 8u) {
            return ops::gemv_q6_batch(m, x, y, batch, stream_, err);
        }
        for (uint32_t off = 0u; off < batch; off += 8u) {
            const uint32_t b = std::min<uint32_t>(8u, batch - off);
            if (!ops::gemv_q6_batch(m, x + static_cast<size_t>(off) * m.cols,
                                    y + static_cast<size_t>(off) * m.rows, b, stream_, err)) {
                return false;
            }
        }
        return true;
    };

    // 1. Compute all PLE row IDs & gather embeddings into persistent pinned host buffers
    //    When branch_split > 0, tokens [branch_split..batch-1] fork from token_ids[0] (anchor)!
    std::vector<uint64_t> ple_rows(batch * S::kPleNumHeads);
    const int32_t init_prev1 = prev_tok1_;
    int32_t cur_p1 = prev_tok1_;
    int32_t cur_p2 = prev_tok2_;
    for (uint32_t t = 0; t < batch; ++t) {
        if (branch_split > 0u && t == branch_split) {
            cur_p2 = init_prev1;
            cur_p1 = token_ids[0];
        }
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
            err = "token_id out of vocab range: " + std::to_string(tok);
            return false;
        }
        compute_ple_row_ids(tok, cur_p1, cur_p2, w_->ple, ple_rows.data() + t * S::kPleNumHeads);
        cur_p2 = cur_p1;
        cur_p1 = tok;
        if (branch_split == 0u || t < branch_split) {
            prev_tok2_ = prev_tok1_;
            prev_tok1_ = tok;
        }
        if (vision_embs_bf16 != nullptr && vision_cursor != nullptr &&
            tok == vision_.config().image_token_id) {
            if (*vision_cursor >= vision_emb_count) {
                err = "vision embedding cursor overflow in forward_chunk";
                return false;
            }
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        vision_embs_bf16 + static_cast<size_t>((*vision_cursor)++) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        } else {
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        w_->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        }
    }

    if (!cuda_copy_h2d_async(d_b_emb_bf16_, h_b_emb_, batch * S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    if (!kernels::replicate_embed_bf16_to_hc(d_b_emb_bf16_, d_b_R_, S::kHiddenSize, S::kHcCount, stream_, err, batch)) {
        return false;
    }

    // Defer PLE NVMe io_uring batch fetch until after Layer 0's GPU attention + HC work is queued
    // so NVMe I/O overlaps with Layer 0 on the GPU (PLE is not consumed until Layer 1)!
    bool ple_batch_fetched = false;
    auto ensure_ple_batch_ready = [&]() -> bool {
        if (ple_batch_fetched) return true;
        ple_batch_fetched = true;
        if (!fetch_ple_batch_with_cache(ple_rows.data(), batch, h_b_ple_fp8_, err)) return false;
        return cuda_copy_h2d_async(d_b_ple_fp8_, h_b_ple_fp8_, batch * S::kPleEmbedDim, stream_, err);
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;
    bool attn_xn_ready = false;

    auto prof_start = [&]() {
        if (profile_ && verify_mode) (void) cuda_event_record(ev_a_, stream_, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_ && verify_mode) {
            (void) cuda_event_record(ev_b_, stream_, err);
            acc += cuda_event_elapsed_ms(ev_a_, ev_b_);
        }
    };

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Layer 1 PLE block (fully batched: 5 launches + 0 D2D copies, inline verify small snapshots!)
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_batch_ready()) return false;
            prof_start();
            if (!kernels::ple_dequant_fp8(d_b_ple_fp8_, w_->ple.weight_scale, d_b_tmp2048_, batch * S::kPleEmbedDim, stream_, err))
                return false;
            if (!q6_proj(w_->ple_key_proj, d_b_tmp2048_, d_b_tmp8192_)) return false;
            if (!q6_proj(w_->ple_val_proj, d_b_tmp2048_, d_b_block_out_)) return false;
            if (!kernels::rmsnorm_per_stream(d_b_tmp8192_, w_->ple_norm_key, d_b_xn_, S::kHiddenSize, S::kHcCount, eps,
                                             stream_, err, batch))
                return false;
            if (!kernels::rmsnorm_per_stream(d_b_R_, w_->ple_norm_query, d_b_hc_gate_, S::kHiddenSize, S::kHcCount, eps,
                                             stream_, err, batch))
                return false;
            if (!kernels::ple_gate_broadcast(d_b_xn_, d_b_hc_gate_, d_b_block_out_, d_b_tmp8192_, S::kHiddenSize,
                                             S::kHcCount, stream_, err, batch))
                return false;
            float* ple_norm_buf = verify_mode ? d_verify_ple_norm_ : d_b_xn_;
            if (!kernels::rmsnorm_per_stream(d_b_tmp8192_, w_->ple_norm_conv, ple_norm_buf, S::kHiddenSize, S::kHcCount, eps,
                                             stream_, err, batch))
                return false;
            if (!kernels::ple_dilated_conv_residual_window(d_ple_hist_, ple_norm_buf, w_->ple_conv1d, d_b_tmp8192_, d_b_R_,
                                                           S::kHcStreamDim, batch, stream_, err,
                                                           nullptr, 0, 0, /*write_hist=*/!verify_mode, branch_split))
                return false;
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        prof_start();
        if (!run_hyper_conn_read_batch(lw.attn_hc, batch, /*has_inject=*/true, err, attn_xn_ready)) return false;
        attn_xn_ready = false;
        prof_end(stats_.prof_hc_ms);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (drafter_ && l > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }

        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            float* gdn_conv_in = verify_mode
                ? (d_verify_gdn_conv_in_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnQkvDim)
                : d_b_tmp8192_;
            if (!q6_proj(lw.gdn_qkv, d_b_mixed_, gdn_conv_in)) return false;
            if (!q6_proj(lw.gdn_z, d_b_mixed_, d_b_tmp4096_)) return false;
            for (uint32_t off = 0u; off < batch; off += 8u) {
                const uint32_t b = std::min<uint32_t>(8u, batch - off);
                if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b,
                                               d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                               d_b_small_a_ + static_cast<size_t>(off) * S::kGdnValHeads,
                                               d_b_small_b_ + static_cast<size_t>(off) * S::kGdnValHeads,
                                               b, S::kGdnValHeads, S::kHiddenSize, stream_, err)) {
                    return false;
                }
            }

            // Stage 4 R4: Immutable GDN conv history during verify_mode (pre-conv QKV saved in d_verify_gdn_conv_in_,
            // exact commit runs once after accept — eliminates 21 MiB small-state snapshot ring!)
            float* qkv_base = verify_mode
                ? (d_verify_gdn_qkv_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnQkvDim)
                : d_b_xn_;      // [batch, 8192] free during GDN attention!
            float* gate_base = verify_mode
                ? (d_verify_gdn_gate_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_a_; // overwritten in-place after alpha read
            float* beta_base = verify_mode
                ? (d_verify_gdn_beta_ + static_cast<size_t>(gdn_idx) * kMaxVerifyWindow * S::kGdnValHeads)
                : d_b_small_b_; // overwritten in-place after beta_in read

            if (!kernels::gdn_conv_silu_window(d_gdn_conv_hist_[gdn_idx], gdn_conv_in, lw.gdn_conv1d, qkv_base,
                                               batch, S::kGdnQkvDim,
                                               nullptr, 0, 0,
                                               stream_, err, /*write_hist=*/!verify_mode, branch_split)) {
                return false;
            }
            if (!kernels::gdn_preprocess_window(qkv_base, d_b_small_a_, d_b_small_b_,
                                                lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
                                                batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                                eps, stream_, err)) {
                return false;
            }
            // ReplaySSM immutable FP32 verify: read d_gdn_state_[g] without writing back during verify_mode
            // (zero GDDR7 write traffic + eliminates 60 MiB snapshot; exact commit happens once after accept!).
            // Stage 3B: 4-CTA/head (128 CTAs) eliminates 26-SM wave tail using free d_b_hc_gate_ as raw output scratch.
            if (!kernels::gdn_recurrent_window(d_gdn_state_[gdn_idx], qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                               batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                               S::kGdnKeyHeads, S::kGdnValHeads, stream_, err,
                                               d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                               d_b_hc_gate_, branch_split)) {
                return false;
            }
            if (!q6_proj(lw.gdn_out, d_b_tmp4096_, d_b_block_out_)) return false;
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (batched prep + batched indexer append + batched dense GQA window when <= budget!)
            prof_start();
            if (!q6_proj(lw.qsa_q, d_b_mixed_, d_b_tmp8192_)) return false;
            if (!q6_proj(lw.qsa_k, d_b_mixed_, d_b_tmp512_c_)) return false;
            if (!q6_proj(lw.qsa_v, d_b_mixed_, d_b_tmp512_b_)) return false;
            if (!q6_proj(lw.idx_qk, d_b_mixed_, d_b_tmp512_)) return false;

            // Reuse d_b_hc_gate_ (32 x 8192 free during QSA!) to store batched q_out [batch, 4096]
            const auto kv = kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8_window(d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                                                      lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                                                      nullptr, nullptr, nullptr, nullptr,
                                                      base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                      S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                      stream_, err, kv, branch_split, rope_delta_, d_mrope_pos3d_all)) {
                return false;
            }
            float* save_idx_k = (verify_mode && branch_split > 0u && d_verify_qsa_idx_k_ != nullptr)
                ? (d_verify_qsa_idx_k_ + static_cast<size_t>(qsa_idx) * kMaxVerifyWindow * S::kIdxHeadDim)
                : nullptr;
            if (!kernels::qsa_indexer_append_k_window(d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                      lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr,
                                                      base_pos, batch, S::kIdxHeadDim, S::kQsaRopeDim,
                                                      eps, w_->config.rope_theta,
                                                      verify_mode ? d_verify_idx_tail_snaps_[0] : nullptr,
                                                      idx_tail_snap_stride_bytes_, idx_tail_off_[qsa_idx],
                                                      stream_, err, kv, branch_split, save_idx_k,
                                                      rope_delta_, d_mrope_pos3d_all)) {
                return false;
            }

            const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);
            if (base_pos + static_cast<int32_t>(batch) <= budget) {
                // Fast batched causal GQA across all `batch` tokens (Stage 3B: Split-KV=2 via free d_b_xn_ for B<=8!).
                if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                             d_b_tmp8192_, d_b_tmp4096_,
                                                             base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, stream_, err, nullptr, 0, kv,
                                                             (batch <= 8u) ? d_b_xn_ : nullptr, branch_split)) {
                    return false;
                }
            } else if (batch <= kMaxVerifyWindow) {
                // Fast batched sparse QSA (> 2048 context): 2 launches per 8 tokens (Stage 6A supports V up to 16!)
                const uint32_t scores_stride = (static_cast<uint32_t>(base_pos) + batch) / S::kIdxCompressRatio + 16u;
                if (!kernels::qsa_indexer_select_window(d_b_tmp512_, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                        d_idx_scores_, scores_stride, d_idx_cells_,
                                                        base_pos, batch, budget,
                                                        S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                        eps, w_->config.rope_theta, stream_, err, kv, branch_split,
                                                        rope_delta_, d_mrope_pos3d_all)) {
                    return false;
                }
                if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                             d_b_tmp8192_, d_b_tmp4096_,
                                                             base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, stream_, err,
                                                             d_idx_cells_, budget, kv,
                                                             (batch <= 8u) ? d_b_xn_ : nullptr, branch_split)) {
                    return false;
                }
            } else {
                // Sparse indexer path (> 2048 context): exact per-token top-K block selection + GQA
                for (uint32_t t = 0; t < batch; ++t) {
                    const int32_t cur_pos = base_pos + static_cast<int32_t>(t);
                    const int32_t seq_len = cur_pos + 1;
                    const float* qfull_t = d_b_tmp8192_ + t * S::kQsaQProjOut;
                    const float* q_t = d_b_hc_gate_ + t * S::kQsaQDim;
                    const float* idx_t = d_b_tmp512_ + t * S::kIdxProjOut;
                    const int32_t* sel_ptr = nullptr;
                    int32_t n_cells = seq_len;
                    if (seq_len > budget) {
                        if (!kernels::qsa_indexer_select(idx_t, lw.idx_q_ln, nullptr,
                                                         d_idx_scores_, d_idx_cells_, cur_pos, budget,
                                                         S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                         eps, w_->config.rope_theta, stream_, err, kv,
                                                         rope_delta_, d_mrope_pos3d_all))
                            return false;
                        const int32_t tail_len = seq_len & 3;
                        const int32_t need_blocks = (budget - tail_len) >> 2;
                        n_cells = (need_blocks << 2) + tail_len;
                        sel_ptr = d_idx_cells_;
                    }
                    if (!kernels::qsa_gqa_decode_i8_gated(q_t, nullptr, nullptr, nullptr, nullptr,
                                                          qfull_t, sel_ptr, d_b_tmp4096_ + t * S::kQsaQDim, n_cells,
                                                          S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, stream_, err, kv))
                        return false;
                }
            }
            if (!q6_proj(lw.qsa_o, d_b_tmp4096_, d_b_block_out_)) return false;
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Fused Attention HC Write + MLP HC RMSNorm + Fused MLP HC Read!
        prof_start();
        if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                               d_b_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
            return false;
        if (!run_hyper_conn_read_batch(lw.mlp_hc, batch, /*has_inject=*/true, err, /*xn_ready=*/true)) return false;
        prof_end(stats_.prof_hc_ms);

        // Overlap PLE NVMe io_uring fetch with Layer 0's GPU attention + hyper-connection work!
        if (l == 0) {
            if (!ensure_ple_batch_ready()) return false;
        }

        // Batched MoE (grouped GPU hits + grouped CPU misses)
        prof_start();
        if (!resolve_and_run_moe_batch(l, batch, err, verify_mode)) return false;
        prof_end(stats_.prof_moe_gpu_ms);

        // Stage 4 C5: After Layer 39 MoE completes on stream_, kick off the idle-DDR5 round promotion burst
        // on copy_stream_ so all 10 expert H2D copies overlap with lm_head + DFlash2::draft() (ZERO CPU DDR5 contention!)
        if (l + 1u == S::kNumLayers && verify_mode) {
            if (!flush_round_promotions(err)) return false;
        }

        // Fused MLP HC Write + next layer's Attn HC (or final_hc_mixer) RMSNorm!
        prof_start();
        if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                                   w_->layers[l + 1u].attn_hc.hc_norm, d_b_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
            attn_xn_ready = true;
        } else if (l + 1u == S::kNumLayers && verify_mode) {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                                   w_->final_hc_mixer.hc_norm, d_b_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, stream_, err, batch))
                return false;
            attn_xn_ready = true;
        } else {
            if (!kernels::gr_post_residual(d_b_R_, d_b_block_out_, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, stream_, err, batch))
                return false;
            attn_xn_ready = false;
        }
        prof_end(stats_.prof_hc_ms);

        // Fallback tap if target_layer_ids includes the final layer
        if (drafter_ && l + 1u == S::kNumLayers) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                if (!drafter_->record_tap(d_b_R_, batch, static_cast<uint32_t>(slot), stream_, err)) return false;
            }
        }
    }

    if (verify_mode) {
        // Compute exact Q6_32 lm_head for ALL `batch` verify rows in ONE weight read!
        // Stage 3C: Persistent 104-CTA fused argmax / top-K eliminates the 7.95 MB FP32 logits write+read when !has_rep_pen!
        (void) greedy_verify;
        prof_start();
        if (!run_hyper_conn_read_batch(w_->final_hc_mixer, batch, /*has_inject=*/false, err, attn_xn_ready)) return false;
        if (verify_argmax_out_dev != nullptr && batch <= kMaxVerifyWindow) {
            for (uint32_t off = 0u; off < batch; off += 8u) {
                const uint32_t b = std::min<uint32_t>(8u, batch - off);
                if (!ops::gemv_q6_lmhead_argmax_batch(w_->lm_head,
                                                      d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      b, d_b_tmp8192_, verify_argmax_out_dev + off, stream_, err)) {
                    return false;
                }
            }
        } else if (verify_topk_ids_dev != nullptr && verify_topk_vals_dev != nullptr &&
                   verify_topk_k > 0u && verify_topk_k <= 64u && batch <= kMaxLogitsRows) {
            if (!ops::gemv_q6_lmhead_topk_batch(w_->lm_head, d_b_mixed_, batch, verify_topk_k, d_b_tmp8192_,
                                                verify_topk_ids_dev, verify_topk_vals_dev, stream_, err)) {
                return false;
            }
        } else {
            if (!ops::gemv_q6_batch(w_->lm_head, d_b_mixed_, d_logits_, batch, stream_, err)) return false;
        }
        prof_end(stats_.prof_lm_head_ms);
    } else {
        if (drafter_) {
            if (!drafter_->commit(batch, base_pos, stream_, err)) return false;
        }
        if (compute_last_logits) {
            const float* last_R = d_b_R_ + (batch - 1u) * S::kHcStreamDim;
            const auto& hc = w_->final_hc_mixer;
            if (!kernels::rmsnorm_per_stream(last_R, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return false;
            if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err)) return false;
            if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return false;
            if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return false;
            if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return false;
            if (!ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return false;
        }
    }

    pos_ += static_cast<int32_t>(batch);
    const size_t old_hist = history_tokens_.size();
    for (uint32_t t = 0; t < batch; ++t) history_tokens_.push_back(token_ids[t]);
    if (!verify_mode) ngram_index_range(old_hist, history_tokens_.size());
    stats_.tokens_processed += batch;
    return true;
}

bool Qwen4Engine::rollback_verify_state(uint32_t accepted,
                                        int32_t base_pos,
                                        int32_t base_prev1,
                                        int32_t base_prev2,
                                        size_t base_hist_size,
                                        const int32_t* verify_ids,
                                        std::string& err) {
    // 1. Pre-verify 30-layer GDN states, GDN conv histories, and PLE history are immutable & committed directly!
    // 2. Restore ONLY the 15 KB QSA idx_tail from post-(accepted-1) snapshot (~0.001 ms!)
    if (!cuda_copy_d2d_async(d_idx_tail_base_, d_verify_idx_tail_snaps_[accepted - 1u], idx_tail_total_bytes_, stream_, err))
        return false;

    // 3. Rewind host position, history & n-gram predecessors
    pos_ = base_pos + static_cast<int32_t>(accepted);
    history_tokens_.resize(base_hist_size + accepted);
    prev_tok1_ = base_prev1;
    prev_tok2_ = base_prev2;
    for (uint32_t t = 0; t < accepted; ++t) {
        prev_tok2_ = prev_tok1_;
        prev_tok1_ = verify_ids[t];
    }
    return true;
}

bool Qwen4Engine::speculative_step(int32_t anchor_tok,
                                   uint32_t max_new_tokens,
                                   const SamplingParams& params,
                                   const std::vector<int32_t>& recent_tokens,
                                   std::vector<int32_t>& out_tokens,
                                   std::string& err,
                                   server::JsonGrammarRunner* grammar,
                                   server::ToolChoiceRunner* tool_choice) {
    using S = Qwen4A3BShape;
    using Clock = std::chrono::steady_clock;
    out_tokens.clear();
    if (max_new_tokens == 0) return true;

    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr &&
                            tool_choice->is_active() && tool_choice->is_constraining());
    const bool constrained_active = grammar_active || tc_active;
    int32_t wait_think_end = -1;
    if (grammar != nullptr && !grammar->is_active()) {
        wait_think_end = grammar->activate_after_tok();
    } else if (tool_choice != nullptr && !tool_choice->is_active() && tool_choice->is_constraining()) {
        wait_think_end = tool_choice->activate_after_tok();
    }

    // If structured JSON schema just finished on `anchor_tok`, terminate immediately with EOS (0 ms!).
    if (grammar_active && grammar->is_complete()) {
        out_tokens.push_back(S::kEosTokenId);
        return true;
    }

    // Fallback to single-token decode if no drafter, only 1 token left, or near context limit
    if (!has_drafter() || max_new_tokens <= 1u || pos_ + 2 > static_cast<int32_t>(max_ctx_)) {
        if (!forward_token(anchor_tok, /*compute_logits=*/true, err)) return false;
        int32_t next_tok = -1;
        if (!sample_next(params, recent_tokens, next_tok, err, grammar, tool_choice)) return false;
        out_tokens.push_back(next_tok);
        return true;
    }

    const uint32_t B = std::min<uint32_t>(drafter_->block_size(), spec_window_);
    const uint32_t rem_ctx = static_cast<uint32_t>(max_ctx_ - static_cast<uint32_t>(pos_));
    const uint32_t max_V = std::min<uint32_t>({B, max_new_tokens, rem_ctx});

    // 1. Grammar/ToolChoice Forced Speculation (0.00 ms draft!) OR Stage 6A O(1) Online Suffix Automaton (SAM)
    int32_t draft_ids[kMaxVerifyWindow]{};
    float draft_probs[kMaxVerifyWindow]{};
    int32_t sam_alt_ids[kMaxVerifyWindow]{};
    uint32_t sam_alt_len = 0u;
    uint32_t V = max_V;
    bool ngram_hit = false;
    uint32_t grammar_forced_tail_start = kMaxVerifyWindow;
    const bool has_rep_pen = (params.repetition_penalty != 1.0f);
    bool tree_spec_enabled = !constrained_active;
    if (!constrained_active) {
        if (const char* env_ts = std::getenv("EXTENSA_TREE_SPEC")) {
            tree_spec_enabled = (std::atoi(env_ts) != 0);
        }
    }
    if (grammar_active) {
        const uint32_t max_forced = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
        const auto forced = grammar->forced_draft_tokens(max_forced);
        bool forced_completes = false;
        if (!forced.empty()) {
            auto sim = grammar->state();
            for (int32_t fid : forced) (void) grammar->advance_state(sim, fid);
            forced_completes = sim.is_complete();
        }
        // Skip DFlash2 (0.00ms draft!) when >=2 tokens are schema-forced or forced span closes the JSON!
        // For a single forced delimiter (e.g. `"`), let DFlash2 draft the whole value following it too.
        if (forced.size() >= 2u || forced_completes) {
            for (size_t i = 0; i < forced.size(); ++i) draft_ids[i] = forced[i];
            V = static_cast<uint32_t>(forced.size()) + 1u;
            ngram_hit = true;
            grammar_forced_tail_start = 0u;
        }
    } else if (tc_active) {
        const uint32_t max_forced = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
        const auto forced = tool_choice->forced_draft_tokens(max_forced);
        if (!forced.empty()) {
            for (size_t i = 0; i < forced.size(); ++i) draft_ids[i] = forced[i];
            V = static_cast<uint32_t>(forced.size()) + 1u;
            ngram_hit = true;
            grammar_forced_tail_start = 0u;
        }
    }
    if (!ngram_hit && !constrained_active && params.temperature <= 0.0f && !has_rep_pen && max_V >= 4u && history_tokens_.size() >= 12u) {
        const size_t n = history_tokens_.size();
        int32_t match_pos = -1;
        uint32_t match_len = 0u;
        if (sam_query_longest_suffix(anchor_tok, match_pos, match_len) && match_pos >= 0) {
            const size_t i = static_cast<size_t>(match_pos);
            uint32_t sam_cap = 0u;
            uint32_t min_take = 0u;
            if (match_len >= 8u) {
                sam_cap = std::min<uint32_t>({kMaxVerifyWindow, max_new_tokens, rem_ctx});  // strong match -> up to V=16!
                min_take = 3u;
            } else if (match_len >= 6u) {
                sam_cap = std::min<uint32_t>({12u, kMaxVerifyWindow, max_new_tokens, rem_ctx});  // 6-7 gram -> up to V=12 (0.00ms draft!)
                min_take = 3u;
            } else if (!tree_spec_enabled && match_len >= 4u && n >= 256u) {
                sam_cap = std::min<uint32_t>({max_V, max_new_tokens, rem_ctx});             // legacy solo 4-5 gram when tree off
                min_take = 4u;
            }
            if (sam_cap >= min_take + 1u && i + min_take < n) {
                const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(sam_cap - 1u, n - 1u - i));
                uint32_t take = 0u;
                for (uint32_t k = 0u; k < avail; ++k) {
                    const int32_t cand = history_tokens_[i + 1u + k];
                    if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                    draft_ids[take++] = cand;
                }
                if (take >= min_take) {
                    V = take + 1u;
                    ngram_hit = true;
                }
            }
            // Hybrid SAM + DFlash2 Dual-Branch: for solid 4..5-gram matches, save SAM continuation as Branch B
            // (capped to 3 tokens, trading low-value Branch A tail slots so total V stays budget-matched!).
            if (!ngram_hit && tree_spec_enabled && match_len >= 4u && i + 2u < n) {
                const uint32_t avail = static_cast<uint32_t>(std::min<size_t>(3u, n - 1u - i));
                for (uint32_t k = 0u; k < avail; ++k) {
                    const int32_t cand = history_tokens_[i + 1u + k];
                    if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                    sam_alt_ids[sam_alt_len++] = cand;
                }
            }
        }
    }

    DraftPosDist draft_dists[kMaxDraftRows]{};
    bool has_stochastic_draft = false;
    bool gpu_stoch_used = false;
    int32_t pos0_alt_tok = -1;
    float pos0_alt_prob = 0.0f;

    // Pre-prepare sorted unique recent-token penalty counts ONCE for both draft q alignment and target p!
    std::vector<int32_t> base_pen_ids;
    std::vector<uint32_t> base_pen_counts;
    bool base_pen_on_gpu = false;
    constexpr size_t kMaxGpuPenUnique = 16384u;
    if (has_rep_pen && !recent_tokens.empty()) {
        std::vector<int32_t> sorted_rec;
        sorted_rec.reserve(recent_tokens.size());
        for (int32_t t : recent_tokens) {
            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) sorted_rec.push_back(t);
        }
        std::sort(sorted_rec.begin(), sorted_rec.end());
        base_pen_ids.reserve(sorted_rec.size() + kMaxDraftRows);
        base_pen_counts.reserve(sorted_rec.size() + kMaxDraftRows);
        for (size_t i = 0; i < sorted_rec.size();) {
            const int32_t tok = sorted_rec[i];
            uint32_t cnt = 1u;
            while (i + cnt < sorted_rec.size() && sorted_rec[i + cnt] == tok) ++cnt;
            base_pen_ids.push_back(tok);
            base_pen_counts.push_back(cnt);
            i += cnt;
        }
        if (d_pen_ids_ && d_pen_counts_ && base_pen_ids.size() <= kMaxGpuPenUnique && !base_pen_ids.empty()) {
            if (!cuda_copy_h2d_async(d_pen_ids_, base_pen_ids.data(), base_pen_ids.size() * sizeof(int32_t), stream_, err))
                return false;
            if (!cuda_copy_h2d_async(d_pen_counts_, base_pen_counts.data(), base_pen_counts.size() * sizeof(uint32_t), stream_, err))
                return false;
            base_pen_on_gpu = true;
        }
    }

    if (!ngram_hit) {
        // Parallel DFlash2 draft (produces B-1 = 7 draft proposals + calibrated token probabilities + pos-0 runner-up).
        // When temperature > 0, uses exact GPU stochastic draft sampling q(·; T, top_p, top_k, rep_penalty)
        // for lossless Leviathan-Chen / Block Verification rejection sampling!
        bool use_stoch = (params.temperature > 0.0f);
        if (const char* env_s = std::getenv("EXTENSA_STOCH_DRAFT")) {
            use_stoch = (std::atoi(env_s) != 0) && (params.temperature > 0.0f);
        }
        float fixed_mult = 0.0f;
        if (const char* env_m = std::getenv("EXTENSA_DRAFT_T_MULT")) {
            fixed_mult = static_cast<float>(std::atof(env_m));
        }
        const uint32_t target_top_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                          ? static_cast<uint32_t>(params.top_k)
                                          : 64u;
        const float draft_t = use_stoch ? params.temperature : 0.0f;
        const auto t_d0 = Clock::now();
        if (!drafter_->draft(anchor_tok, pos_, *w_, d_logits_, stream_, draft_ids, err, draft_probs,
                             use_stoch ? draft_dists : nullptr,
                             draft_t,
                             use_stoch ? params.top_p : 1.0f,
                             params.seed,
                             target_top_k,
                             has_rep_pen ? params.repetition_penalty : 1.0f,
                             base_pen_on_gpu ? d_pen_ids_ : nullptr,
                             base_pen_on_gpu ? d_pen_counts_ : nullptr,
                             base_pen_on_gpu ? static_cast<uint32_t>(base_pen_ids.size()) : 0u,
                             stoch_beta_low_,
                             stoch_beta_high_,
                             fixed_mult,
                             &gpu_stoch_used,
                             &pos0_alt_tok,
                             &pos0_alt_prob)) {
            return false;
        }
        has_stochastic_draft = use_stoch;
        stats_.prof_dflash_draft_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();

        // Adaptive Verify Window W in [3..max_V] + online acceptance-EMA prose clamp & greedy SAM tail extension:
        // Cutoffs are env-tunable for bandwidth-bound boxes (EXTENSA_SPEC_CUM_CUT / EXTENSA_SPEC_PR_CUT);
        // defaults stay at the measured optimum for this engine (0.015 / 0.14 — smaller windows measured worse).
        static const float kCumCut = [] {
            if (const char* e = std::getenv("EXTENSA_SPEC_CUM_CUT")) return std::strtof(e, nullptr);
            return 0.015f;
        }();
        static const float kPrCut = [] {
            if (const char* e = std::getenv("EXTENSA_SPEC_PR_CUT")) return std::strtof(e, nullptr);
            return 0.14f;
        }();
        float draft_cum = 1.0f;
        if (max_V > 3u) {
            uint32_t adapt_V = 1u;
            const uint32_t min_V = (draft_probs[0] >= 0.35f) ? 4u : 3u;
            for (uint32_t p = 0; p + 1u < max_V; ++p) {
                const float pr = draft_probs[p];
                draft_cum *= pr;
                ++adapt_V;
                if (adapt_V >= min_V && (draft_cum < kCumCut || pr < kPrCut)) break;
            }
            V = adapt_V;
        }
        if (!constrained_active && max_V > 4u) {
            // Only clamp verify window when acceptance genuinely collapses (< 28%) so weight-bandwidth-bound
            // V=6..8 windows keep full tokens/round on normal prose (~50%) and code (~43-62%)!
            if (accept_rate_ema_ < 0.28f) {
                const bool high_conf = (V >= 4u && draft_probs[0] >= 0.80f && draft_probs[1] >= 0.70f && draft_probs[2] >= 0.65f);
                if (!high_conf && V > 4u) V = 4u;
            }
        }
        // High-acceptance greedy DFlash2 + SAM tail extension (0.00ms extra draft cost, up to V=14!)
        if (!constrained_active && params.temperature <= 0.0f && !has_rep_pen &&
            V == max_V && max_V >= 4u && draft_cum >= 0.35f && history_tokens_.size() >= 16u && sam_nodes_.size() > 1u) {
            int32_t st = sam_last_;
            int32_t cur_len = sam_nodes_[static_cast<size_t>(st)].len;
            auto step_sam = [&](int32_t tk) {
                if (sam_find_edge(st, tk) < 0) {
                    while (st >= 0 && sam_find_edge(st, tk) < 0) {
                        st = sam_nodes_[static_cast<size_t>(st)].link;
                    }
                    if (st < 0) {
                        st = 0;
                        cur_len = 0;
                        return;
                    }
                    cur_len = sam_nodes_[static_cast<size_t>(st)].len;
                }
                st = sam_find_edge(st, tk);
                ++cur_len;
            };
            step_sam(anchor_tok);
            for (uint32_t k = 0u; k + 1u < V; ++k) step_sam(draft_ids[k]);
            if (st > 0) {
                const auto& ns = sam_nodes_[static_cast<size_t>(st)];
                const uint32_t ext_max = std::min<uint32_t>({14u, kMaxVerifyWindow, max_new_tokens, rem_ctx});
                if (cur_len >= 6 && ns.last_pos >= 0 && V < ext_max) {
                    const size_t base_i = static_cast<size_t>(ns.last_pos);
                    const size_t n_hist = history_tokens_.size();
                    for (uint32_t k = 0u; V < ext_max && base_i + 1u + k < n_hist; ++k) {
                        const int32_t cand = history_tokens_[base_i + 1u + k];
                        if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                        draft_ids[V - 1u] = cand;
                        ++V;
                    }
                }
            }
        }
        // When JSON grammar is active on free-value spans, pre-prune invalid DFlash2 drafts AND fuse
        // any deterministic schema-forced suffix (e.g. `,"next_key":`) onto the tail of the SAME window!
        if (grammar_active) {
            const uint32_t cap_drafts = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
            if (V > cap_drafts + 1u) V = cap_drafts + 1u;
            auto sim_st = grammar->state();
            uint32_t valid_n = 0u;
            while (valid_n + 1u < V) {
                if (!grammar->advance_state(sim_st, draft_ids[valid_n])) break;
                ++valid_n;
                if (sim_st.is_complete()) break;
            }
            if (!sim_st.is_complete() && valid_n < cap_drafts) {
                const auto tail_forced = grammar->forced_draft_tokens_from(sim_st, cap_drafts - valid_n);
                if (!tail_forced.empty()) {
                    grammar_forced_tail_start = valid_n;
                    for (int32_t fid : tail_forced) {
                        draft_ids[valid_n++] = fid;
                    }
                }
            }
            V = valid_n + 1u;
        } else if (tc_active) {
            const uint32_t cap_drafts = std::min<uint32_t>({kMaxLogitsRows - 1u, max_new_tokens - 1u, rem_ctx - 1u});
            if (V > cap_drafts + 1u) V = cap_drafts + 1u;
            auto sim_st = tool_choice->state();
            uint32_t valid_n = 0u;
            while (valid_n + 1u < V) {
                if (!tool_choice->advance_state(sim_st, draft_ids[valid_n])) break;
                ++valid_n;
                if (!sim_st.is_constraining()) {
                    valid_n = V - 1u;
                    break;
                }
            }
            if (sim_st.is_constraining() && valid_n < cap_drafts) {
                const auto tail_forced = tool_choice->forced_draft_tokens_from(sim_st, cap_drafts - valid_n);
                if (!tail_forced.empty()) {
                    grammar_forced_tail_start = valid_n;
                    for (int32_t fid : tail_forced) {
                        draft_ids[valid_n++] = fid;
                    }
                }
            }
            V = valid_n + 1u;
        }
    }

    // 2. Budget-Matched 2-Branch Speculative Tree [anchor, Branch A (V_A-1), optional Branch B (V_B)]:
    //    Trades low-probability (<3%) Branch A tail slots for high-probability (20-40%) pos-0 Branch B slots
    //    so total V stays <= max_V (zero MoE miss explosion!) while strictly lifting expected AL!
    const bool is_greedy = (params.temperature <= 0.0f && !has_rep_pen);
    const uint32_t eff_k_cfg = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? static_cast<uint32_t>(params.top_k)
                                   : 64u;
    uint32_t V_A = V;
    int32_t branch_b_ids[kMaxVerifyWindow]{};
    uint32_t V_B = 0u;
    if (tree_spec_enabled && !ngram_hit && !has_rep_pen && max_new_tokens >= 2u && V <= max_V) {
        const uint32_t max_total_V = std::min<uint32_t>({kMaxLogitsRows, rem_ctx, max_V});
        if (is_greedy && sam_alt_len >= 2u && sam_alt_ids[0] != draft_ids[0] && max_total_V >= 5u) {
            // Hybrid SAM + DFlash2: trim Branch A tail by 1..2 if needed so V_A + V_B <= max_total_V!
            const uint32_t cap_b = std::min<uint32_t>({sam_alt_len, 3u, max_new_tokens - 1u});
            if (V_A + cap_b > max_total_V && V_A > 3u) {
                V_A = std::max<uint32_t>(3u, max_total_V - cap_b);
            }
            if (V_A + cap_b <= max_total_V) {
                for (uint32_t k = 0u; k < cap_b; ++k) branch_b_ids[k] = sam_alt_ids[k];
                V_B = cap_b;
            }
        } else if (pos0_alt_tok >= 0 && pos0_alt_tok != draft_ids[0] &&
                   pos0_alt_tok != S::kEosTokenId && pos0_alt_tok != S::kEotTokenId &&
                   max_total_V >= 4u) {
            if (is_greedy && draft_probs[0] < 0.58f && pos0_alt_prob >= 0.16f) {
                // Trade 1 low-value Branch A tail slot (if V_A >= 4) for a high-value pos-0 runner-up!
                if (V_A >= 4u) --V_A;
                branch_b_ids[0] = pos0_alt_tok;
                V_B = 1u;
                int32_t mpos = -1;
                uint32_t mlen = 0u;
                if (V_A + 2u <= max_total_V && max_new_tokens >= 3u &&
                    sam_query_suffix_after(anchor_tok, pos0_alt_tok, mpos, mlen) && mpos >= 0 && mlen >= 4u) {
                    const size_t i = static_cast<size_t>(mpos);
                    const size_t n = history_tokens_.size();
                    const uint32_t cap_ext = std::min<uint32_t>({2u, max_total_V - V_A - 1u, max_new_tokens - 2u});
                    for (uint32_t k = 0u; k < cap_ext && i + 1u + k < n; ++k) {
                        const int32_t cand = history_tokens_[i + 1u + k];
                        if (cand == S::kEosTokenId || cand == S::kEotTokenId) break;
                        branch_b_ids[V_B++] = cand;
                    }
                }
            } else if (!is_greedy && has_stochastic_draft && gpu_stoch_used && eff_k_cfg <= 64u &&
                       draft_probs[0] < 0.72f && pos0_alt_prob >= 0.12f) {
                // Lossless T>0: preserve full Block Verification chain (only cap V_A <= 7 so V <= 8!)
                if (V_A >= max_total_V) V_A = max_total_V - 1u;
                branch_b_ids[0] = pos0_alt_tok;
                V_B = 1u;
            }
        }
    }
    // If thinking with a pending JSON schema grammar, never verify draft tokens PAST `</think>` in the same round!
    if (wait_think_end >= 0) {
        for (uint32_t k = 0u; k + 1u < V_A; ++k) {
            if (draft_ids[k] == wait_think_end) {
                V_A = k + 1u;
                break;
            }
        }
        for (uint32_t k = 0u; k < V_B; ++k) {
            if (branch_b_ids[k] == wait_think_end) {
                V_B = k;
                break;
            }
        }
    }
    const uint32_t branch_split = (V_B > 0u) ? V_A : 0u;
    const uint32_t n_draft_verify = V_A - 1u;
    V = V_A + V_B;

    int32_t verify_ids[kMaxVerifyWindow]{};
    verify_ids[0] = anchor_tok;
    for (uint32_t i = 0; i < n_draft_verify; ++i) {
        verify_ids[1u + i] = draft_ids[i];
    }
    for (uint32_t i = 0; i < V_B; ++i) {
        verify_ids[V_A + i] = branch_b_ids[i];
    }

    const int32_t base_pos = pos_;
    const int32_t base_prev1 = prev_tok1_;
    const int32_t base_prev2 = prev_tok2_;
    const size_t base_hist_size = history_tokens_.size();

    // 3. Exact V-token target verification pass (linear or 2-branch tree forked at anchor!)
    const bool use_fused_lmhead_argmax = !constrained_active && is_greedy && (V <= kMaxVerifyWindow);
    const bool use_fused_lmhead_topk = false;
    const auto t_v0 = Clock::now();
    if (!forward_chunk(verify_ids, V, /*compute_last_logits=*/true, err, /*verify_mode=*/true, is_greedy,
                       use_fused_lmhead_argmax ? d_verify_argmax_ids_ : nullptr,
                       nullptr, nullptr, 0u, branch_split)) {
        return false;
    }

    // SPEC-09 §3.2: Apply repetition penalty directly on GPU when unique recent tokens fit in scratch (<= 16,384)!
    bool gpu_rep_pen_applied = false;
    if (has_rep_pen) {
        std::vector<int32_t> pen_ids = base_pen_ids;
        std::vector<uint32_t> pen_counts = base_pen_counts;
        const size_t base_unique = pen_ids.size();
        for (uint32_t j = 0; j < n_draft_verify; ++j) {
            const int32_t d = draft_ids[j];
            if (d < 0 || static_cast<uint32_t>(d) >= S::kVocabSize) continue;
            if (std::binary_search(pen_ids.begin(), pen_ids.begin() + static_cast<std::ptrdiff_t>(base_unique), d))
                continue;
            bool dup = false;
            for (size_t k = base_unique; k < pen_ids.size(); ++k) {
                if (pen_ids[k] == d) { dup = true; break; }
            }
            if (!dup) {
                pen_ids.push_back(d);
                pen_counts.push_back(0u);
            }
        }
        if (pen_ids.size() <= kMaxGpuPenUnique) {
            if (!pen_ids.empty()) {
                auto* d_pen_ids = reinterpret_cast<int32_t*>(d_b_tmp512_);
                auto* d_pen_cnt = reinterpret_cast<uint32_t*>(d_b_tmp512_b_);
                auto* d_pen_draft = reinterpret_cast<int32_t*>(d_b_tmp512_c_);
                if (!cuda_copy_h2d_async(d_pen_ids, pen_ids.data(), pen_ids.size() * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_h2d_async(d_pen_cnt, pen_counts.data(), pen_counts.size() * sizeof(uint32_t), stream_, err))
                    return false;
                if (n_draft_verify > 0u) {
                    if (!cuda_copy_h2d_async(d_pen_draft, draft_ids, n_draft_verify * sizeof(int32_t), stream_, err))
                        return false;
                }
                if (!kernels::apply_repetition_penalty_batch(
                        d_logits_, V, S::kVocabSize, d_pen_ids, d_pen_cnt, static_cast<uint32_t>(pen_ids.size()),
                        n_draft_verify > 0u ? d_pen_draft : nullptr, n_draft_verify, params.repetition_penalty,
                        stream_, err)) {
                    return false;
                }
            }
            gpu_rep_pen_applied = true;
        }
    }

    uint32_t matched_drafts = 0;
    uint32_t win_branch = 0;  // 0 = Branch A, 1 = Branch B
    int32_t bonus_tok = -1;

    if (grammar_active) {
        // Grammar-Guided Verification: GPU top-64 fast path + rare single-row full-vocab fallback!
        constexpr uint32_t kGramTopK = 64u;
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * kGramTopK;
        if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                     stream_, err)) {
            return false;
        }
        std::vector<int32_t> tk_ids(static_cast<size_t>(V) * kGramTopK);
        std::vector<float> tk_vals(static_cast<size_t>(V) * kGramTopK);
        if (!cuda_copy_d2h_async(tk_ids.data(), d_tk_ids, tk_ids.size() * sizeof(int32_t), stream_, err)) return false;
        if (!cuda_copy_d2h_async(tk_vals.data(), d_tk_vals, tk_vals.size() * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;

        auto pick_grammar_row = [&](uint32_t r, const server::JsonSchemaGrammar::State& st, int32_t& out_tok) -> bool {
            if (st.is_complete()) {
                out_tok = S::kEosTokenId;
                return true;
            }
            const size_t base = static_cast<size_t>(r) * kGramTopK;
            std::vector<std::pair<float, int32_t>> allowed;
            allowed.reserve(kGramTopK);
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                const int32_t tid = tk_ids[base + i];
                if (grammar->is_token_allowed(st, tid)) {
                    allowed.emplace_back(tk_vals[base + i], tid);
                    if (params.temperature <= 0.0f) {
                        out_tok = tid;
                        return true;
                    }
                }
            }
            if (allowed.empty()) {
                h_logits_.resize(S::kVocabSize);
                if (!cuda_copy_d2h_async(h_logits_.data(), d_logits_ + static_cast<size_t>(r) * S::kVocabSize,
                                         S::kVocabSize * sizeof(float), stream_, err)) {
                    return false;
                }
                if (!cuda_stream_sync(stream_, err)) return false;
                out_tok = grammar->select_best_allowed_full_vocab_state(st, h_logits_.data(), S::kVocabSize);
                return true;
            }
            const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k_cfg);
            const float inv_t = 1.0f / params.temperature;
            const float ml = allowed[0].first;
            float probs[kGramTopK]{};
            float sum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                probs[i] = std::exp((allowed[i].first - ml) * inv_t);
                sum += probs[i];
            }
            const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(lim));
            for (uint32_t i = 0u; i < lim; ++i) probs[i] *= inv_s;
            uint32_t cut = lim;
            if (params.top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < lim; ++i) {
                    cum += probs[i];
                    if (cum >= params.top_p) { cut = i + 1u; break; }
                }
            }
            float nsum = 0.0f;
            for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
            float draw = ops::philox_u01(params.seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r)),
                                         ops::kPhiloxSample) * nsum;
            out_tok = allowed[cut - 1u].second;
            for (uint32_t i = 0u; i < cut; ++i) {
                draw -= probs[i];
                if (draw <= 0.0f) { out_tok = allowed[i].second; break; }
            }
            return true;
        };

        auto st = grammar->state();
        for (uint32_t r = 0u; r < n_draft_verify; ++r) {
            if (r >= grammar_forced_tail_start) {
                // 100% deterministic schema-forced token (head or fused tail): accept directly!
                if (!grammar->advance_state(st, draft_ids[r])) break;
                ++matched_drafts;
                ++stats_.grammar_forced_tokens;
                grammar->add_forced_tokens_emitted(1u);
                if (st.is_complete()) {
                    bonus_tok = S::kEosTokenId;
                    break;
                }
                continue;
            }
            int32_t t_tok = -1;
            if (!pick_grammar_row(r, st, t_tok)) return false;
            if (t_tok == draft_ids[r]) {
                ++matched_drafts;
                if (!grammar->advance_state(st, t_tok)) break;
                if (st.is_complete()) {
                    bonus_tok = S::kEosTokenId;
                    break;
                }
            } else {
                bonus_tok = t_tok;
                break;
            }
        }
        if (bonus_tok < 0) {
            if (!pick_grammar_row(matched_drafts, st, bonus_tok)) return false;
        }
    } else if (tc_active) {
        // Tool-Choice Forced / NameSpan Verification: GPU top-64 fast path + rare single-row full-vocab fallback!
        constexpr uint32_t kGramTopK = 64u;
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * kGramTopK;
        if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                     stream_, err)) {
            return false;
        }
        std::vector<int32_t> tk_ids(static_cast<size_t>(V) * kGramTopK);
        std::vector<float> tk_vals(static_cast<size_t>(V) * kGramTopK);
        if (!cuda_copy_d2h_async(tk_ids.data(), d_tk_ids, tk_ids.size() * sizeof(int32_t), stream_, err)) return false;
        if (!cuda_copy_d2h_async(tk_vals.data(), d_tk_vals, tk_vals.size() * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;

        auto pick_tc_row = [&](uint32_t r, const server::ToolChoiceRunner::State& st, int32_t& out_tok) -> bool {
            if (st.phase == server::ToolChoiceRunner::Phase::Prefix) {
                const auto f1 = tool_choice->forced_draft_tokens_from(st, 1u);
                if (!f1.empty()) {
                    out_tok = f1[0];
                    ++stats_.grammar_forced_tokens;
                    tool_choice->add_forced_tokens_emitted(1u);
                    return true;
                }
            }
            const size_t base = static_cast<size_t>(r) * kGramTopK;
            std::vector<std::pair<float, int32_t>> allowed;
            allowed.reserve(kGramTopK);
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                const int32_t tid = tk_ids[base + i];
                if (tool_choice->is_token_allowed(st, tid)) {
                    allowed.emplace_back(tk_vals[base + i], tid);
                    if (params.temperature <= 0.0f) {
                        out_tok = tid;
                        return true;
                    }
                }
            }
            if (allowed.empty()) {
                h_logits_.resize(S::kVocabSize);
                if (!cuda_copy_d2h_async(h_logits_.data(), d_logits_ + static_cast<size_t>(r) * S::kVocabSize,
                                         S::kVocabSize * sizeof(float), stream_, err)) {
                    return false;
                }
                if (!cuda_stream_sync(stream_, err)) return false;
                out_tok = tool_choice->select_best_allowed_full_vocab_state(st, h_logits_.data(), S::kVocabSize);
                if (out_tok < 0) out_tok = S::kEosTokenId;
                return true;
            }
            const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k_cfg);
            const float inv_t = 1.0f / params.temperature;
            const float ml = allowed[0].first;
            float probs[kGramTopK]{};
            float sum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                probs[i] = std::exp((allowed[i].first - ml) * inv_t);
                sum += probs[i];
            }
            const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(lim));
            for (uint32_t i = 0u; i < lim; ++i) probs[i] *= inv_s;
            uint32_t cut = lim;
            if (params.top_p < 1.0f) {
                float cum = 0.0f;
                for (uint32_t i = 0u; i < lim; ++i) {
                    cum += probs[i];
                    if (cum >= params.top_p) { cut = i + 1u; break; }
                }
            }
            float nsum = 0.0f;
            for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
            float draw = ops::philox_u01(params.seed, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r)),
                                         ops::kPhiloxSample) * nsum;
            out_tok = allowed[cut - 1u].second;
            for (uint32_t i = 0u; i < cut; ++i) {
                draw -= probs[i];
                if (draw <= 0.0f) { out_tok = allowed[i].second; break; }
            }
            return true;
        };

        auto st = tool_choice->state();
        for (uint32_t r = 0u; r < n_draft_verify; ++r) {
            if (r >= grammar_forced_tail_start) {
                if (!tool_choice->advance_state(st, draft_ids[r])) break;
                ++matched_drafts;
                ++stats_.grammar_forced_tokens;
                tool_choice->add_forced_tokens_emitted(1u);
                continue;
            }
            int32_t t_tok = -1;
            if (!pick_tc_row(r, st, t_tok)) return false;
            if (t_tok == draft_ids[r]) {
                ++matched_drafts;
                if (!tool_choice->advance_state(st, t_tok)) break;
            } else {
                bonus_tok = t_tok;
                break;
            }
        }
        if (bonus_tok < 0) {
            if (!pick_tc_row(matched_drafts, st, bonus_tok)) return false;
        }
    } else if (params.temperature <= 0.0f && (!has_rep_pen || gpu_rep_pen_applied)) {
        if (!use_fused_lmhead_argmax) {
            if (!kernels::argmax_batch_f32(d_logits_, V, S::kVocabSize, d_b_tmp8192_, d_verify_argmax_ids_, stream_, err)) {
                return false;
            }
        }
        if (!cuda_copy_d2h_async(h_verify_argmax_ids_, d_verify_argmax_ids_, V * sizeof(int32_t), stream_, err))
            return false;
        if (!cuda_stream_sync(stream_, err)) return false;

        if (h_verify_argmax_ids_[0] == draft_ids[0]) {
            for (uint32_t r = 0; r < n_draft_verify; ++r) {
                if (h_verify_argmax_ids_[r] == draft_ids[r]) {
                    ++matched_drafts;
                } else {
                    bonus_tok = h_verify_argmax_ids_[r];
                    break;
                }
            }
            if (bonus_tok < 0) bonus_tok = h_verify_argmax_ids_[n_draft_verify];
        } else if (V_B > 0u && h_verify_argmax_ids_[0] == branch_b_ids[0]) {
            win_branch = 1u;
            matched_drafts = 1u;
            for (uint32_t r = 1u; r < V_B; ++r) {
                if (h_verify_argmax_ids_[V_A + r - 1u] == branch_b_ids[r]) {
                    ++matched_drafts;
                } else {
                    bonus_tok = h_verify_argmax_ids_[V_A + r - 1u];
                    break;
                }
            }
            if (bonus_tok < 0) bonus_tok = h_verify_argmax_ids_[V_A + V_B - 1u];
        } else {
            bonus_tok = h_verify_argmax_ids_[0];
        }
    } else {
        const uint32_t eff_k = eff_k_cfg;
        const bool use_gpu_topk = (params.temperature > 0.0f && (!has_rep_pen || gpu_rep_pen_applied) && eff_k <= 64u);
        const bool use_gpu_accept = use_gpu_topk && d_verify_res_ && d_verify_draft_ids_ &&
                                    (!has_stochastic_draft || gpu_stoch_used);

        if (use_gpu_accept) {
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * eff_k;
            if (!use_fused_lmhead_topk) {
                if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, eff_k, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                             stream_, err)) {
                    return false;
                }
            }
            if (n_draft_verify > 0u) {
                std::memcpy(h_verify_draft_ids_, draft_ids, n_draft_verify * sizeof(int32_t));
                if (!cuda_copy_h2d_async(d_verify_draft_ids_, h_verify_draft_ids_,
                                         n_draft_verify * sizeof(int32_t), stream_, err)) {
                    return false;
                }
            }
            bool use_block_verify = true;
            if (const char* env_bv = std::getenv("EXTENSA_BLOCK_VERIFY")) {
                use_block_verify = (std::atoi(env_bv) != 0);
            }
            // Verify Branch A [0..V_A-1] with exact lossless Block Verification!
            if (!kernels::verify_accept_stochastic_batch(
                    d_tk_ids, d_tk_vals, V_A, eff_k, d_verify_draft_ids_,
                    (has_stochastic_draft && gpu_stoch_used) ? drafter_->draft_dists_dev() : nullptr,
                    has_stochastic_draft, use_block_verify,
                    params.temperature, params.top_p, params.seed, base_pos,
                    S::kEosTokenId, S::kEotTokenId, d_verify_res_, stream_, err)) {
                return false;
            }
            if (!cuda_copy_d2h_async(h_verify_res_, d_verify_res_, sizeof(kernels::VerifyAcceptResult), stream_, err)) {
                return false;
            }
            if (!cuda_stream_sync(stream_, err)) return false;

            matched_drafts = h_verify_res_->matched_drafts;
            bonus_tok = h_verify_res_->bonus_tok;

            // 100% Lossless Sampled Branch B Bonus: if pos-0 draft was rejected AND the exact residual sample
            // landed on our pre-verified runner-up `branch_b_ids[0]`, sample the NEXT exact token from row V_A!
            if (V_B > 0u && matched_drafts == 0u && bonus_tok == branch_b_ids[0] &&
                bonus_tok != S::kEosTokenId && bonus_tok != S::kEotTokenId && max_new_tokens >= 2u) {
                int32_t b_ids[64]{};
                float b_vals[64]{};
                if (!cuda_copy_d2h_async(b_ids, d_tk_ids + static_cast<size_t>(V_A) * eff_k,
                                         eff_k * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_d2h_async(b_vals, d_tk_vals + static_cast<size_t>(V_A) * eff_k,
                                         eff_k * sizeof(float), stream_, err))
                    return false;
                if (!cuda_stream_sync(stream_, err)) return false;

                const float inv_t = 1.0f / params.temperature;
                const float ml = b_vals[0];
                float probs[64]{};
                float sum = 0.0f;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    probs[i] = std::exp((b_vals[i] - ml) * inv_t);
                    sum += probs[i];
                }
                const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
                for (uint32_t i = 0u; i < eff_k; ++i) probs[i] *= inv_s;
                uint32_t cut = eff_k;
                if (params.top_p < 1.0f) {
                    float cum = 0.0f;
                    for (uint32_t i = 0u; i < eff_k; ++i) {
                        cum += probs[i];
                        if (cum >= params.top_p) { cut = i + 1u; break; }
                    }
                    float nsum = 0.0f;
                    for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
                    if (nsum > 0.0f) {
                        const float inv_n = 1.0f / nsum;
                        for (uint32_t i = 0u; i < cut; ++i) probs[i] *= inv_n;
                    }
                }
                float draw = ops::philox_u01(params.seed, static_cast<uint32_t>(base_pos + 2), ops::kPhiloxBonus);
                int32_t next_b = b_ids[cut - 1u];
                for (uint32_t i = 0u; i < cut; ++i) {
                    draw -= probs[i];
                    if (draw <= 0.0f) { next_b = b_ids[i]; break; }
                }
                win_branch = 1u;
                matched_drafts = 1u;
                bonus_tok = next_b;
            }

            bool enable_ema = false;
            if (const char* env_ema = std::getenv("EXTENSA_STOCH_EMA")) enable_ema = (std::atoi(env_ema) != 0);
            if (enable_ema && h_verify_res_->has_ov_grid && h_verify_res_->pos0_entropy >= 1.2f) {
                static constexpr float kBetaGrid[6] = {0.45f, 0.55f, 0.65f, 0.75f, 0.85f, 0.95f};
                auto& ema = stoch_beta_ema_[1];
                float best_v = -1.0f;
                uint32_t best_m = 3u;
                for (uint32_t m = 0u; m < 6u; ++m) {
                    const float ov = h_verify_res_->ov_grid[m];
                    ema[m] = (ema[m] <= 0.0f) ? ov : (0.92f * ema[m] + 0.08f * ov);
                    if (ema[m] > best_v) {
                        best_v = ema[m];
                        best_m = m;
                    }
                }
                stoch_beta_high_ = kBetaGrid[best_m];
            }
        } else {
            // Host fallback (CPU selector, top_k > 64, or >16K unique recent tokens)
            std::vector<int32_t> gpu_top_ids;
            std::vector<float> gpu_top_vals;
            std::vector<float> all_logits;
            if (use_gpu_topk) {
                auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
                auto* d_tk_vals = d_b_tmp4096_ + static_cast<size_t>(V) * eff_k;
                if (!use_fused_lmhead_topk) {
                    if (!kernels::topk_batch_f32(d_logits_, V, S::kVocabSize, eff_k, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                                 stream_, err)) {
                        return false;
                    }
                }
                gpu_top_ids.resize(static_cast<size_t>(V) * eff_k);
                gpu_top_vals.resize(static_cast<size_t>(V) * eff_k);
                if (!cuda_copy_d2h_async(gpu_top_ids.data(), d_tk_ids, gpu_top_ids.size() * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_d2h_async(gpu_top_vals.data(), d_tk_vals, gpu_top_vals.size() * sizeof(float), stream_, err))
                    return false;
                if (!cuda_stream_sync(stream_, err)) return false;
            } else {
                all_logits.resize(static_cast<size_t>(V) * S::kVocabSize);
                if (!cuda_copy_d2h_async(all_logits.data(), d_logits_, all_logits.size() * sizeof(float), stream_, err))
                    return false;
                if (!cuda_stream_sync(stream_, err)) return false;
            }

            std::vector<int32_t> cur_recent;
            if (has_rep_pen && !gpu_rep_pen_applied) cur_recent = recent_tokens;
            auto build_dist = [&](uint32_t r, std::vector<std::pair<float, int32_t>>& dist_out) {
                if (use_gpu_topk) {
                    dist_out.resize(eff_k);
                    const size_t base = static_cast<size_t>(r) * eff_k;
                    for (uint32_t i = 0; i < eff_k; ++i) {
                        dist_out[i] = {gpu_top_vals[base + i], gpu_top_ids[base + i]};
                    }
                } else {
                    float* lr = all_logits.data() + static_cast<size_t>(r) * S::kVocabSize;
                    if (has_rep_pen && !gpu_rep_pen_applied) {
                        const float rp = params.repetition_penalty;
                        for (int32_t t : cur_recent) {
                            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                                lr[t] = (lr[t] > 0.0f) ? (lr[t] / rp) : (lr[t] * rp);
                            }
                        }
                    }
                    if (params.temperature <= 0.0f) {
                        const int32_t best = static_cast<int32_t>(std::max_element(lr, lr + S::kVocabSize) - lr);
                        dist_out = {{1.0f, best}};
                        return;
                    }
                    dist_out.clear();
                    dist_out.reserve(S::kVocabSize);
                    for (uint32_t i = 0; i < S::kVocabSize; ++i) dist_out.emplace_back(lr[i], static_cast<int32_t>(i));
                    std::nth_element(dist_out.begin(), dist_out.begin() + eff_k, dist_out.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    dist_out.resize(eff_k);
                    std::sort(dist_out.begin(), dist_out.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                const float inv_t = 1.0f / params.temperature;
                const float ml = dist_out[0].first;
                float sum = 0.0f;
                for (auto& pr : dist_out) {
                    pr.first = std::exp((pr.first - ml) * inv_t);
                    sum += pr.first;
                }
                for (auto& pr : dist_out) pr.first /= sum;
                if (params.top_p < 1.0f) {
                    float cum = 0.0f;
                    uint32_t cut = eff_k;
                    for (uint32_t i = 0; i < eff_k; ++i) {
                        cum += dist_out[i].first;
                        if (cum >= params.top_p) { cut = i + 1u; break; }
                    }
                    dist_out.resize(cut);
                    float nsum = 0.0f;
                    for (const auto& pr : dist_out) nsum += pr.first;
                    for (auto& pr : dist_out) pr.first /= nsum;
                }
            };

            auto lookup_q = [&](uint32_t r, int32_t tok_id) -> float {
                if (!has_stochastic_draft) return (tok_id == draft_ids[r]) ? 1.0f : 0.0f;
                const auto& qd = draft_dists[r];
                float q_sum = 0.0f;
                for (uint32_t i = 0; i < qd.count; ++i) {
                    if (qd.ids[i] == tok_id) q_sum += qd.probs[i];
                }
                return q_sum;
            };
            std::vector<std::pair<float, int32_t>> dist;
            for (uint32_t r = 0; r < n_draft_verify; ++r) {
                build_dist(r, dist);
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                const int32_t d = draft_ids[r];
                float pd = 0.0f;
                for (const auto& pr : dist) {
                    if (pr.second == d) { pd = pr.first; break; }
                }
                const float qd = lookup_q(r, d);
                const float accept_prob = (qd > 0.0f) ? std::min(1.0f, pd / qd) : pd;
                if (ops::philox_u01(params.seed, sample_pos, ops::kPhiloxAccept) < accept_prob) {
                    ++matched_drafts;
                    if (has_rep_pen && !gpu_rep_pen_applied) cur_recent.push_back(d);
                } else {
                    float rem = 0.0f;
                    for (const auto& pr : dist) {
                        const float qx = lookup_q(r, pr.second);
                        const float diff = pr.first - qx;
                        if (diff > 0.0f) rem += diff;
                    }
                    if (rem <= 0.0f) {
                        bonus_tok = d;
                    } else {
                        float draw = ops::philox_u01(params.seed, sample_pos, ops::kPhiloxCorrect) * rem;
                        bonus_tok = d;
                        for (const auto& pr : dist) {
                            const float qx = lookup_q(r, pr.second);
                            const float diff = pr.first - qx;
                            if (diff <= 0.0f) continue;
                            bonus_tok = pr.second;
                            draw -= diff;
                            if (draw <= 0.0f) break;
                        }
                    }
                    break;
                }
            }
            if (bonus_tok < 0) {
                build_dist(n_draft_verify, dist);
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft_verify));
                float draw = ops::philox_u01(params.seed, sample_pos, ops::kPhiloxBonus);
                bonus_tok = dist.back().second;
                for (const auto& pr : dist) {
                    draw -= pr.first;
                    if (draw <= 0.0f) { bonus_tok = pr.second; break; }
                }
            }
        }
    }
    stats_.prof_dflash_verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_v0).count();

    // 4. Stop cleanly if any accepted draft token is EOS/EOT (or `</tool_call>` when disable_parallel is active)
    const int32_t* win_drafts = (win_branch == 1u) ? branch_b_ids : draft_ids;
    const int32_t stop_tool_close_id =
        (tool_choice != nullptr && tool_choice->is_active() && tool_choice->disable_parallel())
            ? tool_choice->tool_call_close_id()
            : -1;
    if (matched_drafts >= max_new_tokens) {
        matched_drafts = max_new_tokens - 1u;
    }
    uint32_t accepted = matched_drafts + 1u;
    bool stopped_on_draft_eos = false;
    for (uint32_t i = 0; i < matched_drafts; ++i) {
        const int32_t dt = win_drafts[i];
        out_tokens.push_back(dt);
        if (dt == S::kEosTokenId || dt == S::kEotTokenId ||
            (stop_tool_close_id >= 0 && dt == stop_tool_close_id)) {
            accepted = i + 1u;
            stopped_on_draft_eos = true;
            break;
        }
    }
    if (!stopped_on_draft_eos) {
        out_tokens.push_back(bonus_tok);
    }

    // 5. ReplaySSM + Stage 4 R4 immutable commits (linear or winning Branch B!)
    const uint32_t branch_b_commit = (win_branch == 1u && accepted > 1u) ? V_A : 0u;
    {
        const auto t_r0 = Clock::now();
        if (!kernels::gdn_commit_all_layers(reinterpret_cast<float*>(d_state_base_),
                                            gdn_state_layer_stride_floats_,
                                            d_verify_gdn_qkv_, d_verify_gdn_gate_, d_verify_gdn_beta_,
                                            S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                            S::kGdnQkvDim, S::kGdnKeyDim,
                                            S::kGdnKeyHeads, S::kGdnValHeads, stream_, err, branch_b_commit)) {
            return false;
        }
        if (!kernels::gdn_commit_conv_hist_all_layers(d_gdn_conv_hist_[0],
                                                      gdn_conv_layer_stride_floats_,
                                                      d_verify_gdn_conv_in_,
                                                      S::kNumGdnLayers, kMaxVerifyWindow, accepted,
                                                      S::kGdnQkvDim, stream_, err, branch_b_commit)) {
            return false;
        }
        if (!kernels::ple_commit_hist_window(d_ple_hist_, d_verify_ple_norm_, accepted, S::kHcStreamDim,
                                             stream_, err, branch_b_commit)) {
            return false;
        }
        if (branch_b_commit > 0u) {
            // Compact winning Branch B QSA KV slots + replay QSA indexer from exact post-anchor snapshot!
            if (!cuda_copy_d2d_async(d_idx_tail_base_, d_verify_idx_tail_snaps_[0], idx_tail_total_bytes_, stream_, err)) {
                return false;
            }
            const uint32_t n_move = accepted - 1u;
            uint32_t qsa_i = 0u;
            for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
                if (!w_->layers[l].is_qsa) continue;
                const auto kv = kv_view(qsa_i);
                if (!kernels::qsa_compact_branch_b_kv(nullptr, nullptr, nullptr, nullptr,
                                                      base_pos, V_A, n_move, S::kQsaKvHeads, S::kQsaHeadDim,
                                                      stream_, err, kv)) {
                    return false;
                }
                const float* b_idx_k = d_verify_qsa_idx_k_ +
                                       (static_cast<size_t>(qsa_i) * kMaxVerifyWindow + V_A) * S::kIdxHeadDim;
                if (!kernels::qsa_indexer_append_k_window(b_idx_k, S::kIdxHeadDim, 0u, w_->layers[l].idx_k_ln,
                                                          d_idx_tail_[qsa_i], nullptr,
                                                          base_pos + 1, n_move, S::kIdxHeadDim, S::kQsaRopeDim,
                                                          w_->config.rms_norm_eps, w_->config.rope_theta,
                                                          nullptr, 0, 0, stream_, err, kv, 0u, nullptr, rope_delta_)) {
                    return false;
                }
                ++qsa_i;
            }
            pos_ = base_pos + static_cast<int32_t>(accepted);
            history_tokens_.resize(base_hist_size);
            history_tokens_.push_back(anchor_tok);
            for (uint32_t t = 0u; t < n_move; ++t) history_tokens_.push_back(branch_b_ids[t]);
            prev_tok1_ = base_prev1;
            prev_tok2_ = base_prev2;
            for (uint32_t t = 0u; t < accepted; ++t) {
                prev_tok2_ = prev_tok1_;
                prev_tok1_ = history_tokens_[base_hist_size + t];
            }
            ++stats_.spec_branch_b_wins;
        } else if (accepted < V) {
            if (!rollback_verify_state(accepted, base_pos, base_prev1, base_prev2, base_hist_size, verify_ids, err)) {
                return false;
            }
        }
        ngram_index_range(base_hist_size, base_hist_size + accepted);
        stats_.prof_dflash_rollback_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_r0).count();
    }

    if (!ngram_hit && n_draft_verify > 0u) {
        const float round_acc = static_cast<float>(matched_drafts) / static_cast<float>(n_draft_verify);
        accept_rate_ema_ = 0.80f * accept_rate_ema_ + 0.20f * round_acc;
    }

    // 6. Commit the `accepted` real target taps into DFlash2's KV ring (compacting Branch B taps if it won!)
    const auto t_c0 = Clock::now();
    if (!drafter_->commit(accepted, base_pos, stream_, err, branch_b_commit)) return false;
    stats_.prof_dflash_commit_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_c0).count();

    // Feed newly emitted tokens into dynamic draft supplement + online vocab widening hysteresis
    if (drafter_) {
        const uint32_t cur_lim = drafter_->draft_vocab_limit();
        if (cur_lim > 0u && !std::getenv("EXTENSA_DRAFT_VOCAB")) {
            ++draft_oov_rounds_;
            if (!stopped_on_draft_eos && matched_drafts < n_draft_verify &&
                bonus_tok >= static_cast<int32_t>(cur_lim) &&
                bonus_tok < static_cast<int32_t>(DFlash2Drafter::kSpecialBase)) {
                ++draft_oov_rej_;
            }
            if (draft_oov_rounds_ >= 24u) {
                if (draft_oov_rej_ >= 10u) {
                    const uint32_t next_lim = (cur_lim < 81920u) ? 81920u : 0u;
                    drafter_->set_draft_vocab_limit(next_lim);
                }
                draft_oov_rej_ = 0;
                draft_oov_rounds_ = 0;
            }
        }
        drafter_->add_supplement_tokens(out_tokens.data(), static_cast<uint32_t>(out_tokens.size()));
    }

    ++stats_.spec_rounds;
    stats_.spec_drafted += n_draft_verify;
    stats_.spec_accepted += (accepted - 1u);
    return true;
}

// Safety net for >4K chunked prefill: after a chunk deferred its tail-slot restore, any exit path
// that skips the normal restore (cancellation between chunks, early validation failure, the
// tiny-VRAM forward_chunk fallback) must stream the overwritten tail slots back from host before
// the cache is used again. No-op on the happy path (nothing deferred).
bool Qwen4Engine::flush_deferred_borrowed_slots(std::string& err) {
    if (deferred_active_slots_ >= active_expert_slots_) return true;  // 0xFFFFFFFF or clean
    using S = Qwen4A3BShape;
    const uint8_t* host_base = w_->pinned_experts.host_base();
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const bool file_backed = w_->pinned_experts.is_file_backed();
    if (host_base == nullptr || cache_base == nullptr) {
        deferred_active_slots_ = 0xFFFFFFFFu;
        return true;  // no cache to restore into
    }
    if (!cuda_stream_sync(stream_, err)) return false;
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (uint32_t s = deferred_active_slots_; s < active_expert_slots_; ++s) {
        const int32_t gid = slot_to_expert_[s];
        if (gid < 0) continue;
        if (file_backed) {
            w_->pinned_experts.advise_willneed(static_cast<uint64_t>(gid) * S::kExpertSlotBytes,
                                               S::kExpertSlotBytes);
        }
        const uint8_t* src = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
        uint8_t* dst = cache_base + static_cast<uint64_t>(s) * S::kExpertSlotBytes;
        if (!cuda_copy_h2d_async(dst, src, S::kExpertSlotBytes, copy_stream_, err)) return false;
    }
    device_expert_map_dirty_ = true;
    deferred_active_slots_ = 0xFFFFFFFFu;
    return cuda_stream_sync(copy_stream_, err);
}

bool Qwen4Engine::forward_prefill_gpu(const int32_t* token_ids,
                                      uint32_t batch,
                                      bool compute_last_logits,
                                      std::string& err,
                                      CancelCheck cancel,
                                      bool* out_cancelled,
                                      const uint16_t* vision_embs_bf16,
                                      uint32_t* vision_cursor,
                                      uint32_t vision_emb_count,
                                      const int32_t* d_mrope_pos3d_all,
                                      bool defer_restore) {
    using S = Qwen4A3BShape;
    constexpr uint32_t kMaxMegaBatch = 4096u;
    constexpr uint32_t kDenseTile = 256u;
    constexpr uint32_t kStageHalf = 32u;
    constexpr uint32_t kMaxWavePairs = 16384u;

    if (out_cancelled) *out_cancelled = false;
    if (batch == 0) return true;
    if (cancel.is_cancelled()) {
        if (out_cancelled) *out_cancelled = true;
        err = "cancelled";
        (void) flush_deferred_borrowed_slots(err);
        return false;
    }
    if (batch > kMaxMegaBatch) {
        err = "forward_prefill_gpu batch exceeds kMaxMegaBatch";
        (void) flush_deferred_borrowed_slots(err);
        return false;
    }
    if (pos_ < 0 || static_cast<uint32_t>(pos_) + batch > max_ctx_) {
        err = "context length exceeded in forward_prefill_gpu";
        (void) flush_deferred_borrowed_slots(err);
        return false;
    }

    // Drain any in-flight LRFU promotions & ensure stream_ is done with tail expert slots before borrowing them!
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (ps.active) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
            }
            ps.active = false;
        }
    }
    if (!cuda_stream_sync(stream_, err)) return false;

    const uint32_t T = std::min<uint32_t>(batch, kDenseTile);
    const uint32_t NT = drafter_ ? static_cast<uint32_t>(drafter_->config().target_layer_ids.size()) : 0u;
    const uint32_t keep_taps = drafter_ ? std::min<uint32_t>(batch, drafter_->config().sliding_window) : 0u;
    const uint32_t tap_start = batch - keep_taps;
    const uint32_t total_pairs_cap = batch * S::kTopK;

    // Compute exact borrowed VRAM layout inside the tail of expert_cache_vram (zero extra VRAM allocation!)
    uint64_t b_off = 0;
    auto bump = [&](uint64_t bytes) -> uint64_t {
        b_off = (b_off + 255ull) & ~255ull;
        const uint64_t r = b_off;
        b_off += bytes;
        return r;
    };

    // Use 6 staging buffers (192 experts = 340 MB prefetched during dense compute!) on large batches when VRAM allows,
    // gracefully scaling down to 4 or 2 buffers on smaller prompts or tighter VRAM!
    constexpr uint32_t kMaxStageBufs = 6u;
    const uint32_t n_stage_bufs = (batch >= 2048u && active_expert_slots_ >= 1024u)
                                      ? 6u
                                      : ((batch >= 1024u && active_expert_slots_ >= 768u) ? 4u : 2u);

    uint64_t off_stage[kMaxStageBufs]{};
    for (uint32_t s = 0u; s < n_stage_bufs; ++s) {
        off_stage[s] = bump(static_cast<uint64_t>(kStageHalf) * S::kExpertSlotBytes);
    }
    const uint64_t off_R = bump(static_cast<uint64_t>(batch) * S::kHcStreamDim * sizeof(float));
    const uint64_t off_mixed = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float));
    const uint64_t off_mixed_f16 = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(uint16_t));
    const uint64_t off_block_out = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float));
    const uint64_t off_shared_out = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float));
    const uint64_t off_shared_gate = bump(static_cast<uint64_t>(batch) * sizeof(float));
    const uint64_t off_hc_inject = bump(static_cast<uint64_t>(batch) * S::kHcCount * sizeof(float));
    const uint64_t off_router_ids = bump(static_cast<uint64_t>(total_pairs_cap) * sizeof(int32_t));
    const uint64_t off_router_w = bump(static_cast<uint64_t>(total_pairs_cap) * sizeof(float));
    const uint64_t off_moe_inter = bump(static_cast<uint64_t>(kMaxWavePairs) * S::kMoeInter * sizeof(uint16_t));
    const uint64_t meta_slots_off = 0u;
    const uint64_t meta_uoff_off = 2048u;
    const uint64_t meta_ucnt_off = 3072u;
    const uint64_t meta_ptok_off = 4096u;
    const uint64_t meta_pw_off = 4096u + ((static_cast<uint64_t>(total_pairs_cap) * sizeof(uint32_t) + 255ull) & ~255ull);
    const uint64_t meta_total_bytes = meta_pw_off + static_cast<uint64_t>(total_pairs_cap) * sizeof(float);
    const uint64_t off_g_meta = bump(meta_total_bytes);
    const uint64_t off_taps = keep_taps > 0
        ? bump(static_cast<uint64_t>(keep_taps) * NT * S::kHiddenSize * sizeof(float))
        : 0u;
    // Dense sub-tile scratch [T <= 256]
    const uint64_t off_t_emb = bump(static_cast<uint64_t>(T) * S::kHiddenSize * sizeof(uint16_t));
    const uint64_t off_t_ple = bump(static_cast<uint64_t>(T) * S::kPleEmbedDim);
    const uint64_t off_t_xn = bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(float));
    const uint64_t off_t_hc_lo = bump(static_cast<uint64_t>(T) * S::kHcLowRank * sizeof(float));
    const uint64_t off_t_hc_gate = bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(float));
    const uint64_t off_t_tmp8192 = bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(float));
    const uint64_t off_t_tmp4096 = bump(static_cast<uint64_t>(T) * S::kGdnValDim * sizeof(float));
    const uint64_t off_t_tmp2048 = bump(static_cast<uint64_t>(T) * S::kHiddenSize * sizeof(float));
    const uint64_t off_t_tmp512 = bump(static_cast<uint64_t>(T) * S::kIdxProjOut * sizeof(float));
    const uint64_t off_t_tmp512_b = bump(static_cast<uint64_t>(T) * S::kQsaKvDim * sizeof(float));
    const uint64_t off_t_tmp512_c = bump(static_cast<uint64_t>(T) * S::kSharedInter * sizeof(float));
    const uint64_t off_t_small_a = bump(static_cast<uint64_t>(T) * S::kNumExperts * sizeof(float));
    const uint64_t off_t_small_b = bump(static_cast<uint64_t>(T) * S::kGdnValHeads * sizeof(float));
    // sm_61 runs prefill dense GEMMs in raw FP32 (no BF16 staging); every other arch keeps the BF16 TC path.
    const bool pf_f32 = blas_.is_sm61();
    // sm_61 FP32 prefill never stages tile activations to BF16 (d_t_x_bf16 unused in that mode).
    const uint64_t off_t_x_bf16 = bump(pf_f32 ? 0ull : (static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(uint16_t)));
    // Stage 4 R5+R7: Borrow BOTH weight dequant buffers AND cuBLAS/FP32-tile workspace from tail slots!
    // sm_61 FP32 prefill hoist needs 2x64 MiB (PleKey 64 + everything else <= 64); BF16 TC path stays 2x32.
    const uint64_t w_buf_bytes = pf_f32 ? (64ull << 20) : (32ull << 20);
    const uint64_t off_w_primary = bump(w_buf_bytes);
    const uint64_t off_w_extra = bump(w_buf_bytes);
    // sm_61: one tiny slice for the 4 BF16-native small mats (gdn_in_a/b, router, shared gate) -> FP32
    // raw Sgemm; lets the cuBLAS workspace and the batch BF16 mixed buffer drop to zero bytes.
    const uint64_t off_w_small_f32 = bump(pf_f32 ? (3ull << 20) : 0ull);
    const uint64_t blas_ws_bytes = pf_f32 ? 0ull : (32ull << 20);
    const uint64_t off_blas_ws = bump(blas_ws_bytes);
    const uint64_t off_m_mixed_bf16 = bump(pf_f32 ? 0ull : (static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(uint16_t)));
    const int32_t budget_cfg = static_cast<int32_t>(w_->config.indexer_budget);
    const bool need_sparse_qsa = (pos_ + static_cast<int32_t>(batch) > budget_cfg);
    const uint32_t sparse_scores_stride = need_sparse_qsa
        ? ((static_cast<uint32_t>(pos_) + batch) / S::kIdxCompressRatio + 16u)
        : 0u;
    const uint64_t off_t_idx_scores = need_sparse_qsa
        ? bump(static_cast<uint64_t>(T) * sparse_scores_stride * sizeof(float))
        : 0u;
    const uint64_t off_t_idx_cells = need_sparse_qsa
        ? bump(static_cast<uint64_t>(T) * static_cast<uint32_t>(budget_cfg) * sizeof(int32_t))
        : 0u;

    if (!ensure_kv_pages(static_cast<uint32_t>(pos_) + batch, err)) {
        (void) flush_deferred_borrowed_slots(err);
        return false;
    }
    const uint32_t n_slots = active_expert_slots_;
    const uint32_t n_borrow = static_cast<uint32_t>((b_off + S::kExpertSlotBytes - 1ull) / S::kExpertSlotBytes);
    if (n_borrow + 64u > n_slots) {
        // Fallback to standard chunked prefill if VRAM expert pool is tiny (flush any deferred
        // tail slots first: forward_chunk reads the expert cache and must not see scratch data).
        if (!flush_deferred_borrowed_slots(err)) return false;
        uint32_t off = 0;
        while (off < batch) {
            if (cancel.is_cancelled()) {
                if (out_cancelled) *out_cancelled = true;
                err = "cancelled";
                return false;
            }
            const uint32_t c = std::min<uint32_t>(kMaxDecodeChunk, batch - off);
            if (!forward_chunk(token_ids + off, c, (off + c == batch) && compute_last_logits, err,
                               false, false, nullptr, nullptr, nullptr, 0u, 0u,
                               vision_embs_bf16, vision_cursor, vision_emb_count, d_mrope_pos3d_all)) return false;
            off += c;
        }
        return true;
    }

    if (!h_mega_pinned_) {
        if (!cuda_alloc_pinned_small(h_mega_pinned_, 2621440ull, err)) return false;  // 2.5 MiB
    }
    auto* hp = static_cast<uint8_t*>(h_mega_pinned_);
    auto* h_emb = reinterpret_cast<uint16_t*>(hp);                      // 1 MiB (256 * 2048 * 2)
    auto* h_ple = hp + 1048576u;                                        // 512 KB (256 * 2048)
    auto* h_ids = reinterpret_cast<int32_t*>(hp + 1572864u);            // 128 KB (4096 * 8 * 4)
    auto* h_w = reinterpret_cast<float*>(hp + 1703936u);                // 128 KB (4096 * 8 * 4)
    auto* h_meta = hp + 1835008u;                                       // 786 KB (> 266 KB needed)
    auto* h_all_slots = reinterpret_cast<const uint8_t**>(h_meta + meta_slots_off);
    auto* h_all_uoff = reinterpret_cast<uint32_t*>(h_meta + meta_uoff_off);
    auto* h_all_ucnt = reinterpret_cast<uint32_t*>(h_meta + meta_ucnt_off);
    auto* h_all_ptok = reinterpret_cast<uint32_t*>(h_meta + meta_ptok_off);
    auto* h_all_pw = reinterpret_cast<float*>(h_meta + meta_pw_off);

    // >4K deferred-restore low-water mark: a previous chunk may have left tail slots overwritten
    // with scratch while slot_to_expert_ still maps them. Everything at/above the LOW-water line
    // stays non-resident until the final restore refills the whole range.
    const uint32_t active_slots = std::min(n_slots - n_borrow, deferred_active_slots_);
    const uint32_t eff_borrow = n_slots - active_slots;  // >= n_borrow when a previous chunk deferred
    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();
    // This chunk's scratch sits at ITS OWN borrow offsets (n_slots - n_borrow), never the low-water
    // line, so smaller follow-up chunks don't needlessly re-overwrite earlier scratch.
    uint8_t* borrow_base = cache_base + static_cast<uint64_t>(n_slots - n_borrow) * S::kExpertSlotBytes;
    // --expert-store mmap maps experts with MADV_RANDOM; bulk H2D copies below queue readahead first.
    const bool file_backed_experts = w_->pinned_experts.is_file_backed();

    uint8_t* d_stage[kMaxStageBufs]{};
    for (uint32_t s = 0u; s < n_stage_bufs; ++s) d_stage[s] = borrow_base + off_stage[s];
    auto* d_m_R = reinterpret_cast<float*>(borrow_base + off_R);
    auto* d_m_mixed = reinterpret_cast<float*>(borrow_base + off_mixed);
    auto* d_m_mixed_f16 = reinterpret_cast<uint16_t*>(borrow_base + off_mixed_f16);
    // B2 q8 scratch aliases (pf_f32 prefill only — the f16 buffer is unused in that mode):
    // x_q8 [batch, hidden] + x_sc [batch, hidden/32] fit in the f16 borrow with room to spare.
    auto* d_m_x_q8 = reinterpret_cast<uint8_t*>(d_m_mixed_f16);
    auto* d_m_x_sc = reinterpret_cast<float*>(d_m_x_q8 + static_cast<size_t>(batch) * S::kHiddenSize);
    auto* d_m_block_out = reinterpret_cast<float*>(borrow_base + off_block_out);
    auto* d_m_shared_out = reinterpret_cast<float*>(borrow_base + off_shared_out);
    auto* d_m_shared_gate = reinterpret_cast<float*>(borrow_base + off_shared_gate);
    auto* d_m_hc_inject = reinterpret_cast<float*>(borrow_base + off_hc_inject);
    auto* d_m_router_ids = reinterpret_cast<int32_t*>(borrow_base + off_router_ids);
    auto* d_m_router_w = reinterpret_cast<float*>(borrow_base + off_router_w);
    auto* d_m_moe_inter = reinterpret_cast<float*>(borrow_base + off_moe_inter);
    // B2 inter aliases: q8 [pairs, inter] then per-16 scales [pairs, inter/16] inside the 16 MiB f16 region.
    auto* d_m_inter_q8 = reinterpret_cast<uint8_t*>(d_m_moe_inter);
    auto* d_m_inter_sc =
        reinterpret_cast<float*>(d_m_inter_q8 + static_cast<size_t>(kMaxWavePairs) * S::kMoeInter);
    uint8_t* d_m_g_meta = borrow_base + off_g_meta;
    auto* d_all_slots = reinterpret_cast<const uint8_t**>(d_m_g_meta + meta_slots_off);
    auto* d_all_uoff = reinterpret_cast<uint32_t*>(d_m_g_meta + meta_uoff_off);
    auto* d_all_ucnt = reinterpret_cast<uint32_t*>(d_m_g_meta + meta_ucnt_off);
    auto* d_all_ptok = reinterpret_cast<uint32_t*>(d_m_g_meta + meta_ptok_off);
    auto* d_all_pw = reinterpret_cast<float*>(d_m_g_meta + meta_pw_off);
    auto* d_m_taps = keep_taps > 0 ? reinterpret_cast<float*>(borrow_base + off_taps) : nullptr;

    auto* d_t_emb = reinterpret_cast<uint16_t*>(borrow_base + off_t_emb);
    auto* d_t_ple = borrow_base + off_t_ple;
    auto* d_t_xn = reinterpret_cast<float*>(borrow_base + off_t_xn);
    auto* d_t_hc_lo = reinterpret_cast<float*>(borrow_base + off_t_hc_lo);
    auto* d_t_hc_gate = reinterpret_cast<float*>(borrow_base + off_t_hc_gate);
    auto* d_t_tmp8192 = reinterpret_cast<float*>(borrow_base + off_t_tmp8192);
    auto* d_t_tmp4096 = reinterpret_cast<float*>(borrow_base + off_t_tmp4096);
    auto* d_t_tmp2048 = reinterpret_cast<float*>(borrow_base + off_t_tmp2048);
    auto* d_t_tmp512 = reinterpret_cast<float*>(borrow_base + off_t_tmp512);
    auto* d_t_tmp512_b = reinterpret_cast<float*>(borrow_base + off_t_tmp512_b);
    auto* d_t_tmp512_c = reinterpret_cast<float*>(borrow_base + off_t_tmp512_c);
    auto* d_t_small_a = reinterpret_cast<float*>(borrow_base + off_t_small_a);
    auto* d_t_small_b = reinterpret_cast<float*>(borrow_base + off_t_small_b);
    auto* d_t_x_bf16 = reinterpret_cast<uint16_t*>(borrow_base + off_t_x_bf16);
    auto* d_w_bf16_primary = reinterpret_cast<uint16_t*>(borrow_base + off_w_primary);
    auto* d_w_bf16_extra = reinterpret_cast<uint16_t*>(borrow_base + off_w_extra);
    // sm_61 FP32 prefill aliases of the same borrowed memory (modes are mutually exclusive).
    auto* d_w_f32_primary = reinterpret_cast<float*>(borrow_base + off_w_primary);
    auto* d_w_f32_extra = reinterpret_cast<float*>(borrow_base + off_w_extra);
    auto* d_w_small_f32 = reinterpret_cast<float*>(borrow_base + off_w_small_f32);
    auto* f32_gdn_in_a = d_w_small_f32;                                   // 256 KiB
    auto* f32_gdn_in_b = d_w_small_f32 + (32u * 2048u);                   // 256 KiB
    auto* f32_router = d_w_small_f32 + (64u * 2048u);                     // 2 MiB
    auto* f32_shared_gate = d_w_small_f32 + (320u * 2048u);                // 8 KiB (offset 2.5 MiB, end 2.508 <= 3 MiB)
    auto* d_m_mixed_bf16 = reinterpret_cast<uint16_t*>(borrow_base + off_m_mixed_bf16);
    auto* d_t_idx_scores = need_sparse_qsa ? reinterpret_cast<float*>(borrow_base + off_t_idx_scores) : nullptr;
    auto* d_t_idx_cells = need_sparse_qsa ? reinterpret_cast<int32_t*>(borrow_base + off_t_idx_cells) : nullptr;

    // Bind borrowed cuBLASLt / sm_61 FP32-tile workspace (detached unconditionally in restore_borrowed_slots!)
    if (!blas_.set_workspace(borrow_base + off_blas_ws, blas_ws_bytes, err)) return false;

    // Stage 4 C2: Track per-expert prompt hits separately so long prefills never poison expert_lrfu_ scale,
    // and seed the n_borrow restored tail slots with the hottest prompt experts at 0 ms extra TTFT!
    std::vector<float> prompt_hits(S::kTotalExperts, 0.0f);

    // Guarantee borrowed tail expert slots are ALWAYS restored (or prompt-seeded!) and blas_ workspace detached!
    auto restore_borrowed_slots = [&](std::string& rerr, bool apply_prompt_seed) -> bool {
        if (!cuda_stream_sync(stream_, rerr)) {
            std::string berr;
            (void) blas_.set_workspace(nullptr, 0, berr);
            return false;
        }
        if (!cuda_stream_sync(copy_stream_, rerr)) {
            std::string berr;
            (void) blas_.set_workspace(nullptr, 0, berr);
            return false;
        }
        if (!blas_.set_workspace(nullptr, 0, rerr)) return false;
        // The deferred low-water mark is only cleared once the refill below covers its full range.
        deferred_active_slots_ = 0xFFFFFFFFu;

        if (!apply_prompt_seed) {
            if (file_backed_experts) {
                for (uint32_t s = active_slots; s < n_slots; ++s) {
                    const int32_t gid = slot_to_expert_[s];
                    if (gid >= 0) {
                        w_->pinned_experts.advise_willneed(static_cast<uint64_t>(gid) * S::kExpertSlotBytes,
                                                           S::kExpertSlotBytes);
                    }
                }
            }
            for (uint32_t s = active_slots; s < n_slots; ++s) {
                const int32_t gid = slot_to_expert_[s];
                if (gid >= 0) {
                    const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
                    uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * S::kExpertSlotBytes;
                    if (!cuda_copy_h2d_async(dst_vram, src_host, S::kExpertSlotBytes, copy_stream_, rerr)) return false;
                }
            }
            return cuda_stream_sync(copy_stream_, rerr);
        }

        // Normalize prompt hits and blend with normalized warm/prior LRFU scores (bounded, scale-free!)
        float p_max = 0.0f;
        float w_max = 0.0f;
        for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
            if (prompt_hits[g] > p_max) p_max = prompt_hits[g];
            if (expert_lrfu_[g] > w_max) w_max = expert_lrfu_[g];
        }
        if (p_max > 0.0f) {
            const float alpha = std::min(0.75f, static_cast<float>(batch) / 512.0f);
            const float inv_p = 1.0f / p_max;
            if (w_max > 0.0f) {
                const float inv_w = 1.0f / w_max;
                for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                    expert_lrfu_[g] = 12.0f * ((1.0f - alpha) * (expert_lrfu_[g] * inv_w) + alpha * (prompt_hits[g] * inv_p));
                }
            } else {
                for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                    expert_lrfu_[g] = 12.0f * (prompt_hits[g] * inv_p);
                }
            }
            lrfu_inv_decay_ = 1.0;
            rounds_since_prefill_ = 0;
        }

        // Collect all non-resident candidates sorted descending by blended prompt+warm score.
        // First detach any previously occupied borrowed tail slots [active_slots .. n_slots-1].
        uint32_t borrowed_occupied = 0u;
        for (uint32_t s = active_slots; s < n_slots; ++s) {
            const int32_t old_gid = slot_to_expert_[s];
            if (old_gid >= 0) {
                expert_to_slot_[old_gid] = -1;
                slot_to_expert_[s] = -1;
                ++borrowed_occupied;
            }
        }
        std::vector<uint32_t> cand_nonres;
        cand_nonres.reserve(S::kTotalExperts);
        for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
            if (expert_to_slot_[g] < 0 && expert_lrfu_[g] > 0.0f) cand_nonres.push_back(g);
        }

        if (free_slot_cursor_ < n_slots) {
            // Cold-start / partially-filled cache: NEVER jump free_slot_cursor_ over empty slots!
            // If free_slot_cursor_ overlapped borrowed tail [active_slots..n_slots-1], rewind to active_slots first.
            if (free_slot_cursor_ > active_slots) free_slot_cursor_ = active_slots;
            // Fill up to min(eff_borrow, remaining_free) contiguous slots starting at free_slot_cursor_
            // with the hottest prompt experts (~30 ms), keeping the rest genuinely free for decode!
            const uint32_t fill_n = std::min<uint32_t>({n_slots - free_slot_cursor_, eff_borrow,
                                                        static_cast<uint32_t>(cand_nonres.size())});
            if (fill_n > 0u) {
                std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + fill_n, cand_nonres.end(),
                                  [&](uint32_t a, uint32_t b) { return expert_lrfu_[a] > expert_lrfu_[b]; });
                if (file_backed_experts) {
                    for (uint32_t i = 0u; i < fill_n; ++i) {
                        w_->pinned_experts.advise_willneed(static_cast<uint64_t>(cand_nonres[i]) * S::kExpertSlotBytes,
                                                           S::kExpertSlotBytes);
                    }
                }
                for (uint32_t i = 0u; i < fill_n; ++i) {
                    const uint32_t s = free_slot_cursor_++;
                    const uint32_t gid = cand_nonres[i];
                    slot_to_expert_[s] = static_cast<int32_t>(gid);
                    expert_to_slot_[gid] = static_cast<int32_t>(s);
                    const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
                    uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * S::kExpertSlotBytes;
                    if (!cuda_copy_h2d_async(dst_vram, src_host, S::kExpertSlotBytes, copy_stream_, rerr)) return false;
                }
            }
        } else {
            // Full warm cache: refill the eff_borrow borrowed tail slots [active_slots .. n_slots-1]
            // with the top non-resident blended experts (0 ms extra TTFT vs naive restore!).
            const uint32_t want_top = std::min<uint32_t>(static_cast<uint32_t>(cand_nonres.size()), eff_borrow);
            if (want_top > 0u) {
                std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + want_top, cand_nonres.end(),
                                  [&](uint32_t a, uint32_t b) { return expert_lrfu_[a] > expert_lrfu_[b]; });
            }
            if (file_backed_experts) {
                for (uint32_t i = 0u; i < want_top && active_slots + i < n_slots; ++i) {
                    w_->pinned_experts.advise_willneed(static_cast<uint64_t>(cand_nonres[i]) * S::kExpertSlotBytes,
                                                       S::kExpertSlotBytes);
                }
            }
            uint32_t c_idx = 0u;
            for (uint32_t s = active_slots; s < n_slots && c_idx < want_top; ++s, ++c_idx) {
                const uint32_t gid = cand_nonres[c_idx];
                slot_to_expert_[s] = static_cast<int32_t>(gid);
                expert_to_slot_[gid] = static_cast<int32_t>(s);
                const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * S::kExpertSlotBytes;
                if (!cuda_copy_h2d_async(dst_vram, src_host, S::kExpertSlotBytes, copy_stream_, rerr)) return false;
            }
            (void) borrowed_occupied;
        }

        device_expert_map_dirty_ = true;
        heap_rebuild();
        return cuda_stream_sync(copy_stream_, rerr);
    };

    const float eps = w_->config.rms_norm_eps;
    const int32_t base_pos = pos_;
    const int32_t budget = static_cast<int32_t>(w_->config.indexer_budget);

    // 1. Compute all PLE row IDs & upload embeddings into d_m_R [batch, 8192]
    std::vector<uint64_t> ple_rows(static_cast<size_t>(batch) * S::kPleNumHeads);
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
            err = "token_id out of vocab range: " + std::to_string(tok);
            std::string tmp; restore_borrowed_slots(tmp, false);
            return false;
        }
        compute_ple_row_ids(tok, prev_tok1_, prev_tok2_, w_->ple, ple_rows.data() + static_cast<size_t>(t) * S::kPleNumHeads);
        prev_tok2_ = prev_tok1_;
        prev_tok1_ = tok;
    }
    for (uint32_t off = 0; off < batch; off += T) {
        const uint32_t tc = std::min<uint32_t>(T, batch - off);
        for (uint32_t t = 0; t < tc; ++t) {
            const int32_t tok = token_ids[off + t];
            if (vision_embs_bf16 != nullptr && vision_cursor != nullptr &&
                tok == vision_.config().image_token_id) {
                if (*vision_cursor >= vision_emb_count) {
                    err = "vision embedding cursor overflow in forward_prefill_gpu";
                    std::string tmp; restore_borrowed_slots(tmp, false); return false;
                }
                std::memcpy(h_emb + static_cast<size_t>(t) * S::kHiddenSize,
                            vision_embs_bf16 + static_cast<size_t>((*vision_cursor)++) * S::kHiddenSize,
                            S::kHiddenSize * sizeof(uint16_t));
            } else {
                std::memcpy(h_emb + static_cast<size_t>(t) * S::kHiddenSize,
                            w_->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                            S::kHiddenSize * sizeof(uint16_t));
            }
        }
        if (!cuda_copy_h2d_async(d_t_emb, h_emb, static_cast<size_t>(tc) * S::kHiddenSize * sizeof(uint16_t), stream_, err)) {
            std::string tmp; restore_borrowed_slots(tmp, false); return false;
        }
        if (!kernels::replicate_embed_bf16_to_hc(d_t_emb,
                                                 d_m_R + static_cast<size_t>(off) * S::kHcStreamDim,
                                                 S::kHiddenSize, S::kHcCount, stream_, err, tc)) {
            std::string tmp; restore_borrowed_slots(tmp, false); return false;
        }
        // Sync before reusing h_emb on next tile
        if (off + tc < batch) {
            if (!cuda_stream_sync(stream_, err)) { std::string tmp; restore_borrowed_slots(tmp, false); return false; }
        }
    }

    auto fail = [&]() -> bool {
        std::string tmp;
        restore_borrowed_slots(tmp, false);
        return false;
    };

    auto run_hc_tiled = [&](const HyperConnWeights& hc, bool has_inject, bool post_res_from_block_out) -> bool {
        // Phase 10 P1: Dequant hc.down (4 MiB) + hc.up (4 MiB) ONCE per HC call into borrowed d_w_bf16_primary (32 MiB)!
        // sm_61: dequant ONCE to FP32 instead — per-tile raw cublasSgemm, zero BF16 staging.
        uint16_t* w_down = d_w_bf16_primary;
        uint16_t* w_up = d_w_bf16_primary + static_cast<size_t>(S::kHcLowRank) * S::kHcStreamDim;
        float* w32_down = d_w_f32_primary;                                    // 8 MiB
        float* w32_up = d_w_f32_primary + static_cast<size_t>(S::kHcLowRank) * S::kHcStreamDim;  // 8 MiB
        float* w32_inj = d_w_f32_extra;                                      // 128 KiB
        if (pf_f32) {
            if (!blas_.dequant_q6_to_f32(hc.down, w32_down, stream_, err)) return false;
            if (!blas_.dequant_fp8_to_f32(hc.up, w32_up, stream_, err)) return false;
            if (has_inject &&
                !blas_.convert_bf16_to_f32(hc.block_inject, w32_inj,
                                           static_cast<uint32_t>(S::kHcCount) * S::kHcStreamDim, stream_, err))
                return false;
        } else {
            if (!blas_.dequant_q6_to_bf16(hc.down, w_down, stream_, err)) return false;
            if (!blas_.dequant_fp8_to_bf16(hc.up, w_up, stream_, err)) return false;
        }

        for (uint32_t off = 0; off < batch; off += T) {
            const uint32_t tc = std::min<uint32_t>(T, batch - off);
            float* R_tile = d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
            if (post_res_from_block_out) {
                if (!kernels::gr_post_residual_rmsnorm(R_tile,
                                                       d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                       d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                                       hc.hc_norm, d_t_xn, S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                    return false;
            } else {
                if (!kernels::rmsnorm_per_stream(R_tile, hc.hc_norm, d_t_xn, S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                    return false;
            }
            if (pf_f32) {
                if (!blas_.gemm_f32_raw(w32_down, d_t_xn, d_t_hc_lo, tc, S::kHcLowRank, S::kHcStreamDim, stream_, err)) return false;
                if (has_inject) {
                    if (!blas_.gemm_f32_raw(w32_inj, d_t_xn,
                                             d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                             tc, S::kHcCount, S::kHcStreamDim, stream_, err))
                        return false;
                }
            } else {
                // Convert d_t_xn to BF16 ONCE and share across BOTH hc.down and block_inject!
                if (!blas_.convert_f32_to_bf16(d_t_xn, d_t_x_bf16, tc * S::kHcStreamDim, stream_, err)) return false;
                if (!blas_.gemm_bf16_raw(w_down, d_t_x_bf16, d_t_hc_lo, tc, S::kHcLowRank, S::kHcStreamDim, stream_, err)) return false;
                if (has_inject) {
                    if (!blas_.gemm_bf16_raw(hc.block_inject, d_t_x_bf16, d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                             tc, S::kHcCount, S::kHcStreamDim, stream_, err))
                        return false;
                }
            }
            if (!kernels::gr_down_silu(d_t_hc_lo, tc * S::kHcLowRank, S::kHcCount, stream_, err)) return false;
            if (pf_f32) {
                if (!blas_.gemm_f32_raw(w32_up, d_t_hc_lo, d_t_hc_gate, tc, S::kHcStreamDim, S::kHcLowRank, stream_, err)) return false;
            } else {
                if (!blas_.convert_f32_to_bf16(d_t_hc_lo, d_t_x_bf16, tc * S::kHcLowRank, stream_, err)) return false;
                if (!blas_.gemm_bf16_raw(w_up, d_t_x_bf16, d_t_hc_gate, tc, S::kHcStreamDim, S::kHcLowRank, stream_, err)) return false;
            }
            if (!kernels::gr_pre_gated_mix(d_t_xn, d_t_hc_gate, d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                           S::kHiddenSize, S::kHcCount, stream_, err, tc))
                return false;
        }
        return true;
    };

    // Host scratch vectors for per-layer MoE routing (reused across all 40 layers, zero per-layer heap allocs!)
    std::vector<uint32_t> exp_toks[S::kNumExperts];
    std::vector<float> exp_ws[S::kNumExperts];
    for (uint32_t e = 0; e < S::kNumExperts; ++e) {
        exp_toks[e].reserve(64);
        exp_ws[e].reserve(64);
    }

    struct MoeWave {
        uint32_t u0{0};
        uint32_t nu{0};
        uint32_t p0{0};
        uint32_t np{0};
        uint32_t stage_buf{0};
        bool prefetched{false};
        bool first_for_buf{true};
        bool last_for_buf{true};
        bool h2d_enqueued{false};
        std::array<uint32_t, kStageHalf> gids{};
    };
    std::vector<MoeWave> res_waves;
    std::vector<MoeWave> miss_waves;
    res_waves.reserve(8);
    miss_waves.reserve(16);

    void* ev_h2d[kMaxStageBufs] = {promo_ring_[0].ev_done, promo_ring_[1].ev_done, promo_ring_[2].ev_done,
                                   promo_ring_[3].ev_done, promo_ring_[4].ev_done, promo_ring_[5].ev_done};
    void* ev_comp[kMaxStageBufs] = {promo_ring_[0].ev_wait, promo_ring_[1].ev_wait, promo_ring_[2].ev_wait,
                                    promo_ring_[3].ev_wait, promo_ring_[4].ev_wait, promo_ring_[5].ev_wait};
    uint64_t total_streamed_bytes = 0;

    auto enqueue_gids_h2d = [&](const uint32_t* gids, uint32_t count, uint32_t stage_buf) -> bool {
        uint8_t* dst_base = d_stage[stage_buf];
        if (file_backed_experts) {
            // --expert-store mmap (MADV_RANDOM): queue readahead for the whole wave before the copies fault it in.
            for (uint32_t j = 0; j < count; ++j) {
                w_->pinned_experts.advise_willneed(static_cast<uint64_t>(gids[j]) * S::kExpertSlotBytes,
                                                   S::kExpertSlotBytes);
            }
        }
        uint32_t i = 0;
        while (i < count) {
            uint32_t run_end = i + 1u;
            while (run_end < count && gids[run_end] == gids[run_end - 1u] + 1u) ++run_end;
            const uint32_t run_len = run_end - i;
            const uint64_t bytes = static_cast<uint64_t>(run_len) * S::kExpertSlotBytes;
            const uint8_t* src = host_base + static_cast<uint64_t>(gids[i]) * S::kExpertSlotBytes;
            uint8_t* dst = dst_base + static_cast<uint64_t>(i) * S::kExpertSlotBytes;
            if (!cuda_copy_h2d_async(dst, src, bytes, copy_stream_, err)) return false;
            total_streamed_bytes += bytes;
            i = run_end;
        }
        return cuda_event_record(ev_h2d[stage_buf], copy_stream_, err);
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;

    double pf_ple_ms = 0.0, pf_hc_ms = 0.0, pf_gdn_ms = 0.0, pf_qsa_ms = 0.0, pf_moe_ms = 0.0, pf_rest_ms = 0.0;
    auto pf_t0 = [&]() { return std::chrono::steady_clock::now(); };
    auto pf_add = [&](std::chrono::steady_clock::time_point t0, double& acc) {
        if (profile_) {
            std::string te;
            (void) cuda_stream_sync(stream_, te);
            acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    };

    // Measured at B=418: prefetching at the layer start stalls the host launch pipeline (dense
    // +88 ms) and wastes ~40% extra DMA on unrouted experts, while moe is ALREADY compute-bound
    // (the stage-buf ping-pong hides the H2D) — so the original B>=512 threshold stays.
    const bool enable_expert_prefetch = (batch >= 512u);

    // 2. Layer-major pass across all 40 layers (stream each missed expert ONCE per layer over PCIe!)
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = w_->layers[l];

        // Phase 10 P6: Start streaming up to n_stage_bufs*32 (64 or 128!) non-resident experts of layer `l`
        // into d_stage[0..n_stage_bufs-1] on copy_stream_ RIGHT NOW to overlap PCIe DMA with dense compute!
        uint32_t pref_gids[kMaxStageBufs][kStageHalf]{};
        uint32_t pref_n[kMaxStageBufs]{};
        int8_t pref_buf_of_e[S::kNumExperts];
        std::memset(pref_buf_of_e, -1, sizeof(pref_buf_of_e));
        if (enable_expert_prefetch) {
            uint32_t cur_b = 0u;
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = expert_to_slot_[gid];
                if (slot >= 0 && static_cast<uint32_t>(slot) < active_slots) continue;
                while (cur_b < n_stage_bufs && pref_n[cur_b] >= kStageHalf) ++cur_b;
                if (cur_b >= n_stage_bufs) break;
                const uint32_t p_idx = pref_n[cur_b]++;
                pref_gids[cur_b][p_idx] = gid;
                pref_buf_of_e[e] = static_cast<int8_t>(cur_b);
            }
            for (uint32_t b_idx = 0u; b_idx < n_stage_bufs; ++b_idx) {
                if (pref_n[b_idx] > 0u) {
                    if (!enqueue_gids_h2d(pref_gids[b_idx], pref_n[b_idx], b_idx)) return fail();
                }
            }
        }

        // Layer 1 PLE block (Phase 10 P1+P2: dequant-once + deduped NVMe + 4 batched launches/tile instead of 1,280!)
        if (l == S::kPleLayerIndex) {
            const auto tp0 = pf_t0();
            uint16_t* w_ple_k = d_w_bf16_primary;  // 32 MiB
            uint16_t* w_ple_v = d_w_bf16_extra;     // 8 MiB
            float* w32_ple_k = d_w_f32_primary;      // 64 MiB (8192 x 2048)
            float* w32_ple_v = d_w_f32_extra;        // 16 MiB (2048 x 2048)
            if (pf_f32) {
                if (!blas_.dequant_q6_to_f32(w_->ple_key_proj, w32_ple_k, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(w_->ple_val_proj, w32_ple_v, stream_, err)) return fail();
            } else {
                if (!blas_.dequant_q6_to_bf16(w_->ple_key_proj, w_ple_k, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(w_->ple_val_proj, w_ple_v, stream_, err)) return fail();
            }

            for (uint32_t off = 0; off < batch; off += T) {
                const uint32_t tc = std::min<uint32_t>(T, batch - off);
                if (!fetch_ple_batch_with_cache(ple_rows.data() + static_cast<size_t>(off) * S::kPleNumHeads, tc, h_ple, err))
                    return fail();
                if (!cuda_copy_h2d_async(d_t_ple, h_ple, static_cast<size_t>(tc) * S::kPleEmbedDim, stream_, err)) return fail();
                if (!kernels::ple_dequant_fp8(d_t_ple, w_->ple.weight_scale, d_t_tmp2048, tc * S::kPleEmbedDim, stream_, err))
                    return fail();
                if (pf_f32) {
                    if (!blas_.gemm_f32_raw(w32_ple_k, d_t_tmp2048, d_t_tmp8192, tc, S::kHcStreamDim, S::kPleEmbedDim, stream_, err))
                        return fail();
                    if (!blas_.gemm_f32_raw(w32_ple_v, d_t_tmp2048, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                             tc, S::kHiddenSize, S::kPleEmbedDim, stream_, err))
                        return fail();
                } else {
                    if (!blas_.convert_f32_to_bf16(d_t_tmp2048, d_t_x_bf16, tc * S::kPleEmbedDim, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_ple_k, d_t_x_bf16, d_t_tmp8192, tc, S::kHcStreamDim, S::kPleEmbedDim, stream_, err))
                        return fail();
                    if (!blas_.gemm_bf16_raw(w_ple_v, d_t_x_bf16, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                             tc, S::kHiddenSize, S::kPleEmbedDim, stream_, err))
                        return fail();
                }
                float* R_tile = d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
                if (!kernels::rmsnorm_per_stream(d_t_tmp8192, w_->ple_norm_key, d_t_xn,
                                                 S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                    return fail();
                if (!kernels::rmsnorm_per_stream(R_tile, w_->ple_norm_query, d_t_hc_gate,
                                                 S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                    return fail();
                if (!kernels::ple_gate_broadcast(d_t_xn, d_t_hc_gate,
                                                 d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                 d_t_tmp8192, S::kHiddenSize, S::kHcCount, stream_, err, tc))
                    return fail();
                if (!kernels::rmsnorm_per_stream(d_t_tmp8192, w_->ple_norm_conv, d_t_xn,
                                                 S::kHiddenSize, S::kHcCount, eps, stream_, err, tc))
                    return fail();
                if (!kernels::ple_dilated_conv_residual_window(d_ple_hist_, d_t_xn, w_->ple_conv1d, d_t_tmp8192,
                                                               R_tile, S::kHcStreamDim, tc, stream_, err))
                    return fail();
                if (off + tc < batch) {
                    if (!cuda_stream_sync(stream_, err)) return fail();
                }
            }
            pf_add(tp0, pf_ple_ms);
        }

        // Attn HC Read
        const auto thc0 = pf_t0();
        if (!run_hc_tiled(lw.attn_hc, /*has_inject=*/true, /*post_res_from_block_out=*/false)) return fail();
        pf_add(thc0, pf_hc_ms);

        // DFlash2 learned HC mixed-input taps (only last sliding_window tokens!)
        if (drafter_ && l > 0 && keep_taps > 0) {
            const int slot = drafter_->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!drafter_->record_tap_mixed_to(d_m_mixed + static_cast<size_t>(tap_start) * S::kHiddenSize,
                                                   d_m_taps, keep_taps, static_cast<uint32_t>(slot), stream_, err))
                    return fail();
            }
        }

        // Convert d_m_mixed [batch, 2048] to BF16 ONCE for all attention projections in this layer!
        if (!pf_f32 &&
            !blas_.convert_f32_to_bf16(d_m_mixed, d_m_mixed_bf16, batch * S::kHiddenSize, stream_, err)) return fail();

        // Attention (GDN or QSA), tiled over T with Phase 10 P1 dequant-once per layer!
        if (!lw.is_qsa) {
            const auto tg0 = pf_t0();
            uint16_t* w_qkv = d_w_bf16_primary;                                            // 32 MiB (8192 x 2048)
            uint16_t* w_z = d_w_bf16_extra;                                                 // 16 MiB (4096 x 2048)
            uint16_t* w_out = d_w_bf16_extra + static_cast<size_t>(S::kGdnValDim) * S::kHiddenSize;  // 16 MiB (2048 x 4096)
            float* w32_qkv = d_w_f32_primary;                                               // 64 MiB (8192 x 2048)
            float* w32_z = d_w_f32_extra;                                                   // 32 MiB (4096 x 2048)
            float* w32_out = d_w_f32_extra + static_cast<size_t>(S::kGdnValDim) * S::kHiddenSize;  // 32 MiB (2048 x 4096)
            if (pf_f32) {
                if (!blas_.dequant_q6_to_f32(lw.gdn_qkv, w32_qkv, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.gdn_z, w32_z, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.gdn_out, w32_out, stream_, err)) return fail();
                if (!blas_.convert_bf16_to_f32(lw.gdn_in_a, f32_gdn_in_a, 32u * S::kHiddenSize, stream_, err)) return fail();
                if (!blas_.convert_bf16_to_f32(lw.gdn_in_b, f32_gdn_in_b, 32u * S::kHiddenSize, stream_, err)) return fail();
            } else {
                if (!blas_.dequant_q6_to_bf16(lw.gdn_qkv, w_qkv, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.gdn_z, w_z, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.gdn_out, w_out, stream_, err)) return fail();
            }

            for (uint32_t off = 0; off < batch; off += T) {
                const uint32_t tc = std::min<uint32_t>(T, batch - off);
                const uint16_t* mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                const float* mx32 = d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
                if (pf_f32) {
                    if (!blas_.gemm_f32_raw(w32_qkv, mx32, d_t_tmp8192, tc, S::kGdnQkvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w32_z, mx32, d_t_tmp4096, tc, S::kGdnValDim, S::kHiddenSize, stream_, err)) return fail();
                } else {
                    if (!blas_.gemm_bf16_raw(w_qkv, mx_bf16, d_t_tmp8192, tc, S::kGdnQkvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_z, mx_bf16, d_t_tmp4096, tc, S::kGdnValDim, S::kHiddenSize, stream_, err)) return fail();
                }
                if (pf_f32) {
                    if (!blas_.gemm_f32_raw(f32_gdn_in_a, mx32, d_t_small_a, tc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                        return fail();
                    if (!blas_.gemm_f32_raw(f32_gdn_in_b, mx32, d_t_small_b, tc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                        return fail();
                } else {
                    if (!blas_.gemm_bf16_raw(lw.gdn_in_a, mx_bf16, d_t_small_a, tc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                        return fail();
                    if (!blas_.gemm_bf16_raw(lw.gdn_in_b, mx_bf16, d_t_small_b, tc, S::kGdnValHeads, S::kHiddenSize, stream_, err))
                        return fail();
                }
                if (!kernels::gdn_conv_silu_window(d_gdn_conv_hist_[gdn_idx], d_t_tmp8192, lw.gdn_conv1d, d_t_xn,
                                                   tc, S::kGdnQkvDim, nullptr, 0, 0, stream_, err))
                    return fail();
                if (!kernels::gdn_preprocess_window(d_t_xn, d_t_small_a, d_t_small_b, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                    d_t_small_a, d_t_small_b, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                    S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim, eps, stream_, err))
                    return fail();
                if (!kernels::gdn_recurrent_window(d_gdn_state_[gdn_idx], d_t_xn, d_t_small_a, d_t_small_b, d_t_tmp4096,
                                                   tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                   stream_, err, d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true))
                    return fail();
                if (pf_f32) {
                    if (!blas_.gemm_f32_raw(w32_out, d_t_tmp4096, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                             tc, S::kHiddenSize, S::kGdnValDim, stream_, err))
                        return fail();
                } else {
                    if (!blas_.convert_f32_to_bf16(d_t_tmp4096, d_t_x_bf16, tc * S::kGdnValDim, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_out, d_t_x_bf16, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                             tc, S::kHiddenSize, S::kGdnValDim, stream_, err))
                        return fail();
                }
            }
            pf_add(tg0, pf_gdn_ms);
            ++gdn_idx;
        } else {
            const auto tq0 = pf_t0();
            uint16_t* w_q = d_w_bf16_primary;  // 32 MiB (8192 x 2048)
            uint16_t* w_o = d_w_bf16_extra;     // 16 MiB (2048 x 4096)
            uint16_t* w_k = w_o + static_cast<size_t>(S::kHiddenSize) * (S::kQsaQHeads * S::kQsaHeadDim);  // 2 MiB
            uint16_t* w_v = w_k + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                      // 2 MiB
            uint16_t* w_idx = w_v + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                    // 2.5 MiB (total 22.5 MiB <= 32 MiB!)
            float* w32_q = d_w_f32_primary;      // 64 MiB (8192 x 2048)
            float* w32_o = d_w_f32_extra;        // 32 MiB (2048 x 4096)
            float* w32_k = w32_o + static_cast<size_t>(S::kHiddenSize) * (S::kQsaQHeads * S::kQsaHeadDim);  // 4 MiB
            float* w32_v = w32_k + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                       // 4 MiB
            float* w32_idx = w32_v + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                     // 5 MiB (total 109 MiB <= 128!)
            if (pf_f32) {
                if (!blas_.dequant_q6_to_f32(lw.qsa_q, w32_q, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.qsa_o, w32_o, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.qsa_k, w32_k, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.qsa_v, w32_v, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_f32(lw.idx_qk, w32_idx, stream_, err)) return fail();
            } else {
                if (!blas_.dequant_q6_to_bf16(lw.qsa_q, w_q, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.qsa_o, w_o, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.qsa_k, w_k, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.qsa_v, w_v, stream_, err)) return fail();
                if (!blas_.dequant_q6_to_bf16(lw.idx_qk, w_idx, stream_, err)) return fail();
            }

            for (uint32_t off = 0; off < batch; off += T) {
                const uint32_t tc = std::min<uint32_t>(T, batch - off);
                const int32_t cur_base = base_pos + static_cast<int32_t>(off);
                const uint16_t* mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                const float* mx32 = d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
                if (pf_f32) {
                    if (!blas_.gemm_f32_raw(w32_q, mx32, d_t_tmp8192, tc, lw.qsa_q.rows, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w32_k, mx32, d_t_tmp512_c, tc, S::kQsaKvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w32_v, mx32, d_t_tmp512_b, tc, S::kQsaKvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_f32_raw(w32_idx, mx32, d_t_tmp512, tc, S::kIdxProjOut, S::kHiddenSize, stream_, err)) return fail();
                } else {
                    if (!blas_.gemm_bf16_raw(w_q, mx_bf16, d_t_tmp8192, tc, lw.qsa_q.rows, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_k, mx_bf16, d_t_tmp512_c, tc, S::kQsaKvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_v, mx_bf16, d_t_tmp512_b, tc, S::kQsaKvDim, S::kHiddenSize, stream_, err)) return fail();
                    if (!blas_.gemm_bf16_raw(w_idx, mx_bf16, d_t_tmp512, tc, S::kIdxProjOut, S::kHiddenSize, stream_, err)) return fail();
                }
                const auto kv = kv_view(qsa_idx);
                if (!kernels::qsa_prep_qkv_rope_i8_window(d_t_tmp8192, d_t_tmp512_c, d_t_tmp512_b,
                                                          lw.qsa_q_norm, lw.qsa_k_norm, d_t_hc_gate,
                                                          nullptr, nullptr, nullptr, nullptr,
                                                          cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                          S::kQsaHeadDim, S::kQsaRopeDim, eps, w_->config.rope_theta,
                                                          stream_, err, kv, 0u, rope_delta_, d_mrope_pos3d_all))
                    return fail();
                if (!kernels::qsa_indexer_append_k_window(d_t_tmp512, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                          lw.idx_k_ln, d_idx_tail_[qsa_idx], nullptr,
                                                          cur_base, tc, S::kIdxHeadDim, S::kQsaRopeDim,
                                                          eps, w_->config.rope_theta, nullptr, 0, 0, stream_, err, kv,
                                                          0u, nullptr, rope_delta_, d_mrope_pos3d_all))
                    return fail();
                if (cur_base + static_cast<int32_t>(tc) <= budget) {
                    if (!kernels::qsa_gqa_decode_i8_gated_window(d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                                 d_t_tmp8192, d_t_tmp4096,
                                                                 cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                 S::kQsaHeadDim, stream_, err, nullptr, 0, kv))
                        return fail();
                } else {
                    if (!kernels::qsa_indexer_select_window(d_t_tmp512, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                            d_t_idx_scores, sparse_scores_stride, d_t_idx_cells,
                                                            cur_base, tc, budget,
                                                            S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                            eps, w_->config.rope_theta, stream_, err, kv,
                                                            0u, rope_delta_, d_mrope_pos3d_all))
                        return fail();
                    if (!kernels::qsa_gqa_decode_i8_gated_window(d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                                 d_t_tmp8192, d_t_tmp4096,
                                                                 cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                 S::kQsaHeadDim, stream_, err,
                                                                 d_t_idx_cells, budget, kv))
                        return fail();
                }
                if (pf_f32) {
                    if (!blas_.gemm_f32_raw(w32_o, d_t_tmp4096, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                             tc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, stream_, err))
                        return fail();
                } else {
                    if (!blas_.convert_f32_to_bf16(d_t_tmp4096, d_t_x_bf16, tc * (S::kQsaQHeads * S::kQsaHeadDim), stream_, err))
                        return fail();
                    if (!blas_.gemm_bf16_raw(w_o, d_t_x_bf16, d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                             tc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, stream_, err))
                        return fail();
                }
            }
            pf_add(tq0, pf_qsa_ms);
            ++qsa_idx;
        }

        // Attn HC Write + MLP HC Read
        const auto thc1 = pf_t0();
        if (!run_hc_tiled(lw.mlp_hc, /*has_inject=*/true, /*post_res_from_block_out=*/true)) return fail();
        pf_add(thc1, pf_hc_ms);

        // Mega-Batch Layerwise Streaming GPU MoE!
        const auto tm0 = pf_t0();
        // Convert MLP d_m_mixed to BF16 ONCE for Router + Shared Expert (sm_61 FP32 path skips it)!
        if (!pf_f32) {
            if (!blas_.convert_f32_to_bf16(d_m_mixed, d_m_mixed_bf16, batch * S::kHiddenSize, stream_, err)) return fail();
        } else {
            if (!blas_.convert_bf16_to_f32(lw.router_gate, f32_router, S::kNumExperts * S::kHiddenSize, stream_, err)) return fail();
            if (!blas_.convert_bf16_to_f32(lw.shared_expert_gate, f32_shared_gate, S::kHiddenSize, stream_, err)) return fail();
        }

        // 1. Router + top-8 tiled over T -> single D2H of all [batch, 8] ids & weights
        for (uint32_t off = 0; off < batch; off += T) {
            const uint32_t tc = std::min<uint32_t>(T, batch - off);
            const uint16_t* mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
            const float* mx32 = d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
            if (pf_f32) {
                if (!blas_.gemm_f32_raw(f32_router, mx32, d_t_small_a, tc, S::kNumExperts, S::kHiddenSize, stream_, err))
                    return fail();
            } else {
                if (!blas_.gemm_bf16_raw(lw.router_gate, mx_bf16, d_t_small_a, tc, S::kNumExperts, S::kHiddenSize, stream_, err))
                    return fail();
            }
            if (!kernels::moe_router_top8(d_t_small_a,
                                          d_m_router_ids + static_cast<size_t>(off) * S::kTopK,
                                          d_m_router_w + static_cast<size_t>(off) * S::kTopK,
                                          stream_, err, tc))
                return fail();
        }
        if (!cuda_copy_d2h_async(h_ids, d_m_router_ids, static_cast<size_t>(total_pairs_cap) * sizeof(int32_t), stream_, err))
            return fail();
        if (!cuda_copy_d2h_async(h_w, d_m_router_w, static_cast<size_t>(total_pairs_cap) * sizeof(float), stream_, err))
            return fail();
        if (!cuda_event_record(ev_router_, stream_, err)) return fail();

        // 2. Shared Expert (dequant-once + pre-converted BF16 activations, overlapping router D2H & host grouping!)
        uint16_t* w_sg = d_w_bf16_primary;                                                      // 2 MiB
        uint16_t* w_su = w_sg + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;           // 2 MiB
        uint16_t* w_sd = w_su + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;           // 2 MiB
        float* w32_sg = d_w_f32_primary;                                                          // 4 MiB
        float* w32_su = d_w_f32_primary + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize; // 4 MiB
        float* w32_sd = w32_su + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;          // 4 MiB
        if (pf_f32) {
            if (!blas_.dequant_fp8_to_f32(lw.shared_gate, w32_sg, stream_, err)) return fail();
            if (!blas_.dequant_fp8_to_f32(lw.shared_up, w32_su, stream_, err)) return fail();
            if (!blas_.dequant_fp8_to_f32(lw.shared_down, w32_sd, stream_, err)) return fail();
        } else {
            if (!blas_.dequant_fp8_to_bf16(lw.shared_gate, w_sg, stream_, err)) return fail();
            if (!blas_.dequant_fp8_to_bf16(lw.shared_up, w_su, stream_, err)) return fail();
            if (!blas_.dequant_fp8_to_bf16(lw.shared_down, w_sd, stream_, err)) return fail();
        }
        // Full-batch shared_expert_gate in ONE call!
        if (pf_f32) {
            if (!blas_.gemm_f32_raw(f32_shared_gate, d_m_mixed, d_m_shared_gate, batch, 1u, S::kHiddenSize, stream_, err))
                return fail();
        } else {
            if (!blas_.gemm_bf16_raw(lw.shared_expert_gate, d_m_mixed_bf16, d_m_shared_gate, batch, 1u, S::kHiddenSize, stream_, err))
                return fail();
        }
        for (uint32_t off = 0; off < batch; off += T) {
            const uint32_t tc = std::min<uint32_t>(T, batch - off);
            const uint16_t* mx_bf16 = d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
            const float* mx32 = d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
            if (pf_f32) {
                if (!blas_.gemm_f32_raw(w32_sg, mx32, d_t_tmp512, tc, S::kSharedInter, S::kHiddenSize, stream_, err)) return fail();
                if (!blas_.gemm_f32_raw(w32_su, mx32, d_t_tmp512_b, tc, S::kSharedInter, S::kHiddenSize, stream_, err)) return fail();
            } else {
                if (!blas_.gemm_bf16_raw(w_sg, mx_bf16, d_t_tmp512, tc, S::kSharedInter, S::kHiddenSize, stream_, err)) return fail();
                if (!blas_.gemm_bf16_raw(w_su, mx_bf16, d_t_tmp512_b, tc, S::kSharedInter, S::kHiddenSize, stream_, err)) return fail();
            }
            if (!kernels::swiglu(d_t_tmp512, d_t_tmp512_b, d_t_tmp512_c, tc * S::kSharedInter, stream_, err)) return fail();
            if (pf_f32) {
                if (!blas_.gemm_f32_raw(w32_sd, d_t_tmp512_c, d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                         tc, S::kHiddenSize, S::kSharedInter, stream_, err))
                    return fail();
            } else {
                if (!blas_.convert_f32_to_bf16(d_t_tmp512_c, d_t_x_bf16, tc * S::kSharedInter, stream_, err)) return fail();
                if (!blas_.gemm_bf16_raw(w_sd, d_t_x_bf16, d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                         tc, S::kHiddenSize, S::kSharedInter, stream_, err))
                    return fail();
            }
        }

        if (!cuda_event_sync(ev_router_, err)) return fail();

        // 3. Group all routed pairs by expert e in ascending order (contiguous PCIe DMA coalescing!)
        for (uint32_t e = 0; e < S::kNumExperts; ++e) {
            exp_toks[e].clear();
            exp_ws[e].clear();
        }
        for (uint32_t t = 0; t < batch; ++t) {
            for (uint32_t k = 0; k < S::kTopK; ++k) {
                const uint32_t e = static_cast<uint32_t>(h_ids[static_cast<size_t>(t) * S::kTopK + k]);
                const float w = h_w[static_cast<size_t>(t) * S::kTopK + k];
                exp_toks[e].push_back(t);
                exp_ws[e].push_back(w);
            }
        }

        res_waves.clear();
        miss_waves.clear();
        uint32_t u_cur = 0;
        uint32_t p_cur = 0;

        // Pack resident hit waves first
        {
            MoeWave cur{};
            cur.u0 = u_cur;
            cur.p0 = p_cur;
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                const uint32_t cnt = static_cast<uint32_t>(exp_toks[e].size());
                if (cnt == 0) continue;
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = expert_to_slot_[gid];
                if (slot < 0 || static_cast<uint32_t>(slot) >= active_slots) continue;
                prompt_hits[gid] += static_cast<float>(cnt);
                expert_session_hits_[gid] += static_cast<double>(cnt);
                stats_.expert_cache_hits += cnt;

                if (cur.nu > 0 && cur.np + cnt > kMaxWavePairs) {
                    res_waves.push_back(cur);
                    cur = MoeWave{};
                    cur.u0 = u_cur;
                    cur.p0 = p_cur;
                }
                h_all_slots[u_cur] = cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
                h_all_uoff[u_cur] = cur.np;  // 0-based within this wave's pair slice!
                h_all_ucnt[u_cur] = cnt;
                std::memcpy(h_all_ptok + p_cur, exp_toks[e].data(), cnt * sizeof(uint32_t));
                std::memcpy(h_all_pw + p_cur, exp_ws[e].data(), cnt * sizeof(float));
                ++u_cur;
                p_cur += cnt;
                ++cur.nu;
                cur.np += cnt;
            }
            if (cur.nu > 0) res_waves.push_back(cur);
        }

        // Pack prefetched miss waves (already streamed into d_stage[0..n_stage_bufs-1] during dense compute!)
        for (uint32_t b_idx = 0u; b_idx < n_stage_bufs; ++b_idx) {
            if (pref_n[b_idx] == 0u) continue;
            const size_t first_wave_idx = miss_waves.size();
            MoeWave cur{};
            cur.u0 = u_cur;
            cur.p0 = p_cur;
            cur.stage_buf = b_idx;
            cur.prefetched = true;
            cur.h2d_enqueued = true;
            for (uint32_t pi = 0u; pi < pref_n[b_idx]; ++pi) {
                const uint32_t gid = pref_gids[b_idx][pi];
                const uint32_t e = gid - l * S::kNumExperts;
                const uint32_t cnt = static_cast<uint32_t>(exp_toks[e].size());
                if (cnt == 0u) continue;
                prompt_hits[gid] += static_cast<float>(cnt);
                expert_session_hits_[gid] += static_cast<double>(cnt);
                stats_.expert_cache_misses += cnt;

                if (cur.nu > 0u && cur.np + cnt > kMaxWavePairs) {
                    cur.last_for_buf = false;
                    miss_waves.push_back(cur);
                    cur = MoeWave{};
                    cur.u0 = u_cur;
                    cur.p0 = p_cur;
                    cur.stage_buf = b_idx;
                    cur.prefetched = true;
                    cur.first_for_buf = false;
                    cur.h2d_enqueued = true;
                }
                h_all_slots[u_cur] = d_stage[b_idx] + static_cast<uint64_t>(pi) * S::kExpertSlotBytes;
                h_all_uoff[u_cur] = cur.np;
                h_all_ucnt[u_cur] = cnt;
                std::memcpy(h_all_ptok + p_cur, exp_toks[e].data(), cnt * sizeof(uint32_t));
                std::memcpy(h_all_pw + p_cur, exp_ws[e].data(), cnt * sizeof(float));
                ++u_cur;
                p_cur += cnt;
                ++cur.nu;
                cur.np += cnt;
            }
            if (cur.nu > 0u) {
                cur.last_for_buf = true;
                miss_waves.push_back(cur);
            } else if (miss_waves.size() > first_wave_idx) {
                miss_waves.back().last_for_buf = true;
            }
        }

        // Pack remaining non-prefetched missed expert waves alternating stage_buf 0, 1, 0, 1...
        {
            uint32_t rem_wave_seq = 0u;
            MoeWave cur{};
            cur.u0 = u_cur;
            cur.p0 = p_cur;
            cur.stage_buf = 0u;
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                if (pref_buf_of_e[e] >= 0) continue;
                const uint32_t cnt = static_cast<uint32_t>(exp_toks[e].size());
                if (cnt == 0) continue;
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = expert_to_slot_[gid];
                if (slot >= 0 && static_cast<uint32_t>(slot) < active_slots) continue;
                prompt_hits[gid] += static_cast<float>(cnt);
                expert_session_hits_[gid] += static_cast<double>(cnt);
                stats_.expert_cache_misses += cnt;

                if (cur.nu > 0 && (cur.nu >= kStageHalf || cur.np + cnt > kMaxWavePairs)) {
                    miss_waves.push_back(cur);
                    ++rem_wave_seq;
                    cur = MoeWave{};
                    cur.u0 = u_cur;
                    cur.p0 = p_cur;
                    cur.stage_buf = rem_wave_seq % n_stage_bufs;
                }
                h_all_slots[u_cur] = d_stage[cur.stage_buf] + static_cast<uint64_t>(cur.nu) * S::kExpertSlotBytes;
                h_all_uoff[u_cur] = cur.np;
                h_all_ucnt[u_cur] = cnt;
                cur.gids[cur.nu] = gid;
                std::memcpy(h_all_ptok + p_cur, exp_toks[e].data(), cnt * sizeof(uint32_t));
                std::memcpy(h_all_pw + p_cur, exp_ws[e].data(), cnt * sizeof(float));
                ++u_cur;
                p_cur += cnt;
                ++cur.nu;
                cur.np += cnt;
            }
            if (cur.nu > 0) miss_waves.push_back(cur);
        }

        // 4. Upload ALL metadata for this layer in ONE H2D copy on stream_, AND kick off any free stage_bufs on copy_stream_!
        if (!cuda_copy_h2d_async(d_m_g_meta, h_meta, meta_total_bytes, stream_, err)) return fail();
        // If a stage_buf was NOT prefetched at layer start, kick off its first non-prefetched wave immediately!
        for (uint32_t b_idx = 0u; b_idx < n_stage_bufs; ++b_idx) {
            if (pref_n[b_idx] > 0u) continue;
            for (auto& mw : miss_waves) {
                if (!mw.h2d_enqueued && mw.stage_buf == b_idx) {
                    if (!enqueue_gids_h2d(mw.gids.data(), mw.nu, b_idx)) return fail();
                    mw.h2d_enqueued = true;
                    break;
                }
            }
        }

        bool out_zeroed = false;
        bool x_f16_ready = false;

        // 5. Run ALL resident hit waves on stream_ (overlapped with PCIe DMA!)
        for (const auto& rw : res_waves) {
            if (pf_f32) {
                if (!ops::nvfp4_experts_batch_grouped_q8(d_all_slots + rw.u0, d_all_uoff + rw.u0, d_all_ucnt + rw.u0, rw.nu,
                                                         d_all_ptok + rw.p0, d_all_pw + rw.p0,
                                                         d_m_mixed, d_m_x_q8, d_m_x_sc, d_m_inter_q8, d_m_inter_sc,
                                                         d_m_block_out, batch, S::kHiddenSize, S::kMoeInter,
                                                         S::kGateDataOff, S::kGateScaleOff,
                                                         S::kUpDataOff, S::kUpScaleOff,
                                                         S::kDownDataOff, S::kDownScaleOff,
                                                         S::kMetaOff, stream_, err,
                                                         /*zero_out=*/!out_zeroed,
                                                         /*x_q8_ready=*/x_f16_ready)) {
                    return fail();
                }
            } else if (!ops::nvfp4_experts_batch_grouped(d_all_slots + rw.u0, d_all_uoff + rw.u0, d_all_ucnt + rw.u0, rw.nu,
                                                  d_all_ptok + rw.p0, d_all_pw + rw.p0,
                                                  d_m_mixed, d_m_moe_inter, d_m_block_out,
                                                  batch, S::kHiddenSize, S::kMoeInter,
                                                  S::kGateDataOff, S::kGateScaleOff,
                                                  S::kUpDataOff, S::kUpScaleOff,
                                                  S::kDownDataOff, S::kDownScaleOff,
                                                  S::kMetaOff, stream_, err,
                                                  /*zero_out=*/!out_zeroed,
                                                  /*x_f16_dev=*/d_m_mixed_f16,
                                                  /*x_f16_ready=*/x_f16_ready)) {
                return fail();
            }
            out_zeroed = true;
            x_f16_ready = true;
        }

        // 6. Multi-buffered ping-pong miss waves: as soon as stage_buf finishes compute, immediately stream next wave for that buf!
        bool buf_comp_recorded[kMaxStageBufs]{};
        for (size_t wi = 0; wi < miss_waves.size(); ++wi) {
            auto& mw = miss_waves[wi];
            if (mw.first_for_buf) {
                if (!cuda_stream_wait_event(stream_, ev_h2d[mw.stage_buf], err)) return fail();
            }
            if (pf_f32) {
                if (!ops::nvfp4_experts_batch_grouped_q8(d_all_slots + mw.u0, d_all_uoff + mw.u0, d_all_ucnt + mw.u0, mw.nu,
                                                         d_all_ptok + mw.p0, d_all_pw + mw.p0,
                                                         d_m_mixed, d_m_x_q8, d_m_x_sc, d_m_inter_q8, d_m_inter_sc,
                                                         d_m_block_out, batch, S::kHiddenSize, S::kMoeInter,
                                                         S::kGateDataOff, S::kGateScaleOff,
                                                         S::kUpDataOff, S::kUpScaleOff,
                                                         S::kDownDataOff, S::kDownScaleOff,
                                                         S::kMetaOff, stream_, err,
                                                         /*zero_out=*/!out_zeroed,
                                                         /*x_q8_ready=*/x_f16_ready)) {
                    return fail();
                }
            } else if (!ops::nvfp4_experts_batch_grouped(d_all_slots + mw.u0, d_all_uoff + mw.u0, d_all_ucnt + mw.u0, mw.nu,
                                                  d_all_ptok + mw.p0, d_all_pw + mw.p0,
                                                  d_m_mixed, d_m_moe_inter, d_m_block_out,
                                                  batch, S::kHiddenSize, S::kMoeInter,
                                                  S::kGateDataOff, S::kGateScaleOff,
                                                  S::kUpDataOff, S::kUpScaleOff,
                                                  S::kDownDataOff, S::kDownScaleOff,
                                                  S::kMetaOff, stream_, err,
                                                  /*zero_out=*/!out_zeroed,
                                                  /*x_f16_dev=*/d_m_mixed_f16,
                                                  /*x_f16_ready=*/x_f16_ready)) {
                return fail();
            }
            if (mw.last_for_buf) {
                if (!cuda_event_record(ev_comp[mw.stage_buf], stream_, err)) return fail();
                buf_comp_recorded[mw.stage_buf] = true;
                // Immediately enqueue the next unqueued wave targeting this freed stage_buf!
                for (size_t nj = wi + 1u; nj < miss_waves.size(); ++nj) {
                    if (!miss_waves[nj].h2d_enqueued && miss_waves[nj].stage_buf == mw.stage_buf) {
                        if (!cuda_stream_wait_event(copy_stream_, ev_comp[mw.stage_buf], err)) return fail();
                        if (!enqueue_gids_h2d(miss_waves[nj].gids.data(), miss_waves[nj].nu, mw.stage_buf)) return fail();
                        miss_waves[nj].h2d_enqueued = true;
                        break;
                    }
                }
            }
            out_zeroed = true;
            x_f16_ready = true;
        }
        // Make copy_stream_ wait for this layer's last compute on every used stage_buf before next layer prefetches!
        for (uint32_t b_idx = 0u; b_idx < n_stage_bufs; ++b_idx) {
            if (buf_comp_recorded[b_idx]) {
                if (!cuda_stream_wait_event(copy_stream_, ev_comp[b_idx], err)) return fail();
            }
        }

        // 7. Add gated shared expert + MLP HC Write across all `batch` tokens!
        if (!kernels::add_gated_shared_batch(d_m_block_out, d_m_shared_out, d_m_shared_gate, nullptr,
                                             0xFFFFFFFFu, 0u, S::kHiddenSize, batch, stream_, err))
            return fail();
        if (!kernels::gr_post_residual(d_m_R, d_m_block_out, d_m_hc_inject, S::kHiddenSize, S::kHcCount, stream_, err, batch))
            return fail();
        pf_add(tm0, pf_moe_ms);

        // Fallback tap if target_layer_ids includes final layer
        if (drafter_ && l + 1u == S::kNumLayers && keep_taps > 0) {
            const int slot = drafter_->tap_slot(l);
            if (slot >= 0) {
                // Only needed if a custom drafter taps layer 39 (Qwen4-DFlash2 taps 19,23,27,31,35)
                if (!drafter_->record_tap(d_m_R + static_cast<size_t>(tap_start) * S::kHcStreamDim,
                                          std::min<uint32_t>(keep_taps, 32u), static_cast<uint32_t>(slot), stream_, err))
                    return fail();
            }
        }
    }

    // 3. Commit DFlash2 taps in 32-token slices (100% bit-exact sliding-window KV ring!)
    if (drafter_ && keep_taps > 0) {
        for (uint32_t off = 0; off < keep_taps; off += 32u) {
            const uint32_t cnt = std::min<uint32_t>(32u, keep_taps - off);
            if (!drafter_->commit_from_taps(d_m_taps + static_cast<size_t>(off) * NT * S::kHiddenSize,
                                            cnt, base_pos + static_cast<int32_t>(tap_start + off), stream_, err))
                return fail();
        }
    }

    // 4. Final logits for the last token if requested
    if (compute_last_logits) {
        const float* last_R = d_m_R + static_cast<size_t>(batch - 1u) * S::kHcStreamDim;
        const auto& hc = w_->final_hc_mixer;
        if (!kernels::rmsnorm_per_stream(last_R, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, stream_, err)) return fail();
        if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, stream_, err)) return fail();
        if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, stream_, err)) return fail();
        if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, stream_, err)) return fail();
        if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, stream_, err)) return fail();
        if (!ops::gemv_q6(w_->lm_head, d_mixed_, d_logits_, stream_, err)) return fail();
    }

    // 5. Restore / prompt-seed borrowed tail expert slots (~16-30 ms over PCIe, 0 ms extra TTFT!)
    //    Deferred between >4K chunks: the next chunk immediately re-borrows the same tail slots, so
    //    the ~60 ms PCIe round-trip only runs once (after the LAST chunk, with its prompt seeding).
    const auto tr0 = pf_t0();
    if (!defer_restore) {
        if (!restore_borrowed_slots(err, /*apply_prompt_seed=*/true)) return false;
    } else {
        // Record the low-water line: slot_to_expert_ above this index maps scratch-overwritten
        // VRAM until the final restore; the next chunk clamps its active_slots to it.
        deferred_active_slots_ = active_slots;
        if (!cuda_stream_sync(stream_, err)) return false;
        if (!cuda_stream_sync(copy_stream_, err)) return false;
        if (!blas_.set_workspace(nullptr, 0, err)) return false;
    }
    pf_add(tr0, pf_rest_ms);
    if (profile_) {
        std::fprintf(stderr,
                     "[prefill-gpu B=%u borrow=%u streamed=%.2fGB] ple=%.1fms hc=%.1fms gdn=%.1fms qsa=%.1fms moe=%.1fms restore=%.1fms\n",
                     batch, n_borrow, static_cast<double>(total_streamed_bytes) / 1e9,
                     pf_ple_ms, pf_hc_ms, pf_gdn_ms, pf_qsa_ms, pf_moe_ms, pf_rest_ms);
    }

    pos_ += static_cast<int32_t>(batch);
    const size_t old_hist = history_tokens_.size();
    history_tokens_.insert(history_tokens_.end(), token_ids, token_ids + batch);
    ngram_index_range(old_hist, history_tokens_.size());
    return true;
}

bool Qwen4Engine::forward_batch(const int32_t* token_ids,
                                uint32_t count,
                                bool compute_last_logits,
                                std::string& err,
                                CancelCheck cancel,
                                bool* out_cancelled) {
    if (out_cancelled) *out_cancelled = false;
    auto check_cancelled = [&]() -> bool {
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return true;
        }
        return false;
    };
    if (check_cancelled()) return false;

    // Auto-select full 248K draft vocab for non-ASCII / multilingual prompts, 32K + dynamic 512-token supplement otherwise!
    if (drafter_) {
        uint32_t high_toks = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (token_ids[i] >= 81920 && token_ids[i] < 248044) ++high_toks;
        }
        if (const char* env_v = std::getenv("EXTENSA_DRAFT_VOCAB")) {
            const int v = std::atoi(env_v);
            if (v >= 0 && v <= 248320) drafter_->set_draft_vocab_limit(static_cast<uint32_t>(v));
        } else if (high_toks >= 48u && high_toks * 10u >= count) {
            drafter_->set_draft_vocab_limit(0u);  // full 248K for genuinely non-ASCII / multilingual prompts
        } else if (pos_ == 0) {
            drafter_->set_draft_vocab_limit(81920u);
        }
        drafter_->add_supplement_tokens(token_ids, count);
    }

    // Layerwise PCIe streaming GPU prefill for prompts >= 96 tokens (1,000-2,500+ tok/s vs ~220 tok/s!)
    uint32_t gpu_prefill_min = 96u;
    if (const char* env_m = std::getenv("EXTENSA_GPU_PREFILL_MIN")) {
        const int v = std::atoi(env_m);
        gpu_prefill_min = (v <= 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(v);
    }
    if (count >= gpu_prefill_min && w_->pinned_experts.host_base() != nullptr && active_expert_slots_ >= 320u) {
        constexpr uint32_t kMaxMega = 4096u;
        uint32_t off = 0;
        while (off < count) {
            if (check_cancelled()) {
                // A previous chunk may have deferred its tail-slot restore; flush before bailing.
                if (!flush_deferred_borrowed_slots(err)) return false;
                return false;
            }
            const uint32_t rem = count - off;
            const uint32_t chunk = std::min<uint32_t>(kMaxMega, rem);
            const bool is_last = (off + chunk == count);
            // Defer the restore only when the NEXT chunk also runs the GPU prefill path; a
            // forward_chunk tail (rem - chunk < gpu_prefill_min) needs the cache intact.
            const bool next_uses_gpu_pf = (!is_last && (rem - chunk) >= gpu_prefill_min);
            if (chunk >= gpu_prefill_min) {
                if (!forward_prefill_gpu(token_ids + off, chunk, is_last && compute_last_logits, err,
                                         cancel, out_cancelled, nullptr, nullptr, 0u, nullptr,
                                         /*defer_restore=*/next_uses_gpu_pf)) {
                    return false;
                }
            } else {
                uint32_t sub = 0;
                while (sub < chunk) {
                    if (check_cancelled()) return false;
                    const uint32_t c = std::min<uint32_t>(kMaxDecodeChunk, chunk - sub);
                    if (!forward_chunk(token_ids + off + sub, c, is_last && (sub + c == chunk) && compute_last_logits, err))
                        return false;
                    sub += c;
                }
            }
            off += chunk;
        }
        return true;
    }

    uint32_t off = 0;
    while (off < count) {
        if (check_cancelled()) return false;
        const uint32_t chunk = std::min<uint32_t>(kMaxDecodeChunk, count - off);
        const bool is_last = (off + chunk == count);
        if (!forward_chunk(token_ids + off, chunk, is_last && compute_last_logits, err)) return false;
        off += chunk;
    }
    return true;
}

bool Qwen4Engine::prefill_cached(const std::vector<int32_t>& prompt_ids,
                                 uint32_t& out_cached_tokens,
                                 std::string& err,
                                 uint32_t sys_prefix_hint,
                                 const std::vector<uint32_t>& extra_ckpt_hints,
                                 CancelCheck cancel,
                                 bool* out_cancelled) {
    out_cached_tokens = 0;
    if (out_cancelled) *out_cancelled = false;
    if (prompt_ids.empty()) {
        err = "empty prompt";
        return false;
    }
    if (cancel.is_cancelled()) {
        if (out_cancelled) *out_cancelled = true;
        err = "cancelled";
        return false;
    }

    // Build sorted unique intermediate checkpoint boundaries (system prompt + multi-turn boundaries)
    std::vector<uint32_t> ckpt_bounds;
    if (sys_prefix_hint >= 8u && sys_prefix_hint < prompt_ids.size()) {
        ckpt_bounds.push_back(sys_prefix_hint);
    }
    for (uint32_t h : extra_ckpt_hints) {
        if (h >= 32u && h < prompt_ids.size()) ckpt_bounds.push_back(h);
    }
    std::sort(ckpt_bounds.begin(), ckpt_bounds.end());
    ckpt_bounds.erase(std::unique(ckpt_bounds.begin(), ckpt_bounds.end()), ckpt_bounds.end());

    auto prefill_tail_with_checkpoints = [&](size_t start_off) -> bool {
        // Checkpoint at each meaningful turn/system boundary (>= 128 new tokens apart so we don't micro-split GPU prefill!)
        for (uint32_t bound : ckpt_bounds) {
            if (bound <= start_off || bound >= prompt_ids.size()) continue;
            const bool is_sys = (bound == sys_prefix_hint);
            if (!is_sys && (bound - start_off) < 128u) continue;
            if (cancel.is_cancelled()) {
                if (out_cancelled) *out_cancelled = true;
                err = "cancelled";
                return false;
            }
            if (!forward_batch(prompt_ids.data() + start_off,
                               static_cast<uint32_t>(bound - start_off),
                               /*compute_last_logits=*/false, err, cancel, out_cancelled)) {
                return false;
            }
            if (!save_checkpoint_entry(err)) return false;
            start_off = bound;
        }
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return false;
        }
        const uint32_t rem = static_cast<uint32_t>(prompt_ids.size() - start_off);
        if (!forward_batch(prompt_ids.data() + start_off, rem, /*compute_last_logits=*/true, err,
                           cancel, out_cancelled)) {
            return false;
        }
        // Snapshot the completed prompt BEFORE thinking/generation tokens diverge!
        if (rem >= 32u) {
            if (!save_checkpoint_entry(err)) return false;
        }
        return true;
    };

    // 1. Check exact live continuation (zero-copy instant continuation!)
    if (!has_multimodal_history_ && !history_tokens_.empty() && prompt_ids.size() > history_tokens_.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), prompt_ids.begin())) {
        out_cached_tokens = static_cast<uint32_t>(history_tokens_.size());
        radix_cache_.record_hit(out_cached_tokens);
        return prefill_tail_with_checkpoints(out_cached_tokens);
    }

    // 2. Auto-park the current live chat into the Radix Tree before switching away (~1-5 ms with KV page dedup!)
    if (!has_multimodal_history_ && history_tokens_.size() >= 16u) {
        if (!save_checkpoint_entry(err)) return false;
    }

    // 3. O(prompt_len) Radix Tree longest-prefix lookup across all cached conversation branches!
    if (PrefixCheckpoint* best = radix_cache_.find_longest_prefix(prompt_ids, /*allow_exact=*/false)) {
        if (!restore_checkpoint_entry(*best, err)) return false;
        out_cached_tokens = static_cast<uint32_t>(best->tokens.size());
        radix_cache_.record_hit(out_cached_tokens);
        return prefill_tail_with_checkpoints(out_cached_tokens);
    }

    // 4. Cold start: reset, infer system boundary if omitted, and prefill into Radix Tree!
    radix_cache_.record_miss();
    if (!reset(err)) return false;
    if (sys_prefix_hint == 0) {
        for (size_t i = 0; i + 1 < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == Qwen4A3BShape::kEosTokenId) {
                sys_prefix_hint = static_cast<uint32_t>(i + 1);
                ckpt_bounds.insert(ckpt_bounds.begin(), sys_prefix_hint);
                break;
            }
        }
    }
    return prefill_tail_with_checkpoints(0);
}

bool Qwen4Engine::encode_images(const std::vector<PreprocessedImage>& images,
                                VisionEmbeddingBatch& out,
                                std::string& err) {
    using S = Qwen4A3BShape;
    out = VisionEmbeddingBatch{};
    if (images.empty()) return true;
    if (!vision_.is_available()) {
        err = "this checkpoint does not include Qwen4 vision weights";
        return false;
    }

    uint32_t total_patches = 0;
    for (const auto& im : images) total_patches += im.grid.num_patches();
    const uint64_t need_bytes = vision_.estimate_workspace_bytes(total_patches);
    const uint32_t n_slots = active_expert_slots_;
    const uint32_t n_borrow = static_cast<uint32_t>((need_bytes + S::kExpertSlotBytes - 1ull) / S::kExpertSlotBytes);

    // Drain any in-flight promotions before touching tail expert slots!
    if (!drain_round_promotions(/*blocking=*/true, err)) return false;
    if (!cuda_stream_sync(copy_stream_, err)) return false;
    for (auto& ps : promo_ring_) {
        if (ps.active) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
                device_expert_map_dirty_ = true;
            }
            ps.active = false;
        }
    }
    if (!cuda_stream_sync(stream_, err)) return false;

    uint8_t* cache_base = w_->expert_cache_vram.base();
    const uint8_t* host_base = w_->pinned_experts.host_base();

    if (cache_base != nullptr && host_base != nullptr && n_borrow + 64u <= n_slots) {
        const uint32_t active_slots = n_slots - n_borrow;
        uint8_t* borrow_base = cache_base + static_cast<uint64_t>(active_slots) * S::kExpertSlotBytes;
        const uint64_t borrow_bytes = static_cast<uint64_t>(n_borrow) * S::kExpertSlotBytes;

        const bool ok = vision_.encode_images(images, out, &blas_, stream_, copy_stream_, borrow_base, borrow_bytes, err);

        // Always restore borrowed tail expert slots so text-only/decode VRAM expert cache is 100% preserved!
        std::string rerr;
        bool restore_ok = true;
        if (w_->pinned_experts.is_file_backed()) {
            for (uint32_t s = active_slots; s < n_slots; ++s) {
                const int32_t gid = slot_to_expert_[s];
                if (gid >= 0) {
                    w_->pinned_experts.advise_willneed(static_cast<uint64_t>(gid) * S::kExpertSlotBytes,
                                                       S::kExpertSlotBytes);
                }
            }
        }
        for (uint32_t s = active_slots; s < n_slots; ++s) {
            const int32_t gid = slot_to_expert_[s];
            if (gid >= 0) {
                const uint8_t* src_host = host_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * S::kExpertSlotBytes;
                if (!cuda_copy_h2d_async(dst_vram, src_host, S::kExpertSlotBytes, copy_stream_, rerr)) {
                    restore_ok = false;
                    break;
                }
            }
        }
        if (restore_ok) restore_ok = cuda_stream_sync(copy_stream_, rerr);
        if (!ok) return false;
        if (!restore_ok) {
            err = rerr;
            return false;
        }
        return true;
    }

    // Fallback: transient VRAM allocation (e.g. when expert cache is tiny or disabled).
    return vision_.encode_images(images, out, &blas_, stream_, copy_stream_, nullptr, 0, err);
}

bool Qwen4Engine::forward_multimodal_batch(const int32_t* token_ids,
                                           uint32_t count,
                                           const uint16_t* vision_embs_bf16,
                                           uint32_t vision_emb_count,
                                           const std::vector<RopePos3D>& full_pos3d,
                                           int32_t rope_delta_after,
                                           bool compute_last_logits,
                                           std::string& err,
                                           CancelCheck cancel,
                                           bool* out_cancelled) {
    if (out_cancelled) *out_cancelled = false;
    auto check_cancelled = [&]() -> bool {
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return true;
        }
        return false;
    };
    if (check_cancelled()) return false;
    if (count == 0u) return true;
    if (full_pos3d.size() < static_cast<size_t>(pos_) + count) {
        err = "full_pos3d shorter than target KV range";
        return false;
    }

    // Upload compact 3D mRoPE table [total_len, 3] (48 KiB for 4K tokens) into a transient VRAM buffer.
    std::vector<int32_t> flat_pos3d(full_pos3d.size() * 3u);
    for (size_t i = 0; i < full_pos3d.size(); ++i) {
        flat_pos3d[i * 3u + 0u] = full_pos3d[i].t;
        flat_pos3d[i * 3u + 1u] = full_pos3d[i].h;
        flat_pos3d[i * 3u + 2u] = full_pos3d[i].w;
    }
    VramArena mrope_arena;
    const uint64_t pos_bytes = static_cast<uint64_t>(flat_pos3d.size()) * sizeof(int32_t);
    if (!mrope_arena.init(align_up(pos_bytes, 256ull), err)) return false;
    auto* d_pos3d = reinterpret_cast<int32_t*>(mrope_arena.base());
    if (!cuda_copy_h2d_async(d_pos3d, flat_pos3d.data(), pos_bytes, stream_, err)) return false;

    if (drafter_) {
        drafter_->add_supplement_tokens(token_ids, count);
    }

    uint32_t vision_cursor = 0;
    uint32_t gpu_prefill_min = 96u;
    if (const char* env_m = std::getenv("EXTENSA_GPU_PREFILL_MIN")) {
        const int v = std::atoi(env_m);
        gpu_prefill_min = (v <= 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(v);
    }

    bool ok = true;
    if (count >= gpu_prefill_min && w_->pinned_experts.host_base() != nullptr && active_expert_slots_ >= 320u) {
        constexpr uint32_t kMaxMega = 4096u;
        uint32_t off = 0;
        while (off < count) {
            if (check_cancelled()) { ok = false; break; }
            const uint32_t rem = count - off;
            const uint32_t chunk = std::min<uint32_t>(kMaxMega, rem);
            const bool is_last = (off + chunk == count);
            if (chunk >= gpu_prefill_min) {
                if (!forward_prefill_gpu(token_ids + off, chunk, is_last && compute_last_logits, err,
                                         cancel, out_cancelled,
                                         vision_embs_bf16, &vision_cursor, vision_emb_count, d_pos3d)) {
                    ok = false;
                    break;
                }
            } else {
                uint32_t sub = 0;
                while (sub < chunk) {
                    if (check_cancelled()) { ok = false; break; }
                    const uint32_t c = std::min<uint32_t>(kMaxDecodeChunk, chunk - sub);
                    if (!forward_chunk(token_ids + off + sub, c, is_last && (sub + c == chunk) && compute_last_logits,
                                       err, false, false, nullptr, nullptr, nullptr, 0u, 0u,
                                       vision_embs_bf16, &vision_cursor, vision_emb_count, d_pos3d)) {
                        ok = false;
                        break;
                    }
                    sub += c;
                }
                if (!ok) break;
            }
            off += chunk;
        }
    } else {
        uint32_t off = 0;
        while (off < count) {
            if (check_cancelled()) { ok = false; break; }
            const uint32_t chunk = std::min<uint32_t>(kMaxDecodeChunk, count - off);
            const bool is_last = (off + chunk == count);
            if (!forward_chunk(token_ids + off, chunk, is_last && compute_last_logits, err,
                               false, false, nullptr, nullptr, nullptr, 0u, 0u,
                               vision_embs_bf16, &vision_cursor, vision_emb_count, d_pos3d)) {
                ok = false;
                break;
            }
            off += chunk;
        }
    }

    // Sync before mrope_arena goes out of scope so no kernel reads freed d_pos3d.
    std::string serr;
    if (!cuda_stream_sync(stream_, serr)) {
        if (ok) { err = serr; ok = false; }
    }
    if (!ok) return false;

    if (vision_cursor != vision_emb_count) {
        err = "vision embedding count mismatch: consumed " + std::to_string(vision_cursor) + " of " +
              std::to_string(vision_emb_count);
        return false;
    }
    rope_delta_ = rope_delta_after;
    has_multimodal_history_ = true;
    return true;
}

bool Qwen4Engine::prefill_multimodal_cached(const std::vector<int32_t>& unexpanded_prompt_ids,
                                            const std::vector<RgbImage>& images,
                                            std::vector<int32_t>& out_expanded_ids,
                                            uint32_t& out_cached_tokens,
                                            std::string& err,
                                            uint32_t sys_prefix_hint,
                                            CancelCheck cancel,
                                            bool* out_cancelled) {
    out_cached_tokens = 0;
    if (out_cancelled) *out_cancelled = false;
    if (images.empty()) {
        out_expanded_ids = unexpanded_prompt_ids;
        return prefill_cached(out_expanded_ids, out_cached_tokens, err, sys_prefix_hint, {}, cancel, out_cancelled);
    }
    if (!vision_.is_available()) {
        err = "this checkpoint does not include Qwen4 vision weights";
        return false;
    }

    // Compute a safe per-image max_pixels cap fitting BOTH max_ctx_ and available borrowed VRAM.
    const auto& vcfg = vision_.config();
    const uint64_t ms = vcfg.spatial_merge_size;
    const uint64_t px_per_tok = static_cast<uint64_t>(vcfg.patch_size) * vcfg.patch_size * ms * ms;  // 1024
    const uint64_t ctx_tok_budget = std::max<uint64_t>(64ull, (static_cast<uint64_t>(max_ctx_) / 2ull) / images.size());
    uint64_t max_px_cap = std::min<uint64_t>(vcfg.max_pixels, ctx_tok_budget * px_per_tok);
    // Keep peak vision workspace comfortably inside borrowed VRAM (up to ~4 MP / 4096 vision tokens per request)
    const uint64_t avail_vram = (active_expert_slots_ > 128u)
        ? (static_cast<uint64_t>(active_expert_slots_ - 64u) * Qwen4A3BShape::kExpertSlotBytes)
        : (256ull << 20);
    // ~42 KB/patch + 164 MiB weights/workspace -> derive safe total patch budget
    const uint64_t usable_act = (avail_vram > (180ull << 20)) ? (avail_vram - (180ull << 20)) : (64ull << 20);
    const uint64_t max_total_patches = std::clamp<uint64_t>(usable_act / 43008ull, 256ull, 16384ull);
    const uint64_t vram_px_per_img = std::max<uint64_t>(vcfg.min_pixels,
                                                        (max_total_patches / images.size()) * vcfg.patch_size * vcfg.patch_size);
    max_px_cap = std::min<uint64_t>(max_px_cap, vram_px_per_img);

    std::vector<PreprocessedImage> preproc(images.size());
    std::vector<ImageGridTHW> grids(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        if (!preprocess_image(images[i], vcfg, preproc[i], err, max_px_cap)) return false;
        grids[i] = preproc[i].grid;
    }

    out_expanded_ids = unexpanded_prompt_ids;
    if (!expand_image_pads(out_expanded_ids, grids, vcfg, err)) return false;
    if (out_expanded_ids.empty() || out_expanded_ids.size() >= max_ctx_) {
        err = "multimodal prompt empty or exceeds context length (" + std::to_string(out_expanded_ids.size()) +
              " >= " + std::to_string(max_ctx_) + ")";
        return false;
    }

    std::vector<RopePos3D> full_pos3d;
    int32_t rope_delta = 0;
    if (!compute_mrope_positions(out_expanded_ids, grids, vcfg, full_pos3d, rope_delta, err)) return false;

    // Encode all images on GPU using borrowed tail slots (zero permanent VRAM impact!)
    const auto tv0 = std::chrono::steady_clock::now();
    VisionEmbeddingBatch vbatch;
    if (!encode_images(preproc, vbatch, err)) return false;
    const double tv_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
    std::fprintf(stderr, "[extensa] vision: %zu image(s), %u vision tokens encoded on GPU in %.2fs\n",
                 images.size(), vbatch.total_tokens, tv_sec);

    // Only reuse pure-text prefix strictly before the first vision token (never cache across image pads!).
    size_t first_vision_idx = out_expanded_ids.size();
    for (size_t i = 0; i < out_expanded_ids.size(); ++i) {
        if (out_expanded_ids[i] == vcfg.vision_start_token_id || out_expanded_ids[i] == vcfg.image_token_id) {
            first_vision_idx = i;
            break;
        }
    }

    // Park prior text-only chat if any
    if (!has_multimodal_history_ && history_tokens_.size() >= 16u) {
        if (!save_checkpoint_entry(err)) return false;
    }

    size_t start_off = 0;
    if (first_vision_idx > 0) {
        std::vector<int32_t> text_prefix(out_expanded_ids.begin(),
                                         out_expanded_ids.begin() + static_cast<ptrdiff_t>(first_vision_idx));
        if (!has_multimodal_history_ && !history_tokens_.empty() && history_tokens_.size() <= first_vision_idx &&
            std::equal(history_tokens_.begin(), history_tokens_.end(), text_prefix.begin())) {
            start_off = history_tokens_.size();
            out_cached_tokens = static_cast<uint32_t>(start_off);
            radix_cache_.record_hit(out_cached_tokens);
        } else if (PrefixCheckpoint* best = radix_cache_.find_longest_prefix(text_prefix, /*allow_exact=*/true)) {
            if (!restore_checkpoint_entry(*best, err)) return false;
            start_off = best->tokens.size();
            out_cached_tokens = static_cast<uint32_t>(start_off);
            radix_cache_.record_hit(out_cached_tokens);
        } else {
            radix_cache_.record_miss();
            if (!reset(err)) return false;
            if (sys_prefix_hint >= 8u && sys_prefix_hint <= first_vision_idx) {
                if (!forward_batch(out_expanded_ids.data(), sys_prefix_hint, /*compute_last_logits=*/false,
                                   err, cancel, out_cancelled)) {
                    return false;
                }
                if (!save_checkpoint_entry(err)) return false;
                start_off = sys_prefix_hint;
            }
        }
    } else {
        radix_cache_.record_miss();
        if (!reset(err)) return false;
    }

    const uint32_t rem = static_cast<uint32_t>(out_expanded_ids.size() - start_off);
    return forward_multimodal_batch(out_expanded_ids.data() + start_off, rem,
                                    vbatch.embeddings_bf16.data(), vbatch.total_tokens,
                                    full_pos3d, rope_delta, /*compute_last_logits=*/true,
                                    err, cancel, out_cancelled);
}

bool Qwen4Engine::copy_logits_to_host(std::vector<float>& out_logits, std::string& err) {
    out_logits.resize(Qwen4A3BShape::kVocabSize);
    if (!cuda_copy_d2h_async(out_logits.data(), d_logits_, out_logits.size() * sizeof(float), stream_, err)) return false;
    return cuda_stream_sync(stream_, err);
}

bool Qwen4Engine::sample_next(const SamplingParams& params,
                              const std::vector<int32_t>& recent_tokens,
                              int32_t& out_token,
                              std::string& err,
                              const server::JsonGrammarRunner* grammar,
                              server::ToolChoiceRunner* tool_choice) {
    using S = Qwen4A3BShape;
    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr &&
                            tool_choice->is_active() && tool_choice->is_constraining());
    if (grammar_active && grammar->is_complete()) {
        out_token = S::kEosTokenId;
        return true;
    }
    if (tc_active) {
        const auto forced = tool_choice->forced_draft_tokens(1u);
        if (!forced.empty()) {
            out_token = forced[0];
            ++stats_.grammar_forced_tokens;
            tool_choice->add_forced_tokens_emitted(1u);
            return true;
        }
    }
    const bool has_rep_pen = (params.repetition_penalty != 1.0f);
    bool gpu_rep_pen_applied = false;
    if (has_rep_pen) {
        std::vector<int32_t> sorted_rec;
        sorted_rec.reserve(recent_tokens.size());
        for (int32_t t : recent_tokens) {
            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) sorted_rec.push_back(t);
        }
        std::sort(sorted_rec.begin(), sorted_rec.end());
        std::vector<int32_t> pen_ids;
        std::vector<uint32_t> pen_counts;
        pen_ids.reserve(sorted_rec.size());
        pen_counts.reserve(sorted_rec.size());
        for (size_t i = 0; i < sorted_rec.size();) {
            const int32_t tok = sorted_rec[i];
            uint32_t cnt = 1u;
            while (i + cnt < sorted_rec.size() && sorted_rec[i + cnt] == tok) ++cnt;
            pen_ids.push_back(tok);
            pen_counts.push_back(cnt);
            i += cnt;
        }
        constexpr size_t kMaxGpuPenUnique = static_cast<size_t>(kMaxPrefillBatch) * S::kQsaKvDim;  // 16,384
        if (pen_ids.size() <= kMaxGpuPenUnique) {
            if (!pen_ids.empty()) {
                auto* d_pen_ids = reinterpret_cast<int32_t*>(d_b_tmp512_);
                auto* d_pen_cnt = reinterpret_cast<uint32_t*>(d_b_tmp512_b_);
                if (!cuda_copy_h2d_async(d_pen_ids, pen_ids.data(), pen_ids.size() * sizeof(int32_t), stream_, err))
                    return false;
                if (!cuda_copy_h2d_async(d_pen_cnt, pen_counts.data(), pen_counts.size() * sizeof(uint32_t), stream_, err))
                    return false;
                if (!kernels::apply_repetition_penalty_batch(
                        d_logits_, 1u, S::kVocabSize, d_pen_ids, d_pen_cnt, static_cast<uint32_t>(pen_ids.size()),
                        nullptr, 0u, params.repetition_penalty, stream_, err)) {
                    return false;
                }
            }
            gpu_rep_pen_applied = true;
        }
    }

    if (grammar_active) {
        constexpr uint32_t kGramTopK = 64u;
        const uint32_t eff_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? std::min<uint32_t>(static_cast<uint32_t>(params.top_k), kGramTopK)
                                   : kGramTopK;
        std::vector<std::pair<float, int32_t>> allowed;
        if (!has_rep_pen || gpu_rep_pen_applied) {
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + kGramTopK;
            if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         stream_, err)) {
                return false;
            }
            int32_t h_ids[kGramTopK]{};
            float h_vals[kGramTopK]{};
            if (!cuda_copy_d2h_async(h_ids, d_tk_ids, kGramTopK * sizeof(int32_t), stream_, err)) return false;
            if (!cuda_copy_d2h_async(h_vals, d_tk_vals, kGramTopK * sizeof(float), stream_, err)) return false;
            if (!cuda_stream_sync(stream_, err)) return false;
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                if (grammar->is_token_allowed(grammar->state(), h_ids[i])) {
                    allowed.emplace_back(h_vals[i], h_ids[i]);
                    if (params.temperature <= 0.0f) {
                        out_token = h_ids[i];
                        return true;
                    }
                }
            }
        }
        if (allowed.empty()) {
            if (!copy_logits_to_host(h_logits_, err)) return false;
            if (has_rep_pen && !gpu_rep_pen_applied) {
                const float rp = params.repetition_penalty;
                for (int32_t t : recent_tokens) {
                    if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                        float& v = h_logits_[t];
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                }
            }
            out_token = grammar->select_best_allowed_full_vocab(h_logits_.data(), S::kVocabSize);
            return true;
        }
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k);
        const float inv_t = 1.0f / params.temperature;
        const float max_l = allowed[0].first;
        float probs[kGramTopK]{};
        float sum = 0.0f;
        for (uint32_t i = 0u; i < lim; ++i) {
            probs[i] = std::exp((allowed[i].first - max_l) * inv_t);
            sum += probs[i];
        }
        for (uint32_t i = 0u; i < lim; ++i) probs[i] /= sum;
        uint32_t cut = lim;
        if (params.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                cum += probs[i];
                if (cum >= params.top_p) { cut = i + 1u; break; }
            }
        }
        float norm_sum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) norm_sum += probs[i];
        float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_), ops::kPhiloxSample) * norm_sum;
        for (uint32_t i = 0u; i < cut; ++i) {
            r -= probs[i];
            if (r <= 0.0f) {
                out_token = allowed[i].second;
                return true;
            }
        }
        out_token = allowed[cut - 1u].second;
        return true;
    }

    if (tc_active) {
        constexpr uint32_t kGramTopK = 64u;
        const uint32_t eff_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? std::min<uint32_t>(static_cast<uint32_t>(params.top_k), kGramTopK)
                                   : kGramTopK;
        std::vector<std::pair<float, int32_t>> allowed;
        if (!has_rep_pen || gpu_rep_pen_applied) {
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + kGramTopK;
            if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         stream_, err)) {
                return false;
            }
            int32_t h_ids[kGramTopK]{};
            float h_vals[kGramTopK]{};
            if (!cuda_copy_d2h_async(h_ids, d_tk_ids, kGramTopK * sizeof(int32_t), stream_, err)) return false;
            if (!cuda_copy_d2h_async(h_vals, d_tk_vals, kGramTopK * sizeof(float), stream_, err)) return false;
            if (!cuda_stream_sync(stream_, err)) return false;
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                if (tool_choice->is_token_allowed(tool_choice->state(), h_ids[i])) {
                    allowed.emplace_back(h_vals[i], h_ids[i]);
                    if (params.temperature <= 0.0f) {
                        out_token = h_ids[i];
                        return true;
                    }
                }
            }
        }
        if (allowed.empty()) {
            if (!copy_logits_to_host(h_logits_, err)) return false;
            if (has_rep_pen && !gpu_rep_pen_applied) {
                const float rp = params.repetition_penalty;
                for (int32_t t : recent_tokens) {
                    if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                        float& v = h_logits_[t];
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                }
            }
            out_token = tool_choice->select_best_allowed_full_vocab_state(
                tool_choice->state(), h_logits_.data(), S::kVocabSize);
            if (out_token < 0) out_token = S::kEosTokenId;
            return true;
        }
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k);
        const float inv_t = 1.0f / params.temperature;
        const float max_l = allowed[0].first;
        float probs[kGramTopK]{};
        float sum = 0.0f;
        for (uint32_t i = 0u; i < lim; ++i) {
            probs[i] = std::exp((allowed[i].first - max_l) * inv_t);
            sum += probs[i];
        }
        for (uint32_t i = 0u; i < lim; ++i) probs[i] /= sum;
        uint32_t cut = lim;
        if (params.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                cum += probs[i];
                if (cum >= params.top_p) { cut = i + 1u; break; }
            }
        }
        float norm_sum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) norm_sum += probs[i];
        float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_), ops::kPhiloxSample) * norm_sum;
        for (uint32_t i = 0u; i < cut; ++i) {
            r -= probs[i];
            if (r <= 0.0f) {
                out_token = allowed[i].second;
                return true;
            }
        }
        out_token = allowed[cut - 1u].second;
        return true;
    }

    if (params.temperature <= 0.0f && (!has_rep_pen || gpu_rep_pen_applied)) {
        if (!kernels::argmax_batch_f32(d_logits_, 1u, S::kVocabSize, d_b_tmp8192_, d_argmax_id_, stream_, err)) return false;
        if (!cuda_copy_d2h_async(h_argmax_id_, d_argmax_id_, sizeof(int32_t), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        out_token = *h_argmax_id_;
        return true;
    }

    const uint32_t k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                           ? static_cast<uint32_t>(params.top_k)
                           : 64u;
    std::vector<std::pair<float, int32_t>> top;
    if (params.temperature > 0.0f && (!has_rep_pen || gpu_rep_pen_applied) && k <= 64u) {
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + k;
        if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, k, d_b_tmp8192_, d_tk_ids, d_tk_vals, stream_, err))
            return false;
        std::vector<int32_t> h_ids(k);
        std::vector<float> h_vals(k);
        if (!cuda_copy_d2h_async(h_ids.data(), d_tk_ids, k * sizeof(int32_t), stream_, err)) return false;
        if (!cuda_copy_d2h_async(h_vals.data(), d_tk_vals, k * sizeof(float), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        top.resize(k);
        for (uint32_t i = 0; i < k; ++i) top[i] = {h_vals[i], h_ids[i]};
    } else {
        if (!copy_logits_to_host(h_logits_, err)) return false;

        if (has_rep_pen && !gpu_rep_pen_applied) {
            const float rp = params.repetition_penalty;
            for (int32_t t : recent_tokens) {
                if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                    float& v = h_logits_[t];
                    v = (v > 0.0f) ? (v / rp) : (v * rp);
                }
            }
        }

        if (params.temperature <= 0.0f) {
            out_token = static_cast<int32_t>(
                std::max_element(h_logits_.begin(), h_logits_.end()) - h_logits_.begin());
            return true;
        }

        top.reserve(S::kVocabSize);
        for (uint32_t i = 0; i < S::kVocabSize; ++i) top.emplace_back(h_logits_[i], static_cast<int32_t>(i));
        std::nth_element(top.begin(), top.begin() + k, top.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        top.resize(k);
        std::sort(top.begin(), top.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const float inv_t = 1.0f / params.temperature;
    const float max_l = top[0].first;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        probs[i] = std::exp((top[i].first - max_l) * inv_t);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    // Top-p nucleus cutoff
    uint32_t cut = k;
    if (params.top_p < 1.0f) {
        float cum = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= params.top_p) {
                cut = i + 1;
                break;
            }
        }
    }

    float norm_sum = 0.0f;
    for (uint32_t i = 0; i < cut; ++i) norm_sum += probs[i];
    float r = ops::philox_u01(params.seed, static_cast<uint32_t>(pos_), ops::kPhiloxSample) * norm_sum;
    for (uint32_t i = 0; i < cut; ++i) {
        r -= probs[i];
        if (r <= 0.0f) {
            out_token = top[i].second;
            return true;
        }
    }
    out_token = top[cut - 1].second;
    return true;
}

}  // namespace extensa::models::qwen4_moe
