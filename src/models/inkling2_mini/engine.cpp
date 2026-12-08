#include "extensa/models/inkling2_mini/engine.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

namespace extensa::models::inkling2_mini {
namespace {

using S = Inkling2MiniShape;

}  // namespace

Inkling2Engine::~Inkling2Engine() {
    release();
}

void Inkling2Engine::release() {
    cpu_pool_.shutdown();
    if (h_pinned_) {
        cuda_free_pinned_small(h_pinned_);
        h_pinned_ = nullptr;
    }
    if (stream_) {
        cuda_stream_destroy(stream_);
        stream_ = nullptr;
    }
    runtime_vram_.release();
    w_ = nullptr;
    pos_ = 0;
    active_expert_slots_ = 0;
    history_tokens_.clear();
}

bool Inkling2Engine::init(Inkling2Weights* weights,
                          uint32_t max_ctx,
                          std::string& err,
                          uint64_t vram_headroom_mib) {
    release();
    if (!weights) {
        err = "Inkling2Engine::init: null weights";
        return false;
    }
    w_ = weights;
    max_ctx_ = std::max<uint32_t>(max_ctx, 256u);
    schedule_ = S::build_visit_schedule();

    if (!cuda_stream_create(stream_, err)) return false;

    // 1. Compute exact runtime VRAM arena size
    uint64_t state_bytes = 0;
    for (uint32_t vi = 0; vi < S::kNumVisits; ++vi) {
        const uint32_t cap = schedule_[vi].is_global ? max_ctx_ : S::kSwaWindow;
        kv_cap_[vi] = cap;
        state_bytes += align_up(static_cast<uint64_t>(cap) * S::kKvDim, 256) * 2ull;                // K, V FP8
        state_bytes += align_up(static_cast<uint64_t>(cap) * S::kNumKvHeads * 2ull, 256) * 2ull;    // K, V FP16 scales
        state_bytes += align_up(static_cast<uint64_t>(S::kConvRingSlots) * S::kKvDim * 4ull, 256) * 2ull;
        state_bytes += align_up(static_cast<uint64_t>(S::kConvRingSlots) * S::kHiddenSize * 4ull, 256) * 2ull;
    }
    state_zero_bytes_ = align_up(state_bytes, 256);

    const uint64_t scratch_bytes = 32ull << 20;  // generous scratch for B=8 activations + logits (~10 MiB actual)
    const uint64_t total_rt_bytes = align_up(state_zero_bytes_ + scratch_bytes, 1ull << 20);
    if (!runtime_vram_.init(total_rt_bytes, err)) return false;

    // Carve state region (contiguous from runtime_vram_.base() so reset() is 1 cudaMemsetAsync!)
    d_state_base_ = static_cast<uint8_t*>(runtime_vram_.base());
    for (uint32_t vi = 0; vi < S::kNumVisits; ++vi) {
        const uint32_t cap = kv_cap_[vi];
        d_k_cache_[vi] = static_cast<uint8_t*>(runtime_vram_.alloc(static_cast<uint64_t>(cap) * S::kKvDim, 256));
        d_v_cache_[vi] = static_cast<uint8_t*>(runtime_vram_.alloc(static_cast<uint64_t>(cap) * S::kKvDim, 256));
        d_k_scale_[vi] = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(cap) * S::kNumKvHeads * 2ull, 256));
        d_v_scale_[vi] = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(cap) * S::kNumKvHeads * 2ull, 256));
        d_k_ring_[vi] = static_cast<float*>(runtime_vram_.alloc(static_cast<uint64_t>(S::kConvRingSlots) * S::kKvDim * 4ull, 256));
        d_v_ring_[vi] = static_cast<float*>(runtime_vram_.alloc(static_cast<uint64_t>(S::kConvRingSlots) * S::kKvDim * 4ull, 256));
        d_attn_ring_[vi] = static_cast<float*>(runtime_vram_.alloc(static_cast<uint64_t>(S::kConvRingSlots) * S::kHiddenSize * 4ull, 256));
        d_mlp_ring_[vi] = static_cast<float*>(runtime_vram_.alloc(static_cast<uint64_t>(S::kConvRingSlots) * S::kHiddenSize * 4ull, 256));
    }
    state_zero_bytes_ = runtime_vram_.used();

    auto alloc_f32 = [&](size_t n) -> float* {
        return static_cast<float*>(runtime_vram_.alloc(n * sizeof(float), 256));
    };
    d_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(kMaxBatch * S::kHiddenSize * sizeof(uint16_t), 256));
    d_hidden_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_residual_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_partial_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_partial_prev_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_blocks_ = alloc_f32(kMaxBatch * S::kMaxAttnResBlocks * S::kHiddenSize);
    d_prelude_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_saved_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_prior_last_ = alloc_f32(kMaxBatch * S::kHiddenSize);

    for (int s = 0; s < 3; ++s) {
        d_attn_in_[s] = alloc_f32(kMaxBatch * S::kHiddenSize);
        d_attn_raw_[s] = alloc_f32(kMaxBatch * S::kHiddenSize);
    }
    d_ctrl_msg_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_ctrl_cat_ = alloc_f32(kMaxBatch * 2u * S::kHiddenSize);
    d_ctrl_d_ = alloc_f32(kMaxBatch * S::kGateRank);
    d_ctrl_f_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_ctrl_g_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_ctrl_merged_ = alloc_f32(kMaxBatch * S::kHiddenSize);

    d_qrgs_ = alloc_f32(kMaxBatch * S::kQrgsPaddedDim);
    d_k_proj_ = alloc_f32(kMaxBatch * S::kKvDim);
    d_v_proj_ = alloc_f32(kMaxBatch * S::kKvDim);
    d_ck_ = alloc_f32(kMaxBatch * S::kKvDim);
    d_cv_ = alloc_f32(kMaxBatch * S::kKvDim);
    d_dyn_k_ = alloc_f32(kMaxBatch * 32u);
    d_dyn_v_ = alloc_f32(kMaxBatch * 32u);
    d_attn_gated_ = alloc_f32(kMaxBatch * S::kQDim);
    d_o_proj_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_ao_ = alloc_f32(kMaxBatch * S::kHiddenSize);

    d_mlp_in_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_mlp_normed_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_mlp_x_f16_ = static_cast<uint16_t*>(runtime_vram_.alloc(kMaxBatch * S::kHiddenSize * sizeof(uint16_t), 256));
    d_router_logits_ = alloc_f32(kMaxBatch * S::kNumExperts);
    d_router_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(kMaxBatch * S::kTopK * sizeof(int32_t), 256));
    d_router_weights_ = alloc_f32(kMaxBatch * S::kTopK);
    d_moe_inter_ = alloc_f32(kMaxBatch * S::kTopK * S::kMoeInter);
    d_moe_out_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_cpu_moe_out_ = alloc_f32(kMaxBatch * S::kHiddenSize);
    d_ff_ = alloc_f32(kMaxBatch * S::kHiddenSize);

    constexpr uint32_t kMaxPairs = kMaxBatch * S::kTopK;
    d_g_unique_slots_ = static_cast<const uint8_t**>(runtime_vram_.alloc(kMaxPairs * sizeof(const uint8_t*), 256));
    d_g_unique_off_ = static_cast<uint32_t*>(runtime_vram_.alloc(kMaxPairs * sizeof(uint32_t), 256));
    d_g_unique_cnt_ = static_cast<uint32_t*>(runtime_vram_.alloc(kMaxPairs * sizeof(uint32_t), 256));
    d_g_pair_tok_ = static_cast<uint32_t*>(runtime_vram_.alloc(kMaxPairs * sizeof(uint32_t), 256));
    d_g_pair_w_ = alloc_f32(kMaxPairs);

    d_logits_ = alloc_f32(S::kVocabPadded);
    d_argmax_id_ = static_cast<int32_t*>(runtime_vram_.alloc(sizeof(int32_t), 256));

    // 2. Allocate pinned host staging block
    constexpr uint64_t kPinnedBytes = 1ull << 20;  // 1 MiB
    if (!cuda_alloc_pinned_small(h_pinned_, kPinnedBytes, err)) return false;
    auto* hp = static_cast<uint8_t*>(h_pinned_);
    size_t hoff = 0;
    auto h_carve = [&](size_t bytes) -> void* {
        hoff = static_cast<size_t>(align_up(hoff, 64));
        void* p = hp + hoff;
        hoff += bytes;
        EXTENSA_ASSERT(hoff <= kPinnedBytes);
        return p;
    };
    h_emb_bf16_ = static_cast<uint16_t*>(h_carve(kMaxBatch * S::kHiddenSize * sizeof(uint16_t)));
    h_router_ids_ = static_cast<int32_t*>(h_carve(kMaxPairs * sizeof(int32_t)));
    h_router_weights_ = static_cast<float*>(h_carve(kMaxPairs * sizeof(float)));
    h_mlp_normed_ = static_cast<float*>(h_carve(kMaxBatch * S::kHiddenSize * sizeof(float)));
    h_cpu_moe_out_ = static_cast<float*>(h_carve(kMaxBatch * S::kHiddenSize * sizeof(float)));
    h_g_unique_slots_ = static_cast<const uint8_t**>(h_carve(kMaxPairs * sizeof(const uint8_t*)));
    h_g_unique_off_ = static_cast<uint32_t*>(h_carve(kMaxPairs * sizeof(uint32_t)));
    h_g_unique_cnt_ = static_cast<uint32_t*>(h_carve(kMaxPairs * sizeof(uint32_t)));
    h_g_pair_tok_ = static_cast<uint32_t*>(h_carve(kMaxPairs * sizeof(uint32_t)));
    h_g_pair_w_ = static_cast<float*>(h_carve(kMaxPairs * sizeof(float)));
    h_argmax_id_ = static_cast<int32_t*>(h_carve(sizeof(int32_t)));

    // 3. Allocate Unified VRAM Expert Cache using remaining free VRAM
    if (w_->expert_cache_vram.capacity() == 0) {
        if (!w_->allocate_expert_cache(vram_headroom_mib << 20, err)) return false;
    }
    active_expert_slots_ = w_->expert_cache_slots;
    expert_to_slot_.assign(S::kTotalExperts, -1);
    slot_to_expert_.assign(active_expert_slots_, -1);
    if (!prewarm_loop_experts(err)) return false;

    // 4. Start AVX-VNNI CPU thread pool for VRAM-missed experts (using P1 physical-core topology discovery)
    uint32_t cpu_threads = ops::discover_cpu_topology().default_threads;
    if (const char* env_t = std::getenv("EXTENSA_CPU_THREADS"); env_t && env_t[0] != '\0') {
        const long v = std::strtol(env_t, nullptr, 10);
        if (v >= 1 && v <= 64) cpu_threads = static_cast<uint32_t>(v);
    }
    cpu_pool_.init(cpu_threads);

    // Pre-allocate host sampling scratch buffers (zero per-token heap allocations!)
    h_logits_.resize(S::kVocabUnpadded);
    sample_idx_.resize(S::kVocabUnpadded);
    sample_probs_.resize(S::kVocabUnpadded);

    return reset(err);
}

bool Inkling2Engine::prewarm_loop_experts(std::string& err) {
    if (active_expert_slots_ == 0) return true;
    // Prioritize looped core layers (6..17, visited 3x per token = 75% of all MoE compute!),
    // then coda (18..23), then prelude (0..5).
    std::vector<uint32_t> order;
    order.reserve(S::kTotalExperts);
    for (uint32_t l = S::kLoopStart; l < S::kLoopEnd; ++l) {
        for (uint32_t e = 0; e < S::kNumExperts; ++e) order.push_back(l * S::kNumExperts + e);
    }
    for (uint32_t l = S::kLoopEnd; l < S::kNumLayers; ++l) {
        for (uint32_t e = 0; e < S::kNumExperts; ++e) order.push_back(l * S::kNumExperts + e);
    }
    for (uint32_t l = 0; l < S::kLoopStart; ++l) {
        for (uint32_t e = 0; e < S::kNumExperts; ++e) order.push_back(l * S::kNumExperts + e);
    }

    const uint32_t n_fill = std::min<uint32_t>(active_expert_slots_, static_cast<uint32_t>(order.size()));
    const uint8_t* h_base = w_->pinned_experts.host_base();
    auto* d_base = static_cast<uint8_t*>(w_->expert_cache_vram.base());
    for (uint32_t s = 0; s < n_fill; ++s) {
        const uint32_t gid = order[s];
        expert_to_slot_[gid] = static_cast<int32_t>(s);
        slot_to_expert_[s] = static_cast<int32_t>(gid);
        if (!cuda_copy_h2d_async(d_base + static_cast<uint64_t>(s) * S::kExpertSlotBytes,
                                 h_base + static_cast<uint64_t>(gid) * S::kExpertSlotBytes,
                                 S::kExpertSlotBytes, stream_, err)) {
            return false;
        }
    }
    return cuda_stream_sync(stream_, err);
}

bool Inkling2Engine::reset(std::string& err) {
    pos_ = 0;
    history_tokens_.clear();
    if (d_state_base_ && state_zero_bytes_ > 0) {
        if (!cuda_memset_zero_async(d_state_base_, state_zero_bytes_, stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
    }
    return true;
}

bool Inkling2Engine::run_controller_stream(const ControllerWeights& cw,
                                           const float* x_in,
                                           const float* cp_query,
                                           const uint16_t* post_norm_w,
                                           float* out_normed,
                                           uint32_t batch,
                                           std::string& err) {
    if (!kernels::controller_prep_batch(x_in, d_saved_, d_prior_last_, cp_query, d_ctrl_msg_, d_ctrl_cat_, batch, stream_, err)) {
        return false;
    }
    if (!ops::gemv_bf16_batch(cw.down_w, d_ctrl_cat_, d_ctrl_d_, batch, S::kGateRank, 2u * S::kHiddenSize, stream_, err)) {
        return false;
    }
    if (!ops::gemv_bf16_pair_batch(cw.forget_w, cw.gain_w, d_ctrl_d_, d_ctrl_f_, d_ctrl_g_,
                                   batch, S::kHiddenSize, S::kGateRank, stream_, err)) {
        return false;
    }
    if (!kernels::controller_merge_batch(x_in, d_ctrl_msg_, d_ctrl_f_, d_ctrl_g_, d_ctrl_merged_, batch, stream_, err)) {
        return false;
    }
    return kernels::rmsnorm_batch(d_ctrl_merged_, post_norm_w, out_normed,
                                  batch, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err);
}

bool Inkling2Engine::resolve_and_run_moe(uint32_t physical_layer,
                                         uint32_t batch,
                                         bool is_decode,
                                         std::string& err) {
    const auto& lw = w_->layers[physical_layer];
    if (!ops::gemv_bf16_batch(lw.router_w, d_mlp_normed_, d_router_logits_,
                              batch, S::kNumExperts, S::kHiddenSize, stream_, err)) {
        return false;
    }
    if (!kernels::route_topk_bias_batch(d_router_logits_, lw.router_bias, d_router_ids_, d_router_weights_,
                                        batch, S::kRouteScale, stream_, err)) {
        return false;
    }

    const uint32_t total_pairs = batch * S::kTopK;
    if (!cuda_copy_d2h_async(h_router_ids_, d_router_ids_, total_pairs * sizeof(int32_t), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_router_weights_, d_router_weights_, total_pairs * sizeof(float), stream_, err)) return false;
    if (!cuda_copy_d2h_async(h_mlp_normed_, d_mlp_normed_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
    if (!cuda_stream_sync(stream_, err)) return false;

    // Group hits (VRAM) and misses (pinned host RAM -> AVX-VNNI CPU pool) using fixed stack arrays (zero heap allocs!)
    constexpr uint32_t kMaxPairs = kMaxBatch * S::kTopK;
    EXTENSA_ASSERT(total_pairs <= kMaxPairs);
    int16_t hit_head[S::kNumExperts];
    int16_t hit_tail[S::kNumExperts];
    int16_t miss_head[S::kNumExperts];
    int16_t miss_tail[S::kNumExperts];
    std::fill_n(hit_head, S::kNumExperts, static_cast<int16_t>(-1));
    std::fill_n(hit_tail, S::kNumExperts, static_cast<int16_t>(-1));
    std::fill_n(miss_head, S::kNumExperts, static_cast<int16_t>(-1));
    std::fill_n(miss_tail, S::kNumExperts, static_cast<int16_t>(-1));

    int16_t next_pair[kMaxPairs];
    uint32_t pair_tok_buf[kMaxPairs];
    float pair_w_buf[kMaxPairs];
    uint32_t hit_experts[kMaxPairs];
    uint32_t miss_experts[kMaxPairs];
    uint32_t n_gpu_uniq = 0;
    uint32_t n_cpu_uniq = 0;

    const uint32_t layer_base = physical_layer * S::kNumExperts;
    uint32_t p_idx = 0;
    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t k = 0; k < S::kTopK; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_router_ids_[b * S::kTopK + k]);
            EXTENSA_ASSERT(e < S::kNumExperts);
            const float rw = h_router_weights_[b * S::kTopK + k];
            const uint32_t gid = layer_base + e;
            pair_tok_buf[p_idx] = b;
            pair_w_buf[p_idx] = rw;
            next_pair[p_idx] = -1;
            const int16_t cur = static_cast<int16_t>(p_idx++);
            if (expert_to_slot_[gid] >= 0) {
                if (hit_head[e] < 0) {
                    hit_head[e] = cur;
                    hit_tail[e] = cur;
                    hit_experts[n_gpu_uniq++] = e;
                } else {
                    next_pair[hit_tail[e]] = cur;
                    hit_tail[e] = cur;
                }
                stats_.expert_cache_hits += 1;
                if (is_decode) stats_.decode_expert_hits += 1;
            } else {
                if (miss_head[e] < 0) {
                    miss_head[e] = cur;
                    miss_tail[e] = cur;
                    miss_experts[n_cpu_uniq++] = e;
                } else {
                    next_pair[miss_tail[e]] = cur;
                    miss_tail[e] = cur;
                }
                stats_.expert_cache_misses += 1;
                if (is_decode) stats_.decode_expert_misses += 1;
            }
        }
    }

    // 1. Launch GPU hits asynchronously FIRST so GPU and CPU overlap!
    if (n_gpu_uniq > 0) {
        const auto* d_cache_base = static_cast<const uint8_t*>(w_->expert_cache_vram.base());
        uint32_t off = 0;
        for (uint32_t u = 0; u < n_gpu_uniq; ++u) {
            const uint32_t e = hit_experts[u];
            const int32_t slot = expert_to_slot_[layer_base + e];
            h_g_unique_slots_[u] = d_cache_base + static_cast<uint64_t>(slot) * S::kExpertSlotBytes;
            h_g_unique_off_[u] = off;
            uint32_t cnt = 0;
            for (int16_t node = hit_head[e]; node >= 0; node = next_pair[node]) {
                h_g_pair_tok_[off] = pair_tok_buf[node];
                h_g_pair_w_[off] = pair_w_buf[node];
                ++off;
                ++cnt;
            }
            h_g_unique_cnt_[u] = cnt;
        }
        if (!cuda_copy_h2d_async(d_g_unique_slots_, h_g_unique_slots_, n_gpu_uniq * sizeof(const uint8_t*), stream_, err)) return false;
        if (!cuda_copy_h2d_async(d_g_unique_off_, h_g_unique_off_, n_gpu_uniq * sizeof(uint32_t), stream_, err)) return false;
        if (!cuda_copy_h2d_async(d_g_unique_cnt_, h_g_unique_cnt_, n_gpu_uniq * sizeof(uint32_t), stream_, err)) return false;
        if (!cuda_copy_h2d_async(d_g_pair_tok_, h_g_pair_tok_, off * sizeof(uint32_t), stream_, err)) return false;
        if (!cuda_copy_h2d_async(d_g_pair_w_, h_g_pair_w_, off * sizeof(float), stream_, err)) return false;

        if (!ops::nvfp4_experts_batch_grouped(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, n_gpu_uniq,
                d_g_pair_tok_, d_g_pair_w_,
                d_mlp_normed_, d_moe_inter_, d_moe_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                S::kGateDataOff, S::kGateScaleOff,
                S::kUpDataOff, S::kUpScaleOff,
                S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
                stream_, err,
                /*zero_out=*/true,
                /*x_f16_dev=*/d_mlp_x_f16_,
                /*x_f16_ready=*/false,
                /*num_unique_dev=*/nullptr,
                /*gate_softcap=*/S::kGateSoftcap,
                /*up_softcap=*/S::kUpSoftcap)) {
            return false;
        }
    } else {
        if (!cuda_memset_zero_async(d_moe_out_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
    }

    // 2. Run CPU misses in parallel out of DDR5 pinned host RAM via AVX-VNNI!
    if (n_cpu_uniq > 0) {
        const auto t_cpu0 = std::chrono::steady_clock::now();
        const uint8_t* h_exp_base = w_->pinned_experts.host_base();
        std::array<const uint8_t*, kMaxBatch * S::kTopK> c_slots{};
        std::array<uint32_t, kMaxBatch * S::kTopK> c_off{};
        std::array<uint32_t, kMaxBatch * S::kTopK> c_cnt{};
        std::array<uint32_t, kMaxBatch * S::kTopK> c_tok{};
        std::array<float, kMaxBatch * S::kTopK> c_w{};
        uint32_t off = 0;
        for (uint32_t u = 0; u < n_cpu_uniq; ++u) {
            const uint32_t e = miss_experts[u];
            c_slots[u] = h_exp_base + static_cast<uint64_t>(layer_base + e) * S::kExpertSlotBytes;
            c_off[u] = off;
            uint32_t cnt = 0;
            for (int16_t node = miss_head[e]; node >= 0; node = next_pair[node]) {
                c_tok[off] = pair_tok_buf[node];
                c_w[off] = pair_w_buf[node];
                ++off;
                ++cnt;
            }
            c_cnt[u] = cnt;
        }
        std::memset(h_cpu_moe_out_, 0, batch * S::kHiddenSize * sizeof(float));
        cpu_pool_.run_grouped_misses(
            c_slots.data(), c_off.data(), c_cnt.data(), n_cpu_uniq,
            c_tok.data(), c_w.data(),
            h_mlp_normed_, h_cpu_moe_out_,
            batch, S::kHiddenSize, S::kMoeInter,
            S::kGateDataOff, S::kGateScaleOff,
            S::kUpDataOff, S::kUpScaleOff,
            S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
            nullptr,
            S::kGateSoftcap, S::kUpSoftcap);
        stats_.miss_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();

        if (!cuda_copy_h2d_async(d_cpu_moe_out_, h_cpu_moe_out_, batch * S::kHiddenSize * sizeof(float), stream_, err)) {
            return false;
        }
        if (!kernels::vec_add(d_moe_out_, d_cpu_moe_out_, d_moe_out_, batch * S::kHiddenSize, stream_, err)) {
            return false;
        }
    }
    return true;
}

bool Inkling2Engine::forward_chunk(const int32_t* token_ids,
                                   uint32_t batch,
                                   bool compute_last_logits,
                                   std::string& err) {
    if (batch == 0) return true;
    EXTENSA_ASSERT(batch <= kMaxBatch);
    if (static_cast<uint32_t>(pos_) + batch > max_ctx_) {
        err = "Inkling2Engine context limit exceeded (" + std::to_string(pos_ + batch) + " > " + std::to_string(max_ctx_) + ")";
        return false;
    }

    const uint32_t start_pos = static_cast<uint32_t>(pos_);
    const bool is_decode = (batch == 1u);

    // 1. Gather BF16 embeddings from host RAM -> H2D -> embed_norm
    for (uint32_t b = 0; b < batch; ++b) {
        int32_t tid = token_ids[b];
        if (tid < 0 || static_cast<uint32_t>(tid) >= S::kVocabPadded) tid = 0;
        std::memcpy(h_emb_bf16_ + static_cast<size_t>(b) * S::kHiddenSize,
                    w_->host_embed_tokens.data() + static_cast<size_t>(tid) * S::kHiddenSize,
                    S::kHiddenSize * sizeof(uint16_t));
    }
    if (!cuda_copy_h2d_async(d_emb_bf16_, h_emb_bf16_, batch * S::kHiddenSize * sizeof(uint16_t), stream_, err)) return false;
    if (!kernels::embed_norm_batch(d_emb_bf16_, w_->embed_norm, d_hidden_, batch, stream_, err)) return false;

    uint32_t block_count = 0;
    bool has_prior = false;

    // 2. 48-Visit Looped Forward Pass
    for (uint32_t vi = 0; vi < S::kNumVisits; ++vi) {
        const VisitInfo& v = schedule_[vi];
        const uint32_t l = v.physical_layer;
        const LayerWeights& lw = w_->layers[l];

        // Loop entry bookkeeping (layers 6..17 looped 3 passes)
        if (v.is_loop && l == S::kLoopStart) {
            if (v.pass == 0u) {
                if (!cuda_copy_d2d_async(d_prelude_, d_hidden_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
            } else {
                if (!kernels::extract_block_batch(d_blocks_, 2u, d_saved_, batch, stream_, err)) return false;
                if (!kernels::rmsnorm_batch(d_hidden_, nullptr, d_prior_last_,
                                            batch, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err)) {
                    return false;
                }
                if (!cuda_copy_d2d_async(d_hidden_, d_prelude_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
                block_count = 1u;
                has_prior = true;
            }
        }

        const bool use_prior = v.is_loop && has_prior;
        const bool is_boundary = (l % S::kBlockLayers) == 0u;

        // Pre-attention AttnRes depth attention + optional cross-pass controllers + input norms
        if (!kernels::rmsnorm_batch(d_hidden_, nullptr, d_partial_,
                                    batch, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err)) {
            return false;
        }
        if (is_boundary) {
            if (!cuda_copy_d2d_async(d_partial_prev_, d_partial_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
        }

        const float* in_q = d_attn_in_[0];
        const float* in_k = d_attn_in_[0];
        const float* in_v = d_attn_in_[0];

        if (l == 0u) {
            // Layer 0 has no prior AttnRes blocks
            if (!kernels::rmsnorm_batch(d_hidden_, lw.attn_norm, d_attn_in_[0],
                                        batch, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err)) {
                return false;
            }
        } else if (!v.is_global && !use_prior) {
            if (!kernels::depth_attn_batch(d_blocks_, block_count, d_partial_, w_->attn_queries[l - 1u],
                                           d_attn_raw_[0], batch, stream_, err)) {
                return false;
            }
            if (!kernels::rmsnorm_batch(d_attn_raw_[0], lw.attn_norm, d_attn_in_[0],
                                        batch, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err)) {
                return false;
            }
        } else if (v.is_global && !use_prior) {
            const uint16_t* norms[3] = {lw.q_in_norm, lw.k_in_norm, lw.v_in_norm};
            for (int s = 0; s < 3; ++s) {
                const float* q_ptr = w_->attn_queries[l - 1u] + static_cast<size_t>(s) * S::kHiddenSize;
                if (!kernels::depth_attn_batch(d_blocks_, block_count, d_partial_, q_ptr, d_attn_raw_[s], batch, stream_, err)) {
                    return false;
                }
                if (!kernels::rmsnorm_batch(d_attn_raw_[s], norms[s], d_attn_in_[s],
                                            batch, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err)) {
                    return false;
                }
            }
            in_q = d_attn_in_[0];
            in_k = d_attn_in_[1];
            in_v = d_attn_in_[2];
        } else {
            // Looped pass 1 or 2 (use_prior == true): 3 controllers (attn, k, v)
            const uint32_t loc = l - S::kLoopStart;
            const float* cp_q[3] = {
                w_->cross_pass_queries + static_cast<size_t>(2u * loc) * S::kHiddenSize,
                w_->cross_pass_kv_queries + static_cast<size_t>(2u * loc) * S::kHiddenSize,
                w_->cross_pass_kv_queries + static_cast<size_t>(2u * loc + 1u) * S::kHiddenSize,
            };
            const uint16_t* norms[3] = {
                v.is_global ? lw.q_in_norm : lw.attn_norm,
                v.is_global ? lw.k_in_norm : lw.attn_norm,
                v.is_global ? lw.v_in_norm : lw.attn_norm,
            };
            if (v.is_global) {
                for (int s = 0; s < 3; ++s) {
                    const float* q_ptr = w_->attn_queries[l - 1u] + static_cast<size_t>(s) * S::kHiddenSize;
                    if (!kernels::depth_attn_batch(d_blocks_, block_count, d_partial_, q_ptr, d_attn_raw_[s], batch, stream_, err)) {
                        return false;
                    }
                }
            } else {
                if (!kernels::depth_attn_batch(d_blocks_, block_count, d_partial_, w_->attn_queries[l - 1u],
                                               d_attn_raw_[0], batch, stream_, err)) {
                    return false;
                }
            }
            for (int s = 0; s < 3; ++s) {
                const float* x_src = v.is_global ? d_attn_raw_[s] : d_attn_raw_[0];
                if (!run_controller_stream(lw.ctrl[s], x_src, cp_q[s], norms[s], d_attn_in_[s], batch, err)) {
                    return false;
                }
            }
            in_q = d_attn_in_[0];
            in_k = d_attn_in_[1];
            in_v = d_attn_in_[2];
        }

        // Attention projections (fused QRGS + K + V)
        if (!ops::gemv_nvfp4_batch(lw.w_qrgs, in_q, d_qrgs_, batch, stream_, err)) return false;
        if (!ops::gemv_nvfp4_batch(lw.w_k, in_k, d_k_proj_, batch, stream_, err)) return false;
        if (!ops::gemv_nvfp4_batch(lw.w_v, in_v, d_v_proj_, batch, stream_, err)) return false;

        // K & V short convolutions (static on local layers, dynamic on global layers)
        if (!v.is_global) {
            if (!kernels::static_sconv_batch(d_k_proj_, lw.k_sconv_w, d_k_ring_[vi], d_ck_,
                                             batch, S::kKvDim, start_pos, stream_, err)) {
                return false;
            }
            if (!kernels::static_sconv_batch(d_v_proj_, lw.v_sconv_w, d_v_ring_[vi], d_cv_,
                                             batch, S::kKvDim, start_pos, stream_, err)) {
                return false;
            }
        } else {
            if (!ops::gemv_bf16_batch(lw.k_sconv_proj, in_k, d_dyn_k_, batch, 32u, S::kHiddenSize, stream_, err)) return false;
            if (!ops::gemv_bf16_batch(lw.v_sconv_proj, in_v, d_dyn_v_, batch, 32u, S::kHiddenSize, stream_, err)) return false;
            if (!kernels::dynamic_sconv_batch(d_k_proj_, lw.k_sconv_w, d_dyn_k_, d_k_ring_[vi], d_ck_,
                                              batch, start_pos, stream_, err)) {
                return false;
            }
            if (!kernels::dynamic_sconv_batch(d_v_proj_, lw.v_sconv_w, d_dyn_v_, d_v_ring_[vi], d_cv_,
                                              batch, start_pos, stream_, err)) {
                return false;
            }
        }

        // Q/R clipping + global log-scaling + K clipping + V RMSNorm + FP8 KV store
        if (!kernels::attn_prep_store_fp8_batch(
                d_qrgs_, d_ck_, d_cv_, lw.q_clip_scale, lw.rel_clip_scale,
                d_k_cache_[vi], d_v_cache_[vi], d_k_scale_[vi], d_v_scale_[vi],
                kv_cap_[vi], v.is_global, batch, start_pos, stream_, err)) {
            return false;
        }

        // Relative GQA attention + sink + sigmoid output gate
        const uint32_t window = v.is_global ? 0u : S::kSwaWindow;
        if (!kernels::relative_attention_gated_fp8_batch(
                d_qrgs_, lw.rel_logits_proj,
                d_k_cache_[vi], d_v_cache_[vi], d_k_scale_[vi], d_v_scale_[vi],
                d_attn_gated_, kv_cap_[vi], window, batch, start_pos, stream_, err)) {
            return false;
        }

        // Output projection + post-attention sconv
        if (!ops::gemv_nvfp4_batch(lw.w_o, d_attn_gated_, d_o_proj_, batch, stream_, err)) return false;
        if (!kernels::static_sconv_batch(d_o_proj_, lw.attn_sconv_w, d_attn_ring_[vi], d_ao_,
                                         batch, S::kHiddenSize, start_pos, stream_, err)) {
            return false;
        }

        // Boundary block commit + attention residual
        if (is_boundary) {
            if (!kernels::store_block_batch(d_partial_prev_, d_blocks_, block_count, batch, stream_, err)) return false;
            block_count += 1u;
            if (!cuda_copy_d2d_async(d_residual_, d_ao_, batch * S::kHiddenSize * sizeof(float), stream_, err)) return false;
        } else {
            if (!kernels::vec_add(d_hidden_, d_ao_, d_residual_, batch * S::kHiddenSize, stream_, err)) return false;
        }

        // Pre-MLP AttnRes depth attention + optional MLP controller + mlp_norm
        if (!kernels::rmsnorm_batch(d_residual_, nullptr, d_partial_,
                                    batch, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err)) {
            return false;
        }
        if (!kernels::depth_attn_batch(d_blocks_, block_count, d_partial_, w_->mlp_queries[l],
                                       d_mlp_in_, batch, stream_, err)) {
            return false;
        }
        if (use_prior) {
            const uint32_t loc = l - S::kLoopStart;
            const float* cp_q_mlp = w_->cross_pass_queries + static_cast<size_t>(2u * loc + 1u) * S::kHiddenSize;
            if (!run_controller_stream(lw.ctrl[3], d_mlp_in_, cp_q_mlp, lw.mlp_norm, d_mlp_normed_, batch, err)) {
                return false;
            }
        } else {
            if (!kernels::rmsnorm_batch(d_mlp_in_, lw.mlp_norm, d_mlp_normed_,
                                        batch, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err)) {
                return false;
            }
        }

        // MoE Router + Dual-Bus GPU/CPU NVFP4 Experts (with softcaps 4.0 / 25.0)
        if (!resolve_and_run_moe(l, batch, is_decode, err)) return false;

        // Post-MLP sconv + residual -> hidden
        if (!kernels::static_sconv_batch(d_moe_out_, lw.mlp_sconv_w, d_mlp_ring_[vi], d_ff_,
                                         batch, S::kHiddenSize, start_pos, stream_, err)) {
            return false;
        }
        if (!kernels::vec_add(d_residual_, d_ff_, d_hidden_, batch * S::kHiddenSize, stream_, err)) return false;
    }

    // 3. Final output depth attention + final_norm + unembed + softcap (for the last token in batch)
    if (compute_last_logits) {
        const float* last_hidden = d_hidden_ + static_cast<size_t>(batch - 1u) * S::kHiddenSize;
        const float* last_blocks = d_blocks_ + static_cast<size_t>(batch - 1u) * S::kMaxAttnResBlocks * S::kHiddenSize;
        if (!kernels::rmsnorm_batch(last_hidden, nullptr, d_partial_,
                                    1u, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err)) {
            return false;
        }
        if (!kernels::depth_attn_batch(last_blocks, block_count, d_partial_, w_->output_query,
                                       d_mlp_in_, 1u, stream_, err)) {
            return false;
        }
        if (!kernels::rmsnorm_batch(d_mlp_in_, w_->final_norm, d_mlp_normed_,
                                    1u, S::kHiddenSize, S::kHiddenSize, S::kRmsEps, stream_, err)) {
            return false;
        }
        if (!ops::gemv_nvfp4(w_->unembed, d_mlp_normed_, d_logits_, stream_, err)) return false;
        if (!kernels::final_logit_softcap(d_logits_, S::kVocabUnpadded, S::kVocabPadded, S::kFinalSoftcap, stream_, err)) {
            return false;
        }
    }

    pos_ += static_cast<int32_t>(batch);
    stats_.tokens_processed += batch;
    for (uint32_t b = 0; b < batch; ++b) history_tokens_.push_back(token_ids[b]);
    return true;
}

bool Inkling2Engine::forward_token(int32_t token_id, bool compute_logits, std::string& err) {
    return forward_chunk(&token_id, 1u, compute_logits, err);
}

bool Inkling2Engine::forward_batch(const int32_t* token_ids,
                                   uint32_t count,
                                   bool compute_last_logits,
                                   std::string& err,
                                   CancelCheck cancel,
                                   bool* out_cancelled) {
    if (out_cancelled) *out_cancelled = false;
    if (count == 0) return true;
    uint32_t off = 0;
    while (off < count) {
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return false;
        }
        const uint32_t b = std::min<uint32_t>(kMaxBatch, count - off);
        const bool is_last = (off + b == count);
        if (!forward_chunk(token_ids + off, b, compute_last_logits && is_last, err)) return false;
        off += b;
    }
    return true;
}

bool Inkling2Engine::prefill_cached(const std::vector<int32_t>& prompt_ids,
                                    uint32_t& out_cached_tokens,
                                    std::string& err,
                                    uint32_t /*sys_prefix_hint*/,
                                    const std::vector<uint32_t>& /*extra_ckpt_hints*/,
                                    CancelCheck cancel,
                                    bool* out_cancelled) {
    if (out_cancelled) *out_cancelled = false;
    out_cached_tokens = 0;
    if (prompt_ids.empty()) {
        err = "prefill_cached: empty prompt";
        return false;
    }

    // Reuse live KV + sconv state when prompt is a strict continuation of history_tokens_
    if (!history_tokens_.empty() && prompt_ids.size() > history_tokens_.size() &&
        std::equal(history_tokens_.begin(), history_tokens_.end(), prompt_ids.begin())) {
        out_cached_tokens = static_cast<uint32_t>(history_tokens_.size());
        return forward_batch(prompt_ids.data() + out_cached_tokens,
                             static_cast<uint32_t>(prompt_ids.size() - out_cached_tokens),
                             /*compute_last_logits=*/true, err, cancel, out_cancelled);
    }

    if (!reset(err)) return false;
    return forward_batch(prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()),
                         /*compute_last_logits=*/true, err, cancel, out_cancelled);
}

bool Inkling2Engine::copy_logits_to_host(std::vector<float>& out_logits, std::string& err) {
    out_logits.resize(S::kVocabUnpadded);
    if (!cuda_copy_d2h_async(out_logits.data(), d_logits_, S::kVocabUnpadded * sizeof(float), stream_, err)) {
        return false;
    }
    return cuda_stream_sync(stream_, err);
}

bool Inkling2Engine::sample_next(const SamplingParams& params,
                                 const std::vector<int32_t>& recent_tokens,
                                 int32_t& out_token,
                                 std::string& err,
                                 const server::JsonGrammarRunner* grammar,
                                 server::ToolChoiceRunner* tool_choice) {
    const bool has_constraint = (grammar && grammar->is_active()) || (tool_choice && tool_choice->is_active());
    if (params.temperature <= 0.0f && params.repetition_penalty == 1.0f && !has_constraint) {
        if (!kernels::argmax_logits(d_logits_, S::kVocabUnpadded, d_argmax_id_, stream_, err)) return false;
        if (!cuda_copy_d2h_async(h_argmax_id_, d_argmax_id_, sizeof(int32_t), stream_, err)) return false;
        if (!cuda_stream_sync(stream_, err)) return false;
        out_token = *h_argmax_id_;
        return true;
    }

    if (!copy_logits_to_host(h_logits_, err)) return false;
    const uint32_t V = S::kVocabUnpadded;

    if (params.repetition_penalty != 1.0f && !recent_tokens.empty()) {
        for (int32_t tid : recent_tokens) {
            if (tid >= 0 && static_cast<uint32_t>(tid) < V) {
                float& v = h_logits_[static_cast<size_t>(tid)];
                v = (v > 0.0f) ? (v / params.repetition_penalty) : (v * params.repetition_penalty);
            }
        }
    }

    if (grammar && grammar->is_active()) {
        const auto& st = grammar->state();
        for (uint32_t i = 0; i < V; ++i) {
            if (!grammar->is_token_allowed(st, static_cast<int32_t>(i))) {
                h_logits_[i] = -std::numeric_limits<float>::infinity();
            }
        }
    }
    if (tool_choice && tool_choice->is_active()) {
        const auto& st = tool_choice->state();
        for (uint32_t i = 0; i < V; ++i) {
            if (!tool_choice->is_token_allowed(st, static_cast<int32_t>(i))) {
                h_logits_[i] = -std::numeric_limits<float>::infinity();
            }
        }
    }

    if (params.temperature <= 0.0f) {
        uint32_t best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < V; ++i) {
            if (h_logits_[i] > best_v) {
                best_v = h_logits_[i];
                best = i;
            }
        }
        out_token = static_cast<int32_t>(best);
        return true;
    }

    const uint32_t top_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < V)
                               ? static_cast<uint32_t>(params.top_k)
                               : std::min<uint32_t>(V, 256u);
    std::iota(sample_idx_.begin(), sample_idx_.end(), 0u);
    std::partial_sort(sample_idx_.begin(), sample_idx_.begin() + top_k, sample_idx_.end(),
                      [&](uint32_t a, uint32_t b) { return h_logits_[a] > h_logits_[b]; });

    const float inv_t = 1.0f / params.temperature;
    const float max_l = h_logits_[sample_idx_[0]];
    double sum = 0.0;
    for (uint32_t i = 0; i < top_k; ++i) {
        const float p = std::exp((h_logits_[sample_idx_[i]] - max_l) * inv_t);
        sample_probs_[i] = p;
        sum += p;
    }
    if (sum <= 0.0) {
        out_token = static_cast<int32_t>(sample_idx_[0]);
        return true;
    }
    double cum = 0.0;
    uint32_t cutoff = top_k;
    for (uint32_t i = 0; i < top_k; ++i) {
        sample_probs_[i] = static_cast<float>(sample_probs_[i] / sum);
        cum += sample_probs_[i];
        if (cum >= params.top_p) {
            cutoff = i + 1u;
            break;
        }
    }
    double renorm = 0.0;
    for (uint32_t i = 0; i < cutoff; ++i) renorm += sample_probs_[i];
    std::uniform_real_distribution<double> dist(0.0, renorm);
    double r = dist(rng_);
    for (uint32_t i = 0; i < cutoff; ++i) {
        r -= sample_probs_[i];
        if (r <= 0.0) {
            out_token = static_cast<int32_t>(sample_idx_[i]);
            return true;
        }
    }
    out_token = static_cast<int32_t>(sample_idx_[cutoff - 1u]);
    return true;
}

bool Inkling2Engine::speculative_step(int32_t /*anchor_tok*/,
                                      uint32_t /*max_new_tokens*/,
                                      const SamplingParams& /*params*/,
                                      const std::vector<int32_t>& /*recent_tokens*/,
                                      std::vector<int32_t>& /*out_tokens*/,
                                      std::string& err,
                                      server::JsonGrammarRunner* /*grammar*/,
                                      server::ToolChoiceRunner* /*tool_choice*/) {
    err = "Inkling2Engine does not have a speculative drafter loaded";
    return false;
}

}  // namespace extensa::models::inkling2_mini
