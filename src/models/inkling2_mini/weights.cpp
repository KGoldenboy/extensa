#include "extensa/models/inkling2_mini/weights.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/inkling2_mini/ops.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace extensa::models::inkling2_mini {
namespace {

using S = Inkling2MiniShape;

bool load_raw_to_vram(SafeTensorsArchive& ar,
                      const std::string& name,
                      uint64_t expected_bytes,
                      VramArena& arena,
                      void*& out_dev,
                      std::string& err) {
    const TensorInfo* t = ar.find(name);
    if (!t) {
        err = "missing tensor: " + name;
        return false;
    }
    if (t->nbytes != expected_bytes) {
        err = "tensor size mismatch for " + name + ": got " + std::to_string(t->nbytes) +
              " expected " + std::to_string(expected_bytes);
        return false;
    }
    const uint8_t* ptr = ar.tensor_ptr(*t, err);
    if (!ptr) return false;
    out_dev = arena.alloc(expected_bytes, 256);
    return cuda_copy_h2d(out_dev, ptr, expected_bytes, err);
}

bool quantize_bf16_tensor_to_nvfp4(const uint8_t* src_host_bf16,
                                   uint32_t rows,
                                   uint32_t cols,
                                   VramArena& dense_arena,
                                   void* stage_dev,
                                   uint64_t stage_bytes,
                                   ops::Nvfp4Matrix& out,
                                   std::string& err) {
    out.rows = rows;
    out.cols = cols;
    out.data = static_cast<uint8_t*>(dense_arena.alloc(out.data_bytes(), 256));
    out.group_scales = static_cast<uint8_t*>(dense_arena.alloc(out.group_scale_bytes(), 256));
    out.row_scales = static_cast<float*>(dense_arena.alloc(out.row_scale_bytes(), 256));

    const uint64_t row_bf16_bytes = static_cast<uint64_t>(cols) * sizeof(uint16_t);
    const uint32_t max_chunk_rows = std::max<uint32_t>(1u, static_cast<uint32_t>(stage_bytes / row_bf16_bytes));
    uint32_t r0 = 0;
    while (r0 < rows) {
        const uint32_t rc = std::min(rows - r0, max_chunk_rows);
        const uint64_t copy_bytes = static_cast<uint64_t>(rc) * row_bf16_bytes;
        if (!cuda_copy_h2d(stage_dev, src_host_bf16 + static_cast<size_t>(r0) * row_bf16_bytes, copy_bytes, err)) {
            return false;
        }
        if (!ops::quantize_bf16_to_nvfp4_46(
                stage_dev,
                out.data + static_cast<size_t>(r0) * (cols >> 1),
                out.group_scales + static_cast<size_t>(r0) * (cols >> 4),
                out.row_scales + r0,
                rc, cols, err)) {
            return false;
        }
        r0 += rc;
    }
    return cuda_sync(err);
}

// Deinterleave w13 rows (2*p -> gate[p], 2*p+1 -> up[p]) into Extensa's uniform NVFP4 expert slot!
void pack_deinterleaved_w13(const uint8_t* src_w13_data,
                            const uint8_t* src_w13_scale,
                            uint8_t* dst_slot) {
    constexpr size_t kRowData = S::kHiddenSize / 2;   // 1152
    constexpr size_t kRowScale = S::kHiddenSize / 16; // 144
    uint8_t* gate_d = dst_slot + S::kGateDataOff;
    uint8_t* up_d = dst_slot + S::kUpDataOff;
    uint8_t* gate_s = dst_slot + S::kGateScaleOff;
    uint8_t* up_s = dst_slot + S::kUpScaleOff;
    for (size_t p = 0; p < S::kMoeInter; ++p) {
        std::memcpy(gate_d + p * kRowData, src_w13_data + (2 * p) * kRowData, kRowData);
        std::memcpy(up_d + p * kRowData, src_w13_data + (2 * p + 1) * kRowData, kRowData);
        std::memcpy(gate_s + p * kRowScale, src_w13_scale + (2 * p) * kRowScale, kRowScale);
        std::memcpy(up_s + p * kRowScale, src_w13_scale + (2 * p + 1) * kRowScale, kRowScale);
    }
}

}  // namespace

bool Inkling2Weights::load(const std::string& model_dir,
                           const DeviceInfo& dev,
                           uint32_t ctx_tokens,
                           std::string& err,
                           bool defer_expert_cache) {
    if (!load_config(model_dir, config, err)) return false;
    std::string mismatch;
    if (!config.matches_mini_shape(mismatch)) {
        err = "Inkling-2-Mini config shape mismatch: " + mismatch;
        return false;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir, err)) return false;

    const auto plan = compute_memory_plan(config, dev, ctx_tokens);
    const auto t_dense0 = std::chrono::steady_clock::now();

    // 1. Allocate Dense VRAM Arena + temporary 144 MiB staging arena for NVFP4 packing & MXFP8 conversion
    const uint64_t dense_cap = align_up(plan.dense_vram_bytes + (32ull << 20), 1ull << 20);
    if (!dense_vram.init(dense_cap, err)) return false;

    VramArena stage_vram;
    constexpr uint64_t kStageBytes = 144ull << 20;
    if (!stage_vram.init(kStageBytes, err)) return false;
    void* stage_ptr = stage_vram.base();

    // 2. Host BF16 embedding table (0 MiB VRAM!)
    {
        const TensorInfo* emb_t = ar.find("model.llm.embed.weight");
        if (!emb_t) {
            err = "missing model.llm.embed.weight";
            return false;
        }
        const uint64_t exp_bytes = static_cast<uint64_t>(S::kVocabPadded) * S::kHiddenSize * sizeof(uint16_t);
        if (emb_t->nbytes != exp_bytes) {
            err = "unexpected embed size";
            return false;
        }
        host_embed_tokens.resize(static_cast<size_t>(S::kVocabPadded) * S::kHiddenSize);
        const uint8_t* ptr = ar.tensor_ptr(*emb_t, err);
        if (!ptr) return false;
        std::memcpy(host_embed_tokens.data(), ptr, exp_bytes);
    }

    // 3. Global norms, AttnRes queries, cross-pass queries, unembed
    {
        void* p = nullptr;
        if (!load_raw_to_vram(ar, "model.llm.embed_norm.weight", S::kHiddenSize * 2, dense_vram, p, err)) return false;
        embed_norm = static_cast<uint16_t*>(p);
        if (!load_raw_to_vram(ar, "model.llm.norm.weight", S::kHiddenSize * 2, dense_vram, p, err)) return false;
        final_norm = static_cast<uint16_t*>(p);

        for (uint32_t l = 1; l < S::kNumLayers; ++l) {
            const uint64_t elems = S::is_global_layer(l) ? (3ull * S::kHiddenSize) : static_cast<uint64_t>(S::kHiddenSize);
            const std::string name = "model.llm.attn_res.attn_queries." + std::to_string(l - 1u);
            if (!load_raw_to_vram(ar, name, elems * sizeof(float), dense_vram, p, err)) return false;
            attn_queries[l - 1u] = static_cast<float*>(p);
        }
        for (uint32_t l = 0; l < S::kNumLayers; ++l) {
            const std::string name = "model.llm.attn_res.mlp_queries." + std::to_string(l);
            if (!load_raw_to_vram(ar, name, S::kHiddenSize * sizeof(float), dense_vram, p, err)) return false;
            mlp_queries[l] = static_cast<float*>(p);
        }
        if (!load_raw_to_vram(ar, "model.llm.attn_res.output_query", S::kHiddenSize * sizeof(float), dense_vram, p, err)) return false;
        output_query = static_cast<float*>(p);
        if (!load_raw_to_vram(ar, "model.llm.middle_cycle_cross_pass_queries", 24ull * S::kHiddenSize * sizeof(float), dense_vram, p, err)) return false;
        cross_pass_queries = static_cast<float*>(p);
        if (!load_raw_to_vram(ar, "model.llm.middle_cycle_cross_pass_kv_queries", 24ull * S::kHiddenSize * sizeof(float), dense_vram, p, err)) return false;
        cross_pass_kv_queries = static_cast<float*>(p);

        const TensorInfo* un_t = ar.find("model.llm.unembed.weight");
        if (!un_t) {
            err = "missing model.llm.unembed.weight";
            return false;
        }
        const uint8_t* un_ptr = ar.tensor_ptr(*un_t, err);
        if (!un_ptr) return false;
        if (!quantize_bf16_tensor_to_nvfp4(un_ptr, S::kVocabPadded, S::kHiddenSize, dense_vram, stage_ptr, kStageBytes, unembed, err)) {
            return false;
        }
    }

    // 4. Per-layer dense weights (all 24 physical layers)
    std::vector<uint16_t> qrgs_host(static_cast<size_t>(S::kQrgsPaddedDim) * S::kHiddenSize, 0);
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        auto& lw = layers[l];
        lw.is_global = S::is_global_layer(l);
        lw.has_controllers = (l >= S::kLoopStart && l < S::kLoopEnd);
        const std::string pfx = "model.llm.layers." + std::to_string(l) + ".";
        void* p = nullptr;

        if (!lw.is_global) {
            if (!load_raw_to_vram(ar, pfx + "attn_norm.weight", S::kHiddenSize * 2, dense_vram, p, err)) return false;
            lw.attn_norm = static_cast<uint16_t*>(p);
            if (!load_raw_to_vram(ar, pfx + "attn.k_sconv.weight", S::kKvDim * S::kConvTaps * 2, dense_vram, p, err)) return false;
            lw.k_sconv_w = static_cast<uint16_t*>(p);
            if (!load_raw_to_vram(ar, pfx + "attn.v_sconv.weight", S::kKvDim * S::kConvTaps * 2, dense_vram, p, err)) return false;
            lw.v_sconv_w = static_cast<uint16_t*>(p);
        } else {
            if (!load_raw_to_vram(ar, pfx + "q_input_norm.weight", S::kHiddenSize * 2, dense_vram, p, err)) return false;
            lw.q_in_norm = static_cast<uint16_t*>(p);
            if (!load_raw_to_vram(ar, pfx + "k_input_norm.weight", S::kHiddenSize * 2, dense_vram, p, err)) return false;
            lw.k_in_norm = static_cast<uint16_t*>(p);
            if (!load_raw_to_vram(ar, pfx + "v_input_norm.weight", S::kHiddenSize * 2, dense_vram, p, err)) return false;
            lw.v_in_norm = static_cast<uint16_t*>(p);
            if (!load_raw_to_vram(ar, pfx + "attn.k_sconv.static_w", S::kConvTaps * S::kKvDim * 2, dense_vram, p, err)) return false;
            lw.k_sconv_w = static_cast<uint16_t*>(p);
            if (!load_raw_to_vram(ar, pfx + "attn.v_sconv.static_w", S::kConvTaps * S::kKvDim * 2, dense_vram, p, err)) return false;
            lw.v_sconv_w = static_cast<uint16_t*>(p);
            if (!load_raw_to_vram(ar, pfx + "attn.k_sconv.weight_proj", 32ull * S::kHiddenSize * 2, dense_vram, p, err)) return false;
            lw.k_sconv_proj = static_cast<uint16_t*>(p);
            if (!load_raw_to_vram(ar, pfx + "attn.v_sconv.weight_proj", 32ull * S::kHiddenSize * 2, dense_vram, p, err)) return false;
            lw.v_sconv_proj = static_cast<uint16_t*>(p);
        }

        if (!load_raw_to_vram(ar, pfx + "mlp_norm.weight", S::kHiddenSize * 2, dense_vram, p, err)) return false;
        lw.mlp_norm = static_cast<uint16_t*>(p);
        if (!load_raw_to_vram(ar, pfx + "attn_sconv.weight", S::kHiddenSize * S::kConvTaps * 2, dense_vram, p, err)) return false;
        lw.attn_sconv_w = static_cast<uint16_t*>(p);
        if (!load_raw_to_vram(ar, pfx + "mlp_sconv.weight", S::kHiddenSize * S::kConvTaps * 2, dense_vram, p, err)) return false;
        lw.mlp_sconv_w = static_cast<uint16_t*>(p);

        if (!load_raw_to_vram(ar, pfx + "attn.q_l2_clip.scale", S::kQDim * 2, dense_vram, p, err)) return false;
        lw.q_clip_scale = static_cast<uint16_t*>(p);
        if (!load_raw_to_vram(ar, pfx + "attn.rel_l2_clip.scale", S::kRDim * 2, dense_vram, p, err)) return false;
        lw.rel_clip_scale = static_cast<uint16_t*>(p);
        if (!load_raw_to_vram(ar, pfx + "attn.rel_logits_proj.proj", S::kDRel * S::kRelExtent * 2, dense_vram, p, err)) return false;
        lw.rel_logits_proj = static_cast<uint16_t*>(p);

        // Concatenate Q(3072) + R(384) + Gate(3072) + Sink(24) + 8 zero pad rows -> w_qrgs [6560, 2304] NVFP4
        std::memset(qrgs_host.data(), 0, qrgs_host.size() * sizeof(uint16_t));
        const char* qrgs_names[4] = {"attn.wq_du.weight", "attn.wr_du.weight", "attn.gate_attn.weight", "attn.attn_sink_proj.weight"};
        const uint32_t qrgs_rows[4] = {S::kQDim, S::kRDim, S::kQDim, S::kNumHeads};
        uint32_t row_off = 0;
        for (int q = 0; q < 4; ++q) {
            const TensorInfo* qt = ar.find(pfx + qrgs_names[q]);
            if (!qt) {
                err = "missing tensor: " + pfx + qrgs_names[q];
                return false;
            }
            const uint8_t* qp = ar.tensor_ptr(*qt, err);
            if (!qp) return false;
            std::memcpy(qrgs_host.data() + static_cast<size_t>(row_off) * S::kHiddenSize,
                        qp, static_cast<size_t>(qrgs_rows[q]) * S::kHiddenSize * sizeof(uint16_t));
            row_off += qrgs_rows[q];
        }
        if (!quantize_bf16_tensor_to_nvfp4(reinterpret_cast<const uint8_t*>(qrgs_host.data()),
                                           S::kQrgsPaddedDim, S::kHiddenSize,
                                           dense_vram, stage_ptr, kStageBytes, lw.w_qrgs, err)) {
            return false;
        }

        // w_k, w_v, w_o -> NVFP4
        auto load_nvfp4 = [&](const std::string& tname, uint32_t rows, uint32_t cols, ops::Nvfp4Matrix& dst) -> bool {
            const TensorInfo* ti = ar.find(tname);
            if (!ti) {
                err = "missing tensor: " + tname;
                return false;
            }
            const uint8_t* tp = ar.tensor_ptr(*ti, err);
            if (!tp) return false;
            return quantize_bf16_tensor_to_nvfp4(tp, rows, cols, dense_vram, stage_ptr, kStageBytes, dst, err);
        };
        if (!load_nvfp4(pfx + "attn.wk_dv.weight", S::kKvDim, S::kHiddenSize, lw.w_k)) return false;
        if (!load_nvfp4(pfx + "attn.wv_dv.weight", S::kKvDim, S::kHiddenSize, lw.w_v)) return false;
        if (!load_nvfp4(pfx + "attn.wo_ud.weight", S::kHiddenSize, S::kQDim, lw.w_o)) return false;

        // Cross-pass loop controllers (layers 6..17)
        if (lw.has_controllers) {
            const char* cnames[4] = {"attn", "k", "v", "mlp"};
            for (int c = 0; c < 4; ++c) {
                const std::string cpfx = pfx + "controllers." + cnames[c] + ".";
                if (!load_raw_to_vram(ar, cpfx + "down_weight", S::kGateRank * 2ull * S::kHiddenSize * 2, dense_vram, p, err)) return false;
                lw.ctrl[c].down_w = static_cast<uint16_t*>(p);
                if (!load_raw_to_vram(ar, cpfx + "forget_weight", S::kHiddenSize * static_cast<uint64_t>(S::kGateRank) * 2, dense_vram, p, err)) return false;
                lw.ctrl[c].forget_w = static_cast<uint16_t*>(p);
                if (!load_raw_to_vram(ar, cpfx + "gain_weight", S::kHiddenSize * static_cast<uint64_t>(S::kGateRank) * 2, dense_vram, p, err)) return false;
                lw.ctrl[c].gain_w = static_cast<uint16_t*>(p);
            }
        }

        // MoE router (BF16 weight + F32 bias)
        if (!load_raw_to_vram(ar, pfx + "mlp.gate.weight", S::kNumExperts * static_cast<uint64_t>(S::kHiddenSize) * 2, dense_vram, p, err)) return false;
        lw.router_w = static_cast<uint16_t*>(p);
        if (!load_raw_to_vram(ar, pfx + "mlp.gate.bias", S::kNumExperts * sizeof(float), dense_vram, p, err)) return false;
        lw.router_bias = static_cast<float*>(p);
    }
    dense_load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dense0).count();

    // 5. Load & pack all 3,072 routed experts into pinned host RAM (NVFP4 L0..19 + GPU MXFP8->NVFP4 L20..23)
    const auto t_exp0 = std::chrono::steady_clock::now();
    const uint64_t host_exp_bytes = static_cast<uint64_t>(S::kTotalExperts) * S::kExpertSlotBytes;
    if (!pinned_experts.init(host_exp_bytes, /*gpu_mapped=*/false, err)) return false;
    uint8_t* host_base = pinned_experts.host_base();

    constexpr uint64_t kW13DataExp = S::kGateDataBytes + S::kUpDataBytes;     // 2,654,208
    constexpr uint64_t kW13ScaleExp = S::kGateScaleBytes + S::kUpScaleBytes;  //   331,776
    constexpr uint64_t kW2DataExp = S::kDownDataBytes;                        // 1,327,104
    constexpr uint64_t kW2ScaleExp = S::kDownScaleBytes;                      //   165,888

    // L0..19: raw NVFP4 safetensors -> deinterleave w13 into uniform slot (parallelized across CPU threads!)
    for (uint32_t l = 0; l < 20u; ++l) {
        const std::string epfx = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
        const TensorInfo* t_w13 = ar.find(epfx + "w13_weight");
        const TensorInfo* t_w13s = ar.find(epfx + "w13_weight_scale");
        const TensorInfo* t_w13a = ar.find(epfx + "w13_weight_amax");
        const TensorInfo* t_w13d = ar.find(epfx + "w13_weight_outer_scale_denominator");
        const TensorInfo* t_w2 = ar.find(epfx + "w2_weight");
        const TensorInfo* t_w2s = ar.find(epfx + "w2_weight_scale");
        const TensorInfo* t_w2a = ar.find(epfx + "w2_weight_amax");
        const TensorInfo* t_w2d = ar.find(epfx + "w2_weight_outer_scale_denominator");
        if (!t_w13 || !t_w13s || !t_w13a || !t_w13d || !t_w2 || !t_w2s || !t_w2a || !t_w2d) {
            err = "missing NVFP4 expert tensors on layer " + std::to_string(l);
            return false;
        }
        const uint8_t* p_w13 = ar.tensor_ptr(*t_w13, err);
        const uint8_t* p_w13s = ar.tensor_ptr(*t_w13s, err);
        const auto* p_w13a = reinterpret_cast<const float*>(ar.tensor_ptr(*t_w13a, err));
        const auto* p_w13d = reinterpret_cast<const float*>(ar.tensor_ptr(*t_w13d, err));
        const uint8_t* p_w2 = ar.tensor_ptr(*t_w2, err);
        const uint8_t* p_w2s = ar.tensor_ptr(*t_w2s, err);
        const auto* p_w2a = reinterpret_cast<const float*>(ar.tensor_ptr(*t_w2a, err));
        const auto* p_w2d = reinterpret_cast<const float*>(ar.tensor_ptr(*t_w2d, err));
        if (!p_w13 || !p_w13s || !p_w13a || !p_w13d || !p_w2 || !p_w2s || !p_w2a || !p_w2d) return false;

        const float inv_d13 = 1.0f / p_w13d[0];
        const float inv_d2 = 1.0f / p_w2d[0];

        constexpr uint32_t kWorkers = 8;
        std::vector<std::thread> ths;
        ths.reserve(kWorkers);
        for (uint32_t t = 0; t < kWorkers; ++t) {
            ths.emplace_back([&, t]() {
                const uint32_t e0 = (S::kNumExperts * t) / kWorkers;
                const uint32_t e1 = (S::kNumExperts * (t + 1)) / kWorkers;
                for (uint32_t e = e0; e < e1; ++e) {
                    const uint64_t gid = static_cast<uint64_t>(l) * S::kNumExperts + e;
                    uint8_t* slot = host_base + gid * S::kExpertSlotBytes;
                    pack_deinterleaved_w13(p_w13 + e * kW13DataExp, p_w13s + e * kW13ScaleExp, slot);
                    std::memcpy(slot + S::kDownDataOff, p_w2 + e * kW2DataExp, kW2DataExp);
                    std::memcpy(slot + S::kDownScaleOff, p_w2s + e * kW2ScaleExp, kW2ScaleExp);
                    ExpertMeta meta{};
                    const float s13 = p_w13a[e] * inv_d13;
                    const float s2 = p_w2a[e] * inv_d2;
                    meta.gate_weight_scale2 = s13;
                    meta.up_weight_scale2 = s13;
                    meta.down_weight_scale2 = s2;
                    std::memcpy(slot + S::kMetaOff, &meta, sizeof(meta));
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    // L20..23: MXFP8 -> NVFP4 on GPU in 16-expert batches (fits inside our 144 MiB staging arena!)
    {
        constexpr uint32_t kBatchE = 16;
        constexpr uint64_t kMxW13Bytes = static_cast<uint64_t>(kBatchE) * (2u * S::kMoeInter) * S::kHiddenSize;      // 84.9 MB
        constexpr uint64_t kMxS13Bytes = static_cast<uint64_t>(kBatchE) * (2u * S::kMoeInter) * (S::kHiddenSize / 32); // 2.65 MB
        constexpr uint64_t kDstW13Bytes = static_cast<uint64_t>(kBatchE) * kW13DataExp;                             // 42.5 MB
        constexpr uint64_t kDstS13Bytes = static_cast<uint64_t>(kBatchE) * kW13ScaleExp;                            //  5.3 MB
        static_assert(kMxW13Bytes + kMxS13Bytes + kDstW13Bytes + kDstS13Bytes + 4096 <= kStageBytes);

        auto* d_base = static_cast<uint8_t*>(stage_ptr);
        uint8_t* d_mx_w = d_base;
        uint8_t* d_mx_s = d_mx_w + align_up(kMxW13Bytes, 256);
        uint8_t* d_nv_w = d_mx_s + align_up(kMxS13Bytes, 256);
        uint8_t* d_nv_s = d_nv_w + align_up(kDstW13Bytes, 256);
        auto* d_nv_es = reinterpret_cast<float*>(d_nv_s + align_up(kDstS13Bytes, 256));

        std::vector<uint8_t> h_nv_w(kDstW13Bytes);
        std::vector<uint8_t> h_nv_s(kDstS13Bytes);
        std::vector<float> h_es13(S::kNumExperts);
        std::vector<float> h_es2(S::kNumExperts);

        for (uint32_t l = 20u; l < S::kNumLayers; ++l) {
            const std::string epfx = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
            const TensorInfo* t_w13 = ar.find(epfx + "w13_weight");
            const TensorInfo* t_w13s = ar.find(epfx + "w13_weight_scale");
            const TensorInfo* t_w2 = ar.find(epfx + "w2_weight");
            const TensorInfo* t_w2s = ar.find(epfx + "w2_weight_scale");
            if (!t_w13 || !t_w13s || !t_w2 || !t_w2s) {
                err = "missing MXFP8 expert tensors on layer " + std::to_string(l);
                return false;
            }
            const uint8_t* p_w13 = ar.tensor_ptr(*t_w13, err);
            const uint8_t* p_w13s = ar.tensor_ptr(*t_w13s, err);
            const uint8_t* p_w2 = ar.tensor_ptr(*t_w2, err);
            const uint8_t* p_w2s = ar.tensor_ptr(*t_w2s, err);
            if (!p_w13 || !p_w13s || !p_w2 || !p_w2s) return false;

            const uint64_t mx13_w_e = static_cast<uint64_t>(2u * S::kMoeInter) * S::kHiddenSize;
            const uint64_t mx13_s_e = static_cast<uint64_t>(2u * S::kMoeInter) * (S::kHiddenSize / 32u);
            const uint64_t mx2_w_e = static_cast<uint64_t>(S::kHiddenSize) * S::kMoeInter;
            const uint64_t mx2_s_e = static_cast<uint64_t>(S::kHiddenSize) * (S::kMoeInter / 32u);

            for (uint32_t e0 = 0; e0 < S::kNumExperts; e0 += kBatchE) {
                // Convert w13 batch
                if (!cuda_copy_h2d(d_mx_w, p_w13 + e0 * mx13_w_e, kBatchE * mx13_w_e, err)) return false;
                if (!cuda_copy_h2d(d_mx_s, p_w13s + e0 * mx13_s_e, kBatchE * mx13_s_e, err)) return false;
                if (!kernels::convert_mxfp8_to_nvfp4_experts(
                        d_mx_w, d_mx_s, d_nv_w, d_nv_s, d_nv_es, kBatchE, 2u * S::kMoeInter, S::kHiddenSize, nullptr, err)) {
                    return false;
                }
                if (!cuda_copy_d2h(h_nv_w.data(), d_nv_w, kBatchE * kW13DataExp, err)) return false;
                if (!cuda_copy_d2h(h_nv_s.data(), d_nv_s, kBatchE * kW13ScaleExp, err)) return false;
                if (!cuda_copy_d2h(h_es13.data() + e0, d_nv_es, kBatchE * sizeof(float), err)) return false;

                for (uint32_t b = 0; b < kBatchE; ++b) {
                    const uint64_t gid = static_cast<uint64_t>(l) * S::kNumExperts + (e0 + b);
                    uint8_t* slot = host_base + gid * S::kExpertSlotBytes;
                    pack_deinterleaved_w13(h_nv_w.data() + b * kW13DataExp, h_nv_s.data() + b * kW13ScaleExp, slot);
                }

                // Convert w2 batch
                if (!cuda_copy_h2d(d_mx_w, p_w2 + e0 * mx2_w_e, kBatchE * mx2_w_e, err)) return false;
                if (!cuda_copy_h2d(d_mx_s, p_w2s + e0 * mx2_s_e, kBatchE * mx2_s_e, err)) return false;
                if (!kernels::convert_mxfp8_to_nvfp4_experts(
                        d_mx_w, d_mx_s, d_nv_w, d_nv_s, d_nv_es, kBatchE, S::kHiddenSize, S::kMoeInter, nullptr, err)) {
                    return false;
                }
                if (!cuda_copy_d2h(h_nv_w.data(), d_nv_w, kBatchE * kW2DataExp, err)) return false;
                if (!cuda_copy_d2h(h_nv_s.data(), d_nv_s, kBatchE * kW2ScaleExp, err)) return false;
                if (!cuda_copy_d2h(h_es2.data() + e0, d_nv_es, kBatchE * sizeof(float), err)) return false;

                for (uint32_t b = 0; b < kBatchE; ++b) {
                    const uint64_t gid = static_cast<uint64_t>(l) * S::kNumExperts + (e0 + b);
                    uint8_t* slot = host_base + gid * S::kExpertSlotBytes;
                    std::memcpy(slot + S::kDownDataOff, h_nv_w.data() + b * kW2DataExp, kW2DataExp);
                    std::memcpy(slot + S::kDownScaleOff, h_nv_s.data() + b * kW2ScaleExp, kW2ScaleExp);
                    ExpertMeta meta{};
                    meta.gate_weight_scale2 = h_es13[e0 + b];
                    meta.up_weight_scale2 = h_es13[e0 + b];
                    meta.down_weight_scale2 = h_es2[e0 + b];
                    std::memcpy(slot + S::kMetaOff, &meta, sizeof(meta));
                }
            }
        }
    }

    stage_vram.release();
    experts_load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_exp0).count();

    if (!defer_expert_cache) {
        if (!allocate_expert_cache(192ull << 20, err)) return false;
    }
    return true;
}

bool Inkling2Weights::allocate_expert_cache(uint64_t headroom_bytes, std::string& err) {
    uint64_t free_b = 0, total_b = 0;
    if (!query_vram_usage(free_b, total_b, err)) return false;
    if (free_b <= headroom_bytes + S::kExpertSlotBytes) {
        expert_cache_slots = 0;
        return true;
    }
    uint32_t slots = static_cast<uint32_t>((free_b - headroom_bytes) / S::kExpertSlotBytes);
    if (slots > S::kTotalExperts) slots = S::kTotalExperts;
    // Retry slightly smaller if driver fragmentation rejects exact free_b - headroom
    while (slots > 0) {
        const uint64_t bytes = static_cast<uint64_t>(slots) * S::kExpertSlotBytes;
        if (expert_cache_vram.init(bytes, err)) {
            expert_cache_slots = slots;
            return true;
        }
        err.clear();
        slots = (slots > 16u) ? (slots - 16u) : 0u;
    }
    expert_cache_slots = 0;
    return true;
}

}  // namespace extensa::models::inkling2_mini
