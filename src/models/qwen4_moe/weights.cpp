#include "extensa/models/qwen4_moe/weights.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>

namespace extensa::models::qwen4_moe {

bool PleTableStore::fetch_rows(const uint64_t* global_row_ids, size_t count, uint8_t* dst_fp8, std::string& err) {
    if (count == 0) return true;
    std::vector<IoReadReq> reqs(count);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t gid = global_row_ids[i];
        EXTENSA_ASSERT_MSG(gid < total_rows, "PLE global row index out of bounds");
        const uint32_t shard_idx = static_cast<uint32_t>(gid / rows_per_shard);
        EXTENSA_ASSERT(shard_idx < Qwen4A3BShape::kPleNumShards);
        const uint64_t local_row = gid - static_cast<uint64_t>(shard_idx) * rows_per_shard;
        const auto& sl = shards[shard_idx];
        EXTENSA_ASSERT(local_row < sl.rows);
        reqs[i].file_index = sl.io_file_index;
        reqs[i].file_offset = sl.file_offset + local_row * Qwen4A3BShape::kPleRowDim;
        reqs[i].nbytes = Qwen4A3BShape::kPleRowDim;
        reqs[i].dst = dst_fp8 + i * Qwen4A3BShape::kPleRowDim;
    }
    return io.read_batch(reqs.data(), reqs.size(), err);
}

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

enum class F32Transform { Identity, AddOne, NegExp };

struct StagingUploader {
    SafeTensorsArchive& ar;
    VramArena& vram;
    VramArena& staging;
    bool dense_bf16{false};
    LoraAdapter* lora{nullptr};

    bool maybe_merge_lora(uint16_t* d_bf16,
                          const std::string& tensor_name,
                          uint32_t rows,
                          uint32_t cols,
                          std::string& err) {
        if (lora == nullptr || !lora->is_loaded()) return true;
        return lora->maybe_merge_gpu(d_bf16, tensor_name, rows, cols, staging, /*stream=*/nullptr, err);
    }

    bool load_bf16_raw(const std::string& name, uint16_t*& out_dev, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16) {
            err = "expected BF16 for " + name + ", got " + dtype_name(t->dtype);
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;
        out_dev = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
        if (!cuda_copy_h2d(out_dev, ptr, t->nbytes, err)) return false;
        if (lora != nullptr && lora->is_loaded() && t->shape.size() == 2) {
            staging.reset();
            if (!maybe_merge_lora(out_dev, name, static_cast<uint32_t>(t->shape[0]),
                                  static_cast<uint32_t>(t->shape[1]), err)) {
                return false;
            }
        }
        return true;
    }

    bool load_f32_vec(const std::string& name, F32Transform xform, float*& out_dev, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 && t->dtype != DType::F32) {
            err = "expected BF16/F32 for " + name + ", got " + dtype_name(t->dtype);
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;
        const size_t n = static_cast<size_t>(t->numel());
        std::vector<float> host(n);
        if (t->dtype == DType::BF16) {
            const auto* src = reinterpret_cast<const uint16_t*>(ptr);
            for (size_t i = 0; i < n; ++i) host[i] = bf16_bits_to_f32(src[i]);
        } else {
            std::memcpy(host.data(), ptr, n * sizeof(float));
        }
        if (xform == F32Transform::AddOne) {
            for (size_t i = 0; i < n; ++i) host[i] += 1.0f;
        } else if (xform == F32Transform::NegExp) {
            for (size_t i = 0; i < n; ++i) host[i] = static_cast<float>(-std::exp(static_cast<double>(host[i])));
        }
        out_dev = static_cast<float*>(vram.alloc(n * sizeof(float), 256));
        return cuda_copy_h2d(out_dev, host.data(), n * sizeof(float), err);
    }

    bool load_fp8_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                        ops::Fp8Matrix& out, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        if (dense_bf16) {
            out.bf16_ref = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
            if (!cuda_copy_h2d(out.bf16_ref, ptr, t->nbytes, err)) return false;
            if (lora != nullptr && lora->is_loaded()) {
                staging.reset();
                if (!maybe_merge_lora(out.bf16_ref, name, expected_rows, expected_cols, err)) return false;
            }
            return true;
        }

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!cuda_copy_h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.data = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.scale_bytes(), 256));
        return ops::quantize_bf16_to_fp8_rowwise(tmp_dev, out.data, out.row_scales, expected_rows, expected_cols, err);
    }

    bool load_mxfp8_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                          ops::MxFp8Matrix& out, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        if (dense_bf16) {
            out.bf16_ref = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
            if (!cuda_copy_h2d(out.bf16_ref, ptr, t->nbytes, err)) return false;
            if (lora != nullptr && lora->is_loaded()) {
                staging.reset();
                if (!maybe_merge_lora(out.bf16_ref, name, expected_rows, expected_cols, err)) return false;
            }
            return true;
        }

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!cuda_copy_h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.data = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.scales = static_cast<uint8_t*>(vram.alloc(out.scale_bytes(), 256));
        return ops::quantize_bf16_to_mxfp8_block32(tmp_dev, out.data, out.scales, expected_rows, expected_cols, err);
    }

    bool load_nvfp4_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                          ops::Nvfp4Matrix& out, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!cuda_copy_h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        out.data = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.group_scales = static_cast<uint8_t*>(vram.alloc(out.group_scale_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.row_scale_bytes(), 256));
        return ops::quantize_bf16_to_nvfp4_46(tmp_dev, out.data, out.group_scales, out.row_scales,
                                              expected_rows, expected_cols, err);
    }

    bool load_q6_quant(const std::string& name, uint32_t expected_rows, uint32_t expected_cols,
                       ops::Q6Matrix& out, std::string& err) {
        const TensorInfo* t = ar.find(name);
        if (!t) { err = "missing tensor: " + name; return false; }
        if (t->dtype != DType::BF16 || t->shape.size() != 2 ||
            static_cast<uint32_t>(t->shape[0]) != expected_rows ||
            static_cast<uint32_t>(t->shape[1]) != expected_cols) {
            err = "shape/dtype mismatch for " + name;
            return false;
        }
        const uint8_t* ptr = ar.tensor_ptr(*t, err);
        if (!ptr) return false;

        out.rows = expected_rows;
        out.cols = expected_cols;
        if (dense_bf16) {
            out.bf16_ref = static_cast<uint16_t*>(vram.alloc(t->nbytes, 256));
            if (!cuda_copy_h2d(out.bf16_ref, ptr, t->nbytes, err)) return false;
            if (lora != nullptr && lora->is_loaded()) {
                staging.reset();
                if (!maybe_merge_lora(out.bf16_ref, name, expected_rows, expected_cols, err)) return false;
            }
            return true;
        }

        staging.reset();
        auto* tmp_dev = static_cast<uint16_t*>(staging.alloc(t->nbytes, 256));
        if (!cuda_copy_h2d(tmp_dev, ptr, t->nbytes, err)) return false;
        if (!maybe_merge_lora(tmp_dev, name, expected_rows, expected_cols, err)) return false;

        out.blocks = static_cast<uint8_t*>(vram.alloc(out.data_bytes(), 256));
        out.row_scales = static_cast<float*>(vram.alloc(out.row_scale_bytes(), 256));
        return ops::quantize_bf16_to_q6_32(tmp_dev, out.blocks, out.row_scales,
                                          expected_rows, expected_cols, err);
    }
};

// Bump when the expert slot layout (shape.hpp offsets / ExpertMeta) changes so old expert store files are rebuilt.
constexpr uint32_t kExpertStoreLayoutVersion = 1;

// The 12 source ranges of every routed expert and where each lands in its kExpertSlotBytes slot.
// Shared by the in-RAM packer and the opt-in expert store builder, so both produce the same bytes.
bool collect_expert_copy_ops(const SafeTensorsArchive& ar, std::vector<ExpertStoreCopyOp>& ops, std::string& err) {
    using S = Qwen4A3BShape;
    ops.clear();
    ops.reserve(static_cast<size_t>(S::kTotalExperts) * 12u);
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const std::string lprefix = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
        for (uint32_t e = 0; e < S::kNumExperts; ++e) {
            const uint64_t slot_off = (static_cast<uint64_t>(l) * S::kNumExperts + e) * S::kExpertSlotBytes;
            const std::string ep = lprefix + std::to_string(e);
            auto enqueue = [&](const std::string& suf, uint64_t rel_dst, uint64_t expected_b) -> bool {
                const TensorInfo* info = ar.find(ep + suf);
                if (!info || info->nbytes != expected_b) {
                    err = "missing/bad expert tensor " + ep + suf;
                    return false;
                }
                ops.push_back(ExpertStoreCopyOp{info->shard_index, static_cast<uint32_t>(expected_b),
                                                info->file_offset, slot_off + rel_dst});
                return true;
            };
            if (!enqueue(".gate_proj.weight", S::kGateDataOff, S::kGateDataBytes)) return false;
            if (!enqueue(".gate_proj.weight_scale", S::kGateScaleOff, S::kGateScaleBytes)) return false;
            if (!enqueue(".up_proj.weight", S::kUpDataOff, S::kUpDataBytes)) return false;
            if (!enqueue(".up_proj.weight_scale", S::kUpScaleOff, S::kUpScaleBytes)) return false;
            if (!enqueue(".down_proj.weight", S::kDownDataOff, S::kDownDataBytes)) return false;
            if (!enqueue(".down_proj.weight_scale", S::kDownScaleOff, S::kDownScaleBytes)) return false;
            if (!enqueue(".gate_proj.input_scale", S::kMetaOff + offsetof(ExpertMeta, gate_input_scale), sizeof(float))) return false;
            if (!enqueue(".gate_proj.weight_scale_2", S::kMetaOff + offsetof(ExpertMeta, gate_weight_scale2), sizeof(float))) return false;
            if (!enqueue(".up_proj.input_scale", S::kMetaOff + offsetof(ExpertMeta, up_input_scale), sizeof(float))) return false;
            if (!enqueue(".up_proj.weight_scale_2", S::kMetaOff + offsetof(ExpertMeta, up_weight_scale2), sizeof(float))) return false;
            if (!enqueue(".down_proj.input_scale", S::kMetaOff + offsetof(ExpertMeta, down_input_scale), sizeof(float))) return false;
            if (!enqueue(".down_proj.weight_scale_2", S::kMetaOff + offsetof(ExpertMeta, down_weight_scale2), sizeof(float))) return false;
        }
    }
    return true;
}

}  // namespace

bool build_expert_store_spec(const SafeTensorsArchive& ar, ExpertStoreSpec& spec, std::string& err) {
    using S = Qwen4A3BShape;
    spec = ExpertStoreSpec{};
    for (const auto& sh : ar.shards()) spec.shard_paths.push_back(sh.path);
    spec.slot_bytes = S::kExpertSlotBytes;
    spec.num_slots = S::kTotalExperts;
    spec.layout_version = kExpertStoreLayoutVersion;
    return collect_expert_copy_ops(ar, spec.ops, err);
}

bool Qwen4Weights::load(const std::string& model_dir,
                        const DeviceInfo& dev,
                        uint32_t ctx_tokens,
                        bool direct_io_ple,
                        std::string& err,
                        uint64_t extra_vram_reserve_bytes,
                        bool defer_expert_cache) {
    using S = Qwen4A3BShape;
    using Clock = std::chrono::steady_clock;

    this->model_dir = model_dir;
    lora_loaded = false;
    lora_rank = 0;
    lora_alpha = 0.0f;
    lora_effective_scale = 0.0f;
    lora_merged_pairs = 0;
    lora_total_pairs = 0;
    lora_merge_sec = 0.0;
    lora_base_model.clear();

    if (!load_config(model_dir, config, err)) return false;
    std::string mismatch;
    if (!config.matches_a3b_shape(mismatch)) {
        err = "config does not match Qwen4-35B-A3B shape: " + mismatch;
        return false;
    }

    LoraAdapter lora;
    if (!lora_dir.empty()) {
        if (!lora.load(lora_dir, lora_scale, err)) return false;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir, err)) return false;

    const bool dense_bf16 =
        (std::getenv("EXTENSA_DENSE_BF16") != nullptr && std::atoi(std::getenv("EXTENSA_DENSE_BF16")) != 0);
    const MemoryPlan plan = compute_memory_plan(config, dev, ctx_tokens, /*fp8_dense=*/!dense_bf16, /*q4_kv=*/false);
    const uint64_t lora_staging_bytes =
        lora.is_loaded() ? std::max<uint64_t>(4ull << 20, align_up(lora.max_ab_bytes() + 512, 4096)) : 0ull;

    // Upfront VRAM & host RAM checks so tight laptops get an actionable error instead of raw OOM/SIGKILL.
    {
        auto gib_str = [](uint64_t b) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
            return std::string(buf);
        };
        const uint64_t staging_bytes =
            dense_bf16 ? lora_staging_bytes
                       : (static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * 2 + 4096 + lora_staging_bytes);
        const uint64_t min_vram_load = plan.dense_vram_bytes + staging_bytes;
        const uint64_t min_vram_run = plan.dense_vram_bytes + plan.gdn_state_vram_bytes +
                                      plan.qsa_kv_vram_bytes + plan.workspace_vram_bytes + extra_vram_reserve_bytes;
        const uint64_t min_vram = std::max(min_vram_load, min_vram_run);
        if (dev.vram_free_bytes > 0 && dev.vram_free_bytes < min_vram) {
            err = "insufficient free GPU VRAM: " + gib_str(dev.vram_free_bytes) + " free on " + dev.name +
                  ", need at least " + gib_str(min_vram) + " (close GPU-heavy apps or stop other models)";
            return false;
        }

        const HostMemInfo hmem = query_host_mem_info();
        // The opt-in file-backed store keeps experts in the page cache, so only embeddings need RAM + swap.
        const bool file_store = (expert_store.mode == ExpertStoreMode::Mmap);
        const uint64_t needed_host = plan.host_embed_ram_bytes + (file_store ? 0ull : plan.pinned_experts_ram_bytes);
        if (hmem.total_bytes > 0 && hmem.total_bytes + hmem.swap_free_bytes < needed_host + (1ull << 30)) {
            err = "insufficient host memory for offloaded NVFP4 experts: need ~" + gib_str(needed_host) +
                  " (32 GB RAM recommended for 8 GB GPUs; detected " + gib_str(hmem.total_bytes) +
                  " RAM + " + gib_str(hmem.swap_free_bytes) + " free swap)";
#ifndef _WIN32
            if (!file_store) {
                err += "; or pass --expert-store mmap to page experts from a one-time " +
                       gib_str(plan.pinned_experts_ram_bytes) + " cache file on disk";
            }
#endif
            return false;
        }
        if (!file_store && hmem.available_bytes > 0 &&
            hmem.available_bytes < plan.pinned_experts_ram_bytes + (2ull << 30)) {
            std::fprintf(stderr,
                         "[extensa] note: %s host RAM available (< %.1f GiB for pinned experts) — "
                         "using laptop-safe pageable expert arena.\n",
                         gib_str(hmem.available_bytes).c_str(),
                         static_cast<double>(plan.pinned_experts_ram_bytes + (2ull << 30)) / (1024.0 * 1024.0 * 1024.0));
#ifndef _WIN32
            if (hmem.available_bytes < plan.pinned_experts_ram_bytes) {
                std::fprintf(stderr,
                             "[extensa] hint: the expert arena does not fit in RAM and will swap. "
                             "--expert-store mmap (EXTENSA_EXPERT_STORE=mmap) pages experts from a one-time %s "
                             "cache file instead.\n",
                             gib_str(plan.pinned_experts_ram_bytes).c_str());
            }
#endif
        }
    }

    // 1. Setup PLE io_uring store (Shards 1..5, ZERO RAM copy!)
    {
        std::vector<std::string> ple_paths;
        std::unordered_map<uint32_t, uint32_t> shard_to_io_idx;
        ple.total_rows = 0;
        ple.total_bytes = 0;
        for (uint32_t s = 0; s < S::kPleNumShards; ++s) {
            const std::string name =
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
            const TensorInfo* t = ar.find(name);
            if (!t || t->dtype != DType::F8_E4M3 || t->shape.size() != 2 ||
                static_cast<uint32_t>(t->shape[1]) != S::kPleRowDim) {
                err = "invalid or missing PLE shard tensor: " + name;
                return false;
            }
            auto it = shard_to_io_idx.find(t->shard_index);
            uint32_t io_idx = 0;
            if (it == shard_to_io_idx.end()) {
                io_idx = static_cast<uint32_t>(ple_paths.size());
                shard_to_io_idx.emplace(t->shard_index, io_idx);
                ple_paths.push_back(ar.shards()[t->shard_index].path);
            } else {
                io_idx = it->second;
            }
            const uint64_t rows = static_cast<uint64_t>(t->shape[0]);
            if (s == 0) ple.rows_per_shard = rows;
            ple.shards[s] = {io_idx, t->file_offset, rows};
            ple.total_rows += rows;
            ple.total_bytes += t->nbytes;
        }
        auto read_meta = [&](const std::string& name, void* dst, uint64_t expected_bytes) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || t->nbytes != expected_bytes) {
                err = "missing/size-mismatch PLE metadata tensor: " + name;
                return false;
            }
            return ar.read_tensor(*t, dst, err);
        };
        if (!read_meta("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                       ple.head_offsets.data(), sizeof(ple.head_offsets))) return false;
        if (!read_meta("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                       ple.head_vocab_sizes.data(), sizeof(ple.head_vocab_sizes))) return false;
        if (!read_meta("model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                       ple.layer_multipliers.data(), sizeof(ple.layer_multipliers))) return false;
        {
            // SPEC-09 C1: Support both F32 (4 B) and BF16 (2 B, Integral-Inference) PLE weight_scale!
            const std::string ws_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
            const TensorInfo* ws_t = ar.find(ws_name);
            if (!ws_t) {
                err = "missing PLE metadata tensor: " + ws_name;
                return false;
            }
            if (ws_t->dtype == DType::F32 && ws_t->nbytes == sizeof(float)) {
                if (!ar.read_tensor(*ws_t, &ple.weight_scale, err)) return false;
            } else if (ws_t->dtype == DType::BF16 && ws_t->nbytes == sizeof(uint16_t)) {
                uint16_t bf16_bits = 0;
                if (!ar.read_tensor(*ws_t, &bf16_bits, err)) return false;
                const uint32_t f32_bits = static_cast<uint32_t>(bf16_bits) << 16;
                std::memcpy(&ple.weight_scale, &f32_bits, sizeof(float));
            } else {
                err = "unsupported dtype/size for PLE weight_scale: " + ws_name;
                return false;
            }
        }

        if (!ple.io.init(ple_paths, /*queue_depth=*/128, direct_io_ple, err)) return false;
    }

    // 2. Load host embed_tokens (BF16, 970 MiB in pageable host RAM)
    {
        const TensorInfo* emb = ar.find("model.language_model.embed_tokens.weight");
        if (!emb || emb->dtype != DType::BF16 || emb->nbytes != plan.host_embed_ram_bytes) {
            err = "missing or malformed embed_tokens.weight";
            return false;
        }
        host_embed_tokens.resize(static_cast<size_t>(S::kVocabSize) * S::kHiddenSize);
        if (!ar.read_tensor(*emb, host_embed_tokens.data(), err)) return false;
        if (lora.is_loaded()) {
            if (!lora.maybe_merge_cpu(host_embed_tokens.data(), "model.language_model.embed_tokens.weight",
                                      S::kVocabSize, S::kHiddenSize, err)) {
                return false;
            }
        }
    }

    // 3. Allocate dense VRAM arena + temporary BF16 staging buffer (~972 MiB, freed right after dense load)
    const auto t_dense0 = Clock::now();
    if (!dense_vram.init(plan.dense_vram_bytes, err)) return false;
    {
        VramArena staging;
        if (!dense_bf16) {
            const uint64_t max_bf16_bytes =
                static_cast<uint64_t>(S::kVocabSize) * S::kHiddenSize * 2 + 4096 + lora_staging_bytes;
            if (!staging.init(max_bf16_bytes, err)) return false;
        } else if (lora.is_loaded()) {
            if (!staging.init(lora_staging_bytes, err)) return false;
        }
        StagingUploader up{ar, dense_vram, staging, dense_bf16, lora.is_loaded() ? &lora : nullptr};

        auto load_hc = [&](const std::string& prefix, bool has_inject, HyperConnWeights& hc) -> bool {
            if (!up.load_q6_quant(prefix + ".input_mix_weight_down.weight", S::kHcLowRank, S::kHcStreamDim, hc.down, err))
                return false;
            if (!up.load_fp8_quant(prefix + ".input_mix_weight_up.weight", S::kHcStreamDim, S::kHcLowRank, hc.up, err))
                return false;
            if (!up.load_f32_vec(prefix + ".hc_norm.weight", F32Transform::AddOne, hc.hc_norm, err)) return false;
            if (has_inject) {
                if (!up.load_bf16_raw(prefix + ".block_inject_weight.weight", hc.block_inject, err)) return false;
            }
            return true;
        };

        for (uint32_t l = 0; l < S::kNumLayers; ++l) {
            auto& lw = layers[l];
            lw.is_qsa = S::is_qsa_layer(l);
            const std::string lp = "model.language_model.layers." + std::to_string(l);

            if (!load_hc(lp + ".attn_hyper_connection", true, lw.attn_hc)) return false;
            if (!load_hc(lp + ".mlp_hyper_connection", true, lw.mlp_hc)) return false;

            if (!lw.is_qsa) {
                const std::string ap = lp + ".linear_attn";
                if (!up.load_q6_quant(ap + ".in_proj_qkv.weight", S::kGdnQkvDim, S::kHiddenSize, lw.gdn_qkv, err)) return false;
                if (!up.load_q6_quant(ap + ".in_proj_z.weight", S::kGdnValDim, S::kHiddenSize, lw.gdn_z, err)) return false;
                if (!up.load_q6_quant(ap + ".out_proj.weight", S::kHiddenSize, S::kGdnValDim, lw.gdn_out, err)) return false;
                if (!up.load_bf16_raw(ap + ".in_proj_a.weight", lw.gdn_in_a, err)) return false;
                if (!up.load_bf16_raw(ap + ".in_proj_b.weight", lw.gdn_in_b, err)) return false;
                if (!up.load_f32_vec(ap + ".conv1d.weight", F32Transform::Identity, lw.gdn_conv1d, err)) return false;
                if (!up.load_f32_vec(ap + ".A_log", F32Transform::NegExp, lw.gdn_a_negexp, err)) return false;
                if (!up.load_f32_vec(ap + ".dt_bias", F32Transform::Identity, lw.gdn_dt_bias, err)) return false;
                if (!up.load_f32_vec(ap + ".norm.weight", F32Transform::Identity, lw.gdn_norm, err)) return false;
            } else {
                const std::string ap = lp + ".self_attn";
                if (!up.load_q6_quant(ap + ".q_proj.weight", S::kQsaQProjOut, S::kHiddenSize, lw.qsa_q, err)) return false;
                if (!up.load_q6_quant(ap + ".k_proj.weight", S::kQsaKvDim, S::kHiddenSize, lw.qsa_k, err)) return false;
                if (!up.load_q6_quant(ap + ".v_proj.weight", S::kQsaKvDim, S::kHiddenSize, lw.qsa_v, err)) return false;
                if (!up.load_q6_quant(ap + ".o_proj.weight", S::kHiddenSize, S::kQsaQDim, lw.qsa_o, err)) return false;
                if (!up.load_q6_quant(ap + ".indexer.index_qk_proj.weight", S::kIdxProjOut, S::kHiddenSize, lw.idx_qk, err)) return false;
                if (!up.load_f32_vec(ap + ".q_norm.weight", F32Transform::AddOne, lw.qsa_q_norm, err)) return false;
                if (!up.load_f32_vec(ap + ".k_norm.weight", F32Transform::AddOne, lw.qsa_k_norm, err)) return false;
                if (!up.load_f32_vec(ap + ".indexer.q_layernorm.weight", F32Transform::AddOne, lw.idx_q_ln, err)) return false;
                if (!up.load_f32_vec(ap + ".indexer.k_layernorm.weight", F32Transform::AddOne, lw.idx_k_ln, err)) return false;
            }

            if (!up.load_bf16_raw(lp + ".mlp.gate.weight", lw.router_gate, err)) return false;
            if (!up.load_mxfp8_quant(lp + ".mlp.shared_expert.gate_proj.weight", S::kSharedInter, S::kHiddenSize, lw.shared_gate, err)) return false;
            if (!up.load_mxfp8_quant(lp + ".mlp.shared_expert.up_proj.weight", S::kSharedInter, S::kHiddenSize, lw.shared_up, err)) return false;
            if (!up.load_mxfp8_quant(lp + ".mlp.shared_expert.down_proj.weight", S::kHiddenSize, S::kSharedInter, lw.shared_down, err)) return false;
            if (!up.load_bf16_raw(lp + ".mlp.shared_expert_gate.weight", lw.shared_expert_gate, err)) return false;
        }

        // Layer 1 PLE projection weights
        const std::string pp = "model.language_model.layers.1.ple";
        if (!up.load_q6_quant(pp + ".key_proj.weight", S::kHcStreamDim, S::kHiddenSize, ple_key_proj, err)) return false;
        if (!up.load_q6_quant(pp + ".value_proj.weight", S::kHiddenSize, S::kHiddenSize, ple_val_proj, err)) return false;
        if (!up.load_f32_vec(pp + ".conv1d.weight", F32Transform::Identity, ple_conv1d, err)) return false;
        if (!up.load_f32_vec(pp + ".norm_conv.weight", F32Transform::AddOne, ple_norm_conv, err)) return false;
        if (!up.load_f32_vec(pp + ".norm_key.weight", F32Transform::AddOne, ple_norm_key, err)) return false;
        if (!up.load_f32_vec(pp + ".norm_query.weight", F32Transform::AddOne, ple_norm_query, err)) return false;

        // Final hyper-connection mixer + lm_head
        if (!load_hc("model.language_model.hyper_connection_mixer", false, final_hc_mixer)) return false;
        if (!up.load_q6_quant("lm_head.weight", S::kVocabSize, S::kHiddenSize, lm_head, err)) return false;
        if (!cuda_sync(err)) return false;
        if (lora.is_loaded()) {
            if (!lora.verify_all_applied(err)) return false;
            lora_loaded = true;
            lora_rank = lora.config().r;
            lora_alpha = lora.config().lora_alpha;
            lora_effective_scale = lora.default_effective_scale();
            lora_merged_pairs = static_cast<uint32_t>(lora.applied_count());
            lora_total_pairs = static_cast<uint32_t>(lora.pair_count());
            lora_merge_sec = lora.merge_sec();
            lora_base_model = lora.config().base_model_name_or_path;
            lora.close();
            std::fprintf(stderr,
                         "[extensa] lora=%s r=%u alpha=%.4g scale=%.4g merged=%u/%u in %.2fs\n",
                         lora_dir.c_str(), lora_rank, static_cast<double>(lora_alpha),
                         static_cast<double>(lora_effective_scale),
                         lora_merged_pairs, lora_total_pairs, lora_merge_sec);
        }
    }  // staging VRAM (~972 MiB) released here!
    // Drop dense-weight shard mmaps & page cache BEFORE allocating the 16.9 GiB host expert arena.
    for (uint32_t s = 0; s < ar.shards().size(); ++s) {
        ar.unmap_shard(s);
    }
    dense_load_sec = std::chrono::duration<double>(Clock::now() - t_dense0).count();

    // 4. Routed experts: packed into the host RAM arena (default), or mapped from the opt-in expert store file.
    const auto t_exp0 = Clock::now();
    if (expert_store.mode == ExpertStoreMode::Mmap) {
        if (!map_expert_store(model_dir, ar, err)) return false;
    } else if (!pack_experts_in_ram(ar, plan.pinned_experts_ram_bytes, err)) {
        return false;
    }

    // Release file descriptors.
    ar.close();
    experts_load_sec = std::chrono::duration<double>(Clock::now() - t_exp0).count();

    // 5. Dynamically size and allocate the Unified VRAM Expert Cache from live free VRAM.
    // Stage 4 R1: When `defer_expert_cache == true`, Qwen4Engine::init() calls allocate_expert_cache()
    // AFTER runtime_vram_ and blas_ are allocated, reclaiming ~162+ MiB of blind reserve slack!
    if (!defer_expert_cache) {
        const uint64_t runtime_reserve = plan.gdn_state_vram_bytes + plan.qsa_kv_vram_bytes +
                                         plan.workspace_vram_bytes + plan.headroom_vram_bytes +
                                         extra_vram_reserve_bytes;
        if (!allocate_expert_cache(ctx_tokens, runtime_reserve, err)) return false;
    }
    return true;
}

// Default path: pack all 10,240 NVFP4 routed experts into host RAM ONE shard at a time:
//    - Keeps peak OS page-cache usage at ~1 shard (~3-4 GiB) instead of ~18 GiB at once,
//      eliminating swap thrash when waking on a busy 32 GB laptop.
//    - Sorts copies by file_offset so NVMe reads are strictly sequential within each shard.
bool Qwen4Weights::pack_experts_in_ram(SafeTensorsArchive& ar, uint64_t arena_bytes, std::string& err) {
    using S = Qwen4A3BShape;
    if (!pinned_experts.init(arena_bytes, /*gpu_mapped=*/true, err)) return false;

    struct ExpertCopyOp {
        uint64_t file_off;
        uint64_t dst_off;
        uint32_t nbytes;
    };
    std::vector<std::vector<ExpertCopyOp>> ops_by_shard(ar.shards().size());
    for (auto& v : ops_by_shard) v.reserve(24576);
    {
        std::vector<ExpertStoreCopyOp> all_ops;
        if (!collect_expert_copy_ops(ar, all_ops, err)) return false;
        for (const auto& op : all_ops) {
            ops_by_shard[op.shard].push_back(ExpertCopyOp{op.src_off, op.dst_off, op.nbytes});
        }
    }

    const uint32_t num_threads = std::min<uint32_t>(12, std::max<uint32_t>(1, std::thread::hardware_concurrency()));
    uint8_t* const exp_base = pinned_experts.host_base();

    for (uint32_t s = 0; s < ops_by_shard.size(); ++s) {
        auto& ops = ops_by_shard[s];
        if (ops.empty()) continue;
        std::sort(ops.begin(), ops.end(), [](const ExpertCopyOp& a, const ExpertCopyOp& b) {
            return a.file_off < b.file_off;
        });

        if (!ar.map_shard(s, err)) return false;
        const uint8_t* const shard_base = ar.shards()[s].mapped;
        if (!shard_base) {
            err = "unmapped shard " + std::to_string(s);
            return false;
        }

        constexpr size_t kChunkOps = 64;
        std::atomic<size_t> next_op{0};
        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (uint32_t ti = 0; ti < num_threads; ++ti) {
            workers.emplace_back([&]() {
                while (true) {
                    const size_t begin = next_op.fetch_add(kChunkOps, std::memory_order_relaxed);
                    if (begin >= ops.size()) break;
                    const size_t end = std::min(begin + kChunkOps, ops.size());
                    for (size_t i = begin; i < end; ++i) {
                        const auto& op = ops[i];
                        std::memcpy(exp_base + op.dst_off, shard_base + op.file_off, op.nbytes);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();

        // Immediately evict this shard from OS page cache before mapping the next shard!
        ar.unmap_shard(s);
    }

    // Zero the 232-byte metadata padding tail of each expert slot.
    for (uint64_t slot_idx = 0; slot_idx < S::kTotalExperts; ++slot_idx) {
        std::memset(exp_base + slot_idx * S::kExpertSlotBytes + S::kMetaOff + offsetof(ExpertMeta, pad),
                    0, sizeof(ExpertMeta::pad));
    }
    return true;
}

// Opt-in `--expert-store mmap`: reuse <model_dir>/.extensa-expert-store.bin when its header, fingerprint and
// spot-check match the shards, otherwise build it once (bounded RSS, tmp + rename), then map it read-only.
bool Qwen4Weights::map_expert_store(const std::string& model_dir, const SafeTensorsArchive& ar, std::string& err) {
    ExpertStoreSpec spec;
    if (!build_expert_store_spec(ar, spec, err)) return false;
    uint64_t fingerprint = 0;
    if (!expert_store_fingerprint(spec, fingerprint, err)) return false;
    expert_store_path = expert_store.path.empty() ? expert_store_default_path(model_dir, fingerprint) : expert_store.path;

    std::string why;
    expert_store_built = false;
    if (!expert_store_is_valid(expert_store_path, spec, fingerprint, why)) {
        std::fprintf(stderr, "[extensa] expert store %s: %s\n", expert_store_path.c_str(), why.c_str());
        if (!expert_store_build(expert_store_path, spec, fingerprint, /*num_threads=*/4, err)) return false;
        if (!expert_store_is_valid(expert_store_path, spec, fingerprint, why)) {
            err = "expert store failed validation right after building: " + why;
            return false;
        }
        expert_store_built = true;
    }

    // MADV_RANDOM by default: expert misses touch scattered 1.69 MiB slots, and readahead around a fault
    // (up to read_ahead_kb, 8 MiB on WSL2) mostly fetches neighbouring experts that are never used.
    // One-shot bulk reads (warm-cache hydration) ask for readahead explicitly via advise_willneed().
    MapAdvice advice = MapAdvice::Random;
    const char* advice_name = "random";
    if (const char* env = std::getenv("EXTENSA_EXPERT_STORE_MADV")) {
        const std::string v = env;
        if (v == "normal") {
            advice = MapAdvice::Normal;
            advice_name = "normal";
        } else if (v == "sequential") {
            advice = MapAdvice::Sequential;
            advice_name = "sequential";
        } else if (v != "random") {
            err = "invalid EXTENSA_EXPERT_STORE_MADV '" + v + "' (expected normal, random or sequential)";
            return false;
        }
    }
    if (!pinned_experts.init_file_backed(expert_store_path, kExpertStoreHeaderBytes, spec.payload_bytes(), advice, err)) {
        return false;
    }
    std::fprintf(stderr, "[extensa] expert store: mapped %s (%.2f GiB, %s, madvise=%s)\n", expert_store_path.c_str(),
                 static_cast<double>(spec.payload_bytes()) / (1024.0 * 1024.0 * 1024.0),
                 expert_store_built ? "built" : "reused", advice_name);
    return true;
}

bool Qwen4Weights::allocate_expert_cache(uint32_t ctx_tokens,
                                         uint64_t headroom_bytes,
                                         std::string& err,
                                         bool q4_kv_override) {
    using S = Qwen4A3BShape;
    expert_cache_slots = 0;
    uint64_t free_now = 0, total_now = 0;
    if (!query_vram_usage(free_now, total_now, err)) return false;
    if (free_now <= headroom_bytes + S::kExpertSlotBytes) {
        return true;
    }
    const uint64_t cache_pool = free_now - headroom_bytes;
    // Allow surplus slots above kTotalExperts for elastic KV pages on 24-32 GB+ GPUs (0 expert evictions!).
    const uint64_t max_kv_pages = (static_cast<uint64_t>(ctx_tokens) + 1023ull) / 1024ull;
    const uint64_t slots_per_kv_page = (q4_kv || q4_kv_override) ? 4ull : 7ull;
    const uint64_t max_pool_slots = S::kTotalExperts + max_kv_pages * slots_per_kv_page;
    uint32_t target_slots = static_cast<uint32_t>(std::min<uint64_t>(cache_pool / S::kExpertSlotBytes, max_pool_slots));
    if (const char* env_max = std::getenv("EXTENSA_MAX_VRAM_SLOTS")) {
        const int v = std::atoi(env_max);
        if (v >= 0) target_slots = std::min<uint32_t>(target_slots, static_cast<uint32_t>(v));
    }
    // Retry with small step-down (-4 slots) if fragmented cudaMalloc declines the exact boundary
    while (target_slots > 0u) {
        std::string aerr;
        if (expert_cache_vram.init(static_cast<uint64_t>(target_slots) * S::kExpertSlotBytes, aerr)) {
            expert_cache_slots = target_slots;
            return true;
        }
        if (target_slots <= 8u) {
            err = aerr;
            return false;
        }
        target_slots -= 4u;
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe
