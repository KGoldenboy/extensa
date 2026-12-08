#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

void print_usage() {
    std::printf(
        "Extensa — Blackwell NVFP4 + DFlash2 Inference Engine\n"
        "Usage:\n"
        "  extensa inspect   <model_dir> [--ctx N]\n"
        "  extensa tokenize  <model_dir> --prompt TEXT [--prompt-file PATH] [--effort xhigh|high|low|off]\n"
        "  extensa load-test <model_dir> [--ctx N] [--buffered-ple]\n"
        "  extensa generate    <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) [--image PATH]...\n"
        "                      [--dflash <dflash_dir>] [--spec-window N] [--max-tokens N] [--temp F] [--top-p F] [--top-k N]\n"
        "                      [--rep-penalty F] [--seed N] [--effort xhigh|high|low|off] [--ctx N] [--vram-headroom MiB]\n"
        "                      [--ple-cache-mb N] [--buffered-ple] [--raw] [--profile] [--json-object | --json-schema PATH]\n"
        "  extensa dump-logits <model_dir> (--prompt TEXT | --prompt-file PATH | --prompt-ids-file PATH) --out FILE.f32 [--ctx N] [--ple-cache-mb N]\n"
        "  extensa serve     <model_dir> [--dflash <dflash_dir>] [--spec-window N] [--host 127.0.0.1] [--port 8087]\n"
        "                    [--model-name ID] [--api-key-file PATH] [--idle-sleep SEC]\n"
        "                    [--temp F] [--top-p F] [--top-k N] [--ctx N] [--vram-headroom MiB] [--ple-cache-mb N] [--effort low|high|xhigh|off] [--buffered-ple]\n");
}

int cmd_inspect(const std::string& model_dir, uint32_t ctx_tokens) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    Qwen4Config cfg;
    if (!load_config(model_dir, cfg, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::string mismatch;
    if (!cfg.matches_a3b_shape(mismatch)) {
        std::fprintf(stderr, "error: shape mismatch: %s\n", mismatch.c_str());
        return 1;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    std::printf("Model directory: %s\n", model_dir.c_str());
    std::printf("Architecture:    %s (%u layers: %u GDN + %u QSA, H=%u, E=%u top-%u, V=%u)\n",
                cfg.model_type.c_str(), cfg.num_hidden_layers,
                Qwen4A3BShape::kNumGdnLayers, Qwen4A3BShape::kNumQsaLayers,
                cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok, cfg.vocab_size);
    std::printf("Safetensors:     %zu shards, %zu tensors, %.2f GiB total\n",
                ar.shards().size(), ar.tensors().size(),
                static_cast<double>(ar.total_tensor_bytes()) / (1024.0 * 1024.0 * 1024.0));
    VisionConfig vcfg;
    std::string verr;
    if (load_vision_config(model_dir, vcfg, verr) && vcfg.has_vision) {
        std::printf("Vision Tower:    ViT depth=%u, H=%u (%u heads), MLP=%u, patch=%ux%ux%u, merge=%u -> %u (on-demand)\n",
                    vcfg.depth, vcfg.hidden_size, vcfg.num_heads, vcfg.intermediate_size,
                    vcfg.temporal_patch_size, vcfg.patch_size, vcfg.patch_size,
                    vcfg.spatial_merge_size, vcfg.out_hidden_size);
    }

    auto plan = compute_memory_plan(cfg, dev, ctx_tokens, /*fp8_dense=*/true, /*q4_kv=*/true);
    print_memory_plan(plan, dev);
    return 0;
}

int cmd_tokenize(const std::string& model_dir, const std::string& prompt, const std::string& effort) {
    extensa::tokenizer::Qwen4Tokenizer tok;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<extensa::tokenizer::ChatMessage> msgs = {{"user", prompt, ""}};
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = effort;
    const auto ids = tok.encode_chat(msgs, opts);

    std::printf("Loaded %u tokens in %.1f ms. Encoded %zu tokens:\n", tok.vocab_size(), load_ms, ids.size());
    for (int32_t id : ids) {
        const std::string piece = tok.decode_token(id);
        std::printf("%6d  '", id);
        for (unsigned char c : piece) {
            if (c == '\n') std::printf("\\n");
            else if (c == '\r') std::printf("\\r");
            else if (c == '\t') std::printf("\\t");
            else if (c < 0x20 || c >= 0x7F) std::printf("\\x%02x", c);
            else std::putchar(c);
        }
        std::printf("'\n");
    }
    return 0;
}

int cmd_load_test(const std::string& model_dir, uint32_t ctx_tokens, bool direct_ple) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const uint64_t free_before = dev.vram_free_bytes;

    Qwen4Weights w;
    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    uint64_t free_after = 0, total_after = 0;
    if (!query_vram_usage(free_after, total_after, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    std::printf("\n=== Extensa Phase 1 Real-Model Load Verified ===\n");
    std::printf("  Dense FP8 VRAM:         %.2f / %.2f GiB used (loaded & quantized in %.2fs)\n",
                gib(w.dense_vram.used()), gib(w.dense_vram.capacity()), w.dense_load_sec);
    std::printf("  Host NVFP4 Experts:     %.2f GiB (10,240 slots packed in %.2fs, pinned=%s, GPU-mapped=%s)\n",
                gib(w.pinned_experts.capacity()), w.experts_load_sec,
                w.pinned_experts.is_pinned() ? "yes" : "pageable-safe",
                w.pinned_experts.dev_base() ? "yes" : "no");
    std::printf("  VRAM Expert Cache:      %u / %u slots (%.2f GiB, bulk-DMA verified)\n",
                w.expert_cache_slots, Qwen4A3BShape::kTotalExperts, gib(w.expert_cache_vram.capacity()));
    std::printf("  Live VRAM free:         %.2f GiB -> %.2f GiB (delta %.2f GiB)\n",
                gib(free_before), gib(free_after),
                gib(free_before > free_after ? free_before - free_after : 0));
    std::printf("  PLE io_uring store:     %zu files, %llu rows (%.2f GiB, O_DIRECT=%s, scale=%.6f)\n",
                w.ple.io.file_count(), static_cast<unsigned long long>(w.ple.total_rows),
                gib(w.ple.total_bytes), w.ple.io.direct_io() ? "ON" : "OFF", w.ple.weight_scale);

    // Benchmark 100 token lookups (each = 16 random PLE heads x 128B = 2048B) over io_uring!
    constexpr size_t kIters = 100;
    constexpr size_t kHeads = Qwen4A3BShape::kPleNumHeads;
    uint8_t row_buf[kHeads * Qwen4A3BShape::kPleRowDim];
    uint64_t row_ids[kHeads];
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    const auto t_ple0 = std::chrono::steady_clock::now();
    uint64_t checksum = 0;
    for (size_t it = 0; it < kIters; ++it) {
        for (size_t h = 0; h < kHeads; ++h) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            row_ids[h] = (rng * 0x2545F4914F6CDD1Dull) % w.ple.total_rows;
        }
        if (!w.ple.fetch_rows(row_ids, kHeads, row_buf, err)) {
            std::fprintf(stderr, "PLE fetch failed: %s\n", err.c_str());
            return 1;
        }
        checksum += row_buf[0] + row_buf[kHeads * Qwen4A3BShape::kPleRowDim - 1];
    }
    const double ple_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_ple0).count() / kIters;
    std::printf("  PLE NVMe benchmark:     %.1f us / token (16 random 128B rows via io_uring, chk=%llu)\n",
                ple_us, static_cast<unsigned long long>(checksum));
    return 0;
}

int cmd_generate(const std::string& model_dir,
                 const std::string& dflash_dir,
                 uint32_t spec_window,
                 const std::string& expert_profile,
                 const std::string& prompt,
                 const std::vector<int32_t>& pretokenized_ids,
                 const std::vector<std::string>& image_paths,
                 const std::string& effort,
                 uint32_t ctx_tokens,
                 uint32_t max_tokens,
                 float temperature,
                 float top_p,
                 int32_t top_k,
                 float rep_penalty,
                 uint64_t seed,
                 bool direct_ple,
                 bool raw_prompt,
                 bool profile,
                 uint64_t vram_headroom_mib,
                 uint32_t ple_cache_mb,
                 bool json_object_mode,
                 const std::string& json_schema_file) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::vector<RgbImage> images;
    images.reserve(image_paths.size());
    for (const auto& ip : image_paths) {
        RgbImage im;
        if (!decode_image_file(ip, im, err)) {
            std::fprintf(stderr, "image error (%s): %s\n", ip.c_str(), err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[extensa] loaded image %s (%ux%u RGB)\n", ip.c_str(), im.width, im.height);
        images.push_back(std::move(im));
    }

    std::vector<int32_t> prompt_ids;
    if (!pretokenized_ids.empty()) {
        prompt_ids = pretokenized_ids;
    } else if (raw_prompt) {
        prompt_ids = tok.encode(prompt, /*allow_special=*/true);
    } else {
        tokenizer::ChatMessage um;
        um.role = "user";
        um.content = prompt;
        if (!images.empty()) {
            for (size_t i = 0; i < images.size(); ++i) {
                um.parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
            }
            if (!prompt.empty()) {
                um.parts.push_back({tokenizer::ContentPart::Kind::Text, prompt});
            }
        }
        std::vector<tokenizer::ChatMessage> msgs;
        msgs.push_back(std::move(um));
        tokenizer::ChatOptions opts;
        opts.reasoning_effort = effort;
        prompt_ids = tok.encode_chat(msgs, opts);
    }
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "error: prompt encoded to 0 tokens\n");
        return 1;
    }

    DFlash2Drafter drafter;
    if (!dflash_dir.empty()) {
        std::fprintf(stderr, "[extensa] loading DFlash2 drafter from %s...\n", dflash_dir.c_str());
        if (!drafter.load(dflash_dir, err)) {
            std::fprintf(stderr, "dflash2 load error: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[extensa] dflash2 ready: %.1f MiB VRAM (block=%u, layers=%u, loaded in %.2fs)\n",
                     static_cast<double>(drafter.vram_bytes()) / (1024.0 * 1024.0),
                     drafter.block_size(), drafter.config().num_hidden_layers, drafter.load_sec());
    }

    std::fprintf(stderr, "[extensa] loading model from %s (ctx=%u, prompt=%zu tok)...\n",
                 model_dir.c_str(), ctx_tokens, prompt_ids.size());
    Qwen4Weights w;
    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err, /*extra_vram_reserve_bytes=*/0ull, /*defer_expert_cache=*/true)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine eng;
    if (!eng.init(&w, ctx_tokens, err, drafter.is_loaded() ? &drafter : nullptr, vram_headroom_mib, ple_cache_mb)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    eng.set_spec_window(spec_window);
    const std::string warm_path = expert_profile.empty() ? (model_dir + "/.extensa-warm-cache.bin") : expert_profile;
    uint32_t warm_loaded = 0;
    const auto t_warm0 = std::chrono::steady_clock::now();
    if (!eng.load_warm_profile(warm_path, err, &warm_loaded)) {
        std::fprintf(stderr, "warm profile warning: %s\n", err.c_str());
        err.clear();
    }
    const double warm_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
    std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots (warm=%u in %.2fs)%s\n",
                 w.dense_load_sec, w.experts_load_sec, w.expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                 warm_loaded, warm_sec, eng.has_drafter() ? " [DFlash2 ON]" : "");

    // Batched prefill prompt tokens (with on-demand GPU vision encoding when --image is given)
    eng.reset_stats();
    eng.set_profile(profile);
    const auto t_pf0 = std::chrono::steady_clock::now();
    size_t prefill_tok_count = prompt_ids.size();
    if (!images.empty()) {
        std::vector<int32_t> expanded_ids;
        uint32_t cached_toks = 0;
        if (!eng.prefill_multimodal_cached(prompt_ids, images, expanded_ids, cached_toks, err)) {
            std::fprintf(stderr, "multimodal prefill error: %s\n", err.c_str());
            return 1;
        }
        prefill_tok_count = expanded_ids.size();
    } else {
        if (!eng.forward_batch(prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()), /*compute_last_logits=*/true, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }
    }
    const double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    const auto pf_stats = eng.stats();
    std::fprintf(stderr, "[extensa] prefill: %zu tok in %.2fs (%.1f tok/s, cache hit %.1f%%)\n",
                 prefill_tok_count, pf_sec, prefill_tok_count / std::max(pf_sec, 1e-6),
                 100.0 * pf_stats.expert_cache_hits /
                     std::max<uint64_t>(1, pf_stats.expert_cache_hits + pf_stats.expert_cache_misses));

    // Decode loop (standard or lossless DFlash2 speculative decoding)
    eng.reset_stats();
    eng.set_profile(profile);
    SamplingParams sp;
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.repetition_penalty = rep_penalty;
    sp.seed = seed;
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);

    std::unique_ptr<server::JsonGrammarRunner> grammar_runner;
    if (json_object_mode || !json_schema_file.empty()) {
        if (!json_schema_file.empty()) {
            std::ifstream ifs(json_schema_file, std::ios::binary);
            if (!ifs) {
                std::fprintf(stderr, "cannot open --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            const auto parsed = json::parse(txt);
            if (!parsed.ok || !parsed.value.is_object()) {
                std::fprintf(stderr, "invalid JSON in --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            server::JsonSchemaGrammar gram;
            if (!server::JsonSchemaGrammar::from_json_schema(parsed.value, gram, err)) {
                std::fprintf(stderr, "invalid JSON schema: %s\n", err.c_str());
                return 1;
            }
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                std::move(gram), &tok, Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        } else {
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                server::JsonSchemaGrammar::make_json_object(), &tok,
                Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        }
        const int32_t think_start_id = tok.special_id("<think>");
        const int32_t think_end_id = tok.special_id("</think>");
        if (!raw_prompt && effort != "off" && think_start_id >= 0 && think_end_id >= 0) {
            grammar_runner->set_activate_after(think_end_id);
        }
    }

    auto emit_tok = [&](int32_t tid) {
        generated.push_back(tid);
        if (grammar_runner) (void) grammar_runner->accept_token(tid);
        const std::string piece = tok.decode_token(tid);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    if (max_tokens > 0) {
        int32_t cur_tok = -1;
        if (!eng.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
            std::fprintf(stderr, "\nsample error: %s\n", err.c_str());
            return 1;
        }
        if (cur_tok != Qwen4A3BShape::kEosTokenId && cur_tok != Qwen4A3BShape::kEotTokenId) {
            emit_tok(cur_tok);
            std::vector<int32_t> step_toks;
            while (generated.size() < max_tokens) {
                if (eng.has_drafter()) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (!eng.speculative_step(cur_tok, rem, sp, generated, step_toks, err, grammar_runner.get())) {
                        std::fprintf(stderr, "\nspeculative decode error: %s\n", err.c_str());
                        return 1;
                    }
                    bool hit_eos = false;
                    for (int32_t t : step_toks) {
                        if (t == Qwen4A3BShape::kEosTokenId || t == Qwen4A3BShape::kEotTokenId) {
                            hit_eos = true;
                            break;
                        }
                        emit_tok(t);
                        cur_tok = t;
                        if (generated.size() >= max_tokens) break;
                    }
                    if (hit_eos) break;
                } else {
                    if (!eng.forward_token(cur_tok, /*compute_logits=*/true, err)) {
                        std::fprintf(stderr, "\ndecode error: %s\n", err.c_str());
                        return 1;
                    }
                    if (!eng.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
                        std::fprintf(stderr, "\nsample error: %s\n", err.c_str());
                        return 1;
                    }
                    if (cur_tok == Qwen4A3BShape::kEosTokenId || cur_tok == Qwen4A3BShape::kEotTokenId) {
                        break;
                    }
                    emit_tok(cur_tok);
                }
            }
        }
    }
    std::printf("\n");
    const double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const auto ds = eng.stats();
    const double hit_pct = 100.0 * ds.expert_cache_hits /
                           std::max<uint64_t>(1, ds.expert_cache_hits + ds.expert_cache_misses);
    std::fprintf(stderr,
                 "[extensa] decode: %zu tok in %.2fs (%.2f tok/s | cache hit %.1f%% | ple_io %.1fms | miss_cpu %.1fms)",
                 generated.size(), dec_sec, generated.size() / std::max(dec_sec, 1e-6),
                 hit_pct, ds.ple_io_ms, ds.miss_h2d_ms);
    if (ds.spec_rounds > 0) {
        const double mean_tok = 1.0 + static_cast<double>(ds.spec_accepted) / static_cast<double>(ds.spec_rounds);
        const double acc_pct = 100.0 * ds.spec_accepted / std::max<uint64_t>(1, ds.spec_drafted);
        std::fprintf(stderr, " | dflash2=%.2f tok/round (accept %.1f%%, %llu rounds",
                     mean_tok, acc_pct, static_cast<unsigned long long>(ds.spec_rounds));
        if (ds.spec_branch_b_wins > 0) {
            std::fprintf(stderr, ", branch_b=%llu", static_cast<unsigned long long>(ds.spec_branch_b_wins));
        }
        if (ds.grammar_forced_tokens > 0) {
            std::fprintf(stderr, ", gram_forced=%llu", static_cast<unsigned long long>(ds.grammar_forced_tokens));
        }
        std::fprintf(stderr, ")");
    }
    std::fprintf(stderr, "\n");
    if (profile && ds.spec_rounds > 0) {
        const double nr = static_cast<double>(ds.spec_rounds);
        const double dec_hit_pct = 100.0 * ds.decode_expert_hits /
                                   std::max<uint64_t>(1, ds.decode_expert_hits + ds.decode_expert_misses);
        std::fprintf(stderr,
                     "[dflash2 ms/round] draft=%.2f verify=%.2f rollback=%.2f commit=%.2f total=%.2f\n"
                     "[verify  ms/round] hc=%.2f gdn=%.2f qsa=%.2f moe_all=%.2f lm_head=%.2f ple_gpu=%.2f miss_cpu=%.2f decode_hit=%.1f%%\n",
                     ds.prof_dflash_draft_ms / nr, ds.prof_dflash_verify_ms / nr,
                     ds.prof_dflash_rollback_ms / nr, ds.prof_dflash_commit_ms / nr,
                     (ds.prof_dflash_draft_ms + ds.prof_dflash_verify_ms +
                      ds.prof_dflash_rollback_ms + ds.prof_dflash_commit_ms) / nr,
                     ds.prof_hc_ms / nr, ds.prof_gdn_ms / nr, ds.prof_qsa_ms / nr,
                     ds.prof_moe_gpu_ms / nr, ds.prof_lm_head_ms / nr, ds.prof_ple_gpu_ms / nr,
                     ds.miss_h2d_ms / nr, dec_hit_pct);
        double sum_g = 0.0, sum_c = 0.0, sum_cpu_comp = 0.0, sum_join_max = 0.0, sum_join_gpu = 0.0;
        double sum_cpu_bub = 0.0, sum_gpu_exc = 0.0, sum_ret_comb = 0.0;
        uint32_t cpu_bound_layers = 0;
        for (uint32_t l = 0; l < Qwen4A3BShape::kNumLayers; ++l) {
            const auto& lj = ds.layer_join[l];
            sum_g += lj.gpu_arm_ms / nr;
            sum_c += lj.cpu_arm_ms / nr;
            sum_cpu_comp += lj.cpu_compute_ms / nr;
            sum_join_max += lj.join_max_ms / nr;
            sum_join_gpu += lj.join_gpu_ms / nr;
            sum_cpu_bub += lj.cpu_bubble_ms / nr;
            sum_gpu_exc += lj.gpu_excess_ms / nr;
            sum_ret_comb += lj.return_combine_ms / nr;
            if (lj.cpu_arm_ms > lj.gpu_arm_ms) ++cpu_bound_layers;
        }
        std::fprintf(stderr,
                     "[join40  ms/round] sum_G=%.2f sum_C=%.2f cpu_comp=%.2f join_max=%.2f join_gpu=%.2f "
                     "cpu_bubble=%.2f gpu_excess=%.2f ret+comb=%.2f cpu_bound_layers=%u/40\n"
                     "[cpu_moe ms/round] x_quant=%.2f stage5=%.2f inter_quant=%.2f stage6=%.2f (calls=%llu)\n",
                     sum_g, sum_c, sum_cpu_comp, sum_join_max, sum_join_gpu,
                     sum_cpu_bub, sum_gpu_exc, sum_ret_comb, cpu_bound_layers,
                     ds.cpu_prof.x_quant_ms / nr, ds.cpu_prof.stage5_ms / nr,
                     ds.cpu_prof.inter_quant_ms / nr, ds.cpu_prof.stage6_ms / nr,
                     static_cast<unsigned long long>(ds.cpu_prof.calls));
        std::fprintf(stderr, "  L | hit%%  | uHit | uMis |  G_ms |  C_ms | cpu_ms| joinG | cpuBub| retCb | bound\n");
        for (uint32_t l = 0; l < Qwen4A3BShape::kNumLayers; ++l) {
            const auto& lj = ds.layer_join[l];
            const double lhit = 100.0 * lj.hit_pairs / std::max<uint64_t>(1, lj.hit_pairs + lj.miss_pairs);
            const double gm = lj.gpu_arm_ms / nr;
            const double cm = lj.cpu_arm_ms / nr;
            std::fprintf(stderr,
                         " %2u | %5.1f | %4.1f | %4.1f | %5.3f | %5.3f | %5.3f | %5.3f | %5.3f | %5.3f | %s\n",
                         l, lhit, lj.unique_hits / nr, lj.unique_misses / nr,
                         gm, cm, lj.cpu_compute_ms / nr, lj.join_gpu_ms / nr,
                         lj.cpu_bubble_ms / nr, lj.return_combine_ms / nr,
                         (cm > gm) ? "CPU" : "GPU");
        }
    } else if (profile && ds.tokens_processed > 0) {
        const double nt = static_cast<double>(ds.tokens_processed);
        std::fprintf(stderr,
                     "[profile ms/tok] hc=%.2f gdn=%.2f qsa=%.2f rtr+sh=%.2f miss_dma=%.2f moe_gpu=%.2f lm_head=%.2f ple_gpu=%.2f ple_io=%.2f\n",
                     ds.prof_hc_ms / nt, ds.prof_gdn_ms / nt, ds.prof_qsa_ms / nt,
                     ds.prof_router_shared_ms / nt, ds.prof_miss_dma_ms / nt,
                     ds.prof_moe_gpu_ms / nt, ds.prof_lm_head_ms / nt,
                     ds.prof_ple_gpu_ms / nt, ds.ple_io_ms / nt);
    }
    if (!warm_path.empty()) {
        std::string serr;
        (void) eng.save_warm_profile(warm_path, serr);
    }
    return 0;
}

int cmd_dump_logits(const std::string& model_dir,
                    const std::string& prompt,
                    const std::vector<int32_t>& pretokenized_ids,
                    const std::string& out_path,
                    uint32_t ctx_tokens,
                    bool direct_ple,
                    uint32_t ple_cache_mb) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> ids = !pretokenized_ids.empty() ? pretokenized_ids : tok.encode(prompt, /*allow_special=*/true);
    if (ids.empty()) {
        std::fprintf(stderr, "error: 0 tokens\n");
        return 1;
    }

    Qwen4Weights w;
    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine eng;
    if (!eng.init(&w, ctx_tokens, err, nullptr, 64, ple_cache_mb)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "cannot open --out %s\n", out_path.c_str());
        return 1;
    }
    std::vector<float> row;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!eng.forward_token(ids[i], /*compute_logits=*/true, err)) {
            std::fprintf(stderr, "forward_token error at %zu: %s\n", i, err.c_str());
            return 1;
        }
        if (!eng.copy_logits_to_host(row, err)) {
            std::fprintf(stderr, "copy_logits error: %s\n", err.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
    std::fprintf(stderr, "[extensa] dumped %zu logit rows (%zu floats each) to %s (slots=%u)\n",
                 ids.size(), row.size(), out_path.c_str(), w.expert_cache_slots);
    return 0;
}

bool load_api_key_file(const std::string& path, std::string& out_key, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open api-key file: " + path;
        return false;
    }
    std::string line;
    std::getline(ifs, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
        line.pop_back();
    }
    size_t start = 0;
    while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
    out_key = line.substr(start);
    if (out_key.empty()) {
        err = "api-key file is empty: " + path;
        return false;
    }
    return true;
}

int cmd_serve(const std::string& model_dir,
              const std::string& dflash_dir,
              uint32_t spec_window,
              const std::string& expert_profile,
              const std::string& host,
              uint16_t port,
              const std::string& model_name,
              const std::string& api_key_file,
              uint32_t idle_sleep_sec,
              float default_temp,
              float default_top_p,
              int32_t default_top_k,
              const std::string& effort,
              uint32_t ctx_tokens,
              bool direct_ple,
              uint64_t vram_headroom_mib,
              uint32_t ple_cache_mb) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    std::string api_key;
    if (!api_key_file.empty()) {
        if (!load_api_key_file(api_key_file, api_key, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }

    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::unique_ptr<DFlash2Drafter> drafter;
    std::unique_ptr<Qwen4Weights> weights;
    std::unique_ptr<Qwen4Engine> engine;

    auto wake_up = [&](std::string& werr) -> Qwen4Engine* {
        if (engine) return engine.get();
        DeviceInfo dev{};
        if (!query_device_info(0, dev, werr)) return nullptr;

        if (!dflash_dir.empty()) {
            auto df = std::make_unique<DFlash2Drafter>();
            std::fprintf(stderr, "[extensa] loading DFlash2 drafter from %s...\n", dflash_dir.c_str());
            if (!df->load(dflash_dir, werr)) return nullptr;
            std::fprintf(stderr, "[extensa] dflash2 ready: %.1f MiB VRAM (loaded in %.2fs)\n",
                         static_cast<double>(df->vram_bytes()) / (1024.0 * 1024.0), df->load_sec());
            drafter = std::move(df);
        }

        std::fprintf(stderr, "[extensa] loading %s for OpenAI server (ctx=%u)...\n", model_dir.c_str(), ctx_tokens);
        auto w = std::make_unique<Qwen4Weights>();
        if (!w->load(model_dir, dev, ctx_tokens, direct_ple, werr, /*extra_vram_reserve_bytes=*/0ull, /*defer_expert_cache=*/true)) {
            drafter.reset();
            return nullptr;
        }
        auto eng = std::make_unique<Qwen4Engine>();
        if (!eng->init(w.get(), ctx_tokens, werr, (drafter && drafter->is_loaded()) ? drafter.get() : nullptr,
                       vram_headroom_mib, ple_cache_mb)) {
            w.reset();
            drafter.reset();
            return nullptr;
        }
        eng->set_spec_window(spec_window);
        const std::string warm_path = expert_profile.empty() ? (model_dir + "/.extensa-warm-cache.bin") : expert_profile;
        uint32_t warm_loaded = 0;
        const auto t_warm0 = std::chrono::steady_clock::now();
        std::string wwarn;
        (void) eng->load_warm_profile(warm_path, wwarn, &warm_loaded);
        const double warm_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
        std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots (warm=%u in %.2fs)%s\n",
                     w->dense_load_sec, w->experts_load_sec, w->expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                     warm_loaded, warm_sec, eng->has_drafter() ? " [DFlash2 ON]" : "");
        weights = std::move(w);
        engine = std::move(eng);
        return engine.get();
    };

    const std::string warm_path_save = expert_profile.empty() ? (model_dir + "/.extensa-warm-cache.bin") : expert_profile;
    auto sleep_now = [&]() {
        if (!engine && !weights && !drafter) return;
        if (engine && !warm_path_save.empty()) {
            std::string serr;
            (void) engine->save_warm_profile(warm_path_save, serr);
        }
        std::fprintf(stderr, "[extensa] idle-sleep triggered: releasing VRAM & host expert RAM...\n");
        engine.reset();
        drafter.reset();
        weights.reset();
        cuda_device_reset();
        std::fprintf(stderr, "[extensa] sleeping (0 MiB VRAM); listening for next request.\n");
    };

    if (!wake_up(err)) {
        std::fprintf(stderr, "startup load error: %s\n", err.c_str());
        return 1;
    }

    server::ServerConfig scfg;
    scfg.host = host;
    scfg.port = port;
    scfg.model_id = model_name;
    scfg.default_effort = effort;
    scfg.max_ctx = ctx_tokens;
    scfg.idle_sleep_sec = idle_sleep_sec;
    scfg.default_temperature = default_temp;
    scfg.default_top_p = default_top_p;
    scfg.default_top_k = default_top_k;
    scfg.api_key = std::move(api_key);

    server::ServerHooks hooks;
    hooks.ensure_awake = wake_up;
    hooks.sleep_now = sleep_now;
    hooks.is_awake = [&]() { return engine != nullptr; };
    hooks.peek_engine = [&]() { return engine.get(); };

    const int rc = server::run_openai_server(hooks, tok, scfg, err);
    if (rc != 0 && !err.empty()) {
        std::fprintf(stderr, "server error: %s\n", err.c_str());
    }
    if (engine && !warm_path_save.empty()) {
        std::string serr;
        (void) engine->save_warm_profile(warm_path_save, serr);
    }
    engine.reset();
    drafter.reset();
    weights.reset();
    return rc;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage();
        return 2;
    }
    const std::string cmd = argv[1];
    const std::string model_dir = argv[2];
    uint32_t ctx_tokens = 16384;
    uint32_t max_tokens = 128;
    float temperature = 0.0f;
    bool temp_set = false;
    float top_p = 0.95f;
    int32_t top_k = 40;
    float rep_penalty = 1.0f;
    uint64_t seed = 42ull;
    std::string prompt;
    std::string prompt_file;
    std::string prompt_ids_file;
    std::vector<std::string> image_paths;
    std::string out_path;
    std::string dflash_dir;
    uint32_t spec_window = 8;
    std::string expert_profile;
    std::string effort = "low";
    std::string host = "127.0.0.1";
    uint16_t port = 8087;
    std::string model_name = "qwen4-35b-a3b";
    std::string api_key_file;
    uint32_t idle_sleep_sec = 0;
    bool direct_ple = true;
    bool raw_prompt = false;
    bool profile = false;
    bool json_object_mode = false;
    std::string json_schema_file;
    uint64_t vram_headroom_mib = 64;
    uint32_t ple_cache_mb = 0;

    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) {
            ctx_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (a == "--prompt-file" && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (a == "--prompt-ids-file" && i + 1 < argc) {
            prompt_ids_file = argv[++i];
        } else if (a == "--image" && i + 1 < argc) {
            image_paths.push_back(argv[++i]);
        } else if (a == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "--dflash" && i + 1 < argc) {
            dflash_dir = argv[++i];
        } else if (a == "--spec-window" && i + 1 < argc) {
            spec_window = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--expert-profile" && i + 1 < argc) {
            expert_profile = argv[++i];
        } else if (a == "--effort" && i + 1 < argc) {
            effort = argv[++i];
        } else if (a == "--max-tokens" && i + 1 < argc) {
            max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--temp" && i + 1 < argc) {
            temperature = std::stof(argv[++i]);
            temp_set = true;
        } else if (a == "--top-p" && i + 1 < argc) {
            top_p = std::stof(argv[++i]);
        } else if (a == "--top-k" && i + 1 < argc) {
            top_k = static_cast<int32_t>(std::stol(argv[++i]));
        } else if (a == "--rep-penalty" && i + 1 < argc) {
            rep_penalty = std::stof(argv[++i]);
        } else if (a == "--seed" && i + 1 < argc) {
            seed = static_cast<uint64_t>(std::stoull(argv[++i]));
        } else if (a == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            port = static_cast<uint16_t>(std::stoul(argv[++i]));
        } else if (a == "--model-name" && i + 1 < argc) {
            model_name = argv[++i];
        } else if (a == "--api-key-file" && i + 1 < argc) {
            api_key_file = argv[++i];
        } else if (a == "--idle-sleep" && i + 1 < argc) {
            idle_sleep_sec = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--vram-headroom" && i + 1 < argc) {
            vram_headroom_mib = static_cast<uint64_t>(std::stoull(argv[++i]));
        } else if (a == "--ple-cache-mb" && i + 1 < argc) {
            const unsigned long v = std::stoul(argv[++i]);
            ple_cache_mb = static_cast<uint32_t>(std::clamp<unsigned long>(v, 1ul, 256ul));
        } else if (a == "--buffered-ple") {
            direct_ple = false;
        } else if (a == "--raw") {
            raw_prompt = true;
        } else if (a == "--profile") {
            profile = true;
        } else if (a == "--json-object") {
            json_object_mode = true;
        } else if (a == "--json-schema" && i + 1 < argc) {
            json_schema_file = argv[++i];
        } else {
            std::fprintf(stderr, "unknown flag: %s\n", a.c_str());
            return 2;
        }
    }

    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "cannot open --prompt-file: %s\n", prompt_file.c_str());
            return 2;
        }
        prompt.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    }

    std::vector<int32_t> pretokenized_ids;
    if (!prompt_ids_file.empty()) {
        std::ifstream ifs(prompt_ids_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "cannot open --prompt-ids-file: %s\n", prompt_ids_file.c_str());
            return 2;
        }
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        size_t pos = 0;
        while (pos < txt.size()) {
            while (pos < txt.size() && (txt[pos] == ',' || txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t')) {
                ++pos;
            }
            if (pos >= txt.size()) break;
            size_t end = pos;
            while (end < txt.size() && txt[end] >= '0' && txt[end] <= '9') ++end;
            if (end == pos) {
                std::fprintf(stderr, "malformed token ID in --prompt-ids-file at byte %zu\n", pos);
                return 2;
            }
            pretokenized_ids.push_back(static_cast<int32_t>(std::stol(txt.substr(pos, end - pos))));
            pos = end;
        }
    }

    if (cmd == "inspect") return cmd_inspect(model_dir, ctx_tokens);
    if (cmd == "tokenize") {
        if (prompt.empty()) {
            std::fprintf(stderr, "tokenize requires --prompt TEXT or --prompt-file PATH\n");
            return 2;
        }
        return cmd_tokenize(model_dir, prompt, effort);
    }
    if (cmd == "load-test") return cmd_load_test(model_dir, ctx_tokens, direct_ple);
    if (cmd == "generate") {
        if (prompt.empty() && pretokenized_ids.empty() && image_paths.empty()) {
            std::fprintf(stderr, "generate requires --prompt TEXT, --prompt-file PATH, --prompt-ids-file PATH, or --image PATH\n");
            return 2;
        }
        return cmd_generate(model_dir, dflash_dir, spec_window, expert_profile, prompt, pretokenized_ids, image_paths,
                            effort, ctx_tokens, max_tokens, temperature, top_p, top_k, rep_penalty, seed, direct_ple,
                            raw_prompt, profile, vram_headroom_mib, ple_cache_mb, json_object_mode, json_schema_file);
    }
    if (cmd == "dump-logits") {
        if ((prompt.empty() && pretokenized_ids.empty()) || out_path.empty()) {
            std::fprintf(stderr, "dump-logits requires (--prompt|--prompt-file|--prompt-ids-file) and --out FILE.f32\n");
            return 2;
        }
        return cmd_dump_logits(model_dir, prompt, pretokenized_ids, out_path, ctx_tokens, direct_ple, ple_cache_mb);
    }
    if (cmd == "serve") {
        const float serve_temp = temp_set ? temperature : 0.7f;
        return cmd_serve(model_dir, dflash_dir, spec_window, expert_profile, host, port, model_name, api_key_file,
                         idle_sleep_sec, serve_temp, top_p, top_k, effort, ctx_tokens, direct_ple, vram_headroom_mib,
                         ple_cache_mb);
    }

    print_usage();
    return 2;
}
