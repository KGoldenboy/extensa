#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/core/safetensors.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#endif
#ifdef EXTENSA_MODEL_INKLING2_MINI
#include "extensa/models/inkling2_mini/config.hpp"
#include "extensa/models/inkling2_mini/engine.hpp"
#include "extensa/models/inkling2_mini/ops.hpp"
#include "extensa/models/inkling2_mini/shape.hpp"
#include "extensa/models/inkling2_mini/weights.hpp"
#endif
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

void test_json() {
    const auto r = extensa::json::parse(
        R"({"a": 42, "b": -3.5, "c": [true, false, null, "hi\n\u0041"], "d": {"k": "v"}})");
    EXTENSA_ASSERT(r.ok && r.value.is_object());
    EXTENSA_ASSERT(r.value.get("a")->as_i64() == 42);
    EXTENSA_ASSERT(std::fabs(r.value.get("b")->as_f64() - (-3.5)) < 1e-9);
    EXTENSA_ASSERT(r.value.get("c")->as_array().size() == 4);
    EXTENSA_ASSERT(r.value.get("c")->as_array()[3].as_string() == "hi\nA");
    EXTENSA_ASSERT(r.value.get("d")->get("k")->as_string() == "v");
    std::printf("[PASS] json\n");
}

void test_fp8_quant_gpu() {
    using namespace extensa;
    constexpr uint32_t R = 64, C = 256;
    std::vector<uint16_t> h_bf16(R * C);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < C; ++c) {
            const float val = std::sin(static_cast<float>(r * 13 + c * 7) * 0.1f) * (1.0f + 0.05f * r);
            uint32_t bits = 0;
            std::memcpy(&bits, &val, sizeof(bits));
            h_bf16[r * C + c] = static_cast<uint16_t>(bits >> 16);
        }
    }

    VramArena vram;
    std::string err;
    EXTENSA_ASSERT_MSG(vram.init(1ull << 20, err), err.c_str());
    void* d_src = vram.alloc(R * C * 2, 256);
    auto* d_dst = static_cast<uint8_t*>(vram.alloc(R * C, 256));
    auto* d_sc = static_cast<float*>(vram.alloc(R * sizeof(float), 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_src, h_bf16.data(), R * C * 2, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_src, d_dst, d_sc, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> h_sc(R);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sc.data(), d_sc, R * sizeof(float), err), err.c_str());
    for (uint32_t r = 0; r < R; ++r) {
        EXTENSA_ASSERT(h_sc[r] > 0.0f && std::isfinite(h_sc[r]));
    }
    std::printf("[PASS] fp8_quant_gpu\n");
}

// Opt-in file-backed expert store (--expert-store mmap): build / validate / map round-trip on synthetic shards.
void test_expert_store_file_backed_arena() {
#ifdef _WIN32
    using namespace extensa;
    ExpertStoreMode mode = ExpertStoreMode::Ram;
    EXTENSA_ASSERT(parse_expert_store_mode("mmap", mode) && mode == ExpertStoreMode::Mmap);
    EXTENSA_ASSERT(parse_expert_store_mode("ram", mode) && mode == ExpertStoreMode::Ram);
    EXTENSA_ASSERT(!parse_expert_store_mode("auto", mode));
    ExpertStoreOptions opts;
    std::string err;
    EXTENSA_ASSERT(resolve_expert_store_options("ram", "", opts, err) && opts.mode == ExpertStoreMode::Ram);
    EXTENSA_ASSERT(!resolve_expert_store_options("mmap", "", opts, err) && !err.empty());
    std::printf("[PASS] expert_store_file_backed_arena (Windows option guard verified; mmap is Linux-only)\n");
#else
    using namespace extensa;
    namespace fs = std::filesystem;
    std::string err;

    const fs::path dir = fs::temp_directory_path() / ("extensa-expert-store-test-" + std::to_string(compat::current_pid()));
    fs::remove_all(dir);
    fs::create_directories(dir);

    // Two "shards" of pseudo-random bytes; each slot gathers unaligned ranges from both and keeps a zero tail.
    const uint64_t shard_bytes[2] = {3ull << 20, 2ull << 20};
    std::vector<std::vector<uint8_t>> shard_data(2);
    ExpertStoreSpec spec;
    uint64_t rng = 0x243F6A8885A308D3ull;
    auto next = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };
    for (int s = 0; s < 2; ++s) {
        shard_data[s].resize(shard_bytes[s]);
        for (auto& b : shard_data[s]) b = static_cast<uint8_t>(next());
        const fs::path p = dir / ("model-0000" + std::to_string(s + 1) + "-of-00002.safetensors");
        FILE* f = std::fopen(p.string().c_str(), "wb");
        EXTENSA_ASSERT(f != nullptr);
        EXTENSA_ASSERT(std::fwrite(shard_data[s].data(), 1, shard_data[s].size(), f) == shard_data[s].size());
        std::fclose(f);
        spec.shard_paths.push_back(p.string());
    }
    spec.slot_bytes = 3u * 4096u;
    spec.num_slots = 40;  // > one 32-slot build group, last group partial
    spec.layout_version = 1;
    std::vector<uint8_t> ref(spec.payload_bytes(), 0);
    for (uint64_t slot = 0; slot < spec.num_slots; ++slot) {
        const uint64_t base = slot * spec.slot_bytes;
        const ExpertStoreCopyOp slot_ops[3] = {
            {0u, 4096u, ((next() % (shard_bytes[0] - 8192u)) & ~63ull) | 8u, base},
            {1u, 5000u, (next() % (shard_bytes[1] - 8192u)) | 16u, base + 4096u},
            {static_cast<uint32_t>(slot & 1u), 4u, next() % 4096u, base + 9096u},
        };
        for (const auto& op : slot_ops) {
            spec.ops.push_back(op);
            std::memcpy(ref.data() + op.dst_off, shard_data[op.shard].data() + op.src_off, op.nbytes);
        }
    }

    uint64_t fp = 0;
    EXTENSA_ASSERT_MSG(expert_store_fingerprint(spec, fp, err), err.c_str());
    const std::string store = (dir / ".extensa-expert-store.bin").string();
    EXTENSA_ASSERT(expert_store_default_path(dir.string(), fp) == store);
    std::string why;
    EXTENSA_ASSERT(!expert_store_is_valid(store, spec, fp, why));

    // A partial file left by a dead build process is cleaned up; a valid store appears only after rename().
    const std::string stale = store + ".tmp.999999999";
    { FILE* f = std::fopen(stale.c_str(), "wb"); EXTENSA_ASSERT(f != nullptr); std::fclose(f); }
    EXTENSA_ASSERT_MSG(expert_store_build(store, spec, fp, 3, err), err.c_str());
    EXTENSA_ASSERT(!fs::exists(stale));
    for (const auto& ent : fs::directory_iterator(dir)) {
        EXTENSA_ASSERT(ent.path().filename().string().find(".tmp.") == std::string::npos);
    }
    EXTENSA_ASSERT(fs::file_size(store) == kExpertStoreHeaderBytes + spec.payload_bytes());
    EXTENSA_ASSERT_MSG(expert_store_is_valid(store, spec, fp, why), why.c_str());

    // Mapped view is byte-identical to the in-RAM packing (copy ops + zero tail) and usable as an H2D source.
    {
        PinnedArena pa;
        EXTENSA_ASSERT_MSG(pa.init_file_backed(store, kExpertStoreHeaderBytes, spec.payload_bytes(), MapAdvice::Normal, err),
                           err.c_str());
        EXTENSA_ASSERT(pa.is_file_backed() && !pa.is_pinned() && pa.dev_base() == nullptr);
        pa.advise_willneed(0, 0);
        pa.advise_willneed(spec.payload_bytes(), 4096);
        pa.advise_willneed(0, spec.slot_bytes);
        EXTENSA_ASSERT(std::memcmp(pa.host_base(), ref.data(), ref.size()) == 0);
        VramArena va;
        EXTENSA_ASSERT_MSG(va.init(spec.slot_bytes, err), err.c_str());
        const uint8_t* last = pa.host_base() + (spec.num_slots - 1) * spec.slot_bytes;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(va.base(), last, spec.slot_bytes, err), err.c_str());
        std::vector<uint8_t> back(spec.slot_bytes);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(back.data(), va.base(), spec.slot_bytes, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(back.data(), ref.data() + (spec.num_slots - 1) * spec.slot_bytes, back.size()) == 0);
        pa.release();
        EXTENSA_ASSERT(!pa.is_file_backed() && pa.host_base() == nullptr);
    }

    // Changed model files (mtime) invalidate the store; corrupted content fails the spot-check.
    {
        uint64_t fp2 = 0;
        fs::last_write_time(spec.shard_paths[0], fs::last_write_time(spec.shard_paths[0]) + std::chrono::hours(1));
        EXTENSA_ASSERT_MSG(expert_store_fingerprint(spec, fp2, err), err.c_str());
        EXTENSA_ASSERT(fp2 != fp && !expert_store_is_valid(store, spec, fp2, why));
        FILE* f = std::fopen(store.c_str(), "r+b");
        EXTENSA_ASSERT(f != nullptr);
        std::fseek(f, static_cast<long>(kExpertStoreHeaderBytes + spec.ops[0].dst_off), SEEK_SET);
        const uint8_t flipped = static_cast<uint8_t>(~ref[spec.ops[0].dst_off]);
        std::fwrite(&flipped, 1, 1, f);
        std::fclose(f);
        EXTENSA_ASSERT(!expert_store_is_valid(store, spec, fp, why));
        ExpertStoreSpec empty_spec;
        EXTENSA_ASSERT(!expert_store_is_valid(store, empty_spec, fp, why));
    }

    ExpertStoreMode mode = ExpertStoreMode::Ram;
    EXTENSA_ASSERT(parse_expert_store_mode("mmap", mode) && mode == ExpertStoreMode::Mmap);
    EXTENSA_ASSERT(parse_expert_store_mode("ram", mode) && mode == ExpertStoreMode::Ram);
    EXTENSA_ASSERT(!parse_expert_store_mode("auto", mode));
    ExpertStoreOptions opts;
    EXTENSA_ASSERT(resolve_expert_store_options("mmap", "/tmp/x.bin", opts, err));
    EXTENSA_ASSERT(opts.mode == ExpertStoreMode::Mmap && opts.path == "/tmp/x.bin");
    EXTENSA_ASSERT(!resolve_expert_store_options("bogus", "", opts, err));

    fs::remove_all(dir);
    std::printf("[PASS] expert_store_file_backed_arena (%llu slots, build/validate/map/H2D parity)\n",
                static_cast<unsigned long long>(spec.num_slots));
#endif
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
// Real-model byte parity of a built expert store (gated: EXTENSA_TEST_EXPERT_STORE=<store file>).
// Every one of the 122,880 copy ops is compared against the shards, and every slot's metadata pad must be zero,
// i.e. the mapped store holds exactly what pack_experts_in_ram() writes into host RAM.
void test_real_expert_store_parity() {
#ifdef _WIN32
    std::printf("[SKIP] real expert store parity (--expert-store mmap is Linux-only)\n");
#else
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    const char* store = std::getenv("EXTENSA_TEST_EXPERT_STORE");
    const char* model_dir = std::getenv("EXTENSA_TEST_MODEL_DIR");
    if (store == nullptr || model_dir == nullptr || store[0] == '\0' || model_dir[0] == '\0') {
        std::printf("[SKIP] real expert store parity (set EXTENSA_TEST_MODEL_DIR and EXTENSA_TEST_EXPERT_STORE)\n");
        return;
    }
    std::string err;
    SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(model_dir, err), err.c_str());
    ExpertStoreSpec spec;
    EXTENSA_ASSERT_MSG(build_expert_store_spec(ar, spec, err), err.c_str());
    EXTENSA_ASSERT(spec.ops.size() == static_cast<size_t>(S::kTotalExperts) * 12u);
    uint64_t fp = 0;
    EXTENSA_ASSERT_MSG(expert_store_fingerprint(spec, fp, err), err.c_str());
    std::string why;
    EXTENSA_ASSERT_MSG(expert_store_is_valid(store, spec, fp, why), why.c_str());
    PinnedArena pa;
    EXTENSA_ASSERT_MSG(pa.init_file_backed(store, kExpertStoreHeaderBytes, spec.payload_bytes(), MapAdvice::Sequential, err),
                       err.c_str());
    std::sort(spec.ops.begin(), spec.ops.end(), [](const ExpertStoreCopyOp& a, const ExpertStoreCopyOp& b) {
        return a.dst_off < b.dst_off;
    });
    std::vector<uint8_t> src(S::kGateDataBytes);
    uint64_t compared = 0;
    for (const auto& op : spec.ops) {
        TensorInfo t;
        t.name = "expert op";
        t.shard_index = op.shard;
        t.file_offset = op.src_off;
        t.nbytes = op.nbytes;
        EXTENSA_ASSERT(op.nbytes <= src.size());
        EXTENSA_ASSERT_MSG(ar.read_tensor(t, src.data(), err), err.c_str());
        EXTENSA_ASSERT_MSG(std::memcmp(pa.host_base() + op.dst_off, src.data(), op.nbytes) == 0, "expert store byte mismatch");
        compared += op.nbytes;
        if (op.nbytes >= (64u << 10)) {
            (void) ::madvise(pa.host_base() + (op.dst_off & ~4095ull), op.nbytes, MADV_DONTNEED);
        }
    }
    for (uint64_t slot = 0; slot < S::kTotalExperts; ++slot) {
        const uint8_t* pad = pa.host_base() + slot * S::kExpertSlotBytes + S::kMetaOff + offsetof(ExpertMeta, pad);
        for (size_t i = 0; i < sizeof(ExpertMeta::pad); ++i) EXTENSA_ASSERT(pad[i] == 0);
    }
    std::printf("[PASS] real_expert_store_parity (%zu ops, %.2f GiB compared, pads zero)\n", spec.ops.size(),
                static_cast<double>(compared) / (1024.0 * 1024.0 * 1024.0));
#endif
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_qwen4_metadata_and_tokenizer() {
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[SKIP] real Qwen4 model tests (set EXTENSA_TEST_MODEL_DIR to enable)\n");
        return;
    }

    std::string err;
    extensa::models::qwen4_moe::Qwen4Config cfg;
    EXTENSA_ASSERT_MSG(extensa::models::qwen4_moe::load_config(model_dir, cfg, err), err.c_str());
    std::string mismatch;
    EXTENSA_ASSERT_MSG(cfg.matches_a3b_shape(mismatch), mismatch.c_str());

    // Exact 36-token golden parity check against README-tokenizer.md (lines 50-86)!
    extensa::tokenizer::Qwen4Tokenizer tok;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    EXTENSA_ASSERT(tok.vocab_size() == 248320);

    const std::vector<extensa::tokenizer::ChatMessage> msgs = {
        {"user", "Write a Python function to merge two sorted linked lists. <think>", ""},
    };
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = "high";
    opts.add_generation_prompt = true;
    const auto got = tok.encode_chat(msgs, opts);

    const std::vector<int32_t> expected = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140,
        13, 361, 26003, 29, 248046, 198,
        248045, 74455, 198, 248068,
    };

    if (got != expected) {
        std::fprintf(stderr, "Tokenizer golden mismatch! got %zu vs expected %zu\n", got.size(), expected.size());
        for (size_t i = 0; i < std::max(got.size(), expected.size()); ++i) {
            const int32_t g = i < got.size() ? got[i] : -1;
            const int32_t e = i < expected.size() ? expected[i] : -1;
            if (g != e) {
                std::fprintf(stderr, "  idx %zu: got %d ('%s') != expected %d ('%s')\n",
                             i, g, tok.decode_token(g).c_str(), e, tok.decode_token(e).c_str());
            }
        }
        EXTENSA_ASSERT_MSG(false, "tokenizer golden parity failed");
    }
    std::printf("[PASS] tokenizer_golden_qwen4 (36/36 exact IDs including <think> anti-injection)\n");

    // Verify SafeTensorsArchive reads all 11 shards & IoUringStore matches pread byte-for-byte
    extensa::SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(model_dir, err), err.c_str());
    EXTENSA_ASSERT(ar.shards().size() == 11);

    const auto* t0 = ar.find("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
    EXTENSA_ASSERT(t0 != nullptr);
    uint8_t ref_row[128]{};
    uint8_t uring_row[128]{};
    extensa::TensorInfo sub = *t0;
    sub.file_offset += 12345ull * 128;
    sub.nbytes = 128;
    EXTENSA_ASSERT_MSG(ar.read_tensor(sub, ref_row, err), err.c_str());

    extensa::IoUringStore io;
    EXTENSA_ASSERT_MSG(io.init({ar.shards()[t0->shard_index].path}, 32, /*use_direct_io=*/true, err), err.c_str());
    extensa::IoReadReq req{0, sub.file_offset, 128, uring_row};
    EXTENSA_ASSERT_MSG(io.read_batch(&req, 1, err), err.c_str());
    EXTENSA_ASSERT_MSG(std::memcmp(ref_row, uring_row, 128) == 0, "io_uring O_DIRECT bytes != pread");
    // Also verify O_DIRECT pread() fallback parity on the real NVMe shard
    uint8_t fallback_row[128]{};
    io.set_timeout_ms(0);
    extensa::IoReadReq fb_req{0, sub.file_offset, 128, fallback_row};
    EXTENSA_ASSERT_MSG(io.read_batch(&fb_req, 1, err), err.c_str());
    EXTENSA_ASSERT(io.used_pread_fallback());
    EXTENSA_ASSERT_MSG(std::memcmp(ref_row, fallback_row, 128) == 0, "io_uring O_DIRECT pread fallback bytes != pread");
    std::printf("[PASS] safetensors_11_shards + io_uring_o_direct_parity (O_DIRECT=%s, fallback=OK)\n",
                io.direct_io() ? "ON" : "OFF");
}

void test_phase2_kernels_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    VramArena vram;
    EXTENSA_ASSERT_MSG(vram.init(32ull << 20, err), err.c_str());

    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t b = 0;
        std::memcpy(&b, &v, 4);
        return static_cast<uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
    };
    auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t b = static_cast<uint32_t>(h) << 16;
        float v = 0.0f;
        std::memcpy(&v, &b, 4);
        return v;
    };

    // 1. BF16 GEMV & FP8 GEMV parity
    {
        constexpr uint32_t R = 32, C = 256;
        std::vector<uint16_t> h_w(R * C);
        std::vector<float> h_x(C), ref_y(R, 0.0f);
        for (uint32_t c = 0; c < C; ++c) h_x[c] = std::cos(static_cast<float>(c) * 0.13f);
        for (uint32_t r = 0; r < R; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                const float wv = std::sin(static_cast<float>(r * 17 + c * 5) * 0.07f);
                h_w[r * C + c] = f32_to_bf16(wv);
                acc += static_cast<double>(bf16_to_f32(h_w[r * C + c])) * static_cast<double>(h_x[c]);
            }
            ref_y[r] = static_cast<float>(acc);
        }

        auto* d_w = static_cast<uint16_t*>(vram.alloc(R * C * 2, 256));
        auto* d_x = static_cast<float*>(vram.alloc(C * 4, 256));
        auto* d_y = static_cast<float*>(vram.alloc(R * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), R * C * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), C * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16(d_w, d_x, d_y, R, C, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got_y(R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_y.data(), d_y, R * 4, err), err.c_str());
        float max_bf16_err = 0.0f;
        for (uint32_t r = 0; r < R; ++r) max_bf16_err = std::max(max_bf16_err, std::fabs(got_y[r] - ref_y[r]));
        EXTENSA_ASSERT_MSG(max_bf16_err < 1e-4f, "gemv_bf16 parity failed");

        ops::Fp8Matrix mat;
        mat.rows = R;
        mat.cols = C;
        mat.data = static_cast<uint8_t*>(vram.alloc(mat.data_bytes(), 256));
        mat.row_scales = static_cast<float*>(vram.alloc(mat.scale_bytes(), 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w, mat.data, mat.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8(mat, d_x, d_y, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_y.data(), d_y, R * 4, err), err.c_str());
        float max_fp8_err = 0.0f;
        for (uint32_t r = 0; r < R; ++r) {
            const float diff = std::fabs(got_y[r] - ref_y[r]);
            max_fp8_err = std::max(max_fp8_err, diff);
        }
        std::printf("  [debug] gemv_fp8: ref[0]=%.4f got[0]=%.4f ref[1]=%.4f got[1]=%.4f max_abs_err=%.4f\n",
                    ref_y[0], got_y[0], ref_y[1], got_y[1], max_fp8_err);
        EXTENSA_ASSERT_MSG(max_fp8_err < 0.5f, "gemv_fp8 parity failed");
        std::printf("[PASS] gemv_bf16 (max_err=%.2e) + gemv_fp8 (max_abs=%.4f)\n", max_bf16_err, max_fp8_err);

        // Also verify cuBLAS Tensor Core batched FP8 GEMM (B=4) matches gemv_fp8!
        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());
        constexpr uint32_t B = 4;
        std::vector<float> h_xb(B * C);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < C; ++c) h_xb[b * C + c] = h_x[c] * (1.0f + 0.25f * static_cast<float>(b));
        }
        auto* d_xb = static_cast<float*>(vram.alloc(B * C * 4, 256));
        auto* d_yb = static_cast<float*>(vram.alloc(B * R * 4, 256));
        auto* d_w16 = static_cast<uint16_t*>(vram.alloc(R * C * 2, 256));
        auto* d_x16 = static_cast<uint16_t*>(vram.alloc(B * C * 2, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xb, h_xb.data(), B * C * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_fp8_batch(mat, d_xb, d_yb, B, d_w16, d_x16, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got_yb(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_yb.data(), d_yb, B * R * 4, err), err.c_str());
        float max_gemm_err = 0.0f;
        for (uint32_t b = 0; b < B; ++b) {
            const float mult = 1.0f + 0.25f * static_cast<float>(b);
            for (uint32_t r = 0; r < R; ++r) {
                max_gemm_err = std::max(max_gemm_err, std::fabs(got_yb[b * R + r] - got_y[r] * mult));
            }
        }
        std::printf("  [debug] cublas_gemm_fp8_batch: b0(ref=%.4f got=%.4f) b3(ref=%.4f got=%.4f) max_diff=%.4f\n",
                    got_y[0], got_yb[0], got_y[0] * 1.75f, got_yb[3 * R], max_gemm_err);
        EXTENSA_ASSERT_MSG(max_gemm_err < 0.25f, "gemm_fp8_batch parity failed");
        std::printf("[PASS] cublas_gemm_fp8_batch (B=4, max_diff_vs_gemv=%.2e)\n", max_gemm_err);
    }

    // 2. MoE Router top-8 softmax + renormalization parity
    {
        std::vector<float> h_logits(256);
        for (uint32_t i = 0; i < 256; ++i) h_logits[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.0f;
        auto* d_l = static_cast<float*>(vram.alloc(256 * 4, 256));
        auto* d_ids = static_cast<int32_t*>(vram.alloc(8 * 4, 256));
        auto* d_w = static_cast<float*>(vram.alloc(8 * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_l, h_logits.data(), 256 * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::moe_router_top8(d_l, d_ids, d_w, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        int32_t got_ids[8];
        float got_w[8];
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ids, d_ids, 32, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_w, d_w, 32, err), err.c_str());

        // CPU reference
        double mx = *std::max_element(h_logits.begin(), h_logits.end());
        std::vector<std::pair<double, int32_t>> probs(256);
        double sum = 0.0;
        for (int32_t i = 0; i < 256; ++i) {
            probs[i] = {std::exp(static_cast<double>(h_logits[i]) - mx), i};
            sum += probs[i].first;
        }
        for (auto& p : probs) p.first /= sum;
        std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        double top_sum = 0.0;
        for (int k = 0; k < 8; ++k) top_sum += probs[k].first;
        for (int k = 0; k < 8; ++k) {
            EXTENSA_ASSERT(got_ids[k] == probs[k].second);
            const double ref_w = probs[k].first / top_sum;
            EXTENSA_ASSERT(std::fabs(got_w[k] - ref_w) < 1e-5);
        }
        std::printf("[PASS] moe_router_top8 (exact top-8 IDs & renormalized weights)\n");
    }

    // 3. NVFP4 top-K expert MLP parity against exact CPU E2M1 x FP8 x scale2 reference
    {
        constexpr uint32_t H = 64, I = 32;
        constexpr uint64_t g_data = I * (H / 2), g_sc = I * (H / 16);
        constexpr uint64_t d_data = H * (I / 2), d_sc = H * (I / 16);
        constexpr uint64_t g_data_off = 0;
        constexpr uint64_t g_sc_off = g_data_off + g_data;
        constexpr uint64_t u_data_off = g_sc_off + g_sc;
        constexpr uint64_t u_sc_off = u_data_off + g_data;
        constexpr uint64_t d_data_off = u_sc_off + g_sc;
        constexpr uint64_t d_sc_off = d_data_off + d_data;
        constexpr uint64_t meta_off = align_up(d_sc_off + d_sc, 16);
        constexpr uint64_t slot_bytes = align_up(meta_off + sizeof(ExpertMeta), 256);

        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        // Use exact FP8 E4M3 value 0x38 = 1.0f, 0x40 = 2.0f, 0x30 = 0.5f
        std::vector<uint8_t> h_slot(slot_bytes, 0);
        auto fill_mat = [&](uint64_t doff, uint64_t soff, uint32_t rows, uint32_t cols, uint32_t seed) {
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = 0; c < cols / 2; ++c) {
                    uint8_t lo = static_cast<uint8_t>((r * 3 + c * 5 + seed) & 15u);
                    uint8_t hi = static_cast<uint8_t>((r * 7 + c * 11 + seed + 1) & 15u);
                    h_slot[doff + r * (cols / 2) + c] = static_cast<uint8_t>(lo | (hi << 4));
                }
                for (uint32_t g = 0; g < cols / 16; ++g) {
                    h_slot[soff + r * (cols / 16) + g] = ((r + g + seed) & 1u) ? 0x38u : 0x30u;  // 1.0 or 0.5
                }
            }
        };
        fill_mat(g_data_off, g_sc_off, I, H, 1);
        fill_mat(u_data_off, u_sc_off, I, H, 2);
        fill_mat(d_data_off, d_sc_off, H, I, 3);
        ExpertMeta meta{};
        meta.gate_weight_scale2 = 0.25f;
        meta.up_weight_scale2 = 0.5f;
        meta.down_weight_scale2 = 0.125f;
        std::memcpy(h_slot.data() + meta_off, &meta, sizeof(meta));

        std::vector<float> h_x(H);
        for (uint32_t i = 0; i < H; ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.2f);
        const float rw = 0.75f;

        // CPU reference
        auto matvec_nvfp4 = [&](uint64_t doff, uint64_t soff, float s2, uint32_t rows, uint32_t cols,
                                const std::vector<float>& x) {
            std::vector<float> out(rows, 0.0f);
            for (uint32_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (uint32_t g = 0; g < cols / 16; ++g) {
                    const float sc = (h_slot[soff + r * (cols / 16) + g] == 0x38u) ? 1.0f : 0.5f;
                    double gs = 0.0;
                    for (uint32_t j = 0; j < 8; ++j) {
                        const uint8_t b = h_slot[doff + r * (cols / 2) + g * 8 + j];
                        gs += kE2M1[b & 0xFu] * x[g * 16 + 2 * j];
                        gs += kE2M1[b >> 4] * x[g * 16 + 2 * j + 1];
                    }
                    acc += gs * sc;
                }
                out[r] = static_cast<float>(acc * s2);
            }
            return out;
        };
        auto g_ref = matvec_nvfp4(g_data_off, g_sc_off, meta.gate_weight_scale2, I, H, h_x);
        auto u_ref = matvec_nvfp4(u_data_off, u_sc_off, meta.up_weight_scale2, I, H, h_x);
        std::vector<float> inter_ref(I);
        for (uint32_t i = 0; i < I; ++i) inter_ref[i] = (g_ref[i] / (1.0f + std::exp(-g_ref[i]))) * u_ref[i];
        auto out_ref = matvec_nvfp4(d_data_off, d_sc_off, meta.down_weight_scale2 * rw, H, I, inter_ref);

        auto* d_slot = static_cast<uint8_t*>(vram.alloc(slot_bytes, 256));
        auto* d_ptrs = static_cast<const uint8_t**>(vram.alloc(sizeof(void*), 256));
        auto* d_rw = static_cast<float*>(vram.alloc(sizeof(float), 256));
        auto* d_x = static_cast<float*>(vram.alloc(H * 4, 256));
        auto* d_inter = static_cast<float*>(vram.alloc(I * 4, 256));
        auto* d_out = static_cast<float*>(vram.alloc(H * 4, 256));
        const uint8_t* ptr_host = d_slot;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slot, h_slot.data(), slot_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptrs, &ptr_host, sizeof(void*), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rw, &rw, sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_topk(d_ptrs, d_rw, d_x, d_inter, d_out, 1, H, I,
                                                   g_data_off, g_sc_off, u_data_off, u_sc_off,
                                                   d_data_off, d_sc_off, meta_off, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got_out(H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_out.data(), d_out, H * 4, err), err.c_str());
        float max_err = 0.0f;
        for (uint32_t i = 0; i < H; ++i) max_err = std::max(max_err, std::fabs(got_out[i] - out_ref[i]));
        EXTENSA_ASSERT_MSG(max_err < 1e-4f, "nvfp4_experts_topk parity failed");

        // Also verify AVX2 CPU NVFP4 pool matches GPU & exact CPU FP64 reference!
        ops::CpuNvfp4Pool cpu_pool;
        cpu_pool.init(4);
        const uint8_t* h_ptr = h_slot.data();
        std::vector<float> cpu_out(H, 0.0f);
        cpu_pool.run_experts(&h_ptr, &rw, 1, h_x.data(), cpu_out.data(), H, I,
                             g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
        float max_cpu_err = 0.0f;
        float max_cpu_rel = 0.0f;
        for (uint32_t i = 0; i < H; ++i) {
            const float d = std::fabs(cpu_out[i] - out_ref[i]);
            max_cpu_err = std::max(max_cpu_err, d);
            max_cpu_rel = std::max(max_cpu_rel, d / std::max(1.0f, std::fabs(out_ref[i])));
        }
        std::printf("  [debug] cpu_nvfp4: ref[0]=%.4f cpu[0]=%.4f ref[1]=%.4f cpu[1]=%.4f max_abs=%.4f max_rel=%.4f\n",
                    out_ref[0], cpu_out[0], out_ref[1], cpu_out[1], max_cpu_err, max_cpu_rel);
        EXTENSA_ASSERT_MSG(max_cpu_rel < 0.05f, "cpu_nvfp4 AVX2 parity failed");
        std::printf("[PASS] nvfp4_experts_topk (gpu_err=%.2e, cpu_avx2_rel=%.4f)\n", max_err, max_cpu_rel);
    }

    // 4. PLE n-gram hash EOS-cut & XOR structure test
    {
        PleTableStore ple{};
        ple.layer_multipliers = {1000003ll, 2000003ll, 3000017ll};
        for (uint32_t h = 0; h < 16; ++h) {
            ple.head_vocab_sizes[h] = 1000003ll + h * 10;
            ple.head_offsets[h] = h * 2000000ll;
        }
        uint64_t r1[16], r2[16];
        // EOS (248044) at prev1 must cut prev2 as well!
        compute_ple_row_ids(42, 248044, 999, ple, r1);
        compute_ple_row_ids(42, -1, -1, ple, r2);
        for (uint32_t h = 0; h < 16; ++h) EXTENSA_ASSERT(r1[h] == r2[h]);
        std::printf("[PASS] ple_ngram_hash (EOS forward cut verified)\n");
    }

    // 5. QSA MQA sparse indexer top-K block selector + tail cell inclusion test
    {
        constexpr uint32_t kBlocks = 10;
        constexpr uint32_t kSeqLen = 42;  // 10 completed blocks (0..39) + 2 tail cells (40, 41)
        constexpr int32_t kBudget = 16;   // need_blocks = (16 - 2) / 4 = 3 blocks -> 12 + 2 = 14 cells
        std::vector<float> h_pooled(kBlocks * 128, 0.0f);
        for (uint32_t b = 0; b < kBlocks; ++b) {
            // Make blocks 2, 7, 9 have the highest alignment with q (all ones on dim 64..127 unrotated!)
            const float val = (b == 2) ? 5.0f : (b == 7) ? 8.0f : (b == 9) ? 6.0f : (0.1f * static_cast<float>(b));
            for (uint32_t d = 64; d < 128; ++d) h_pooled[b * 128 + d] = val;
        }
        std::vector<float> h_q(4 * 128, 0.0f), h_qln(128, 1.0f);
        for (uint32_t h = 0; h < 4; ++h) {
            for (uint32_t d = 64; d < 128; ++d) h_q[h * 128 + d] = 1.0f;
        }

        auto* d_pooled = static_cast<float*>(vram.alloc(h_pooled.size() * 4, 256));
        auto* d_q = static_cast<float*>(vram.alloc(h_q.size() * 4, 256));
        auto* d_qln = static_cast<float*>(vram.alloc(h_qln.size() * 4, 256));
        auto* d_scores = static_cast<float*>(vram.alloc((kBlocks + 1024) * 4, 256));
        auto* d_cells = static_cast<int32_t*>(vram.alloc(64 * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pooled, h_pooled.data(), h_pooled.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qln, h_qln.data(), h_qln.size() * 4, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select(d_q, d_qln, d_pooled, d_scores, d_cells,
                                                       kSeqLen - 1, kBudget, 4, 128, 64, 1e-6f, 1e7, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        int32_t got[14]{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got, d_cells, sizeof(got), err), err.c_str());
        // Selected blocks 2, 7, 9 in ascending order + tail cells 40, 41
        const int32_t expected[14] = {8, 9, 10, 11, 28, 29, 30, 31, 36, 37, 38, 39, 40, 41};
        for (int i = 0; i < 14; ++i) {
            EXTENSA_ASSERT_MSG(got[i] == expected[i], "qsa_indexer_select mismatch");
        }
        // Verify batched qsa_indexer_select_window matches single-token bit-for-bit across B=4 tokens!
        constexpr uint32_t kWinB = 4;
        std::vector<float> h_q_win(kWinB * 512, 0.0f);
        for (uint32_t t = 0; t < kWinB; ++t) {
            std::memcpy(h_q_win.data() + t * 512, h_q.data(), 4 * 128 * sizeof(float));
        }
        auto* d_q_win = static_cast<float*>(vram.alloc(h_q_win.size() * 4, 256));
        auto* d_sc_win = static_cast<float*>(vram.alloc(kWinB * 32 * 4, 256));
        auto* d_c_win = static_cast<int32_t*>(vram.alloc(kWinB * kBudget * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q_win, h_q_win.data(), h_q_win.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(d_q_win, 512, d_qln, d_pooled, d_sc_win, 32, d_c_win,
                                                              kSeqLen - static_cast<int32_t>(kWinB), kWinB, kBudget,
                                                              4, 128, 64, 1e-6f, 1e7, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<int32_t> h_c_win(kWinB * kBudget, -1);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_c_win.data(), d_c_win, h_c_win.size() * 4, err), err.c_str());
        for (int i = 0; i < 14; ++i) {
            EXTENSA_ASSERT_MSG(h_c_win[(kWinB - 1) * kBudget + i] == expected[i], "qsa_indexer_select_window mismatch");
        }
        std::printf("[PASS] qsa_indexer_select + select_window (exact top-K blocks + tail cells)\n");
    }
}

void test_phase4_dflash2_kernels() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    VramArena vram;
    EXTENSA_ASSERT_MSG(vram.init(32ull << 20, err), err.c_str());

    // 1. Test batched weight-reuse FP8 GEMV (B=7) against single-row gemv_fp8
    {
        constexpr uint32_t R = 1024, C = 256, B = 7;
        std::vector<uint16_t> h_w_bf16(R * C);
        std::vector<float> h_x(B * C);
        for (size_t i = 0; i < h_w_bf16.size(); ++i) {
            const float v = std::sin(static_cast<float>(i) * 0.013f) * 0.7f;
            h_w_bf16[i] = f32_to_bf16(v);
        }
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = std::cos(static_cast<float>(i) * 0.029f) * 0.5f;
        }
        auto* d_w_bf16 = static_cast<uint16_t*>(vram.alloc(h_w_bf16.size() * 2, 256));
        ops::Fp8Matrix w{static_cast<uint8_t*>(vram.alloc(R * C, 256)),
                         static_cast<float*>(vram.alloc(R * 4, 256)), R, C};
        auto* d_x = static_cast<float*>(vram.alloc(h_x.size() * 4, 256));
        auto* d_y_batch = static_cast<float*>(vram.alloc(B * R * 4, 256));
        auto* d_y_ref = static_cast<float*>(vram.alloc(B * R * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w_bf16, w.data, w.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(w, d_x, d_y_batch, B, nullptr, err), err.c_str());
        for (uint32_t b = 0; b < B; ++b) {
            EXTENSA_ASSERT_MSG(ops::gemv_fp8(w, d_x + b * C, d_y_ref + b * R, nullptr, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_yb(B * R), h_yr(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_yb.data(), d_y_batch, B * R * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_yr.data(), d_y_ref, B * R * 4, err), err.c_str());
        float max_diff = 0.0f;
        for (size_t i = 0; i < h_yb.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_yb[i] - h_yr[i]));
        EXTENSA_ASSERT(max_diff < 0.08f);
        std::printf("[PASS] gemv_fp8_batch TC (B=%u, max_diff=%.2e)\n", B, max_diff);
    }

    // 2. Test DFlash2 dyn_conv2 against exact CPU formula
    {
        constexpr uint32_t T = 8, H = 256, G = 16, GROUPS = H / G, LD = 4 * GROUPS;
        std::vector<float> h_x(T * H), h_dyn(T * LD), h_base(2 * H), h_out(T * H);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.1f);
        for (size_t i = 0; i < h_dyn.size(); ++i) h_dyn[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.25f;
        for (size_t i = 0; i < h_base.size(); ++i) h_base[i] = 0.5f + 0.1f * std::sin(static_cast<float>(i));

        auto* d_x = static_cast<float*>(vram.alloc(h_x.size() * 4, 256));
        auto* d_dyn = static_cast<float*>(vram.alloc(h_dyn.size() * 4, 256));
        auto* d_base = static_cast<float*>(vram.alloc(h_base.size() * 4, 256));
        auto* d_out = static_cast<float*>(vram.alloc(h_out.size() * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dyn, h_dyn.data(), h_dyn.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_base, h_base.data(), h_base.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::dyn_conv2(d_x, d_dyn, LD, d_base, d_out, T, H, G, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out.data(), d_out, h_out.size() * 4, err), err.c_str());

        float max_diff = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < H; ++c) {
                const uint32_t g = c / G;
                float ref = (h_base[c] + h_dyn[t * LD + g]) * h_x[t * H + c];
                if (t > 0) ref += (h_base[H + c] + h_dyn[t * LD + GROUPS + g]) * h_x[(t - 1) * H + c];
                max_diff = std::max(max_diff, std::fabs(h_out[t * H + c] - ref));
            }
        }
        EXTENSA_ASSERT(max_diff < 1e-5f);
        std::printf("[PASS] dflash2_dyn_conv2 (max_diff=%.2e)\n", max_diff);
    }

    // 3. Test DFlash2 topk_logprobs + CPU bilinear candidate path selector
    {
        constexpr uint32_t ROWS = 2, V = 4096, K = 16, RANK = 32;
        std::vector<float> h_logits(ROWS * V, -5.0f);
        h_logits[0 * V + 100] = 3.0f;
        h_logits[0 * V + 200] = 2.5f;
        h_logits[1 * V + 300] = 4.0f;
        h_logits[1 * V + 400] = 3.8f;

        auto* d_logits = static_cast<float*>(vram.alloc(h_logits.size() * 4, 256));
        auto* d_scratch = static_cast<float*>(vram.alloc(dflash2_kernels::topk_logprobs_scratch_floats(ROWS, V, K) * 4, 256));
        auto* d_ids = static_cast<int32_t*>(vram.alloc(ROWS * K * 4, 256));
        auto* d_lp = static_cast<float*>(vram.alloc(ROWS * K * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::topk_logprobs(d_logits, ROWS, V, K, d_scratch, d_ids, d_lp, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<int32_t> ids(ROWS * K);
        std::vector<float> lp(ROWS * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ids.data(), d_ids, ids.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(lp.data(), d_lp, lp.size() * 4, err), err.c_str());
        EXTENSA_ASSERT(ids[0] == 100 && ids[1] == 200);
        EXTENSA_ASSERT(ids[K + 0] == 300 && ids[K + 1] == 400);

        // Verify bilinear path selector flips row 0 pick from 100 -> 200 when pred[anchor]*h*succ[200] > 1.0
        std::vector<uint16_t> pred(V * RANK, f32_to_bf16(0.0f));
        std::vector<uint16_t> succ(V * RANK, f32_to_bf16(0.0f));
        std::vector<float> sel_h(ROWS * RANK, 0.0f);
        const int32_t anchor = 7;
        pred[anchor * RANK + 0] = f32_to_bf16(1.0f);
        sel_h[0 * RANK + 0] = 2.0f;
        succ[200 * RANK + 0] = f32_to_bf16(1.0f);  // bonus +2.0 -> beats 100!
        pred[200 * RANK + 1] = f32_to_bf16(1.0f);
        sel_h[1 * RANK + 1] = 2.0f;
        succ[400 * RANK + 1] = f32_to_bf16(1.0f);  // bonus +2.0 -> beats 300!

        int32_t out_path[ROWS]{};
        dflash2_select_candidate_path_cpu(ids.data(), lp.data(), sel_h.data(),
                                          pred.data(), succ.data(), anchor, ROWS, K, RANK, out_path);
        EXTENSA_ASSERT(out_path[0] == 200 && out_path[1] == 400);
        std::printf("[PASS] dflash2_topk_logprobs + candidate_path_cpu\n");
    }

    // 4. Test nvfp4_experts_batch_grouped TC against exact nvfp4_experts_topk reference!
    {
        constexpr uint32_t H = 256, INTER = 128, B = 6;
        constexpr uint64_t g_data_off = 0;
        constexpr uint64_t g_scale_off = static_cast<uint64_t>(INTER) * (H / 2);
        constexpr uint64_t u_data_off = g_scale_off + static_cast<uint64_t>(INTER) * (H / 16);
        constexpr uint64_t u_scale_off = u_data_off + static_cast<uint64_t>(INTER) * (H / 2);
        constexpr uint64_t d_data_off = u_scale_off + static_cast<uint64_t>(INTER) * (H / 16);
        constexpr uint64_t d_scale_off = d_data_off + static_cast<uint64_t>(H) * (INTER / 2);
        constexpr uint64_t meta_off = align_up(d_scale_off + static_cast<uint64_t>(H) * (INTER / 16), 256);
        constexpr uint64_t slot_bytes = meta_off + sizeof(ExpertMeta);

        std::vector<uint8_t> h_slot(slot_bytes, 0);
        for (uint64_t i = 0; i < meta_off; ++i) {
            h_slot[i] = static_cast<uint8_t>((i * 37u + 11u) & 0x77u);
        }
        // Valid FP8 scales (0x38 = 1.0f, 0x34 = 0.75f)
        for (uint64_t i = g_scale_off; i < u_data_off; ++i) h_slot[i] = 0x38u;
        for (uint64_t i = u_scale_off; i < d_data_off; ++i) h_slot[i] = 0x34u;
        for (uint64_t i = d_scale_off; i < meta_off; ++i) h_slot[i] = 0x38u;
        ExpertMeta meta{1.0f, 0.25f, 1.0f, 0.25f, 1.0f, 0.25f, {}};
        std::memcpy(h_slot.data() + meta_off, &meta, sizeof(meta));

        std::vector<float> h_x(B * H);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.6f;

        auto* d_slot = static_cast<uint8_t*>(vram.alloc(slot_bytes, 256));
        auto* d_x = static_cast<float*>(vram.alloc(B * H * 4, 256));
        auto* d_inter = static_cast<float*>(vram.alloc(B * INTER * 4, 256));
        auto* d_out_grp = static_cast<float*>(vram.alloc(B * H * 4, 256));
        auto* d_out_ref = static_cast<float*>(vram.alloc(B * H * 4, 256));
        auto* d_uslots = static_cast<const uint8_t**>(vram.alloc(64, 256));
        auto* d_uoff = static_cast<uint32_t*>(vram.alloc(64, 256));
        auto* d_ucnt = static_cast<uint32_t*>(vram.alloc(64, 256));
        auto* d_ptok = static_cast<uint32_t*>(vram.alloc(64, 256));
        auto* d_pw = static_cast<float*>(vram.alloc(64, 256));

        const uint8_t* h_uslots[1] = {d_slot};
        uint32_t h_uoff[1] = {0}, h_ucnt[1] = {B};
        uint32_t h_ptok[B] = {0, 1, 2, 3, 4, 5};
        float h_pw[B] = {0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slot, h_slot.data(), slot_bytes, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, h_uslots, sizeof(h_uslots), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, h_uoff, sizeof(h_uoff), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, h_ucnt, sizeof(h_ucnt), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, h_ptok, sizeof(h_ptok), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, h_pw, sizeof(h_pw), err), err.c_str());

        auto* d_xf16_grp = static_cast<uint16_t*>(vram.alloc(B * H * 2, 256));
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
            d_uslots, d_uoff, d_ucnt, 1, d_ptok, d_pw, d_x, d_inter, d_out_grp, B, H, INTER,
            g_data_off, g_scale_off, u_data_off, u_scale_off, d_data_off, d_scale_off, meta_off,
            nullptr, err, true, d_xf16_grp, false), err.c_str());

        for (uint32_t b = 0; b < B; ++b) {
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_topk(
                d_uslots, d_pw + b, d_x + b * H, d_inter, d_out_ref + b * H, 1, H, INTER,
                g_data_off, g_scale_off, u_data_off, u_scale_off, d_data_off, d_scale_off, meta_off, nullptr, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_og(B * H), h_or(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_og.data(), d_out_grp, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, B * H * 4, err), err.c_str());
        float max_diff = 0.0f, max_ref = 1e-6f;
        for (size_t i = 0; i < h_og.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(h_og[i] - h_or[i]));
            max_ref = std::max(max_ref, std::fabs(h_or[i]));
        }
        std::printf("[PASS] nvfp4_experts_batch_grouped TC (B=%u, max_diff=%.2e, rel=%.4f)\n", B, max_diff, max_diff / max_ref);
        EXTENSA_ASSERT(max_diff / max_ref < 0.03f);
    }
}

void test_phase6_kernels() {
    using namespace extensa;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

    // 1. Four-over-Six NVFP4 quantization + Blackwell W4A16 gemv_nvfp4_batch
    {
        constexpr uint32_t R = 512, C = 512, B = 6;
        std::vector<float> h_w(R * C), h_x(B * C);
        std::vector<uint16_t> h_w_bf16(R * C);
        for (uint32_t i = 0; i < R * C; ++i) {
            h_w[i] = std::sin(static_cast<float>(i) * 0.0137f) * 1.4f;
            uint32_t bits;
            std::memcpy(&bits, &h_w[i], 4);
            h_w_bf16[i] = static_cast<uint16_t>(bits >> 16);
        }
        for (uint32_t i = 0; i < B * C; ++i) h_x[i] = std::cos(static_cast<float>(i) * 0.0191f);

        auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * 2));
        auto* d_x = static_cast<float*>(arena.alloc(B * C * 4));
        auto* d_y = static_cast<float*>(arena.alloc(B * R * 4));
        ops::Nvfp4Matrix w_nv;
        w_nv.rows = R;
        w_nv.cols = C;
        w_nv.data = static_cast<uint8_t*>(arena.alloc(R * (C / 2)));
        w_nv.group_scales = static_cast<uint8_t*>(arena.alloc(R * (C / 16)));
        w_nv.row_scales = static_cast<float*>(arena.alloc(R * 4));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_w_bf16.data(), R * C * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * C * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_bf16, w_nv.data, w_nv.group_scales, w_nv.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_nvfp4_batch(w_nv, d_x, d_y, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_y(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y.data(), d_y, B * R * 4, err), err.c_str());

        double dot = 0.0, n_ref = 0.0, n_got = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < R; ++r) {
                float ref = 0.0f;
                for (uint32_t c = 0; c < C; ++c) ref += h_w[r * C + c] * h_x[b * C + c];
                const float got = h_y[b * R + r];
                dot += static_cast<double>(ref) * got;
                n_ref += static_cast<double>(ref) * ref;
                n_got += static_cast<double>(got) * got;
            }
        }
        const double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-12);
        std::printf("[PASS] nvfp4_46_quant + gemv_nvfp4_batch TC (B=%u, cos=%.5f)\n", B, cos_sim);
        EXTENSA_ASSERT(cos_sim > 0.995);
    }

    // 2. Fused Split-K Hyper-Connection Read (hc_read_fused_fp8_batch vs 4-kernel reference)
    {
        constexpr uint32_t B = 6, H = 2048, HC = 4, SD = H * HC, LR = 256;
        std::vector<uint16_t> h_down_bf16(LR * SD), h_up_bf16(SD * LR);
        std::vector<float> h_xn(B * SD);
        auto to_bf16 = [](float v) {
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            return static_cast<uint16_t>(bits >> 16);
        };
        for (size_t i = 0; i < h_down_bf16.size(); ++i) h_down_bf16[i] = to_bf16(std::sin(static_cast<float>(i) * 0.0073f) * 0.25f);
        for (size_t i = 0; i < h_up_bf16.size(); ++i) h_up_bf16[i] = to_bf16(std::cos(static_cast<float>(i) * 0.0097f) * 0.25f);
        for (size_t i = 0; i < h_xn.size(); ++i) h_xn[i] = std::sin(static_cast<float>(i) * 0.0113f);

        auto* d_tmp_bf16 = static_cast<uint16_t*>(arena.alloc(SD * LR * 2));
        ops::Fp8Matrix m_down, m_up;
        m_down.rows = LR; m_down.cols = SD;
        m_down.data = static_cast<uint8_t*>(arena.alloc(LR * SD));
        m_down.row_scales = static_cast<float*>(arena.alloc(LR * 4));
        m_up.rows = SD; m_up.cols = LR;
        m_up.data = static_cast<uint8_t*>(arena.alloc(SD * LR));
        m_up.row_scales = static_cast<float*>(arena.alloc(SD * 4));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp_bf16, h_down_bf16.data(), LR * SD * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp_bf16, m_down.data, m_down.row_scales, LR, SD, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp_bf16, h_up_bf16.data(), SD * LR * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp_bf16, m_up.data, m_up.row_scales, SD, LR, err), err.c_str());

        auto* d_xn = static_cast<float*>(arena.alloc(B * SD * 4));
        auto* d_lo = static_cast<float*>(arena.alloc(B * LR * 4));
        auto* d_gate = static_cast<float*>(arena.alloc(B * SD * 4));
        auto* d_mix_ref = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_mix_fused = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_splitk = static_cast<float*>(arena.alloc(8 * B * LR * 4));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xn, h_xn.data(), B * SD * 4, err), err.c_str());

        // Reference 4-kernel path
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(m_down, d_xn, d_lo, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gr_down_silu(d_lo, B * LR, HC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(m_up, d_lo, d_gate, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gr_pre_gated_mix(d_xn, d_gate, d_mix_ref, H, HC, nullptr, err, B), err.c_str());

        // Fused Split-K 2-kernel path
        EXTENSA_ASSERT_MSG(ops::hc_read_fused_fp8_batch(m_down, m_up, d_xn, d_splitk, d_mix_fused, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_ref(B * H), h_fus(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_mix_ref, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fus.data(), d_mix_fused, B * H * 4, err), err.c_str());
        float max_diff = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(h_ref[i] - h_fus[i]));
        std::printf("[PASS] hc_read_fused_fp8_batch Split-K TC (B=%u, max_diff=%.2e)\n", B, max_diff);
        EXTENSA_ASSERT(max_diff < 5e-3f);

        // Also test Q6_32 4-way Split-K hc.down + 2-tile 64-block hc.up fused kernel!
        ops::Q6Matrix m_down_q6;
        m_down_q6.rows = LR;
        m_down_q6.cols = SD;
        m_down_q6.blocks = static_cast<uint8_t*>(arena.alloc(m_down_q6.row_bytes() * LR));
        m_down_q6.row_scales = static_cast<float*>(arena.alloc(LR * 4));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp_bf16, h_down_bf16.data(), LR * SD * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_tmp_bf16, m_down_q6.blocks, m_down_q6.row_scales, LR, SD, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(m_down_q6, d_xn, d_lo, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gr_down_silu(d_lo, B * LR, HC, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(m_up, d_lo, d_gate, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gr_pre_gated_mix(d_xn, d_gate, d_mix_ref, H, HC, nullptr, err, B), err.c_str());

        EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(m_down_q6, m_up, d_xn, d_splitk, d_mix_fused, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_mix_ref, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fus.data(), d_mix_fused, B * H * 4, err), err.c_str());
        float q6_hc_diff = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) q6_hc_diff = std::max(q6_hc_diff, std::fabs(h_ref[i] - h_fus[i]));
        std::printf("[PASS] hc_read_fused_q6_fp8_batch 4-SK Q6 + 2-tile up (B=%u, max_diff=%.2e)\n", B, q6_hc_diff);
        EXTENSA_ASSERT(q6_hc_diff < 5e-3f);
    }

    // 3. Fused Shared Expert FP8 TC (shared_expert_fused_fp8_batch vs 5-kernel reference)
    {
        constexpr uint32_t B = 6, H = 2048, INTER = 512;
        std::vector<uint16_t> h_g(INTER * H), h_u(INTER * H), h_d(H * INTER), h_eg(H);
        std::vector<float> h_x(B * H);
        auto to_bf16 = [](float v) {
            uint32_t bits; std::memcpy(&bits, &v, 4); return static_cast<uint16_t>(bits >> 16);
        };
        for (size_t i = 0; i < h_g.size(); ++i) h_g[i] = to_bf16(std::sin(static_cast<float>(i) * 0.0053f) * 0.25f);
        for (size_t i = 0; i < h_u.size(); ++i) h_u[i] = to_bf16(std::cos(static_cast<float>(i) * 0.0071f) * 0.25f);
        for (size_t i = 0; i < h_d.size(); ++i) h_d[i] = to_bf16(std::sin(static_cast<float>(i) * 0.0093f) * 0.25f);
        for (size_t i = 0; i < h_eg.size(); ++i) h_eg[i] = to_bf16(std::cos(static_cast<float>(i) * 0.013f) * 0.5f);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.017f);

        auto* d_tmp = static_cast<uint16_t*>(arena.alloc(H * INTER * 2));
        ops::Fp8Matrix mg{nullptr, nullptr, INTER, H}, mu{nullptr, nullptr, INTER, H}, md{nullptr, nullptr, H, INTER};
        mg.data = static_cast<uint8_t*>(arena.alloc(INTER * H)); mg.row_scales = static_cast<float*>(arena.alloc(INTER * 4));
        mu.data = static_cast<uint8_t*>(arena.alloc(INTER * H)); mu.row_scales = static_cast<float*>(arena.alloc(INTER * 4));
        md.data = static_cast<uint8_t*>(arena.alloc(H * INTER)); md.row_scales = static_cast<float*>(arena.alloc(H * 4));
        auto* d_eg = static_cast<uint16_t*>(arena.alloc(H * 2));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_g.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp, mg.data, mg.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_u.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp, mu.data, mu.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tmp, h_d.data(), H * INTER * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_tmp, md.data, md.row_scales, H, INTER, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_eg, h_eg.data(), H * 2, err), err.c_str());

        auto* d_x = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(B * H * 2));
        auto* d_if16 = static_cast<uint16_t*>(arena.alloc(B * INTER * 2));
        auto* d_tg = static_cast<float*>(arena.alloc(B * INTER * 4));
        auto* d_tu = static_cast<float*>(arena.alloc(B * INTER * 4));
        auto* d_ti = static_cast<float*>(arena.alloc(B * INTER * 4));
        auto* d_out_ref = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_out_fus = static_cast<float*>(arena.alloc(B * H * 4));
        auto* d_gs_ref = static_cast<float*>(arena.alloc(B * 4));
        auto* d_gs_fus = static_cast<float*>(arena.alloc(B * 4));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(mg, d_x, d_tg, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(mu, d_x, d_tu, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(md, d_ti, d_out_ref, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::shared_expert_fused_fp8_batch(
            mg, mu, md, d_eg, d_x, d_xf16, d_if16, d_out_fus, d_gs_fus, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_or(B * H), h_of(B * H), h_gr(B), h_gf(B);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_or.data(), d_out_ref, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_of.data(), d_out_fus, B * H * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gr.data(), d_gs_ref, B * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gf.data(), d_gs_fus, B * 4, err), err.c_str());
        float max_od = 0.0f, max_or = 1e-6f, max_gd = 0.0f;
        for (size_t i = 0; i < h_or.size(); ++i) {
            max_od = std::max(max_od, std::fabs(h_or[i] - h_of[i]));
            max_or = std::max(max_or, std::fabs(h_or[i]));
        }
        for (uint32_t b = 0; b < B; ++b) max_gd = std::max(max_gd, std::fabs(h_gr[b] - h_gf[b]));
        std::printf("[PASS] shared_expert_fused_fp8_batch TC (B=%u, rel_out=%.5f, gate_diff=%.2e)\n", B, max_od / max_or, max_gd);
        EXTENSA_ASSERT(max_od / max_or < 1e-3f && max_gd < 1e-3f);
    }

    // 4. ReplaySSM single-launch 4-CTA/head gdn_commit_all_layers vs sequential gdn_recurrent_window (bitwise FP32!)
    {
        constexpr uint32_t NL = 2, HV = 4, HK = 2, S = 128, W = 8, ACC = 5;
        constexpr uint32_t KEY_DIM = HK * S, QKV_DIM = 2 * KEY_DIM + HV * S;
        const uint64_t layer_floats = static_cast<uint64_t>(HV) * S * S;
        std::vector<float> h_st(NL * layer_floats), h_qkv(NL * W * QKV_DIM), h_gate(NL * W * HV), h_beta(NL * W * HV);
        for (size_t i = 0; i < h_st.size(); ++i) h_st[i] = std::sin(static_cast<float>(i) * 0.011f) * 0.2f;
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.3f;
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = -0.1f - 0.05f * static_cast<float>(i % 7);
        for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.25f + 0.05f * static_cast<float>(i % 5);

        auto* d_st_ref = static_cast<float*>(arena.alloc(h_st.size() * 4, 256));
        auto* d_st_all = static_cast<float*>(arena.alloc(h_st.size() * 4, 256));
        auto* d_qkv = static_cast<float*>(arena.alloc(h_qkv.size() * 4, 256));
        auto* d_gate = static_cast<float*>(arena.alloc(h_gate.size() * 4, 256));
        auto* d_beta = static_cast<float*>(arena.alloc(h_beta.size() * 4, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st.data(), h_st.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_all, h_st.data(), h_st.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate.data(), h_gate.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta, h_beta.data(), h_beta.size() * 4, err), err.c_str());

        for (uint32_t g = 0; g < NL; ++g) {
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gdn_recurrent_window(
                d_st_ref + g * layer_floats, d_qkv + g * W * QKV_DIM, d_gate + g * W * HV, d_beta + g * W * HV,
                nullptr, ACC, QKV_DIM, KEY_DIM, HK, HV, nullptr, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::gdn_commit_all_layers(
            d_st_all, layer_floats, d_qkv, d_gate, d_beta, NL, W, ACC, QKV_DIM, KEY_DIM, HK, HV, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> out_ref(h_st.size()), out_all(h_st.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_ref.data(), d_st_ref, h_st.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(out_all.data(), d_st_all, h_st.size() * 4, err), err.c_str());
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_all[i]));
        std::printf("[PASS] gdn_commit_all_layers 4-CTA/head FP32 (NL=%u, ACC=%u, max_diff=%.2e)\n", NL, ACC, max_diff);
        EXTENSA_ASSERT(max_diff < 1e-6f);
    }

    // 5. CpuNvfp4Pool::run_grouped_misses (Bias-12 unsigned-LUT + 4-row ILP + 2-row multi-token) vs GPU TC reference!
    {
        using S = models::qwen4_moe::Qwen4A3BShape;
        constexpr uint32_t B = 6, H = S::kHiddenSize, INTER = S::kMoeInter;
        constexpr uint32_t NUM_U = 3;
        std::vector<uint8_t> host_slots(NUM_U * S::kExpertSlotBytes, 0);
        for (uint32_t u = 0; u < NUM_U; ++u) {
            uint8_t* sl = host_slots.data() + static_cast<size_t>(u) * S::kExpertSlotBytes;
            for (size_t i = 0; i < S::kGateDataBytes; ++i) {
                const uint32_t h1 = static_cast<uint32_t>(i * 2654435761u + u * 40503u + 17u);
                const uint32_t h2 = static_cast<uint32_t>(i * 2246822519u + u * 65537u + 31u);
                sl[S::kGateDataOff + i] = static_cast<uint8_t>((h1 >> 16) & 0xFFu);
                sl[S::kUpDataOff + i] = static_cast<uint8_t>((h2 >> 16) & 0xFFu);
            }
            for (size_t i = 0; i < S::kDownDataBytes; ++i) {
                const uint32_t h3 = static_cast<uint32_t>(i * 3266489917u + u * 99991u + 53u);
                sl[S::kDownDataOff + i] = static_cast<uint8_t>((h3 >> 16) & 0xFFu);
            }
            std::memset(sl + S::kGateScaleOff, 0x38, S::kGateScaleBytes);  // FP8 E4M3 1.0
            std::memset(sl + S::kUpScaleOff, 0x38, S::kUpScaleBytes);
            std::memset(sl + S::kDownScaleOff, 0x38, S::kDownScaleBytes);
            models::qwen4_moe::ExpertMeta meta{};
            meta.gate_weight_scale2 = 0.08f;
            meta.up_weight_scale2 = 0.08f;
            meta.down_weight_scale2 = 0.08f;
            std::memcpy(sl + S::kMetaOff, &meta, sizeof(meta));
        }

        // Expert 0: cnt=1 (tests 4-row ILP); Expert 1: cnt=3 (tests 2-row multi-token); Expert 2: cnt=2
        const uint32_t u_off[NUM_U] = {0, 1, 4};
        const uint32_t u_cnt[NUM_U] = {1, 3, 2};
        const uint32_t p_tok[6] = {0, 1, 2, 3, 4, 5};
        const float p_w[6] = {0.4f, 0.3f, 0.5f, 0.25f, 0.6f, 0.35f};

        std::vector<float> h_x(B * H), h_cpu_out(B * H, 0.0f);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = std::sin(static_cast<float>(i) * 0.731f + 0.3f) * 0.8f;
        }

        const uint8_t* h_ptrs[NUM_U] = {
            host_slots.data(),
            host_slots.data() + S::kExpertSlotBytes,
            host_slots.data() + 2 * S::kExpertSlotBytes
        };

        ops::CpuNvfp4Pool pool;
        pool.init(8);
        pool.run_grouped_misses(h_ptrs, u_off, u_cnt, NUM_U, p_tok, p_w, h_x.data(), h_cpu_out.data(),
                                B, H, INTER, S::kGateDataOff, S::kGateScaleOff,
                                S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
        pool.shutdown();

        auto* d_slots_blob = static_cast<uint8_t*>(arena.alloc(host_slots.size(), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slots_blob, host_slots.data(), host_slots.size(), err), err.c_str());
        const uint8_t* d_ptrs_h[NUM_U] = {
            d_slots_blob, d_slots_blob + S::kExpertSlotBytes, d_slots_blob + 2 * S::kExpertSlotBytes
        };
        auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(NUM_U * 8, 256));
        auto* d_uoff = static_cast<uint32_t*>(arena.alloc(NUM_U * 4, 256));
        auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(NUM_U * 4, 256));
        auto* d_ptok = static_cast<uint32_t*>(arena.alloc(6 * 4, 256));
        auto* d_pw = static_cast<float*>(arena.alloc(6 * 4, 256));
        auto* d_x = static_cast<float*>(arena.alloc(B * H * 4, 256));
        auto* d_inter = static_cast<float*>(arena.alloc(6 * INTER * 4, 256));
        auto* d_out = static_cast<float*>(arena.alloc(B * H * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, d_ptrs_h, NUM_U * 8, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, u_off, NUM_U * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, u_cnt, NUM_U * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, p_tok, 6 * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, p_w, 6 * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * H * 4, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
            d_uslots, d_uoff, d_ucnt, NUM_U, d_ptok, d_pw, d_x, d_inter, d_out,
            B, H, INTER, S::kGateDataOff, S::kGateScaleOff,
            S::kUpDataOff, S::kUpScaleOff, S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
            nullptr, err, /*zero_out=*/true), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_gpu_out(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gpu_out.data(), d_out, B * H * 4, err), err.c_str());
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < h_gpu_out.size(); ++i) {
            const double d = h_cpu_out[i] - h_gpu_out[i];
            num += d * d;
            den += static_cast<double>(h_gpu_out[i]) * h_gpu_out[i];
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-12));
        std::printf("[PASS] cpu_nvfp4 Bias-12 + 4-row ILP grouped_misses (B=%u, rel_l2=%.4f)\n", B, rel_l2);
        EXTENSA_ASSERT(rel_l2 < 0.02);
    }

    // 6. Q6_32 quantizer + Blackwell TC gemv_q6 / gemv_q6_batch (small & large) + cuBLAS gemm_q6_batch vs BF16 & FP8!
    {
        arena.reset();
        auto to_bf16 = [](float v) {
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            return static_cast<uint16_t>(bits >> 16);
        };
        auto from_bf16 = [](uint16_t b) {
            uint32_t bits = static_cast<uint32_t>(b) << 16;
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        };
        constexpr uint32_t R = 2048, C = 1024, B = 6;
        std::vector<uint16_t> h_w_bf16(R * C);
        std::vector<float> h_w(R * C), h_x(B * C);
        for (size_t i = 0; i < h_w.size(); ++i) {
            const float v = std::sin(static_cast<float>(i) * 0.0137f) * 0.4f +
                            std::cos(static_cast<float>(i) * 0.0311f) * 0.15f;
            h_w_bf16[i] = to_bf16(v);
            h_w[i] = from_bf16(h_w_bf16[i]);
        }
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.0193f);

        auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * 2, 256));
        auto* d_x = static_cast<float*>(arena.alloc(B * C * 4, 256));
        auto* d_y_q6 = static_cast<float*>(arena.alloc(B * R * 4, 256));
        auto* d_y_q6_b1 = static_cast<float*>(arena.alloc(R * 4, 256));
        auto* d_y_fp8 = static_cast<float*>(arena.alloc(B * R * 4, 256));
        auto* d_y_gemm = static_cast<float*>(arena.alloc(B * R * 4, 256));
        auto* d_w_scr = static_cast<uint16_t*>(arena.alloc(R * C * 2, 256));
        auto* d_x_scr = static_cast<uint16_t*>(arena.alloc(B * C * 2, 256));

        ops::Q6Matrix mq6;
        mq6.rows = R; mq6.cols = C;
        mq6.blocks = static_cast<uint8_t*>(arena.alloc(mq6.data_bytes(), 256));
        mq6.row_scales = static_cast<float*>(arena.alloc(mq6.row_scale_bytes(), 256));

        ops::Fp8Matrix mfp8;
        mfp8.rows = R; mfp8.cols = C;
        mfp8.data = static_cast<uint8_t*>(arena.alloc(mfp8.data_bytes(), 256));
        mfp8.row_scales = static_cast<float*>(arena.alloc(mfp8.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16, h_w_bf16.data(), R * C * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * C * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(
            d_w_bf16, mq6.blocks, mq6.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_w_bf16, mfp8.data, mfp8.row_scales, R, C, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::gemv_q6(mq6, d_x, d_y_q6_b1, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(mq6, d_x, d_y_q6, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_fp8_batch(mfp8, d_x, d_y_fp8, B, nullptr, err), err.c_str());

        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_q6_batch(mq6, d_x, d_y_gemm, B, d_w_scr, d_x_scr, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        blas.release();

        std::vector<float> hy_q6(B * R), hy_b1(R), hy_fp8(B * R), hy_gemm(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hy_q6.data(), d_y_q6, B * R * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hy_b1.data(), d_y_q6_b1, R * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hy_fp8.data(), d_y_fp8, B * R * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(hy_gemm.data(), d_y_gemm, B * R * 4, err), err.c_str());

        double q6_err2 = 0.0, fp8_err2 = 0.0, ref2 = 0.0, gemm_err2 = 0.0, b1_diff = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < R; ++r) {
                float ref = 0.0f;
                for (uint32_t c = 0; c < C; ++c) ref += h_w[r * C + c] * h_x[b * C + c];
                const double eq6 = hy_q6[b * R + r] - ref;
                const double efp8 = hy_fp8[b * R + r] - ref;
                const double egm = hy_gemm[b * R + r] - hy_q6[b * R + r];
                q6_err2 += eq6 * eq6;
                fp8_err2 += efp8 * efp8;
                gemm_err2 += egm * egm;
                ref2 += static_cast<double>(ref) * ref;
                if (b == 0) b1_diff = std::max(b1_diff, static_cast<double>(std::fabs(hy_b1[r] - hy_q6[r])));
            }
        }
        const double q6_rel = std::sqrt(q6_err2 / ref2);
        const double fp8_rel = std::sqrt(fp8_err2 / ref2);
        const double gemm_rel = std::sqrt(gemm_err2 / ref2);
        std::printf("[PASS] Q6_32 TC vs BF16 & FP8 (B=%u, q6_rel=%.5f vs fp8_rel=%.5f, b1_diff=%.2e, gemm_rel=%.5f)\n",
                    B, q6_rel, fp8_rel, b1_diff, gemm_rel);
        EXTENSA_ASSERT(q6_rel < fp8_rel && q6_rel < 0.015 && b1_diff < 5e-2 && gemm_rel < 5e-3);
    }
}

void test_phase8_elastic_paged_kv() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using KV = kernels::QsaKvView;
    std::string err;
    // Verify bit-exact parity between flat QSA KV+indexer and 3-page hybrid VRAM + GPU-mapped pinned host RAM
    // across 2,060 tokens (crossing both 1,024-token page boundaries and the 2,048 sparse indexer budget!).
    constexpr uint32_t kTotalToks = 2060u;
    constexpr uint32_t kPages = 3u;
    constexpr uint32_t kLayerIdx = 3u;
    constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
    constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
    constexpr int32_t budget = 2048;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(96ull << 20, err), err.c_str());

    // 2 VRAM pages (pages 0 & 2) + 1 GPU-mapped pinned host RAM page (page 1)!
    auto* d_pg0 = static_cast<uint8_t*>(arena.alloc(KV::kPageBytes, 256));
    auto* d_pg2 = static_cast<uint8_t*>(arena.alloc(KV::kPageBytes, 256));
    void* h_pg1 = nullptr;
    void* d_pg1_void = nullptr;
    EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_pg1, d_pg1_void, KV::kPageBytes, err), err.c_str());
    auto* d_pg1 = static_cast<uint8_t*>(d_pg1_void);
    uint8_t* h_ptrs[kPages] = {d_pg0, d_pg1, d_pg2};
    auto** d_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptrs, h_ptrs, sizeof(h_ptrs), err), err.c_str());
    KV kv{d_ptrs, kLayerIdx};

    // Legacy flat buffers for exact reference
    const uint32_t max_blk = kTotalToks / 4u + 4u;
    auto* d_fk = static_cast<int8_t*>(arena.alloc(static_cast<uint64_t>(kTotalToks) * h_kv * head_dim, 256));
    auto* d_fks = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kTotalToks) * h_kv * 4u * 2u, 256));
    auto* d_fv = static_cast<int8_t*>(arena.alloc(static_cast<uint64_t>(kTotalToks) * h_kv * head_dim, 256));
    auto* d_fvs = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kTotalToks) * h_kv * 4u * 2u, 256));
    auto* d_fpk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(max_blk) * idx_d * 4u, 256));

    auto* d_qn = static_cast<float*>(arena.alloc(head_dim * 4u, 256));
    auto* d_kn = static_cast<float*>(arena.alloc(head_dim * 4u, 256));
    auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * 4u, 256));
    auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * 4u, 256));
    auto* d_tail_f = static_cast<float*>(arena.alloc(3u * idx_d * 4u, 256));
    auto* d_tail_p = static_cast<float*>(arena.alloc(3u * idx_d * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_f, 3u * idx_d * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_p, 3u * idx_d * 4u, err), err.c_str());

    std::vector<float> ones_h(head_dim, 1.0f), ones_i(idx_d, 1.0f);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, ones_h.data(), head_dim * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, ones_h.data(), head_dim * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, ones_i.data(), idx_d * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, ones_i.data(), idx_d * 4u, err), err.c_str());

    constexpr uint32_t kChunk = 256u;
    auto* d_qf = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * 2u * head_dim * 4u, 256));
    auto* d_ki = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4u, 256));
    auto* d_vi = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4u, 256));
    auto* d_iqk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * idx_proj * 4u, 256));
    auto* d_qo = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * head_dim * 4u, 256));
    auto* d_out_f = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4u, 256));
    auto* d_out_p = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4u, 256));
    const uint32_t s_stride = max_blk + 16u;
    auto* d_sc = static_cast<float*>(arena.alloc(8ull * s_stride * 4u, 256));
    auto* d_cells_f = static_cast<int32_t*>(arena.alloc(8ull * budget * 4u, 256));
    auto* d_cells_p = static_cast<int32_t*>(arena.alloc(8ull * budget * 4u, 256));

    std::mt19937 rng(20261205);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_qf(kChunk * h_q * 2u * head_dim), h_ki(kChunk * h_kv * head_dim),
        h_vi(kChunk * h_kv * head_dim), h_iqk(kChunk * idx_proj);

    for (uint32_t pos = 0; pos < kTotalToks; pos += kChunk) {
        const uint32_t tc = std::min<uint32_t>(kChunk, kTotalToks - pos);
        for (size_t i = 0; i < tc * h_q * 2u * head_dim; ++i) h_qf[i] = dist(rng);
        for (size_t i = 0; i < tc * h_kv * head_dim; ++i) { h_ki[i] = dist(rng); h_vi[i] = dist(rng); }
        for (size_t i = 0; i < tc * idx_proj; ++i) h_iqk[i] = dist(rng);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qf.data(), tc * h_q * 2u * head_dim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), tc * h_kv * head_dim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), tc * h_kv * head_dim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), tc * idx_proj * 4u, err), err.c_str());

        // Populate flat reference
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
            d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, d_fk, d_fks, d_fv, d_fvs,
            static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
            d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_f, d_fpk,
            static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err), err.c_str());

        // Populate paged (VRAM pg0 + Host-Mapped pg1 + VRAM pg2!)
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
            d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
            static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
            d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_p, nullptr,
            static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv), err.c_str());

        if (pos + tc == kTotalToks) {
            // Run 6-token sparse verify window right past 2,048 (positions 2054..2059)!
            constexpr uint32_t W = 6u;
            const uint32_t base_off = tc - W;
            const int32_t base_p = static_cast<int32_t>(kTotalToks - W);
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                d_iqk + base_off * idx_proj, idx_proj, d_iqn, d_fpk, d_sc, s_stride, d_cells_f,
                base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_qo + base_off * h_q * head_dim, d_fk, d_fks, d_fv, d_fvs,
                d_qf + base_off * h_q * 2u * head_dim, d_out_f, base_p, W, h_q, h_kv, head_dim,
                nullptr, err, d_cells_f, budget), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                d_iqk + base_off * idx_proj, idx_proj, d_iqn, nullptr, d_sc, s_stride, d_cells_p,
                base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_qo + base_off * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                d_qf + base_off * h_q * 2u * head_dim, d_out_p, base_p, W, h_q, h_kv, head_dim,
                nullptr, err, d_cells_p, budget, kv), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> hf(W * h_q * head_dim), hp(W * h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hf.data(), d_out_f, hf.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hp.data(), d_out_p, hp.size() * 4u, err), err.c_str());
            float max_diff = 0.0f;
            for (size_t i = 0; i < hf.size(); ++i) max_diff = std::max(max_diff, std::fabs(hf[i] - hp[i]));
            std::printf("[PASS] phase8_elastic_paged_kv (2060 tok, VRAM+MappedHost, sparse W=6, max_diff=%.2e)\n", max_diff);
            EXTENSA_ASSERT(max_diff == 0.0f);
        }
    }
    cuda_free_pinned_small(h_pg1);
}

void test_phase9_draft_gather_and_gpu_selector() {
    using namespace extensa;
    std::string err;

    // 1. Test gemv_q6_gather_batch exact parity vs gemv_q6_batch + dynamic topk_logprobs supplement!
    constexpr uint32_t R = 256u;
    constexpr uint32_t C = 2048u;
    constexpr uint32_t B = 7u;
    constexpr uint32_t kMaxSupp = 128u;
    constexpr uint32_t kActiveSupp = 37u;
    constexpr uint32_t kBaseRows = 128u;
    constexpr uint32_t kTopK = 16u;

    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> wdist(-0.5f, 0.5f);
    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(R) * C);
    for (auto& v : h_w_bf16) v = f32_to_bf16(wdist(rng));
    std::vector<float> h_x(static_cast<size_t>(B) * C);
    for (auto& v : h_x) v = wdist(rng);

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(h_w_bf16.size() * 2u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * 2u, err), err.c_str());

    ops::Q6Matrix q6;
    q6.rows = R;
    q6.cols = C;
    q6.blocks = static_cast<uint8_t*>(arena.alloc(q6.data_bytes(), 256));
    q6.row_scales = static_cast<float*>(arena.alloc(q6.row_scale_bytes(), 256));
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_w_bf16, q6.blocks, q6.row_scales, R, C, err), err.c_str());

    auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4u, 256));
    auto* d_y_full = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * R * 4u, 256));
    auto* d_y_gather = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * kMaxSupp * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4u, err), err.c_str());

    std::vector<int32_t> h_supp_ids(kActiveSupp);
    for (uint32_t i = 0; i < kActiveSupp; ++i) h_supp_ids[i] = static_cast<int32_t>(kBaseRows + (i * 3u) % (R - kBaseRows));
    // Ensure uniqueness for topk_logprobs test
    std::sort(h_supp_ids.begin(), h_supp_ids.end());
    h_supp_ids.erase(std::unique(h_supp_ids.begin(), h_supp_ids.end()), h_supp_ids.end());
    const uint32_t n_supp = static_cast<uint32_t>(h_supp_ids.size());

    auto* d_supp_ids = static_cast<int32_t*>(arena.alloc(kMaxSupp * 4u, 256));
    auto* d_supp_cnt = static_cast<uint32_t*>(arena.alloc(256u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_supp_ids, h_supp_ids.data(), n_supp * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_supp_cnt, &n_supp, sizeof(uint32_t), err), err.c_str());

    EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(q6, d_x, d_y_full, B, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::gemv_q6_gather_batch(q6, d_supp_ids, d_supp_cnt, kMaxSupp, d_x, d_y_gather, B, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> h_y_full(static_cast<size_t>(B) * R);
    std::vector<float> h_y_gather(static_cast<size_t>(B) * kMaxSupp);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y_full.data(), d_y_full, h_y_full.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_y_gather.data(), d_y_gather, h_y_gather.size() * 4u, err), err.c_str());

    float gather_max_diff = 0.0f;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < n_supp; ++i) {
            const float ref = h_y_full[static_cast<size_t>(b) * R + static_cast<uint32_t>(h_supp_ids[i])];
            const float got = h_y_gather[static_cast<size_t>(b) * kMaxSupp + i];
            gather_max_diff = std::max(gather_max_diff, std::fabs(ref - got));
        }
    }
    std::printf("[PASS] phase9_gemv_q6_gather_batch (B=%u, n_supp=%u, max_diff=%.2e)\n", B, n_supp, gather_max_diff);
    EXTENSA_ASSERT(gather_max_diff == 0.0f);

    // 2. Test dynamic topk_logprobs with gather supplement + empty-supplement guard!
    ops::Q6Matrix q6_lo = q6;
    q6_lo.rows = kBaseRows;
    auto* d_y_lo = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * kBaseRows * 4u, 256));
    EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(q6_lo, d_x, d_y_lo, B, nullptr, err), err.c_str());
    auto* d_scratch = static_cast<float*>(arena.alloc(
        models::qwen4_moe::dflash2_kernels::topk_logprobs_scratch_floats(B, R, kTopK) * 4u, 256));
    auto* d_ids = static_cast<int32_t*>(arena.alloc(static_cast<size_t>(B) * kTopK * 4u, 256));
    auto* d_lp = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * kTopK * 4u, 256));
    EXTENSA_ASSERT_MSG(models::qwen4_moe::dflash2_kernels::topk_logprobs(
                           d_y_lo, B, kBaseRows, kTopK, d_scratch, d_ids, d_lp, nullptr, err,
                           d_y_gather, 0u, kMaxSupp, d_supp_ids, d_supp_cnt, R),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<int32_t> h_ids(static_cast<size_t>(B) * kTopK);
    std::vector<float> h_lp(static_cast<size_t>(B) * kTopK);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ids.data(), d_ids, h_ids.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_lp.data(), d_lp, h_lp.size() * 4u, err), err.c_str());

    float topk_lp_diff = 0.0f;
    for (uint32_t b = 0; b < B; ++b) {
        std::vector<std::pair<float, int32_t>> ref_cands;
        for (uint32_t i = 0; i < kBaseRows; ++i)
            ref_cands.emplace_back(h_y_full[static_cast<size_t>(b) * R + i], static_cast<int32_t>(i));
        for (uint32_t i = 0; i < n_supp; ++i)
            ref_cands.emplace_back(h_y_full[static_cast<size_t>(b) * R + static_cast<uint32_t>(h_supp_ids[i])], h_supp_ids[i]);
        float mx = -1e30f;
        for (const auto& p : ref_cands) mx = std::max(mx, p.first);
        double sum = 0.0;
        for (const auto& p : ref_cands) sum += std::exp(static_cast<double>(p.first - mx));
        const float lse = mx + static_cast<float>(std::log(sum));
        std::sort(ref_cands.begin(), ref_cands.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        for (uint32_t k = 0; k < kTopK; ++k) {
            EXTENSA_ASSERT(h_ids[static_cast<size_t>(b) * kTopK + k] == ref_cands[k].second);
            topk_lp_diff = std::max(topk_lp_diff, std::fabs(h_lp[static_cast<size_t>(b) * kTopK + k] - (ref_cands[k].first - lse)));
        }
    }
    // Also verify n_supp == 0 does not produce NaN!
    const uint32_t zero_supp = 0u;
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_supp_cnt, &zero_supp, sizeof(uint32_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(models::qwen4_moe::dflash2_kernels::topk_logprobs(
                           d_y_lo, B, kBaseRows, kTopK, d_scratch, d_ids, d_lp, nullptr, err,
                           d_y_gather, 0u, kMaxSupp, d_supp_ids, d_supp_cnt, R),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> h_lp_zero(static_cast<size_t>(B) * kTopK);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_lp_zero.data(), d_lp, h_lp_zero.size() * 4u, err), err.c_str());
    for (float v : h_lp_zero) EXTENSA_ASSERT(std::isfinite(v));
    std::printf("[PASS] phase9_topk_dynamic_supplement (exact IDs, lp_diff=%.2e, empty-supp finite)\n", topk_lp_diff);
    EXTENSA_ASSERT(topk_lp_diff < 1e-5f);

    // 3. Test GPU lazy rank-256 candidate selector (GPU-mapped pinned host codebooks) vs CPU reference!
    constexpr uint32_t kSelVocab = 1024u;
    constexpr uint32_t kRank = 256u;
    void* h_pred_p = nullptr;
    void* d_pred_p = nullptr;
    void* h_succ_p = nullptr;
    void* d_succ_p = nullptr;
    const uint64_t cb_bytes = static_cast<uint64_t>(kSelVocab) * kRank * sizeof(uint16_t);
    EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_pred_p, d_pred_p, cb_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(h_succ_p, d_succ_p, cb_bytes, err), err.c_str());
    auto* hp = static_cast<uint16_t*>(h_pred_p);
    auto* hs = static_cast<uint16_t*>(h_succ_p);
    for (uint64_t i = 0; i < static_cast<uint64_t>(kSelVocab) * kRank; ++i) {
        hp[i] = f32_to_bf16(wdist(rng));
        hs[i] = f32_to_bf16(wdist(rng));
    }

    std::vector<int32_t> h_cids(B * kTopK);
    std::vector<float> h_clp(B * kTopK);
    std::vector<float> h_selh(B * kRank);
    std::uniform_int_distribution<int32_t> idist(0, static_cast<int32_t>(kSelVocab - 1u));
    std::uniform_real_distribution<float> lpdist(-4.0f, -0.05f);
    for (auto& x : h_cids) x = idist(rng);
    for (auto& x : h_clp) x = lpdist(rng);
    for (auto& x : h_selh) x = wdist(rng);
    const int32_t anchor = 137;

    int32_t cpu_out[B]{};
    float cpu_probs[B]{};
    models::qwen4_moe::dflash2_select_candidate_path_cpu(
        h_cids.data(), h_clp.data(), h_selh.data(), hp, hs, anchor, B, kTopK, kRank, cpu_out, cpu_probs);

    auto* d_cids = static_cast<int32_t*>(arena.alloc(h_cids.size() * 4u, 256));
    auto* d_clp = static_cast<float*>(arena.alloc(h_clp.size() * 4u, 256));
    auto* d_selh = static_cast<float*>(arena.alloc(h_selh.size() * 4u, 256));
    auto* d_anchor = static_cast<int32_t*>(arena.alloc(256u, 256));
    auto* d_out_tok = static_cast<int32_t*>(arena.alloc(256u, 256));
    auto* d_out_prob = static_cast<float*>(arena.alloc(256u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cids, h_cids.data(), h_cids.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_clp, h_clp.data(), h_clp.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_selh, h_selh.data(), h_selh.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_anchor, &anchor, sizeof(int32_t), err), err.c_str());

    EXTENSA_ASSERT_MSG(models::qwen4_moe::dflash2_kernels::lazy_select_candidate_path(
                           d_cids, d_clp, d_selh,
                           static_cast<const uint16_t*>(d_pred_p), static_cast<const uint16_t*>(d_succ_p),
                           d_anchor, B, kTopK, kRank, kSelVocab, d_out_tok, d_out_prob, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    int32_t gpu_out[B]{};
    float gpu_probs[B]{};
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_out, d_out_tok, sizeof(gpu_out), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_probs, d_out_prob, sizeof(gpu_probs), err), err.c_str());

    float prob_diff = 0.0f;
    for (uint32_t p = 0; p < B; ++p) {
        EXTENSA_ASSERT(gpu_out[p] == cpu_out[p]);
        prob_diff = std::max(prob_diff, std::fabs(gpu_probs[p] - cpu_probs[p]));
    }
    std::printf("[PASS] phase9_gpu_lazy_selector (7/7 exact token IDs, prob_diff=%.2e)\n", prob_diff);
    EXTENSA_ASSERT(prob_diff < 1e-5f);

    cuda_free_pinned_small(h_pred_p);
    cuda_free_pinned_small(h_succ_p);
}

void test_phase9b_microkernels() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    // 1. Verify multi-CTA argmax_batch_f32 + topk_batch_f32 (top_k=40 & 64) on full 8 x 248,320 logits with ties!
    constexpr uint32_t B = 8u;
    constexpr uint32_t V = 248320u;
    std::mt19937 rng(9002);
    std::uniform_real_distribution<float> ldist(-12.0f, 12.0f);
    std::vector<float> h_logits(static_cast<size_t>(B) * V);
    for (auto& x : h_logits) x = ldist(rng);
    // Inject exact ties, -0.0f, and high values at boundary indices!
    for (uint32_t b = 0; b < B; ++b) {
        h_logits[static_cast<size_t>(b) * V + 17] = 15.25f;
        h_logits[static_cast<size_t>(b) * V + 99999] = 15.25f;  // lower ID (17) must win!
        h_logits[static_cast<size_t>(b) * V + (V - 1u)] = 14.5f;
        h_logits[static_cast<size_t>(b) * V + 4096] = -0.0f;
    }

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
    auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * 4u, 256));
    auto* d_scratch = arena.alloc(static_cast<uint64_t>(B) * 64u * 64u * 8u, 256);
    auto* d_arg_ids = static_cast<int32_t*>(arena.alloc(B * 4u, 256));
    auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(B) * 64u * 4u, 256));
    auto* d_tk_vals = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * 64u * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * 4u, err), err.c_str());

    EXTENSA_ASSERT_MSG(kernels::argmax_batch_f32(d_logits, B, V, d_scratch, d_arg_ids, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(kernels::topk_batch_f32(d_logits, B, V, 64u, d_scratch, d_tk_ids, d_tk_vals, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<int32_t> h_arg(B);
    std::vector<int32_t> h_tk_ids(static_cast<size_t>(B) * 64u);
    std::vector<float> h_tk_vals(static_cast<size_t>(B) * 64u);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_arg.data(), d_arg_ids, h_arg.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_tk_ids.data(), d_tk_ids, h_tk_ids.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_tk_vals.data(), d_tk_vals, h_tk_vals.size() * 4u, err), err.c_str());

    for (uint32_t b = 0; b < B; ++b) {
        std::vector<std::pair<float, int32_t>> ref(V);
        const float* lr = h_logits.data() + static_cast<size_t>(b) * V;
        for (uint32_t i = 0; i < V; ++i) ref[i] = {lr[i], static_cast<int32_t>(i)};
        std::partial_sort(ref.begin(), ref.begin() + 64, ref.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        EXTENSA_ASSERT(h_arg[b] == ref[0].second);
        EXTENSA_ASSERT(h_arg[b] == 17);
        for (uint32_t k = 0; k < 64u; ++k) {
            EXTENSA_ASSERT(h_tk_ids[static_cast<size_t>(b) * 64u + k] == ref[k].second);
            EXTENSA_ASSERT(h_tk_vals[static_cast<size_t>(b) * 64u + k] == ref[k].first);
        }
    }
    std::printf("[PASS] phase9b_argmax_and_topk64_batch (8 x 248320, exact ties & bit-exact top-64)\n");

    // 2. Verify GQA group-4 shared verify attention vs single-head reference kernel (exact causal parity!)
    constexpr uint32_t kSeq = 135u;  // non-multiple of 4 to test tail!
    constexpr uint32_t kW = 6u;
    constexpr uint32_t kHq = 16u, kHkv = 2u, kHd = 256u;
    auto* d_k = static_cast<int8_t*>(arena.alloc(static_cast<uint64_t>(kSeq) * kHkv * kHd, 256));
    auto* d_ks = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kSeq) * kHkv * 4u * 2u, 256));
    auto* d_v = static_cast<int8_t*>(arena.alloc(static_cast<uint64_t>(kSeq) * kHkv * kHd, 256));
    auto* d_vs = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kSeq) * kHkv * 4u * 2u, 256));
    auto* d_q = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kHq * kHd * 4u, 256));
    auto* d_qf = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kHq * 2u * kHd * 4u, 256));
    auto* d_out_grp4 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kHq * kHd * 4u, 256));
    auto* d_out_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kHq * kHd * 4u, 256));

    std::uniform_int_distribution<int> i8dist(-120, 120);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::vector<int8_t> hk(static_cast<size_t>(kSeq) * kHkv * kHd), hv(static_cast<size_t>(kSeq) * kHkv * kHd);
    std::vector<uint16_t> hks(static_cast<size_t>(kSeq) * kHkv * 4u, 0x2C00u), hvs(static_cast<size_t>(kSeq) * kHkv * 4u, 0x2C00u);  // FP16 0.0625
    std::vector<float> hq(static_cast<size_t>(kW) * kHq * kHd), hqf(static_cast<size_t>(kW) * kHq * 2u * kHd);
    for (auto& x : hk) x = static_cast<int8_t>(i8dist(rng));
    for (auto& x : hv) x = static_cast<int8_t>(i8dist(rng));
    for (auto& x : hq) x = fdist(rng);
    for (auto& x : hqf) x = fdist(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_k, hk.data(), hk.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_v, hv.data(), hv.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ks, hks.data(), hks.size() * 2u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vs, hvs.data(), hvs.size() * 2u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, hq.data(), hq.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, hqf.data(), hqf.size() * 4u, err), err.c_str());

    const int32_t base_pos = static_cast<int32_t>(kSeq - kW);
    EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                           d_q, d_k, d_ks, d_v, d_vs, d_qf, d_out_grp4, base_pos, kW, kHq, kHkv, kHd, nullptr, err),
                       err.c_str());
    for (uint32_t s = 0; s < kW; ++s) {
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               d_q + static_cast<size_t>(s) * kHq * kHd, d_k, d_ks, d_v, d_vs,
                               d_qf + static_cast<size_t>(s) * kHq * 2u * kHd, nullptr,
                               d_out_ref + static_cast<size_t>(s) * kHq * kHd,
                               base_pos + static_cast<int32_t>(s) + 1, kHq, kHkv, kHd, nullptr, err),
                           err.c_str());
    }
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> ho_g4(static_cast<size_t>(kW) * kHq * kHd), ho_ref(static_cast<size_t>(kW) * kHq * kHd);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ho_g4.data(), d_out_grp4, ho_g4.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(ho_ref.data(), d_out_ref, ho_ref.size() * 4u, err), err.c_str());
    float g4_diff = 0.0f;
    for (size_t i = 0; i < ho_g4.size(); ++i) g4_diff = std::max(g4_diff, std::fabs(ho_g4[i] - ho_ref[i]));
    std::printf("[PASS] phase9b_qsa_gqa_window_parity (seq=%u, W=%u, max_diff=%.2e)\n", kSeq, kW, g4_diff);
    EXTENSA_ASSERT(g4_diff < 1e-5f);
}

void test_phase10_indexer_128k() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    // Test SPEC-05 A0 multi-CTA tiled score + 4-pass radix compact at 128K (32,768 blocks) with forced equal-score ties!
    constexpr uint32_t kSeq = 131075u;  // 32,768 pooled blocks + 3 tail cells!
    constexpr uint32_t kBlocks = kSeq >> 2;
    constexpr uint32_t kBudget = 2048u;
    constexpr uint32_t kW = 8u;
    constexpr uint32_t kIdxH = 4u, kIdxD = 128u, kIdxProj = 640u, kNRot = 64u;
    constexpr uint32_t kStride = kBlocks + 16u;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto* d_pk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kBlocks) * kIdxD * 4u, 256));
    auto* d_qln = static_cast<float*>(arena.alloc(kIdxD * 4u, 256));
    auto* d_iqk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kIdxProj * 4u, 256));
    auto* d_sc_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kW) * kStride * 4u, 256));
    auto* d_sc_ref = static_cast<float*>(arena.alloc((kBlocks + 1024ull) * 4u, 256));
    auto* d_cells_win = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(kW) * kBudget * 4u, 256));
    auto* d_cells_ref = static_cast<int32_t*>(arena.alloc(kBudget * 4u, 256));

    std::mt19937 rng(10128);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> h_pk(static_cast<size_t>(kBlocks) * kIdxD);
    for (auto& x : h_pk) x = dist(rng);
    // Force 100 identical blocks to stress exact tie-breaking at the radix threshold!
    for (uint32_t b = 1000u; b < 1100u; ++b) {
        std::memcpy(h_pk.data() + static_cast<size_t>(b) * kIdxD, h_pk.data(), kIdxD * sizeof(float));
    }
    std::vector<float> h_qln(kIdxD, 1.0f);
    std::vector<float> h_iqk(static_cast<size_t>(kW) * kIdxProj);
    for (auto& x : h_iqk) x = dist(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pk, h_pk.data(), h_pk.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qln, h_qln.data(), h_qln.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), h_iqk.size() * 4u, err), err.c_str());

    const int32_t base_pos = static_cast<int32_t>(kSeq - kW);
    // Warmup + timed 128K 8-token sparse select
    EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                           d_iqk, kIdxProj, d_qln, d_pk, d_sc_win, kStride, d_cells_win,
                           base_pos, kW, kBudget, kIdxH, kIdxD, kNRot, 1e-6f, 1e7, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 10; ++it) {
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_iqk, kIdxProj, d_qln, d_pk, d_sc_win, kStride, d_cells_win,
                               base_pos, kW, kBudget, kIdxH, kIdxD, kNRot, 1e-6f, 1e7, nullptr, err),
                           err.c_str());
    }
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    const double ms_per_layer = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;

    // Bit-exact check on last verify row (pos = 131074, 32768 blocks + 3 tail) vs reference qsa_indexer_select!
    const int32_t last_pos = base_pos + static_cast<int32_t>(kW - 1u);
    EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select(
                           d_iqk + static_cast<size_t>(kW - 1u) * kIdxProj, d_qln, d_pk, d_sc_ref, d_cells_ref,
                           last_pos, kBudget, kIdxH, kIdxD, kNRot, 1e-6f, 1e7, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<int32_t> h_cw(kBudget), h_cr(kBudget);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_cw.data(), d_cells_win + static_cast<size_t>(kW - 1u) * kBudget, kBudget * 4u, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_cr.data(), d_cells_ref, kBudget * 4u, err), err.c_str());
    const uint32_t n_expected = (((kBudget - (kSeq & 3u)) & ~3u) + (kSeq & 3u));
    for (uint32_t i = 0; i < n_expected; ++i) {
        EXTENSA_ASSERT_MSG(h_cw[i] == h_cr[i], "128K indexer_select_window cell mismatch vs reference");
    }
    std::printf("[PASS] phase10_indexer_128k (32768 blks, W=8, %u/%u exact cells, %.3f ms/layer -> %.2f ms/10L)\n",
                n_expected, n_expected, ms_per_layer, ms_per_layer * 10.0);

    // 2. Verify batched PLE gate_broadcast + dilated_conv_residual_window vs per-token reference (exact parity!)
    constexpr uint32_t kPleB = 24u, kPleH = 2048u, kPleHc = 4u, kPleDim = kPleH * kPleHc;
    auto* d_k = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_q = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_v = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleH * 4u, 256));
    auto* d_cw = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleDim) * 4u * 4u, 256));
    auto* d_g_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_g_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_R_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_R_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleB) * kPleDim * 4u, 256));
    auto* d_h_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleDim) * 9u * 4u, 256));
    auto* d_h_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kPleDim) * 9u * 4u, 256));

    std::vector<float> h_k(kPleB * kPleDim), h_q(kPleB * kPleDim), h_v(kPleB * kPleH), h_convw(kPleDim * 4u);
    std::vector<float> h_R(kPleB * kPleDim), h_hist(kPleDim * 9u);
    for (auto& x : h_k) x = dist(rng);
    for (auto& x : h_q) x = dist(rng);
    for (auto& x : h_v) x = dist(rng);
    for (auto& x : h_convw) x = dist(rng);
    for (auto& x : h_R) x = dist(rng);
    for (auto& x : h_hist) x = dist(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_k, h_k.data(), h_k.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_v, h_v.data(), h_v.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, h_convw.data(), h_convw.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R.data(), h_R.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_win, h_R.data(), h_R.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_ref, h_hist.data(), h_hist.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_win, h_hist.data(), h_hist.size() * 4u, err), err.c_str());

    for (uint32_t t = 0u; t < kPleB; ++t) {
        EXTENSA_ASSERT_MSG(kernels::ple_gate_broadcast(d_k + t * kPleDim, d_q + t * kPleDim, d_v + t * kPleH,
                                                       d_g_ref + t * kPleDim, kPleH, kPleHc, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual(d_h_ref, d_g_ref + t * kPleDim, d_cw,
                                                              d_g_ref + t * kPleDim, d_R_ref + t * kPleDim,
                                                              kPleDim, nullptr, err),
                           err.c_str());
    }
    EXTENSA_ASSERT_MSG(kernels::ple_gate_broadcast(d_k, d_q, d_v, d_g_win, kPleH, kPleHc, nullptr, err, kPleB), err.c_str());
    EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(d_h_win, d_g_win, d_cw, d_g_win, d_R_win, kPleDim, kPleB, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> o_ref(kPleB * kPleDim), o_win(kPleB * kPleDim), hr_out(kPleDim * 9u), hw_out(kPleDim * 9u);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_R_ref, o_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_win.data(), d_R_win, o_win.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hr_out.data(), d_h_ref, hr_out.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(hw_out.data(), d_h_win, hw_out.size() * 4u, err), err.c_str());
    float ple_diff = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) ple_diff = std::max(ple_diff, std::fabs(o_ref[i] - o_win[i]));
    for (size_t i = 0; i < hr_out.size(); ++i) ple_diff = std::max(ple_diff, std::fabs(hr_out[i] - hw_out[i]));
    std::printf("[PASS] phase10_ple_batched_window (B=%u, 9-slot halo, max_diff=%.2e)\n", kPleB, ple_diff);
    EXTENSA_ASSERT(ple_diff == 0.0f);
}

void test_phase11_gpu_rep_penalty_philox_and_verify_ple() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 1. Stateless Philox4x32-10 determinism, range [0, 1), and seed/pos/purpose sensitivity
    double mean = 0.0;
    for (uint32_t pos = 0u; pos < 10000u; ++pos) {
        const float u = extensa::ops::philox_u01(1337ull, pos, extensa::ops::kPhiloxAccept);
        EXTENSA_ASSERT(u >= 0.0f && u < 1.0f);
        EXTENSA_ASSERT(u == extensa::ops::philox_u01(1337ull, pos, extensa::ops::kPhiloxAccept));
        mean += static_cast<double>(u);
    }
    mean /= 10000.0;
    EXTENSA_ASSERT(mean > 0.48 && mean < 0.52);
    EXTENSA_ASSERT(extensa::ops::philox_u01(42ull, 7u, extensa::ops::kPhiloxAccept) !=
                   extensa::ops::philox_u01(43ull, 7u, extensa::ops::kPhiloxAccept));
    EXTENSA_ASSERT(extensa::ops::philox_u01(42ull, 7u, extensa::ops::kPhiloxAccept) !=
                   extensa::ops::philox_u01(42ull, 7u, extensa::ops::kPhiloxCorrect));
    std::printf("[PASS] phase11_philox4x32_10 (10k draws, mean=%.4f, deterministic)\n", mean);

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    std::mt19937 rng(202611);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    // 2. On-GPU repetition penalty across V=8 verify rows (duplicates in recent + repeated unseen draft tokens!)
    constexpr uint32_t kV = 8u, kVocab = 1024u;
    constexpr float kRp = 1.15f;
    std::vector<float> h_logits(kV * kVocab);
    for (auto& x : h_logits) x = dist(rng);
    std::vector<int32_t> recent = {5, 17, 5, 5, 42, 900, 17, 1023, 0, 42};
    std::vector<int32_t> drafts = {5, 77, 77, 17, 300, 77, 5};  // 77 & 300 not in recent!

    // Reference sequential host penalty
    std::vector<float> ref_logits = h_logits;
    std::vector<int32_t> cur_rec = recent;
    for (uint32_t r = 0u; r < kV; ++r) {
        float* lr = ref_logits.data() + static_cast<size_t>(r) * kVocab;
        for (int32_t t : cur_rec) {
            lr[t] = (lr[t] > 0.0f) ? (lr[t] / kRp) : (lr[t] * kRp);
        }
        if (r < drafts.size()) cur_rec.push_back(drafts[r]);
    }

    // Pack unique (pen_ids, pen_counts) + unseen drafts
    std::vector<int32_t> srec = recent;
    std::sort(srec.begin(), srec.end());
    std::vector<int32_t> pen_ids;
    std::vector<uint32_t> pen_counts;
    for (size_t i = 0; i < srec.size();) {
        int32_t tok = srec[i];
        uint32_t cnt = 1u;
        while (i + cnt < srec.size() && srec[i + cnt] == tok) ++cnt;
        pen_ids.push_back(tok);
        pen_counts.push_back(cnt);
        i += cnt;
    }
    const size_t base_u = pen_ids.size();
    for (int32_t d : drafts) {
        if (std::binary_search(pen_ids.begin(), pen_ids.begin() + static_cast<std::ptrdiff_t>(base_u), d)) continue;
        if (std::find(pen_ids.begin() + static_cast<std::ptrdiff_t>(base_u), pen_ids.end(), d) == pen_ids.end()) {
            pen_ids.push_back(d);
            pen_counts.push_back(0u);
        }
    }

    auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * 4u, 256));
    auto* d_pids = static_cast<int32_t*>(arena.alloc(pen_ids.size() * 4u, 256));
    auto* d_pcnt = static_cast<uint32_t*>(arena.alloc(pen_counts.size() * 4u, 256));
    auto* d_drafts = static_cast<int32_t*>(arena.alloc(drafts.size() * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pids, pen_ids.data(), pen_ids.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pcnt, pen_counts.data(), pen_counts.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_drafts, drafts.data(), drafts.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(kernels::apply_repetition_penalty_batch(
                           d_logits, kV, kVocab, d_pids, d_pcnt, static_cast<uint32_t>(pen_ids.size()),
                           d_drafts, static_cast<uint32_t>(drafts.size()), kRp, nullptr, err),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> got_logits(h_logits.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_logits.data(), d_logits, got_logits.size() * 4u, err), err.c_str());
    float rp_diff = 0.0f;
    for (size_t i = 0; i < got_logits.size(); ++i) rp_diff = std::max(rp_diff, std::fabs(got_logits[i] - ref_logits[i]));
    std::printf("[PASS] phase11_gpu_rep_penalty_batch (V=%u, max_diff=%.2e)\n", kV, rp_diff);
    EXTENSA_ASSERT(rp_diff == 0.0f);

    // 3. Batched replicate_embed_bf16_to_hc(batch=8)
    constexpr uint32_t kH = 2048u, kHc = 4u, kDim = kH * kHc;
    std::vector<uint16_t> h_emb(kV * kH);
    for (auto& b : h_emb) b = f32_to_bf16(dist(rng));
    auto* d_emb = static_cast<uint16_t*>(arena.alloc(h_emb.size() * 2u, 256));
    auto* d_R_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kV) * kDim * 4u, 256));
    auto* d_R_bat = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kV) * kDim * 4u, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_emb, h_emb.data(), h_emb.size() * 2u, err), err.c_str());
    for (uint32_t t = 0u; t < kV; ++t) {
        EXTENSA_ASSERT_MSG(kernels::replicate_embed_bf16_to_hc(d_emb + t * kH, d_R_ref + t * kDim, kH, kHc, nullptr, err),
                           err.c_str());
    }
    EXTENSA_ASSERT_MSG(kernels::replicate_embed_bf16_to_hc(d_emb, d_R_bat, kH, kHc, nullptr, err, kV), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::vector<float> r_ref(kV * kDim), r_bat(kV * kDim);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_bat.data(), d_R_bat, r_bat.size() * 4u, err), err.c_str());
    float emb_diff = 0.0f;
    for (size_t i = 0; i < r_ref.size(); ++i) emb_diff = std::max(emb_diff, std::fabs(r_ref[i] - r_bat[i]));
    std::printf("[PASS] phase11_replicate_embed_batch (V=%u, max_diff=%.2e)\n", kV, emb_diff);
    EXTENSA_ASSERT(emb_diff == 0.0f);

    // 4. Batched verify PLE dilated conv with inline small snapshots (t=0..V-2)
    constexpr uint64_t kPleHistBytes = static_cast<uint64_t>(kDim) * 9u * sizeof(float);
    constexpr uint64_t kSnapOff = 512ull;
    constexpr uint64_t kSnapStride = ((kSnapOff + kPleHistBytes) + 255ull) & ~255ull;
    auto* d_norm = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kV) * kDim * 4u, 256));
    auto* d_gated = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kV) * kDim * 4u, 256));
    auto* d_cw = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kDim) * 4u * 4u, 256));
    auto* d_h_ref = static_cast<float*>(arena.alloc(kPleHistBytes, 256));
    auto* d_h_win = static_cast<float*>(arena.alloc(kPleHistBytes, 256));
    auto* d_snaps = static_cast<uint8_t*>(arena.alloc(kSnapStride * (kV - 1u), 256));
    std::vector<float> h_norm(kV * kDim), h_gated(kV * kDim), h_cw(kDim * 4u), h_hist(kDim * 9u);
    for (auto& x : h_norm) x = dist(rng);
    for (auto& x : h_gated) x = dist(rng);
    for (auto& x : h_cw) x = dist(rng);
    for (auto& x : h_hist) x = dist(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_norm, h_norm.data(), h_norm.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gated, h_gated.data(), h_gated.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_ref, h_hist.data(), kPleHistBytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_h_win, h_hist.data(), kPleHistBytes, err), err.c_str());

    std::vector<std::vector<float>> ref_snaps(kV - 1u, std::vector<float>(kDim * 9u));
    for (uint32_t t = 0u; t < kV; ++t) {
        EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual(d_h_ref, d_norm + t * kDim, d_cw,
                                                              d_gated + t * kDim, d_R_ref + t * kDim,
                                                              kDim, nullptr, err),
                           err.c_str());
        if (t + 1u < kV) {
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_snaps[t].data(), d_h_ref, kPleHistBytes, err), err.c_str());
        }
    }
    EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(d_h_win, d_norm, d_cw, d_gated, d_R_bat,
                                                                 kDim, kV, nullptr, err,
                                                                 d_snaps, kSnapStride, kSnapOff),
                       err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    float snap_diff = 0.0f;
    std::vector<float> got_snap(kDim * 9u);
    for (uint32_t t = 0u; t + 1u < kV; ++t) {
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_snap.data(), d_snaps + t * kSnapStride + kSnapOff, kPleHistBytes, err), err.c_str());
        for (size_t i = 0; i < got_snap.size(); ++i) {
            snap_diff = std::max(snap_diff, std::fabs(got_snap[i] - ref_snaps[t][i]));
        }
    }
    std::printf("[PASS] phase11_ple_verify_inline_snapshots (V=%u, %u snaps, max_diff=%.2e)\n", kV, kV - 1u, snap_diff);
    EXTENSA_ASSERT(snap_diff == 0.0f);
}
#endif  // EXTENSA_MODEL_QWEN4_MOE

void test_stop_sequence_filter_and_host_mem() {
    using extensa::server::StopSequenceFilter;
    std::string out;

    // 1. Empty stop list: zero-holdback passthrough
    {
        StopSequenceFilter f({});
        EXTENSA_ASSERT(!f.push("hello world", out));
        EXTENSA_ASSERT(out == "hello world");
        f.flush(out);
        EXTENSA_ASSERT(out.empty());
    }

    // 2. Multi-token split stop sequence: never leaks prefix over SSE
    {
        StopSequenceFilter f({"\nUser:"});
        std::string streamed;
        EXTENSA_ASSERT(!f.push("Hello", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "Hello");
        EXTENSA_ASSERT(!f.push("\nUs", out));
        EXTENSA_ASSERT(out.empty());  // held back!
        EXTENSA_ASSERT(f.push("er: ignored", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "Hello");
    }

    // 3. False prefix recovery + inline stop preserves prefix before match
    {
        StopSequenceFilter f({"END", "STOP"});
        std::string streamed;
        EXTENSA_ASSERT(!f.push("EN", out));
        EXTENSA_ASSERT(out.empty());
        EXTENSA_ASSERT(!f.push("GINE ", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "ENGINE ");
        EXTENSA_ASSERT(f.push("done.STOP trailing", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "ENGINE done.");
    }

    // 4. Flush emits held non-matching tail at EOF
    {
        StopSequenceFilter f({"<|end|>"});
        std::string streamed;
        EXTENSA_ASSERT(!f.push("value <|", out));
        streamed += out;
        EXTENSA_ASSERT(streamed == "value ");
        f.flush(out);
        streamed += out;
        EXTENSA_ASSERT(streamed == "value <|");
    }

    const auto hmem = extensa::query_host_mem_info();
    EXTENSA_ASSERT(hmem.total_bytes > 0);
    EXTENSA_ASSERT(hmem.available_bytes > 0);
    std::printf("[PASS] stop_sequence_filter_and_host_mem (MemTotal=%.1f GiB, MemAvail=%.1f GiB)\n",
                static_cast<double>(hmem.total_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(hmem.available_bytes) / (1024.0 * 1024.0 * 1024.0));
}

void test_stage1_fixes() {
    using namespace extensa;
    std::string err;

    // 1. F1 tiny-row overflow guard: BF16 1e-38 row + zeros must never produce NaN/Inf in FP8, NVFP4 4/6, or Q6_32!
    constexpr uint32_t R = 4u, C = 1024u;
    std::vector<uint16_t> h_bf16(R * C, 0u);
    const uint16_t tiny_bf16 = f32_to_bf16(1.5e-38f);
    const uint16_t norm_bf16 = f32_to_bf16(0.5f);
    h_bf16[0 * C + 0] = tiny_bf16;      // tiny positive normal + 1023 zeros
    h_bf16[1 * C + 17] = 0x0001u;       // smallest positive BF16 subnormal (~9.18e-41) + zeros
    // row 2: all zeros
    h_bf16[3 * C + 3] = norm_bf16;      // normal row

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * sizeof(uint16_t), 256));
    auto* d_fp8 = static_cast<uint8_t*>(arena.alloc(R * C, 256));
    auto* d_fp8_sc = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
    auto* d_fp4_data = static_cast<uint8_t*>(arena.alloc(R * (C >> 1), 256));
    auto* d_fp4_gs = static_cast<uint8_t*>(arena.alloc(R * (C >> 4), 256));
    auto* d_fp4_rs = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
    auto* d_q6_blks = static_cast<uint8_t*>(arena.alloc(R * (C >> 10) * 800ull, 256));
    auto* d_q6_rs = static_cast<float*>(arena.alloc(R * sizeof(float), 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_bf16, d_fp8, d_fp8_sc, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_bf16, d_fp4_data, d_fp4_gs, d_fp4_rs, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_bf16, d_q6_blks, d_q6_rs, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<uint8_t> h_fp8(R * C);
    std::vector<float> h_fp8_sc(R), h_fp4_rs(R), h_q6_rs(R);
    std::vector<uint8_t> h_fp4_gs(R * (C >> 4));
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8.data(), d_fp8, h_fp8.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8_sc.data(), d_fp8_sc, R * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp4_rs.data(), d_fp4_rs, R * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp4_gs.data(), d_fp4_gs, h_fp4_gs.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_q6_rs.data(), d_q6_rs, R * sizeof(float), err), err.c_str());

    for (uint32_t r = 0; r < R; ++r) {
        EXTENSA_ASSERT(std::isfinite(h_fp8_sc[r]) && h_fp8_sc[r] > 0.0f);
        EXTENSA_ASSERT(std::isfinite(h_fp4_rs[r]) && h_fp4_rs[r] > 0.0f);
        EXTENSA_ASSERT(std::isfinite(h_q6_rs[r]) && h_q6_rs[r] > 0.0f);
    }
    // FP8 E4M3 NaN is 0x7F or 0xFF — ensure zero NaNs produced on tiny/subnormal rows!
    for (uint8_t b : h_fp8) {
        EXTENSA_ASSERT((b & 0x7Fu) != 0x7Fu);
    }
    for (uint8_t b : h_fp4_gs) {
        EXTENSA_ASSERT((b & 0x7Fu) != 0x7Fu);
    }
    std::printf("[PASS] stage1_f1_tiny_row_quant_guards (FP8, NVFP4-4/6, Q6_32 zero NaN/Inf on 1e-38/subnormal)\n");
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_stage2_stochastic_gpu_and_block_verify() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());

    // 1. Philox4x32-10 Host vs Device bit-exact parity across 10,000 tuples
    {
        constexpr uint32_t kN = 10000u;
        const uint64_t seed = 0x123456789ABCDEF0ull;
        std::vector<uint32_t> h_pos(kN), h_purp(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            h_pos[i] = i * 7u + 3u;
            h_purp[i] = i % 8u;
        }
        auto* d_pos = static_cast<uint32_t*>(arena.alloc(kN * sizeof(uint32_t), 256));
        auto* d_purp = static_cast<uint32_t*>(arena.alloc(kN * sizeof(uint32_t), 256));
        auto* d_u01 = static_cast<float*>(arena.alloc(kN * sizeof(float), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pos, h_pos.data(), kN * sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_purp, h_purp.data(), kN * sizeof(uint32_t), err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::test_philox_u01_gpu(seed, d_pos, d_purp, kN, d_u01, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_u01(kN);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_u01.data(), d_u01, kN * sizeof(float), err), err.c_str());
        for (uint32_t i = 0; i < kN; ++i) {
            const float ref = ops::philox_u01(seed, h_pos[i], h_purp[i]);
            EXTENSA_ASSERT(h_u01[i] == ref);
        }
        std::printf("[PASS] stage2_philox_host_device_parity (%u tuples, 0 ULP diff)\n", kN);
    }

    // 2. Duplicate supplement ID guard + out_lse parity in topk_logprobs
    {
        constexpr uint32_t kRows = 2u, kVocab = 256u, kTotalVocab = 512u, kSupp = 8u, kTopK = 16u;
        std::vector<float> h_lo(kRows * kVocab, -2.0f);
        h_lo[0 * kVocab + 10] = 5.0f;
        h_lo[0 * kVocab + 20] = 4.0f;
        h_lo[1 * kVocab + 5] = 6.0f;
        std::vector<int32_t> h_sp_ids = {10, 20, 300, 301, 5, 400, 512, -1};  // 10,20,5 overlap vocab; 512,-1 OOB!
        std::vector<float> h_sp_logits(kRows * kSupp, -1.0f);
        h_sp_logits[0 * kSupp + 0] = 5.0f;   // duplicate of id=10!
        h_sp_logits[0 * kSupp + 2] = 4.5f;   // valid supplement id=300
        h_sp_logits[1 * kSupp + 4] = 6.0f;   // duplicate of id=5!
        h_sp_logits[1 * kSupp + 5] = 5.5f;   // valid supplement id=400

        auto* d_lo = static_cast<float*>(arena.alloc(h_lo.size() * 4u, 256));
        auto* d_sp = static_cast<float*>(arena.alloc(h_sp_logits.size() * 4u, 256));
        auto* d_sp_ids = static_cast<int32_t*>(arena.alloc(h_sp_ids.size() * 4u, 256));
        auto* d_sp_cnt = static_cast<uint32_t*>(arena.alloc(256u, 256));
        auto* d_scr = static_cast<float*>(arena.alloc(
            dflash2_kernels::topk_logprobs_scratch_floats(kRows, kTotalVocab, kTopK) * 4u, 256));
        auto* d_ids = static_cast<int32_t*>(arena.alloc(kRows * kTopK * 4u, 256));
        auto* d_lp = static_cast<float*>(arena.alloc(kRows * kTopK * 4u, 256));
        auto* d_lse = static_cast<float*>(arena.alloc(kRows * 4u, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_lo, h_lo.data(), h_lo.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sp, h_sp_logits.data(), h_sp_logits.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sp_ids, h_sp_ids.data(), h_sp_ids.size() * 4u, err), err.c_str());
        const uint32_t sp_n = kSupp;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sp_cnt, &sp_n, 4u, err), err.c_str());

        EXTENSA_ASSERT_MSG(dflash2_kernels::topk_logprobs(
                               d_lo, kRows, kVocab, kTopK, d_scr, d_ids, d_lp, nullptr, err,
                               d_sp, 0u, kSupp, d_sp_ids, d_sp_cnt, kTotalVocab, d_lse),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<int32_t> got_ids(kRows * kTopK);
        std::vector<float> got_lse(kRows);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ids.data(), d_ids, got_ids.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_lse.data(), d_lse, kRows * 4u, err), err.c_str());

        // Row 0 top-3 must be 10 (5.0), 300 (4.5), 20 (4.0) with ZERO duplicates!
        EXTENSA_ASSERT(got_ids[0] == 10 && got_ids[1] == 300 && got_ids[2] == 20);
        for (uint32_t a = 0; a < kTopK; ++a) {
            for (uint32_t b = a + 1u; b < kTopK; ++b) {
                EXTENSA_ASSERT(got_ids[a] != got_ids[b]);
            }
        }
        EXTENSA_ASSERT(std::isfinite(got_lse[0]) && got_lse[0] > 5.0f);
        std::printf("[PASS] stage2_topk_logprobs_dup_supp_guard (0 dups, lse=%.4f)\n", got_lse[0]);
    }

    // 3. GPU stochastic verification exactness: Block Verify vs Token Verify TVD, duplicate-ID q, zero residual, EOS!
    {
        // Construct a 2-step (V=3) Markov distribution over 4 tokens {10, 11, 12, 13}:
        // Target p1 = [0.45, 0.30, 0.15, 0.10], draft q1 = [0.60, 0.20, 0.15, 0.05]
        // Target p2(x1) varies by x1; draft q2(x1) differs so p1/q1 < 1 < p2/q2 occurs frequently!
        const int32_t toks[4] = {10, 11, 12, 13};
        const double p1[4] = {0.45, 0.30, 0.15, 0.10};
        const double q1[4] = {0.60, 0.20, 0.15, 0.05};
        const double p2[4][4] = {
            {0.50, 0.25, 0.15, 0.10},
            {0.20, 0.40, 0.25, 0.15},
            {0.10, 0.20, 0.50, 0.20},
            {0.25, 0.25, 0.25, 0.25},
        };
        const double q2[4][4] = {
            {0.35, 0.35, 0.20, 0.10},
            {0.30, 0.30, 0.20, 0.20},
            {0.20, 0.25, 0.35, 0.20},
            {0.40, 0.20, 0.20, 0.20},
        };

        auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(16u * 4u * sizeof(int32_t), 256));
        auto* d_tk_vals = static_cast<float*>(arena.alloc(16u * 4u * sizeof(float), 256));
        auto* d_dids = static_cast<int32_t*>(arena.alloc(16u * sizeof(int32_t), 256));
        auto* d_ddists = static_cast<DraftPosDist*>(arena.alloc(4u * sizeof(DraftPosDist), 256));
        auto* d_res = static_cast<kernels::VerifyAcceptResult*>(arena.alloc(sizeof(kernels::VerifyAcceptResult), 256));

        auto run_mc = [&](bool use_block, double& out_tvd, double& out_al) {
            constexpr uint32_t kTrials = 4000u;
            uint32_t cnt[4][4]{};
            uint64_t total_matched = 0;
            std::mt19937 rng(2026u);
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            auto draw_cat = [&](const double* ps) -> int {
                double u = uni(rng);
                for (int i = 0; i < 4; ++i) {
                    u -= ps[i];
                    if (u <= 0.0) return i;
                }
                return 3;
            };
            for (uint32_t t = 0; t < kTrials; ++t) {
                const int d0 = draw_cat(q1);
                const int d1 = draw_cat(q2[d0]);
                // Pack sorted target logits (T=1.0, top_p=1.0 -> exact probs p1, p2[d0], p2[d1])
                int32_t h_tk_ids[12];
                float h_tk_vals[12];
                auto pack_row = [&](int r, const double* ps) {
                    std::pair<float, int32_t> arr[4];
                    for (int i = 0; i < 4; ++i) arr[i] = {static_cast<float>(std::log(ps[i])), toks[i]};
                    std::sort(arr, arr + 4, [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (int i = 0; i < 4; ++i) {
                        h_tk_ids[r * 4 + i] = arr[i].second;
                        h_tk_vals[r * 4 + i] = arr[i].first;
                    }
                };
                pack_row(0, p1);
                pack_row(1, p2[d0]);
                pack_row(2, p2[d1]);

                DraftPosDist h_dd[2]{};
                // Deliberately split q1[0]=0.60 into TWO duplicate entries (0.35 + 0.25) to verify duplicate-ID sum!
                h_dd[0].count = 5u;
                h_dd[0].ids[0] = toks[0]; h_dd[0].probs[0] = 0.35f;
                h_dd[0].ids[1] = toks[0]; h_dd[0].probs[1] = 0.25f;
                h_dd[0].ids[2] = toks[1]; h_dd[0].probs[2] = static_cast<float>(q1[1]);
                h_dd[0].ids[3] = toks[2]; h_dd[0].probs[3] = static_cast<float>(q1[2]);
                h_dd[0].ids[4] = toks[3]; h_dd[0].probs[4] = static_cast<float>(q1[3]);
                h_dd[1].count = 4u;
                for (int i = 0; i < 4; ++i) {
                    h_dd[1].ids[i] = toks[i];
                    h_dd[1].probs[i] = static_cast<float>(q2[d0][i]);
                }
                int32_t h_dids[2] = {toks[d0], toks[d1]};
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_ids, h_tk_ids, sizeof(h_tk_ids), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_vals, h_tk_vals, sizeof(h_tk_vals), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dids, h_dids, sizeof(h_dids), err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ddists, h_dd, sizeof(h_dd), err), err.c_str());

                EXTENSA_ASSERT_MSG(kernels::verify_accept_stochastic_batch(
                                       d_tk_ids, d_tk_vals, 3u, 4u, d_dids, d_ddists, true, use_block,
                                       1.0f, 1.0f, 1000ull + t, 10, 999, 998, d_res, nullptr, err),
                                   err.c_str());
                kernels::VerifyAcceptResult res{};
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(&res, d_res, sizeof(res), err), err.c_str());
                total_matched += res.matched_drafts;

                int x0 = -1, x1 = -1;
                if (res.matched_drafts == 2u) {
                    x0 = d0; x1 = d1;
                } else if (res.matched_drafts == 1u) {
                    x0 = d0; x1 = res.bonus_tok - 10;
                } else {
                    x0 = res.bonus_tok - 10;
                    x1 = draw_cat(p2[x0]);  // exact autoregressive continuation
                }
                EXTENSA_ASSERT(x0 >= 0 && x0 < 4 && x1 >= 0 && x1 < 4);
                cnt[x0][x1] += 1u;
            }
            double tvd = 0.0;
            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    tvd += std::fabs(static_cast<double>(cnt[a][b]) / kTrials - p1[a] * p2[a][b]);
                }
            }
            out_tvd = 0.5 * tvd;
            out_al = 1.0 + static_cast<double>(total_matched) / kTrials;
        };

        double tvd_tok = 0.0, al_tok = 0.0, tvd_blk = 0.0, al_blk = 0.0;
        run_mc(false, tvd_tok, al_tok);
        run_mc(true, tvd_blk, al_blk);
        EXTENSA_ASSERT(tvd_tok < 0.035);
        EXTENSA_ASSERT(tvd_blk < 0.035);
        EXTENSA_ASSERT(al_blk > al_tok);  // Block Verify strictly beats Token Verify!

        // Test EOS truncation & zero-residual p==q edge case
        {
            int32_t h_tk_ids[8] = {999, 10, 11, 12, 10, 11, 12, 13};
            float h_tk_vals[8] = {10.0f, -10.0f, -10.0f, -10.0f, 10.0f, -10.0f, -10.0f, -10.0f};
            int32_t h_dids[2] = {999, 10};
            DraftPosDist h_dd[2]{};
            h_dd[0].count = 1u; h_dd[0].ids[0] = 999; h_dd[0].probs[0] = 1.0f;
            h_dd[1].count = 1u; h_dd[1].ids[0] = 10;  h_dd[1].probs[0] = 1.0f;
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_ids, h_tk_ids, sizeof(h_tk_ids), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_tk_vals, h_tk_vals, sizeof(h_tk_vals), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dids, h_dids, sizeof(h_dids), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ddists, h_dd, sizeof(h_dd), err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::verify_accept_stochastic_batch(
                                   d_tk_ids, d_tk_vals, 2u, 4u, d_dids, d_ddists, true, true,
                                   1.0f, 1.0f, 42ull, 5, 999, 998, d_res, nullptr, err),
                               err.c_str());
            kernels::VerifyAcceptResult res{};
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&res, d_res, sizeof(res), err), err.c_str());
            EXTENSA_ASSERT(res.stopped_on_eos == 1u && res.accepted == 1u && res.bonus_tok == -1);
        }

        std::printf("[PASS] stage2_block_verify_exact_tvd (tok_tvd=%.4f AL=%.3f | blk_tvd=%.4f AL=%.3f | dup-q & EOS exact)\n",
                    tvd_tok, al_tok, tvd_blk, al_blk);
    }
}

void test_stage3_serial_gpu_kernels() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;
    std::mt19937 rng(30303u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. gemv_nvfp4_gate_up_swiglu_batch + gemv_bf16_pair_batch
    {
        const uint32_t B = 8u, R = 512u, C = 1024u;
        std::vector<uint16_t> h_g(R * C), h_u(R * C);
        std::vector<float> h_x(B * C);
        for (auto& v : h_g) v = f32_to_bf16(nd(rng));
        for (auto& v : h_u) v = f32_to_bf16(nd(rng));
        for (auto& v : h_x) v = nd(rng);

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
        auto* d_g_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * 2ull, 256));
        auto* d_u_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * 2ull, 256));
        auto* d_x = static_cast<float*>(arena.alloc(B * C * 4ull, 256));
        auto* d_ref_g = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        auto* d_ref_u = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        auto* d_ref_out = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        auto* d_fused_out = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        EXTENSA_ASSERT(d_g_bf16 && d_u_bf16 && d_x && d_ref_g && d_ref_u && d_ref_out && d_fused_out);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g_bf16, h_g.data(), R * C * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_u_bf16, h_u.data(), R * C * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * C * 4ull, err), err.c_str());

        ops::Nvfp4Matrix g_m{}, u_m{};
        g_m.rows = u_m.rows = R;
        g_m.cols = u_m.cols = C;
        g_m.data = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 1), 256));
        g_m.group_scales = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 4), 256));
        g_m.row_scales = static_cast<float*>(arena.alloc(R * 4ull, 256));
        u_m.data = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 1), 256));
        u_m.group_scales = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 4), 256));
        u_m.row_scales = static_cast<float*>(arena.alloc(R * 4ull, 256));
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_g_bf16, g_m.data, g_m.group_scales, g_m.row_scales, R, C, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_u_bf16, u_m.data, u_m.group_scales, u_m.row_scales, R, C, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::gemv_nvfp4_batch(g_m, d_x, d_ref_g, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_nvfp4_batch(u_m, d_x, d_ref_u, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::swiglu(d_ref_g, d_ref_u, d_ref_out, B * R, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_nvfp4_gate_up_swiglu_batch(g_m, u_m, d_x, d_fused_out, B, nullptr, err), err.c_str());

        std::vector<float> h_ref(B * R), h_got(B * R);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref.data(), d_ref_out, B * R * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_got.data(), d_fused_out, B * R * 4ull, err), err.c_str());
        float max_diff_swiglu = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_diff_swiglu = std::max(max_diff_swiglu, std::fabs(h_ref[i] - h_got[i]));
        EXTENSA_ASSERT(max_diff_swiglu < 1e-4f);

        // gemv_bf16_pair_batch (B=7, rows=32, cols=2048)
        const uint32_t Bp = 7u, Rp = 32u, Cp = 2048u;
        std::vector<uint16_t> h_wa(Rp * Cp), h_wb(Rp * Cp);
        std::vector<float> h_xp(Bp * Cp);
        for (auto& v : h_wa) v = f32_to_bf16(nd(rng));
        for (auto& v : h_wb) v = f32_to_bf16(nd(rng));
        for (auto& v : h_xp) v = nd(rng);
        auto* d_wa = static_cast<uint16_t*>(arena.alloc(Rp * Cp * 2ull, 256));
        auto* d_wb = static_cast<uint16_t*>(arena.alloc(Rp * Cp * 2ull, 256));
        auto* d_xp = static_cast<float*>(arena.alloc(Bp * Cp * 4ull, 256));
        auto* d_ya_ref = static_cast<float*>(arena.alloc(Bp * Rp * 4ull, 256));
        auto* d_yb_ref = static_cast<float*>(arena.alloc(Bp * Rp * 4ull, 256));
        auto* d_ya_got = static_cast<float*>(arena.alloc(Bp * Rp * 4ull, 256));
        auto* d_yb_got = static_cast<float*>(arena.alloc(Bp * Rp * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wa, h_wa.data(), Rp * Cp * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_wb, h_wb.data(), Rp * Cp * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_xp, h_xp.data(), Bp * Cp * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_wa, d_xp, d_ya_ref, Bp, Rp, Cp, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_wb, d_xp, d_yb_ref, Bp, Rp, Cp, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_bf16_pair_batch(d_wa, d_wb, d_xp, d_ya_got, d_yb_got, Bp, Rp, Cp, nullptr, err), err.c_str());
        std::vector<float> ya_r(Bp * Rp), yb_r(Bp * Rp), ya_g(Bp * Rp), yb_g(Bp * Rp);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ya_r.data(), d_ya_ref, Bp * Rp * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(yb_r.data(), d_yb_ref, Bp * Rp * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ya_g.data(), d_ya_got, Bp * Rp * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(yb_g.data(), d_yb_got, Bp * Rp * 4ull, err), err.c_str());
        float max_diff_pair = 0.0f;
        for (size_t i = 0; i < ya_r.size(); ++i) {
            max_diff_pair = std::max(max_diff_pair, std::fabs(ya_r[i] - ya_g[i]));
            max_diff_pair = std::max(max_diff_pair, std::fabs(yb_r[i] - yb_g[i]));
        }
        EXTENSA_ASSERT(max_diff_pair < 1e-4f);
        std::printf("[PASS] stage3_nvfp4_gate_up_swiglu_and_bf16_pair (swiglu_diff=%.2e, pair_diff=%.2e)\n",
                    max_diff_swiglu, max_diff_pair);
    }

    // 2. Persistent 104-CTA fused Q6_32 lm_head argmax & top-64 exact parity vs gemv_q6_batch + argmax/topk_batch_f32
    {
        const uint32_t B = 7u, R = 16384u, C = 2048u, K = 64u;
        std::vector<uint16_t> h_w(static_cast<size_t>(R) * C);
        std::vector<float> h_x(static_cast<size_t>(B) * C);
        for (auto& v : h_w) v = f32_to_bf16(nd(rng));
        for (auto& v : h_x) v = nd(rng);

        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(160ull << 20, err), err.c_str());
        auto* d_w_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(R) * C * 2ull, 256));
        auto* d_x = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * C * 4ull, 256));
        auto* d_logits = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * R * 4ull, 256));
        auto* d_scratch = arena.alloc(1ull << 20, 256);
        auto* d_ref_arg = static_cast<int32_t*>(arena.alloc(B * 4ull, 256));
        auto* d_got_arg = static_cast<int32_t*>(arena.alloc(B * 4ull, 256));
        auto* d_ref_ids = static_cast<int32_t*>(arena.alloc(B * K * 4ull, 256));
        auto* d_ref_vals = static_cast<float*>(arena.alloc(B * K * 4ull, 256));
        auto* d_got_ids = static_cast<int32_t*>(arena.alloc(B * K * 4ull, 256));
        auto* d_got_vals = static_cast<float*>(arena.alloc(B * K * 4ull, 256));
        EXTENSA_ASSERT(d_w_bf16 && d_x && d_logits && d_scratch);

        ops::Q6Matrix q6{};
        q6.rows = R;
        q6.cols = C;
        q6.blocks = static_cast<uint8_t*>(arena.alloc(static_cast<uint64_t>(R) * (C >> 10) * 800ull, 256));
        q6.row_scales = static_cast<float*>(arena.alloc(R * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w_bf16, h_w.data(), static_cast<uint64_t>(R) * C * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), static_cast<uint64_t>(B) * C * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_w_bf16, q6.blocks, q6.row_scales, R, C, err), err.c_str());

        EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(q6, d_x, d_logits, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::argmax_batch_f32(d_logits, B, R, d_scratch, d_ref_arg, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_argmax_batch(q6, d_x, B, d_scratch, d_got_arg, nullptr, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::topk_batch_f32(d_logits, B, R, K, d_scratch, d_ref_ids, d_ref_vals, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(q6, d_x, B, K, d_scratch, d_got_ids, d_got_vals, nullptr, err), err.c_str());

        std::vector<int32_t> ref_arg(B), got_arg(B), ref_ids(B * K), got_ids(B * K);
        std::vector<float> ref_vals(B * K), got_vals(B * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_arg.data(), d_ref_arg, B * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_arg.data(), d_got_arg, B * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_ids.data(), d_ref_ids, B * K * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ids.data(), d_got_ids, B * K * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ref_vals.data(), d_ref_vals, B * K * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_vals.data(), d_got_vals, B * K * 4ull, err), err.c_str());

        for (uint32_t b = 0; b < B; ++b) {
            EXTENSA_ASSERT(ref_arg[b] == got_arg[b]);
            EXTENSA_ASSERT(got_ids[b * K] == got_arg[b]);
        }
        float max_vdiff = 0.0f;
        for (size_t i = 0; i < ref_ids.size(); ++i) {
            EXTENSA_ASSERT(ref_ids[i] == got_ids[i]);
            max_vdiff = std::max(max_vdiff, std::fabs(ref_vals[i] - got_vals[i]));
        }
        EXTENSA_ASSERT(max_vdiff == 0.0f);
        std::printf("[PASS] stage3_q6_lmhead_fused_argmax_topk (B=%u R=%u K=%u, 100%% bit-exact IDs & val_diff=%.2e)\n",
                    B, R, K, max_vdiff);
    }

    // 3. GDN 4-CTA/head, QSA Split-KV=2 + exp2f, and DFlash2 RoPE LUT + SWA Split-KV=2 parity
    {
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

        // 3a. GDN 4-CTA/head vs 1-CTA/head
        const uint32_t B = 6u, h_k = 16u, h_v = 32u, S_d = 128u;
        const uint32_t key_dim = h_k * S_d, qkv_stride = 2u * key_dim + h_v * S_d;
        const size_t state_n = static_cast<size_t>(h_v) * S_d * S_d;
        std::vector<float> h_st(state_n), h_qkv(B * qkv_stride), h_gate(B * h_v), h_beta(B * h_v),
                           h_z(B * h_v * S_d), h_gam(S_d);
        for (auto& v : h_st) v = nd(rng) * 0.1f;
        for (auto& v : h_qkv) v = nd(rng) * 0.1f;
        for (auto& v : h_gate) v = -std::fabs(nd(rng));
        for (auto& v : h_beta) v = 0.2f + 0.1f * std::fabs(nd(rng));
        for (auto& v : h_z) v = nd(rng);
        for (auto& v : h_gam) v = 1.0f + 0.1f * nd(rng);

        auto* d_st1 = static_cast<float*>(arena.alloc(state_n * 4ull, 256));
        auto* d_st2 = static_cast<float*>(arena.alloc(state_n * 4ull, 256));
        auto* d_qkv = static_cast<float*>(arena.alloc(B * qkv_stride * 4ull, 256));
        auto* d_gate = static_cast<float*>(arena.alloc(B * h_v * 4ull, 256));
        auto* d_beta = static_cast<float*>(arena.alloc(B * h_v * 4ull, 256));
        auto* d_z = static_cast<float*>(arena.alloc(B * h_v * S_d * 4ull, 256));
        auto* d_gam = static_cast<float*>(arena.alloc(S_d * 4ull, 256));
        auto* d_out1 = static_cast<float*>(arena.alloc(B * h_v * S_d * 4ull, 256));
        auto* d_out2 = static_cast<float*>(arena.alloc(B * h_v * S_d * 4ull, 256));
        auto* d_raw = static_cast<float*>(arena.alloc(B * h_v * S_d * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st1, h_st.data(), state_n * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st2, h_st.data(), state_n * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv, h_qkv.data(), B * qkv_stride * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate, h_gate.data(), B * h_v * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta, h_beta.data(), B * h_v * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_z, h_z.data(), B * h_v * S_d * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gam, h_gam.data(), S_d * 4ull, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st1, d_qkv, d_gate, d_beta, d_out1,
                                                         B, qkv_stride, key_dim, h_k, h_v, nullptr, err,
                                                         d_z, d_gam, 1e-6f, true, nullptr), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st2, d_qkv, d_gate, d_beta, d_out2,
                                                         B, qkv_stride, key_dim, h_k, h_v, nullptr, err,
                                                         d_z, d_gam, 1e-6f, true, d_raw), err.c_str());
        std::vector<float> o1(B * h_v * S_d), o2(B * h_v * S_d), st1(state_n), st2(state_n);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(o1.data(), d_out1, o1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(o2.data(), d_out2, o2.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(st1.data(), d_st1, st1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(st2.data(), d_st2, st2.size() * 4ull, err), err.c_str());
        float gdn_odiff = 0.0f, gdn_sdiff = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) gdn_odiff = std::max(gdn_odiff, std::fabs(o1[i] - o2[i]));
        for (size_t i = 0; i < st1.size(); ++i) gdn_sdiff = std::max(gdn_sdiff, std::fabs(st1[i] - st2[i]));
        EXTENSA_ASSERT(gdn_odiff < 1e-5f && gdn_sdiff < 1e-6f);

        // 3b. QSA Split-KV=2 vs single-CTA q4 window (base_pos=320, B=6)
        const int32_t base_pos = 320;
        const uint32_t seq_cap = static_cast<uint32_t>(base_pos) + B;
        const uint32_t qsa_hq = 16u, qsa_hkv = 2u, hd = 256u;
        std::vector<float> h_q(B * qsa_hq * hd), h_qfull(B * qsa_hq * 2u * hd);
        std::vector<int8_t> h_ki(seq_cap * qsa_hkv * hd), h_vi(seq_cap * qsa_hkv * hd);
        std::vector<uint16_t> h_ks(seq_cap * qsa_hkv * 4u), h_vs(seq_cap * qsa_hkv * 4u);
        for (auto& v : h_q) v = nd(rng);
        for (auto& v : h_qfull) v = nd(rng);
        for (auto& v : h_ki) v = static_cast<int8_t>(std::clamp(static_cast<int>(nd(rng) * 80.0f), -127, 127));
        for (auto& v : h_vi) v = static_cast<int8_t>(std::clamp(static_cast<int>(nd(rng) * 80.0f), -127, 127));
        for (auto& v : h_ks) v = 0x3400u;  // 0.25 in FP16
        for (auto& v : h_vs) v = 0x3400u;

        auto* d_q = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
        auto* d_qf = static_cast<float*>(arena.alloc(h_qfull.size() * 4ull, 256));
        auto* d_ki = static_cast<int8_t*>(arena.alloc(h_ki.size(), 256));
        auto* d_vi = static_cast<int8_t*>(arena.alloc(h_vi.size(), 256));
        auto* d_ks = static_cast<uint16_t*>(arena.alloc(h_ks.size() * 2ull, 256));
        auto* d_vs = static_cast<uint16_t*>(arena.alloc(h_vs.size() * 2ull, 256));
        auto* d_qo1 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
        auto* d_qo2 = static_cast<float*>(arena.alloc(h_q.size() * 4ull, 256));
        auto* d_qsplit = static_cast<float*>(arena.alloc(1ull << 20, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qfull.data(), h_qfull.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), h_ki.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), h_vi.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ks, h_ks.data(), h_ks.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vs, h_vs.data(), h_vs.size() * 2ull, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(d_q, d_ki, d_ks, d_vi, d_vs, d_qf, d_qo1,
                                                                   base_pos, B, qsa_hq, qsa_hkv, hd, nullptr, err,
                                                                   nullptr, 0, {}, nullptr), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(d_q, d_ki, d_ks, d_vi, d_vs, d_qf, d_qo2,
                                                                   base_pos, B, qsa_hq, qsa_hkv, hd, nullptr, err,
                                                                   nullptr, 0, {}, d_qsplit), err.c_str());
        std::vector<float> qo1(h_q.size()), qo2(h_q.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(qo1.data(), d_qo1, qo1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(qo2.data(), d_qo2, qo2.size() * 4ull, err), err.c_str());
        float qsa_diff = 0.0f;
        for (size_t i = 0; i < qo1.size(); ++i) qsa_diff = std::max(qsa_diff, std::fabs(qo1[i] - qo2[i]));
        EXTENSA_ASSERT(qsa_diff < 1e-4f);

        // 3c. DFlash2 SWA Split-KV=2 vs single-CTA q4 (T=8, pos=300, sw=256, ring_cap=256)
        const uint32_t dT = 8u, dn_q = 16u, dn_kv = 4u, dhd = 128u, dring = 256u;
        std::vector<float> hd_q(dT * dn_q * dhd);
        std::vector<uint16_t> hd_rk(dring * dn_kv * dhd), hd_rv(dring * dn_kv * dhd);
        for (auto& v : hd_q) v = nd(rng);
        for (auto& v : hd_rk) v = f32_to_bf16(nd(rng));
        for (auto& v : hd_rv) v = f32_to_bf16(nd(rng));
        auto* dd_q = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_rk = static_cast<uint16_t*>(arena.alloc(hd_rk.size() * 2ull, 256));
        auto* dd_rv = static_cast<uint16_t*>(arena.alloc(hd_rv.size() * 2ull, 256));
        auto* dd_o1 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        auto* dd_o2 = static_cast<float*>(arena.alloc(hd_q.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_q, hd_q.data(), hd_q.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_rk, hd_rk.data(), hd_rk.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(dd_rv, hd_rv.data(), hd_rv.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(dd_q, dd_rk, dd_rv, dd_o1,
                                                               dT, 300, 256u, dring, false, dn_q, dn_kv, dhd,
                                                               nullptr, err, nullptr, nullptr), err.c_str());
        EXTENSA_ASSERT_MSG(dflash2_kernels::sliding_window_gqa(dd_q, dd_rk, dd_rv, dd_o2,
                                                               dT, 300, 256u, dring, false, dn_q, dn_kv, dhd,
                                                               nullptr, err, nullptr, d_qsplit), err.c_str());
        std::vector<float> do1(hd_q.size()), do2(hd_q.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(do1.data(), dd_o1, do1.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(do2.data(), dd_o2, do2.size() * 4ull, err), err.c_str());
        float swa_diff = 0.0f;
        for (size_t i = 0; i < do1.size(); ++i) swa_diff = std::max(swa_diff, std::fabs(do1[i] - do2[i]));
        EXTENSA_ASSERT(swa_diff < 1e-4f);

        std::printf("[PASS] stage3_gdn_4cta_qsa_split2_dflash_swa_split2 (gdn=%.2e/%.2e, qsa=%.2e, swa=%.2e)\n",
                    gdn_odiff, gdn_sdiff, qsa_diff, swa_diff);
    }
}

void test_stage4_r4_immutable_conv_ple_and_blas_ws() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. R4 GDN immutable conv verify + gdn_commit_conv_hist_all_layers exact parity across accepted=1..8
    {
        constexpr uint32_t kLayers = 4u, kW = 8u, kC = 1024u;
        const uint64_t stride_f = kC * 3u;
        std::vector<float> h_hist0(kLayers * stride_f);
        std::vector<float> h_in(kLayers * kW * kC);
        std::vector<float> h_w(kC * 4u);
        for (float& v : h_hist0) v = nd(rng);
        for (float& v : h_in) v = nd(rng);
        for (float& v : h_w) v = nd(rng);

        auto* d_hist_ref = static_cast<float*>(arena.alloc(h_hist0.size() * 4ull, 256));
        auto* d_hist_imm = static_cast<float*>(arena.alloc(h_hist0.size() * 4ull, 256));
        auto* d_in = static_cast<float*>(arena.alloc(h_in.size() * 4ull, 256));
        auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4ull, 256));
        auto* d_out_ref = static_cast<float*>(arena.alloc(kW * kC * 4ull, 256));
        auto* d_out_imm = static_cast<float*>(arena.alloc(kW * kC * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_in, h_in.data(), h_in.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4ull, err), err.c_str());

        for (uint32_t acc = 1u; acc <= kW; ++acc) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist0.data(), h_hist0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_imm, h_hist0.data(), h_hist0.size() * 4ull, err), err.c_str());
            for (uint32_t l = 0u; l < kLayers; ++l) {
                const float* in_l = d_in + static_cast<size_t>(l) * kW * kC;
                // Reference: mutable window of `acc` tokens
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_ref + l * stride_f, in_l, d_w, d_out_ref,
                                                                 acc, kC, nullptr, 0, 0, nullptr, err, true),
                                   err.c_str());
                // Immutable verify window of full kW=8 tokens (must leave d_hist_imm untouched!)
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_imm + l * stride_f, in_l, d_w, d_out_imm,
                                                                 kW, kC, nullptr, 0, 0, nullptr, err, false),
                                   err.c_str());
                std::vector<float> o_ref(acc * kC), o_imm(acc * kC);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_ref.data(), d_out_ref, o_ref.size() * 4ull, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(o_imm.data(), d_out_imm, o_imm.size() * 4ull, err), err.c_str());
                for (size_t i = 0; i < o_ref.size(); ++i) {
                    EXTENSA_ASSERT(o_ref[i] == o_imm[i]);
                }
            }
            // Verify d_hist_imm was untouched before commit
            std::vector<float> h_chk(h_hist0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_chk.data(), d_hist_imm, h_chk.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(h_chk == h_hist0);
            // Commit `acc` tokens across all layers in 1 launch
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_conv_hist_all_layers(
                                   d_hist_imm, stride_f, d_in, kLayers, kW, acc, kC, nullptr, err),
                               err.c_str());
            std::vector<float> hr(h_hist0.size()), hi(h_hist0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hr.data(), d_hist_ref, hr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hi.data(), d_hist_imm, hi.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(hr == hi);
        }
        std::printf("[PASS] stage4_r4_gdn_immutable_conv_commit (accepted=1..8, 0.00e+00 bit-exact)\n");
    }

    // 2. R4 PLE immutable conv verify + ple_commit_hist_window exact parity across accepted=1..8
    {
        constexpr uint32_t kW = 8u, kC = 1024u;
        std::vector<float> h_hist0(kC * 9u), h_norm(kW * kC), h_w(kC * 4u), h_gated(kW * kC), h_R(kW * kC);
        for (float& v : h_hist0) v = nd(rng);
        for (float& v : h_norm) v = nd(rng);
        for (float& v : h_w) v = nd(rng);
        for (float& v : h_gated) v = nd(rng);
        for (float& v : h_R) v = nd(rng);

        auto* d_hist_ref = static_cast<float*>(arena.alloc(h_hist0.size() * 4ull, 256));
        auto* d_hist_imm = static_cast<float*>(arena.alloc(h_hist0.size() * 4ull, 256));
        auto* d_norm = static_cast<float*>(arena.alloc(h_norm.size() * 4ull, 256));
        auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4ull, 256));
        auto* d_gated = static_cast<float*>(arena.alloc(h_gated.size() * 4ull, 256));
        auto* d_R_ref = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        auto* d_R_imm = static_cast<float*>(arena.alloc(h_R.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_norm, h_norm.data(), h_norm.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gated, h_gated.data(), h_gated.size() * 4ull, err), err.c_str());

        for (uint32_t acc = 1u; acc <= kW; ++acc) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist0.data(), h_hist0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_imm, h_hist0.data(), h_hist0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R.data(), h_R.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_imm, h_R.data(), h_R.size() * 4ull, err), err.c_str());

            EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(
                                   d_hist_ref, d_norm, d_w, d_gated, d_R_ref, kC, acc, nullptr, err,
                                   nullptr, 0, 0, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(
                                   d_hist_imm, d_norm, d_w, d_gated, d_R_imm, kC, kW, nullptr, err,
                                   nullptr, 0, 0, false),
                               err.c_str());
            std::vector<float> r_ref(acc * kC), r_imm(acc * kC), h_chk(h_hist0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(r_imm.data(), d_R_imm, r_imm.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_chk.data(), d_hist_imm, h_chk.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(r_ref == r_imm);
            EXTENSA_ASSERT(h_chk == h_hist0);

            EXTENSA_ASSERT_MSG(kernels::ple_commit_hist_window(d_hist_imm, d_norm, acc, kC, nullptr, err), err.c_str());
            std::vector<float> hr(h_hist0.size()), hi(h_hist0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hr.data(), d_hist_ref, hr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(hi.data(), d_hist_imm, hi.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(hr == hi);
        }
        std::printf("[PASS] stage4_r4_ple_immutable_conv_commit (accepted=1..8, 0.00e+00 bit-exact)\n");
    }

    // 3. R7 BlasContext external borrowed workspace bind + GEMM + detach
    {
        ops::BlasContext blas;
        EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());
        void* d_ws = arena.alloc(4ull << 20, 256);
        EXTENSA_ASSERT_MSG(blas.set_workspace(d_ws, 4ull << 20, err), err.c_str());
        constexpr uint32_t B = 16u, R = 64u, C = 128u;
        std::vector<uint16_t> h_w(R * C), h_x(B * C);
        for (auto& v : h_w) v = f32_to_bf16(nd(rng));
        for (auto& v : h_x) v = f32_to_bf16(nd(rng));
        auto* d_w = static_cast<uint16_t*>(arena.alloc(h_w.size() * 2ull, 256));
        auto* d_x = static_cast<uint16_t*>(arena.alloc(h_x.size() * 2ull, 256));
        auto* d_y = static_cast<float*>(arena.alloc(B * R * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 2ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.gemm_bf16_raw(d_w, d_x, d_y, B, R, C, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.set_workspace(nullptr, 0, err), err.c_str());
        std::printf("[PASS] stage4_r7_blas_borrowed_workspace (bind/gemm/detach clean)\n");
    }
}

void test_stage5_cpu_moe_and_device_plan() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    std::string err;

    // 1. Stage 5A: 2 MiB THP cudaHostRegister PinnedArena round-trip
    {
        PinnedArena pa;
        EXTENSA_ASSERT_MSG(pa.init(8ull << 20, true, err), err.c_str());
        EXTENSA_ASSERT(pa.is_pinned());
        EXTENSA_ASSERT(pa.host_base() != nullptr);
        EXTENSA_ASSERT((reinterpret_cast<uintptr_t>(pa.host_base()) & ((2ull << 20) - 1ull)) == 0ull || !pa.is_thp_registered());
        std::memset(pa.host_base(), 0x5A, 4096u);
        VramArena va;
        EXTENSA_ASSERT_MSG(va.init(4096u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(va.base(), pa.host_base(), 4096u, err), err.c_str());
        uint8_t chk[4096]{};
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(chk, va.base(), 4096u, err), err.c_str());
        EXTENSA_ASSERT(chk[0] == 0x5A && chk[4095] == 0x5A);
        std::printf("[PASS] stage5a_thp_pinned_arena (pinned=%d thp_reg=%d)\n",
                    pa.is_pinned() ? 1 : 0, pa.is_thp_registered() ? 1 : 0);
    }

    // 2. Stage 5A: CPU MoE fused Stage 56 determinism (0.00e+00 across 5 runs, K in {1,2,3,4,6})
    //    + Stage 5B: Device moe_plan_route_batch + indirect nvfp4_experts_batch_grouped parity (mixed, all-hit, all-miss!)
    {
        constexpr uint32_t H = 256u, I = 128u, B = 8u, E = 256u, n_slots = 6u;
        const uint64_t g_data_b = static_cast<uint64_t>(I) * (H >> 1);
        const uint64_t g_sc_b = static_cast<uint64_t>(I) * (H >> 4);
        const uint64_t d_data_b = static_cast<uint64_t>(H) * (I >> 1);
        const uint64_t d_sc_b = static_cast<uint64_t>(H) * (I >> 4);
        const uint64_t g_data_off = 0ull;
        const uint64_t g_sc_off = align_up(g_data_off + g_data_b, 256);
        const uint64_t u_data_off = align_up(g_sc_off + g_sc_b, 256);
        const uint64_t u_sc_off = align_up(u_data_off + g_data_b, 256);
        const uint64_t d_data_off = align_up(u_sc_off + g_sc_b, 256);
        const uint64_t d_sc_off = align_up(d_data_off + d_data_b, 256);
        const uint64_t meta_off = align_up(d_sc_off + d_sc_b, 256);
        const uint64_t slot_bytes = align_up(meta_off + 256u, 256);

        std::mt19937 rng(5555u);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(16, 80);  // valid non-NaN UE4M3 scales
        std::normal_distribution<float> nd(0.0f, 0.3f);

        std::vector<uint8_t> h_slots(n_slots * slot_bytes, 0);
        for (uint32_t s = 0; s < n_slots; ++s) {
            uint8_t* p = h_slots.data() + s * slot_bytes;
            for (uint64_t i = 0; i < g_data_b; ++i) {
                p[g_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
                p[u_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            }
            for (uint64_t i = 0; i < g_sc_b; ++i) {
                p[g_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
                p[u_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            }
            for (uint64_t i = 0; i < d_data_b; ++i) p[d_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            for (uint64_t i = 0; i < d_sc_b; ++i) p[d_sc_off + i] = static_cast<uint8_t>(sc_dist(rng));
            auto* m = reinterpret_cast<float*>(p + meta_off);
            for (int k = 0; k < 6; ++k) m[k] = 0.02f;
        }
        std::vector<float> h_x(B * H);
        for (float& v : h_x) v = nd(rng);

        // CPU determinism across K = 1, 2, 3, 4, 6
        const uint8_t* c_slots[5] = {
            h_slots.data() + 0 * slot_bytes,
            h_slots.data() + 1 * slot_bytes,
            h_slots.data() + 2 * slot_bytes,
            h_slots.data() + 3 * slot_bytes,
            h_slots.data() + 4 * slot_bytes,
        };
        const uint32_t c_cnt[5] = {6u, 4u, 3u, 2u, 1u};
        const uint32_t c_off[5] = {0u, 6u, 10u, 13u, 15u};
        const uint32_t c_ptok[16] = {0, 1, 2, 3, 4, 5, 1, 2, 5, 7, 0, 4, 6, 3, 7, 2};
        float c_pw[16];
        for (int i = 0; i < 16; ++i) c_pw[i] = 0.125f + 0.01f * i;

        ops::CpuNvfp4Pool pool;
        pool.init(8);
        std::vector<float> out_ref(B * H, 0.0f), out_cur(B * H, 0.0f);
        pool.run_grouped_misses(c_slots, c_off, c_cnt, 5u, c_ptok, c_pw, h_x.data(), out_ref.data(),
                                B, H, I, g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
        for (int it = 0; it < 5; ++it) {
            std::fill(out_cur.begin(), out_cur.end(), -999.0f);
            pool.run_grouped_misses(c_slots, c_off, c_cnt, 5u, c_ptok, c_pw, h_x.data(), out_cur.data(),
                                    B, H, I, g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off);
            EXTENSA_ASSERT(out_cur == out_ref);
        }
        pool.shutdown();

        // Device moe_plan_route_batch + indirect nvfp4_experts_batch_grouped vs direct host-packed path
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
        auto* d_cache = static_cast<uint8_t*>(arena.alloc(h_slots.size(), 256));
        auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4ull, 256));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(h_x.size() * 2ull, 256));
        auto* d_inter = static_cast<float*>(arena.alloc(B * 8u * I * 4ull, 256));
        auto* d_out_dir = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
        auto* d_out_ind = static_cast<float*>(arena.alloc(B * H * 4ull, 256));
        auto* d_rids = static_cast<int32_t*>(arena.alloc(B * 8u * 4ull, 256));
        auto* d_rw = static_cast<float*>(arena.alloc(B * 8u * 4ull, 256));
        auto* d_map = static_cast<int32_t*>(arena.alloc(E * 4ull, 256));
        auto* d_uslots = static_cast<const uint8_t**>(arena.alloc(256u * sizeof(uint8_t*), 256));
        auto* d_uoff = static_cast<uint32_t*>(arena.alloc(256u * 4ull, 256));
        auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(256u * 4ull, 256));
        auto* d_ptok = static_cast<uint32_t*>(arena.alloc(256u * 4ull, 256));
        auto* d_pw = static_cast<float*>(arena.alloc(256u * 4ull, 256));
        auto* d_num_u = static_cast<uint32_t*>(arena.alloc(256u, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cache, h_slots.data(), h_slots.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4ull, err), err.c_str());

        std::vector<int32_t> h_rids(B * 8u);
        std::vector<float> h_rw(B * 8u);
        for (uint32_t t = 0; t < B; ++t) {
            for (uint32_t k = 0; k < 8u; ++k) {
                h_rids[t * 8u + k] = static_cast<int32_t>((t * 3u + k * 5u) % 12u);
                h_rw[t * 8u + k] = 0.125f;
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rids, h_rids.data(), h_rids.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rw, h_rw.data(), h_rw.size() * 4ull, err), err.c_str());

        // Case A: Mixed hits (experts 0..5 resident in slots 0..5, experts 6..11 misses)
        std::vector<int32_t> h_map(E, -1);
        for (uint32_t s = 0; s < n_slots; ++s) h_map[s] = static_cast<int32_t>(s);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_map, h_map.data(), E * 4ull, err), err.c_str());

        // Build direct host-packed reference
        std::vector<const uint8_t*> hu_slots;
        std::vector<uint32_t> hu_off, hu_cnt, hp_tok;
        std::vector<float> hp_w;
        for (uint32_t e = 0; e < n_slots; ++e) {
            uint32_t off0 = static_cast<uint32_t>(hp_tok.size());
            uint32_t cnt = 0;
            for (uint32_t i = 0; i < B * 8u; ++i) {
                if (h_rids[i] == static_cast<int32_t>(e)) {
                    hp_tok.push_back(i >> 3);
                    hp_w.push_back(h_rw[i]);
                    ++cnt;
                }
            }
            if (cnt > 0) {
                hu_slots.push_back(d_cache + static_cast<uint64_t>(e) * slot_bytes);
                hu_off.push_back(off0);
                hu_cnt.push_back(cnt);
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uslots, hu_slots.data(), hu_slots.size() * sizeof(uint8_t*), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, hu_off.data(), hu_off.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, hu_cnt.data(), hu_cnt.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, hp_tok.data(), hp_tok.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, hp_w.data(), hp_w.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                               d_uslots, d_uoff, d_ucnt, static_cast<uint32_t>(hu_slots.size()),
                               d_ptok, d_pw, d_x, d_inter, d_out_dir, B, H, I,
                               g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                               nullptr, err, true, d_xf16, false),
                           err.c_str());

        // Run device moe_plan_route_batch + indirect nvfp4_experts_batch_grouped!
        EXTENSA_ASSERT_MSG(kernels::moe_plan_route_batch(
                               d_rids, d_rw, d_map, d_cache, slot_bytes, B,
                               d_uslots, d_uoff, d_ucnt, d_ptok, d_pw, d_num_u, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                               d_uslots, d_uoff, d_ucnt, B * 8u,
                               d_ptok, d_pw, d_x, d_inter, d_out_ind, B, H, I,
                               g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                               nullptr, err, true, d_xf16, true, d_num_u),
                           err.c_str());
        std::vector<float> odir(B * H), oind(B * H);
        uint32_t got_nu = 0;
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(odir.data(), d_out_dir, odir.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oind.data(), d_out_ind, oind.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&got_nu, d_num_u, 4u, err), err.c_str());
        EXTENSA_ASSERT(got_nu == hu_slots.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < odir.size(); ++i) max_diff = std::max(max_diff, std::fabs(odir[i] - oind[i]));
        EXTENSA_ASSERT(max_diff < 1e-4f);

        // Case B: All-miss (all entries -1 -> *d_num_u == 0 and exact zero output!)
        std::fill(h_map.begin(), h_map.end(), -1);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_map, h_map.data(), E * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::moe_plan_route_batch(
                               d_rids, d_rw, d_map, d_cache, slot_bytes, B,
                               d_uslots, d_uoff, d_ucnt, d_ptok, d_pw, d_num_u, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                               d_uslots, d_uoff, d_ucnt, B * 8u,
                               d_ptok, d_pw, d_x, d_inter, d_out_ind, B, H, I,
                               g_data_off, g_sc_off, u_data_off, u_sc_off, d_data_off, d_sc_off, meta_off,
                               nullptr, err, true, d_xf16, true, d_num_u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&got_nu, d_num_u, 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oind.data(), d_out_ind, oind.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT(got_nu == 0u);
        for (float v : oind) EXTENSA_ASSERT(v == 0.0f);

        std::printf("[PASS] stage5_cpu_determinism_and_device_moe_plan (cpu=0.00e+00x5, plan_diff=%.2e, all_miss=0)\n",
                    max_diff);
    }
}

void test_stage6_sam_v16_and_vram_idx_pool() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using KV = kernels::QsaKvView;
    std::string err;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());
    std::mt19937 rng(6666u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. Stage 6A: V=16 immutable GDN conv & PLE commits across accepted in {1, 5, 9, 12, 16} (0.00e+00 bit-exact!)
    {
        constexpr uint32_t kLayers = 2u, kW = 16u, kC = 512u;
        const uint64_t gdn_stride = kC * 3u;
        std::vector<float> h_gh0(kLayers * gdn_stride), h_gin(kLayers * kW * kC), h_gw(kC * 4u);
        std::vector<float> h_ph0(kC * 9u), h_pn(kW * kC), h_pw(kC * 4u), h_pg(kW * kC), h_pR(kW * kC);
        for (float& v : h_gh0) v = nd(rng);
        for (float& v : h_gin) v = nd(rng);
        for (float& v : h_gw) v = nd(rng);
        for (float& v : h_ph0) v = nd(rng);
        for (float& v : h_pn) v = nd(rng);
        for (float& v : h_pw) v = nd(rng);
        for (float& v : h_pg) v = nd(rng);
        for (float& v : h_pR) v = nd(rng);

        auto* d_gh_ref = static_cast<float*>(arena.alloc(h_gh0.size() * 4ull, 256));
        auto* d_gh_imm = static_cast<float*>(arena.alloc(h_gh0.size() * 4ull, 256));
        auto* d_gin = static_cast<float*>(arena.alloc(h_gin.size() * 4ull, 256));
        auto* d_gw = static_cast<float*>(arena.alloc(h_gw.size() * 4ull, 256));
        auto* d_gout = static_cast<float*>(arena.alloc(kW * kC * 4ull, 256));
        auto* d_ph_ref = static_cast<float*>(arena.alloc(h_ph0.size() * 4ull, 256));
        auto* d_ph_imm = static_cast<float*>(arena.alloc(h_ph0.size() * 4ull, 256));
        auto* d_pn = static_cast<float*>(arena.alloc(h_pn.size() * 4ull, 256));
        auto* d_pw = static_cast<float*>(arena.alloc(h_pw.size() * 4ull, 256));
        auto* d_pg = static_cast<float*>(arena.alloc(h_pg.size() * 4ull, 256));
        auto* d_pR = static_cast<float*>(arena.alloc(h_pR.size() * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gin, h_gin.data(), h_gin.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gw, h_gw.data(), h_gw.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pn, h_pn.data(), h_pn.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, h_pw.data(), h_pw.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pg, h_pg.data(), h_pg.size() * 4ull, err), err.c_str());

        for (uint32_t acc : {1u, 5u, 9u, 12u, 16u}) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gh_ref, h_gh0.data(), h_gh0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gh_imm, h_gh0.data(), h_gh0.size() * 4ull, err), err.c_str());
            for (uint32_t l = 0; l < kLayers; ++l) {
                const float* in_l = d_gin + static_cast<size_t>(l) * kW * kC;
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_gh_ref + l * gdn_stride, in_l, d_gw, d_gout,
                                                                 acc, kC, nullptr, 0, 0, nullptr, err, true),
                                   err.c_str());
                EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_gh_imm + l * gdn_stride, in_l, d_gw, d_gout,
                                                                 kW, kC, nullptr, 0, 0, nullptr, err, false),
                                   err.c_str());
            }
            EXTENSA_ASSERT_MSG(kernels::gdn_commit_conv_hist_all_layers(
                                   d_gh_imm, gdn_stride, d_gin, kLayers, kW, acc, kC, nullptr, err),
                               err.c_str());
            std::vector<float> gr(h_gh0.size()), gi(h_gh0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gr.data(), d_gh_ref, gr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gi.data(), d_gh_imm, gi.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(gr == gi);

            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ph_ref, h_ph0.data(), h_ph0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ph_imm, h_ph0.data(), h_ph0.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pR, h_pR.data(), h_pR.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(
                                   d_ph_ref, d_pn, d_pw, d_pg, d_pR, kC, acc, nullptr, err, nullptr, 0, 0, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::ple_dilated_conv_residual_window(
                                   d_ph_imm, d_pn, d_pw, d_pg, d_pR, kC, kW, nullptr, err, nullptr, 0, 0, false),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::ple_commit_hist_window(d_ph_imm, d_pn, acc, kC, nullptr, err), err.c_str());
            std::vector<float> pr(h_ph0.size()), pi(h_ph0.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(pr.data(), d_ph_ref, pr.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(pi.data(), d_ph_imm, pi.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT(pr == pi);
        }
        std::printf("[PASS] stage6a_v16_immutable_conv_ple_commit (V=16, acc in {1,5,9,12,16}, 0.00e+00)\n");
    }

    // 2. Stage 6B (SPEC-16 12A): Compact VRAM idx_pages parity for BOTH B=16 window and B=1 single-token select!
    {
        constexpr uint32_t kPages = 4u, kLayer = 3u, kIdxH = 4u, kIdxD = 128u, kRot = 64u;
        constexpr uint32_t kBlocks = kPages * 256u;  // 1024 blocks = 4096 tokens > budget=2048
        constexpr int32_t kBasePos = 4080;
        constexpr uint32_t kBatch = 16u;
        constexpr int32_t kBudget = 2048;

        std::vector<float> h_flat_pk(kBlocks * kIdxD);
        for (float& v : h_flat_pk) v = nd(rng);
        std::vector<float> h_qk(kBatch * 640u), h_qln(kIdxD);
        for (float& v : h_qk) v = nd(rng);
        for (float& v : h_qln) v = 1.0f + 0.1f * nd(rng);

        auto* d_flat_pk = static_cast<float*>(arena.alloc(h_flat_pk.size() * 4ull, 256));
        auto* d_qk = static_cast<float*>(arena.alloc(h_qk.size() * 4ull, 256));
        auto* d_qln = static_cast<float*>(arena.alloc(h_qln.size() * 4ull, 256));
        auto* d_scores = static_cast<float*>(arena.alloc(8ull * (kBlocks + 64u) * 4ull, 256));
        auto* d_cells_ref = static_cast<int32_t*>(arena.alloc(kBatch * kBudget * 4ull, 256));
        auto* d_cells_vram = static_cast<int32_t*>(arena.alloc(kBatch * kBudget * 4ull, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_flat_pk, h_flat_pk.data(), h_flat_pk.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qk, h_qk.data(), h_qk.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qln, h_qln.data(), h_qln.size() * 4ull, err), err.c_str());

        // Allocate 4 compact VRAM idx_pages (simulating spilled cold KV pages!)
        uint8_t* h_dummy_kv[kPages]{};
        uint8_t* h_idx_p[kPages]{};
        for (uint32_t p = 0; p < kPages; ++p) {
            h_dummy_kv[p] = reinterpret_cast<uint8_t*>(0x1000);  // never dereferenced when idx_pages[p] != nullptr!
            h_idx_p[p] = static_cast<uint8_t*>(arena.alloc(KV::kIdxPageBytes, 256));
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(h_idx_p[p] + kLayer * KV::kIdxLayerStride,
                                             h_flat_pk.data() + p * 256u * kIdxD,
                                             KV::kIdxLayerStride, err),
                               err.c_str());
        }
        auto* d_kv_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto* d_idx_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kv_ptrs, h_dummy_kv, sizeof(h_dummy_kv), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_p, sizeof(h_idx_p), err), err.c_str());
        KV kv_vram_idx{d_kv_ptrs, kLayer, d_idx_ptrs};

        const uint32_t s_stride = kBlocks + 16u;
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_qk, 640u, d_qln, d_flat_pk, d_scores, s_stride, d_cells_ref,
                               kBasePos, kBatch, kBudget, kIdxH, kIdxD, kRot, 1e-6f, 1e6, nullptr, err, {}),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                               d_qk, 640u, d_qln, nullptr, d_scores, s_stride, d_cells_vram,
                               kBasePos, kBatch, kBudget, kIdxH, kIdxD, kRot, 1e-6f, 1e6, nullptr, err, kv_vram_idx),
                           err.c_str());
        std::vector<int32_t> cref(kBatch * kBudget), cvram(kBatch * kBudget);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(cref.data(), d_cells_ref, cref.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(cvram.data(), d_cells_vram, cvram.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT(cref == cvram);

        // Also test single-token qsa_indexer_select routed through tiled+radix with kv_vram_idx!
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select(
                               d_qk, d_qln, nullptr, d_scores, d_cells_vram,
                               kBasePos, kBudget, kIdxH, kIdxD, kRot, 1e-6f, 1e6, nullptr, err, kv_vram_idx),
                           err.c_str());
        std::vector<int32_t> c1(kBudget);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(c1.data(), d_cells_vram, c1.size() * 4ull, err), err.c_str());
        for (int32_t i = 0; i < kBudget; ++i) EXTENSA_ASSERT(c1[i] == cref[i]);

        std::printf("[PASS] stage6b_vram_idx_pool_and_b16_select (B=16 & B=1, 100%% exact cell IDs)\n");
    }
}

void test_top3_vk_igpu_nvfp4_parity() {
    using namespace extensa;
    using S = models::qwen4_moe::Qwen4A3BShape;
    PinnedArena arena;
    std::string err;
    constexpr uint32_t kNumExp = 16u;
    const uint64_t bytes = align_up(static_cast<uint64_t>(kNumExp) * S::kExpertSlotBytes, 2ull << 20);
    EXTENSA_ASSERT_MSG(arena.init(bytes, /*gpu_mapped=*/true, err), err.c_str());

    std::mt19937 rng(777);
    uint8_t* base = arena.host_base();
    for (uint32_t e = 0; e < kNumExp; ++e) {
        uint8_t* ep = base + static_cast<size_t>(e) * S::kExpertSlotBytes;
        for (size_t i = 0; i < S::kMetaOff; i += 4) {
            uint32_t v = rng();
            std::memcpy(ep + i, &v, 4);
        }
        auto fix_sc = [&](uint64_t off, uint64_t sz) {
            for (uint64_t i = 0; i < sz; ++i) ep[off + i] = static_cast<uint8_t>(0x24 + (ep[off + i] & 0x17));
        };
        fix_sc(S::kGateScaleOff, S::kGateScaleBytes);
        fix_sc(S::kUpScaleOff, S::kUpScaleBytes);
        fix_sc(S::kDownScaleOff, S::kDownScaleBytes);
        float meta[6] = {1.0f, 0.02f, 1.0f, 0.02f, 1.0f, 0.02f};
        std::memcpy(ep + S::kMetaOff, meta, sizeof(meta));
    }

    ops::VkIgpuNvfp4 igpu;
    std::string info;
    if (!igpu.init(arena.host_base(), arena.capacity(), info)) {
        std::printf("[PASS] top3_vk_igpu_nvfp4_parity (skipped cleanly: %s)\n", info.c_str());
        return;
    }

    ops::CpuNvfp4Pool cpu;
    cpu.init(8);
    constexpr uint32_t kB = 8u;
    constexpr uint32_t kU = 12u;
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<float> h_x(kB * S::kHiddenSize);
    for (float& v : h_x) v = ud(rng);

    const uint8_t* ptrs[kU]{};
    uint32_t uoff[kU]{}, ucnt[kU]{}, ptok[kU * 2]{};
    float pw[kU * 2]{};
    uint32_t pcur = 0;
    for (uint32_t u = 0; u < kU; ++u) {
        ptrs[u] = base + static_cast<size_t>(u) * S::kExpertSlotBytes;
        uoff[u] = pcur;
        ucnt[u] = 2u;
        for (uint32_t k = 0; k < 2u; ++k) {
            ptok[pcur] = (u + k) % kB;
            pw[pcur] = 0.15f + 0.05f * static_cast<float>(k);
            ++pcur;
        }
    }

    std::vector<float> y_cpu(kB * S::kHiddenSize, 0.0f);
    cpu.run_grouped_misses(ptrs, uoff, ucnt, kU, ptok, pw, h_x.data(), y_cpu.data(),
                           kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff,
                           S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);

    // 1. Full iGPU parity vs CPU AVX-VNNI
    std::vector<float> y_igpu(kB * S::kHiddenSize, 0.0f);
    EXTENSA_ASSERT(igpu.submit_grouped_misses(ptrs, uoff, ucnt, kU, ptok, pw, h_x.data(), kB));
    EXTENSA_ASSERT(igpu.wait_and_accum(y_igpu.data(), kB, S::kHiddenSize, /*overwrite=*/true));

    // 2. Hybrid 50/50 split parity vs CPU AVX-VNNI
    std::vector<float> y_hyb(kB * S::kHiddenSize, 0.0f);
    constexpr uint32_t kUg = 5u;
    EXTENSA_ASSERT(igpu.submit_grouped_misses(ptrs, uoff, ucnt, kUg, ptok, pw, h_x.data(), kB));
    cpu.run_grouped_misses(ptrs + kUg, uoff + kUg, ucnt + kUg, kU - kUg, ptok, pw, h_x.data(), y_hyb.data(),
                           kB, S::kHiddenSize, S::kMoeInter,
                           S::kGateDataOff, S::kGateScaleOff,
                           S::kUpDataOff, S::kUpScaleOff,
                           S::kDownDataOff, S::kDownScaleOff, S::kMetaOff);
    EXTENSA_ASSERT(igpu.wait_and_accum(y_hyb.data(), kB, S::kHiddenSize, /*overwrite=*/false));

    auto rel_l2 = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };
    const double r_full = rel_l2(y_igpu, y_cpu);
    const double r_hyb = rel_l2(y_hyb, y_cpu);
    EXTENSA_ASSERT(r_full < 0.025 && r_hyb < 0.02);
    igpu.release();
    std::printf("[PASS] top3_vk_igpu_nvfp4_parity (%s | full_rel=%.4f, hyb_rel=%.4f)\n",
                igpu.device_name().empty() ? info.c_str() : igpu.device_name().c_str(), r_full, r_hyb);
}

void test_top3_branching_tree_verify() {
    using namespace extensa;
    namespace K = models::qwen4_moe::kernels;
    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(128ull << 20, err), err.c_str());

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. PLE dilated conv + immutable Branch B commit parity (V_A=5, V_B=3 -> total V=8, fork at t=0!)
    {
        constexpr uint32_t kC = 256u, kVA = 5u, kVB = 3u, kV = kVA + kVB;
        std::vector<float> h_hist0(kC * 9u), h_norm(kV * kC), h_w(kC * 4u), h_gated(kV * kC), h_R0(kV * kC);
        for (float& v : h_hist0) v = nd(rng);
        for (float& v : h_norm) v = nd(rng);
        for (float& v : h_w) v = nd(rng);
        for (float& v : h_gated) v = nd(rng);
        for (float& v : h_R0) v = nd(rng);

        // Build serial Branch B inputs [0, V_A, V_A+1, V_A+2]
        constexpr uint32_t kAccB = 1u + kVB;
        std::vector<float> h_norm_b(kAccB * kC), h_gated_b(kAccB * kC), h_R_b(kAccB * kC);
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            std::memcpy(h_norm_b.data() + k * kC, h_norm.data() + row * kC, kC * 4u);
            std::memcpy(h_gated_b.data() + k * kC, h_gated.data() + row * kC, kC * 4u);
            std::memcpy(h_R_b.data() + k * kC, h_R0.data() + row * kC, kC * 4u);
        }

        auto* d_h_tree = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_h_ref = static_cast<float*>(arena.alloc(h_hist0.size() * 4u, 256));
        auto* d_norm = static_cast<float*>(arena.alloc(h_norm.size() * 4u, 256));
        auto* d_norm_b = static_cast<float*>(arena.alloc(h_norm_b.size() * 4u, 256));
        auto* d_w = static_cast<float*>(arena.alloc(h_w.size() * 4u, 256));
        auto* d_g = static_cast<float*>(arena.alloc(h_gated.size() * 4u, 256));
        auto* d_g_b = static_cast<float*>(arena.alloc(h_gated_b.size() * 4u, 256));
        auto* d_R_tree = static_cast<float*>(arena.alloc(h_R0.size() * 4u, 256));
        auto* d_R_ref = static_cast<float*>(arena.alloc(h_R_b.size() * 4u, 256));
        EXTENSA_ASSERT(cuda_copy_h2d(d_h_tree, h_hist0.data(), h_hist0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_h_ref, h_hist0.data(), h_hist0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_norm, h_norm.data(), h_norm.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_norm_b, h_norm_b.data(), h_norm_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_g, h_gated.data(), h_gated.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_g_b, h_gated_b.data(), h_gated_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_R_tree, h_R0.data(), h_R0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_R_ref, h_R_b.data(), h_R_b.size() * 4u, err));

        EXTENSA_ASSERT(K::ple_dilated_conv_residual_window(d_h_tree, d_norm, d_w, d_g, d_R_tree, kC, kV, nullptr, err,
                                                           nullptr, 0, 0, /*write_hist=*/false, /*branch_split=*/kVA));
        EXTENSA_ASSERT(K::ple_commit_hist_window(d_h_tree, d_norm, kAccB, kC, nullptr, err, /*branch_b_start=*/kVA));
        EXTENSA_ASSERT(K::ple_dilated_conv_residual_window(d_h_ref, d_norm_b, d_w, d_g_b, d_R_ref, kC, kAccB, nullptr, err,
                                                           nullptr, 0, 0, /*write_hist=*/true, 0u));

        std::vector<float> r_tree(kV * kC), r_ref(kAccB * kC), h_tree(kC * 9u), h_ref(kC * 9u);
        EXTENSA_ASSERT(cuda_copy_d2h(r_tree.data(), d_R_tree, r_tree.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(r_ref.data(), d_R_ref, r_ref.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_tree.data(), d_h_tree, h_tree.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(h_ref.data(), d_h_ref, h_ref.size() * 4u, err));
        float max_d = 0.0f;
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            for (uint32_t c = 0; c < kC; ++c) max_d = std::max(max_d, std::fabs(r_tree[row * kC + c] - r_ref[k * kC + c]));
        }
        for (size_t i = 0; i < h_tree.size(); ++i) max_d = std::max(max_d, std::fabs(h_tree[i] - h_ref[i]));
        EXTENSA_ASSERT(max_d < 1e-6f);
    }

    // 2. GDN conv + 4-CTA recurrent + immutable Branch B commit parity (V_A=5, V_B=3 -> total V=8!)
    {
        constexpr uint32_t kHK = 4u, kHV = 8u, kS = 128u, kKD = kHK * kS, kVD = kHV * kS, kQKV = 2u * kKD + kVD;
        constexpr uint32_t kVA = 5u, kVB = 3u, kV = kVA + kVB, kAccB = 1u + kVB;
        std::vector<float> h_st0(kHV * kS * kS), h_ch0(kQKV * 3u), h_cw(kQKV * 4u), h_cin(kV * kQKV);
        std::vector<float> h_gate(kV * kHV), h_beta(kV * kHV);
        for (float& v : h_st0) v = nd(rng) * 0.2f;
        for (float& v : h_ch0) v = nd(rng);
        for (float& v : h_cw) v = nd(rng);
        for (float& v : h_cin) v = nd(rng);
        for (float& v : h_gate) v = -0.2f - std::fabs(nd(rng)) * 0.3f;
        for (float& v : h_beta) v = 0.1f + 0.3f * std::fabs(nd(rng));

        std::vector<float> h_cin_b(kAccB * kQKV), h_gate_b(kAccB * kHV), h_beta_b(kAccB * kHV);
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            std::memcpy(h_cin_b.data() + k * kQKV, h_cin.data() + row * kQKV, kQKV * 4u);
            std::memcpy(h_gate_b.data() + k * kHV, h_gate.data() + row * kHV, kHV * 4u);
            std::memcpy(h_beta_b.data() + k * kHV, h_beta.data() + row * kHV, kHV * 4u);
        }

        auto* d_st_t = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_st_r = static_cast<float*>(arena.alloc(h_st0.size() * 4u, 256));
        auto* d_ch_t = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_ch_r = static_cast<float*>(arena.alloc(h_ch0.size() * 4u, 256));
        auto* d_cw = static_cast<float*>(arena.alloc(h_cw.size() * 4u, 256));
        auto* d_cin = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_cin_b = static_cast<float*>(arena.alloc(h_cin_b.size() * 4u, 256));
        auto* d_qkv_t = static_cast<float*>(arena.alloc(h_cin.size() * 4u, 256));
        auto* d_qkv_r = static_cast<float*>(arena.alloc(h_cin_b.size() * 4u, 256));
        auto* d_gate_t = static_cast<float*>(arena.alloc(h_gate.size() * 4u, 256));
        auto* d_beta_t = static_cast<float*>(arena.alloc(h_beta.size() * 4u, 256));
        auto* d_gate_r = static_cast<float*>(arena.alloc(h_gate_b.size() * 4u, 256));
        auto* d_beta_r = static_cast<float*>(arena.alloc(h_beta_b.size() * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kAccB * kVD * 4u, 256));
        auto* d_scr = static_cast<float*>(arena.alloc(kV * kVD * 4u, 256));
        EXTENSA_ASSERT(cuda_copy_h2d(d_st_t, h_st0.data(), h_st0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_st_r, h_st0.data(), h_st0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ch_t, h_ch0.data(), h_ch0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ch_r, h_ch0.data(), h_ch0.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cw, h_cw.data(), h_cw.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cin, h_cin.data(), h_cin.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_cin_b, h_cin_b.data(), h_cin_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_gate_t, h_gate.data(), h_gate.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_beta_t, h_beta.data(), h_beta.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_gate_r, h_gate_b.data(), h_gate_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_beta_r, h_beta_b.data(), h_beta_b.size() * 4u, err));

        EXTENSA_ASSERT(K::gdn_conv_silu_window(d_ch_t, d_cin, d_cw, d_qkv_t, kV, kQKV, nullptr, 0, 0, nullptr, err, false, kVA));
        EXTENSA_ASSERT(K::gdn_recurrent_window(d_st_t, d_qkv_t, d_gate_t, d_beta_t, d_out_t, kV, kQKV, kKD, kHK, kHV,
                                               nullptr, err, nullptr, nullptr, 1e-6f, /*write_state=*/false, d_scr, kVA));
        EXTENSA_ASSERT(K::gdn_commit_all_layers(d_st_t, h_st0.size(), d_qkv_t, d_gate_t, d_beta_t, 1u, kV, kAccB,
                                                kQKV, kKD, kHK, kHV, nullptr, err, kVA));
        EXTENSA_ASSERT(K::gdn_commit_conv_hist_all_layers(d_ch_t, h_ch0.size(), d_cin, 1u, kV, kAccB, kQKV, nullptr, err, kVA));

        EXTENSA_ASSERT(K::gdn_conv_silu_window(d_ch_r, d_cin_b, d_cw, d_qkv_r, kAccB, kQKV, nullptr, 0, 0, nullptr, err, true, 0u));
        EXTENSA_ASSERT(K::gdn_recurrent_window(d_st_r, d_qkv_r, d_gate_r, d_beta_r, d_out_r, kAccB, kQKV, kKD, kHK, kHV,
                                               nullptr, err, nullptr, nullptr, 1e-6f, /*write_state=*/true, d_scr, 0u));

        std::vector<float> o_t(kV * kVD), o_r(kAccB * kVD), s_t(h_st0.size()), s_r(h_st0.size()), c_t(h_ch0.size()), c_r(h_ch0.size());
        EXTENSA_ASSERT(cuda_copy_d2h(o_t.data(), d_out_t, o_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(o_r.data(), d_out_r, o_r.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(s_t.data(), d_st_t, s_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(s_r.data(), d_st_r, s_r.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(c_t.data(), d_ch_t, c_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(c_r.data(), d_ch_r, c_r.size() * 4u, err));

        float max_o = 0.0f, max_s = 0.0f;
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            for (uint32_t j = 0; j < kVD; ++j) max_o = std::max(max_o, std::fabs(o_t[row * kVD + j] - o_r[k * kVD + j]));
        }
        for (size_t i = 0; i < s_t.size(); ++i) max_s = std::max(max_s, std::fabs(s_t[i] - s_r[i]));
        for (size_t i = 0; i < c_t.size(); ++i) max_s = std::max(max_s, std::fabs(c_t[i] - c_r[i]));
        EXTENSA_ASSERT(max_o < 1e-5f && max_s < 1e-5f);
    }

    // 3. QSA dense tree attention + Branch B KV compaction parity (base_pos=300, V_A=5, V_B=3 -> total V=8!)
    {
        constexpr uint32_t kHQ = 16u, kHKV = 2u, kHD = 256u, kRot = 64u;
        constexpr int32_t kBase = 300;
        constexpr uint32_t kVA = 5u, kVB = 3u, kV = kVA + kVB, kAccB = 1u + kVB;
        constexpr uint32_t kCap = 320u;

        std::vector<int8_t> h_k0(kCap * kHKV * kHD), h_v0(kCap * kHKV * kHD);
        std::vector<uint16_t> h_ks0(kCap * kHKV * 4u), h_vs0(kCap * kHKV * 4u);
        std::uniform_int_distribution<int> id(-64, 64);
        for (int8_t& b : h_k0) b = static_cast<int8_t>(id(rng));
        for (int8_t& b : h_v0) b = static_cast<int8_t>(id(rng));
        for (uint16_t& s : h_ks0) s = 0x3000u;  // small positive FP16 scale
        for (uint16_t& s : h_vs0) s = 0x3000u;

        std::vector<float> h_qf(kV * kHQ * 2u * kHD), h_ki(kV * kHKV * kHD), h_vi(kV * kHKV * kHD);
        std::vector<float> h_qn(kHD, 1.0f), h_kn(kHD, 1.0f);
        for (float& v : h_qf) v = nd(rng);
        for (float& v : h_ki) v = nd(rng);
        for (float& v : h_vi) v = nd(rng);

        std::vector<float> h_qf_b(kAccB * kHQ * 2u * kHD), h_ki_b(kAccB * kHKV * kHD), h_vi_b(kAccB * kHKV * kHD);
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            std::memcpy(h_qf_b.data() + k * kHQ * 2u * kHD, h_qf.data() + row * kHQ * 2u * kHD, kHQ * 2u * kHD * 4u);
            std::memcpy(h_ki_b.data() + k * kHKV * kHD, h_ki.data() + row * kHKV * kHD, kHKV * kHD * 4u);
            std::memcpy(h_vi_b.data() + k * kHKV * kHD, h_vi.data() + row * kHKV * kHD, kHKV * kHD * 4u);
        }

        auto* d_kt = static_cast<int8_t*>(arena.alloc(h_k0.size(), 256));
        auto* d_vt = static_cast<int8_t*>(arena.alloc(h_v0.size(), 256));
        auto* d_kst = static_cast<uint16_t*>(arena.alloc(h_ks0.size() * 2u, 256));
        auto* d_vst = static_cast<uint16_t*>(arena.alloc(h_vs0.size() * 2u, 256));
        auto* d_kr = static_cast<int8_t*>(arena.alloc(h_k0.size(), 256));
        auto* d_vr = static_cast<int8_t*>(arena.alloc(h_v0.size(), 256));
        auto* d_ksr = static_cast<uint16_t*>(arena.alloc(h_ks0.size() * 2u, 256));
        auto* d_vsr = static_cast<uint16_t*>(arena.alloc(h_vs0.size() * 2u, 256));
        auto* d_qf = static_cast<float*>(arena.alloc(h_qf.size() * 4u, 256));
        auto* d_ki = static_cast<float*>(arena.alloc(h_ki.size() * 4u, 256));
        auto* d_vi = static_cast<float*>(arena.alloc(h_vi.size() * 4u, 256));
        auto* d_qfb = static_cast<float*>(arena.alloc(h_qf_b.size() * 4u, 256));
        auto* d_kib = static_cast<float*>(arena.alloc(h_ki_b.size() * 4u, 256));
        auto* d_vib = static_cast<float*>(arena.alloc(h_vi_b.size() * 4u, 256));
        auto* d_qn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_kn = static_cast<float*>(arena.alloc(kHD * 4u, 256));
        auto* d_qo_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_qo_r = static_cast<float*>(arena.alloc(kAccB * kHQ * kHD * 4u, 256));
        auto* d_out_t = static_cast<float*>(arena.alloc(kV * kHQ * kHD * 4u, 256));
        auto* d_out_r = static_cast<float*>(arena.alloc(kAccB * kHQ * kHD * 4u, 256));
        auto* d_split = static_cast<float*>(arena.alloc(kV * kHQ * 2u * 258u * 4u, 256));

        EXTENSA_ASSERT(cuda_copy_h2d(d_kt, h_k0.data(), h_k0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vt, h_v0.data(), h_v0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kst, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vst, h_vs0.data(), h_vs0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kr, h_k0.data(), h_k0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vr, h_v0.data(), h_v0.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ksr, h_ks0.data(), h_ks0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vsr, h_vs0.data(), h_vs0.size() * 2u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qf, h_qf.data(), h_qf.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_ki, h_ki.data(), h_ki.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vi, h_vi.data(), h_vi.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qfb, h_qf_b.data(), h_qf_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kib, h_ki_b.data(), h_ki_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_vib, h_vi_b.data(), h_vi_b.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qn, h_qn.data(), kHD * 4u, err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_kn, h_kn.data(), kHD * 4u, err));

        EXTENSA_ASSERT(K::qsa_prep_qkv_rope_i8_window(d_qf, d_ki, d_vi, d_qn, d_kn, d_qo_t, d_kt, d_kst, d_vt, d_vst,
                                                      kBase, kV, kHQ, kHKV, kHD, kRot, 1e-6f, 1e6, nullptr, err, {}, kVA));
        EXTENSA_ASSERT(K::qsa_gqa_decode_i8_gated_window(d_qo_t, d_kt, d_kst, d_vt, d_vst, d_qf, d_out_t,
                                                         kBase, kV, kHQ, kHKV, kHD, nullptr, err, nullptr, 0, {}, d_split, kVA));
        EXTENSA_ASSERT(K::qsa_compact_branch_b_kv(d_kt, d_kst, d_vt, d_vst, kBase, kVA, kVB, kHKV, kHD, nullptr, err, {}));

        EXTENSA_ASSERT(K::qsa_prep_qkv_rope_i8_window(d_qfb, d_kib, d_vib, d_qn, d_kn, d_qo_r, d_kr, d_ksr, d_vr, d_vsr,
                                                      kBase, kAccB, kHQ, kHKV, kHD, kRot, 1e-6f, 1e6, nullptr, err, {}, 0u));
        EXTENSA_ASSERT(K::qsa_gqa_decode_i8_gated_window(d_qo_r, d_kr, d_ksr, d_vr, d_vsr, d_qfb, d_out_r,
                                                         kBase, kAccB, kHQ, kHKV, kHD, nullptr, err, nullptr, 0, {}, d_split, 0u));

        std::vector<float> o_t(kV * kHQ * kHD), o_r(kAccB * kHQ * kHD);
        EXTENSA_ASSERT(cuda_copy_d2h(o_t.data(), d_out_t, o_t.size() * 4u, err));
        EXTENSA_ASSERT(cuda_copy_d2h(o_r.data(), d_out_r, o_r.size() * 4u, err));
        float max_qsa = 0.0f;
        for (uint32_t k = 0; k < kAccB; ++k) {
            const uint32_t row = (k == 0u) ? 0u : (kVA + k - 1u);
            for (uint32_t j = 0; j < kHQ * kHD; ++j) {
                max_qsa = std::max(max_qsa, std::fabs(o_t[row * kHQ * kHD + j] - o_r[k * kHQ * kHD + j]));
            }
        }
        // Verify compacted KV slots [kBase .. kBase + kAccB - 1] match reference bit-for-bit!
        std::vector<int8_t> kt_h(h_k0.size()), kr_h(h_k0.size());
        EXTENSA_ASSERT(cuda_copy_d2h(kt_h.data(), d_kt, kt_h.size(), err));
        EXTENSA_ASSERT(cuda_copy_d2h(kr_h.data(), d_kr, kr_h.size(), err));
        for (uint32_t p = kBase; p < kBase + kAccB; ++p) {
            const size_t off = static_cast<size_t>(p) * kHKV * kHD;
            EXTENSA_ASSERT(std::memcmp(kt_h.data() + off, kr_h.data() + off, kHKV * kHD) == 0);
        }
        EXTENSA_ASSERT(max_qsa < 1e-5f);
    }

    std::printf("[PASS] top3_branching_tree_verify (PLE=0.00e+00, GDN_4CTA<1e-5, QSA_split2+compact=exact)\n");
}
#endif  // EXTENSA_MODEL_QWEN4_MOE

void test_top3_radix_prefix_cache() {
    using namespace extensa;
    RadixPrefixCache cache;

    auto make_page = [](uint8_t fill, size_t sz) {
        return std::make_shared<std::vector<uint8_t>>(sz, fill);
    };
    auto make_cp = [&](std::vector<int32_t> toks,
                       std::vector<std::shared_ptr<std::vector<uint8_t>>> pages,
                       size_t state_sz) {
        auto cp = std::make_unique<PrefixCheckpoint>();
        cp->tokens = std::move(toks);
        cp->pos = static_cast<int32_t>(cp->tokens.size());
        cp->state_bytes.assign(state_sz, 1);
        cp->kv_pages = static_cast<uint32_t>(pages.size());
        cp->kv_page_data = std::move(pages);
        return cp;
    };

    // Shared 2048-token system prompt with 2 shared immutable KV pages (4 MiB each -> 8 MiB shared)
    constexpr size_t kPageBytes = 4ull << 20;
    constexpr size_t kStateBytes = 1ull << 20;
    auto shared_p0 = make_page(0x11, kPageBytes);
    auto shared_p1 = make_page(0x22, kPageBytes);

    std::vector<int32_t> sys_toks(2048);
    std::iota(sys_toks.begin(), sys_toks.end(), 100);
    cache.insert(make_cp(sys_toks, {shared_p0, shared_p1}, kStateBytes));

    // Insert 4 distinct conversation branches sharing shared_p0 & shared_p1, plus 1 unique tail page each!
    for (int b = 0; b < 4; ++b) {
        std::vector<int32_t> branch_toks = sys_toks;
        for (int k = 0; k < 50; ++k) branch_toks.push_back(10000 + b * 1000 + k);
        auto tail_p = make_page(static_cast<uint8_t>(0xA0 + b), kPageBytes);
        cache.insert(make_cp(branch_toks, {shared_p0, shared_p1, tail_p}, kStateBytes));
    }
    // Also insert a deeper sub-branch under branch 2 (tests radix edge splitting!)
    std::vector<int32_t> sub_b2 = sys_toks;
    for (int k = 0; k < 25; ++k) sub_b2.push_back(10000 + 2 * 1000 + k);
    for (int k = 0; k < 10; ++k) sub_b2.push_back(99000 + k);
    auto sub_tail = make_page(0xEE, kPageBytes);
    cache.insert(make_cp(sub_b2, {shared_p0, shared_p1, sub_tail}, kStateBytes));

    // Verify longest-prefix lookup across branches
    std::vector<int32_t> q_b2 = sys_toks;
    for (int k = 0; k < 50; ++k) q_b2.push_back(10000 + 2 * 1000 + k);
    q_b2.push_back(77777);
    PrefixCheckpoint* hit_b2 = cache.find_longest_prefix(q_b2, /*allow_exact=*/false);
    EXTENSA_ASSERT(hit_b2 != nullptr && hit_b2->tokens.size() == 2098u);

    // Query diverging right after sys_toks -> must hit shared system checkpoint (2048 tokens)
    std::vector<int32_t> q_new = sys_toks;
    q_new.push_back(555555);
    PrefixCheckpoint* hit_sys = cache.find_longest_prefix(q_new, /*allow_exact=*/false);
    EXTENSA_ASSERT(hit_sys != nullptr && hit_sys->tokens.size() == 2048u);

    // Verify deduplicated RAM accounting: 6 checkpoints share 2x4 MiB pages (12 logical shared pages -> 2 unique!)
    const auto st = cache.stats();
    EXTENSA_ASSERT(st.checkpoints == 6u);
    EXTENSA_ASSERT(st.logical_kv_pages == 17u);  // 2 + 4*3 + 3 = 17
    EXTENSA_ASSERT(st.unique_kv_pages == 7u);    // 2 shared + 5 unique tails = 7!
    EXTENSA_ASSERT(st.unique_ram_bytes < st.logical_ram_bytes);

    // Touch shared ancestor so it's hot, then evict down to 3 checkpoints -> leaves evicted first, ancestor kept!
    cache.evict_to_budget(/*max_checkpoints=*/3u, /*max_ram_bytes=*/1024ull << 20);
    EXTENSA_ASSERT(cache.find_exact(sys_toks) != nullptr);
    const auto st2 = cache.stats();
    EXTENSA_ASSERT(st2.checkpoints == 3u && st2.evictions == 3u);
    std::printf("[PASS] top3_radix_prefix_cache (6 branches, %u->%u unique KV pages dedup, leaf-LRU evict OK)\n",
                st.logical_kv_pages, st.unique_kv_pages);
}

void test_phase6_disk_prefix_cache() {
    using namespace extensa;
    namespace fs = std::filesystem;
    std::string err;

    const fs::path root =
        fs::temp_directory_path() / ("extensa-disk-prefix-cache-test-" + std::to_string(compat::current_pid()));
    fs::remove_all(root);
    fs::create_directories(root);

    // 1. CLI / env option resolution (default off, env vars, CLI precedence, XDG default, invalid rejection)
    {
        auto save_env = [](const char* name) -> std::pair<bool, std::string> {
            const char* v = std::getenv(name);
            return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
        };
        auto set_env = [](const char* name, const char* val) {
#ifdef _WIN32
            _putenv_s(name, val ? val : "");
#else
            if (val) {
                ::setenv(name, val, 1);
            } else {
                ::unsetenv(name);
            }
#endif
        };
        const auto orig_mib = save_env("EXTENSA_PREFIX_CACHE_DISK_MIB");
        const auto orig_dir = save_env("EXTENSA_PREFIX_CACHE_DIR");
        const auto orig_xdg = save_env("XDG_CACHE_HOME");

        set_env("EXTENSA_PREFIX_CACHE_DISK_MIB", nullptr);
        set_env("EXTENSA_PREFIX_CACHE_DIR", nullptr);
        set_env("XDG_CACHE_HOME", (root / "xdg-cache").string().c_str());

        DiskPrefixCacheOptions opts;
        EXTENSA_ASSERT(resolve_prefix_cache_options("", "", opts, err));
        EXTENSA_ASSERT(!opts.enabled() && opts.disk_budget_bytes == 0);
        EXTENSA_ASSERT(opts.min_free_disk_bytes == (4ull << 30));
        EXTENSA_ASSERT(opts.min_persist_tokens == 2048u);

        // Env sets budget -> XDG default directory resolved
        set_env("EXTENSA_PREFIX_CACHE_DISK_MIB", "2048");
        EXTENSA_ASSERT(resolve_prefix_cache_options("", "", opts, err));
        EXTENSA_ASSERT(opts.enabled() && opts.disk_budget_bytes == (2048ull << 20));
        EXTENSA_ASSERT(opts.dir.find("extensa") != std::string::npos &&
                       opts.dir.find("prefix-cache") != std::string::npos);

        // CLI overrides env (including disabling with "0")
        set_env("EXTENSA_PREFIX_CACHE_DIR", (root / "env-dir").string().c_str());
        EXTENSA_ASSERT(resolve_prefix_cache_options((root / "cli-dir").string(), "4096", opts, err));
        EXTENSA_ASSERT(opts.enabled() && opts.disk_budget_bytes == (4096ull << 20) &&
                       opts.dir == (root / "cli-dir").string());

        EXTENSA_ASSERT(resolve_prefix_cache_options("", "0", opts, err));
        EXTENSA_ASSERT(!opts.enabled() && opts.disk_budget_bytes == 0);

        // Invalid budget strings rejected
        EXTENSA_ASSERT(!resolve_prefix_cache_options("", "-10", opts, err) && !err.empty());
        EXTENSA_ASSERT(!resolve_prefix_cache_options("", "abc", opts, err) && !err.empty());

        // Restore original environment
        set_env("EXTENSA_PREFIX_CACHE_DISK_MIB", orig_mib.first ? orig_mib.second.c_str() : nullptr);
        set_env("EXTENSA_PREFIX_CACHE_DIR", orig_dir.first ? orig_dir.second.c_str() : nullptr);
        set_env("XDG_CACHE_HOME", orig_xdg.first ? orig_xdg.second.c_str() : nullptr);
    }

    // 2. FastHash64 streaming chunk-invariance + model fingerprint sensitivity
    {
        std::vector<uint8_t> buf(513);
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        FastHash64 h_whole;
        h_whole.update(buf.data(), buf.size());
        FastHash64 h_chunked;
        const size_t chunks[] = {1, 7, 31, 32, 33, 64, 13, 100, 232};
        size_t off = 0;
        for (size_t c : chunks) {
            h_chunked.update(buf.data() + off, c);
            off += c;
        }
        EXTENSA_ASSERT(off == buf.size());
        EXTENSA_ASSERT(h_whole.finish() == h_chunked.finish());

        const fs::path mdir = root / "fake-model";
        fs::create_directories(mdir);
        {
            std::ofstream ofs(mdir / "config.json", std::ios::binary);
            ofs << R"({"model_type":"qwen4_moe"})";
        }
        {
            std::ofstream ofs(mdir / "model-00001-of-00001.safetensors", std::ios::binary);
            ofs << "dummy-safetensors-v1";
        }
        const uint64_t fp_base = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, "", false);
        const uint64_t fp_same = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, "", false);
        const uint64_t fp_bf16 = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, "", true);
        const uint64_t fp_lora = compute_model_fingerprint("qwen4_moe", mdir.string(), (root / "lora").string(), 1.0f, "", false);
        const uint64_t fp_dflash = compute_model_fingerprint("qwen4_moe", mdir.string(), "", 1.0f, (root / "dflash").string(), false);
        EXTENSA_ASSERT(fp_base == fp_same);
        EXTENSA_ASSERT(fp_base != fp_bf16);
        EXTENSA_ASSERT(fp_base != fp_lora);
        EXTENSA_ASSERT(fp_base != fp_dflash);
    }

    auto make_cp = [](const std::vector<int32_t>& toks,
                      int32_t prev1,
                      int32_t prev2,
                      uint8_t state_seed,
                      uint8_t ring_seed,
                      uint32_t n_pages,
                      size_t page_bytes,
                      uint8_t page_seed) {
        auto cp = std::make_unique<PrefixCheckpoint>();
        cp->tokens = toks;
        cp->pos = static_cast<int32_t>(toks.size());
        cp->prev_tok1 = prev1;
        cp->prev_tok2 = prev2;
        cp->state_bytes.resize(4096);
        for (size_t i = 0; i < cp->state_bytes.size(); ++i) {
            cp->state_bytes[i] = static_cast<uint8_t>((state_seed + i * 13u) & 0xFFu);
        }
        cp->dflash_ring_bytes.resize(1024);
        for (size_t i = 0; i < cp->dflash_ring_bytes.size(); ++i) {
            cp->dflash_ring_bytes[i] = static_cast<uint8_t>((ring_seed + i * 7u) & 0xFFu);
        }
        cp->kv_pages = n_pages;
        cp->kv_page_data.resize(n_pages);
        for (uint32_t p = 0; p < n_pages; ++p) {
            auto pg = std::make_shared<std::vector<uint8_t>>(page_bytes);
            for (size_t i = 0; i < page_bytes; ++i) {
                (*pg)[i] = static_cast<uint8_t>((page_seed + p * 37u + i * 3u) & 0xFFu);
            }
            cp->kv_page_data[p] = std::move(pg);
        }
        return cp;
    };

    const auto abundant_space = [](const std::string&, uint64_t& avail) {
        avail = 64ull << 30;  // 64 GiB simulated free space
        return true;
    };

    // 3. Round-trip save/restore across simulated --idle-sleep / restart + min-token threshold + mismatch/corruption rejection
    {
        const fs::path cdir = root / "cache-roundtrip";
        DiskPrefixCacheOptions opts;
        opts.dir = cdir.string();
        opts.disk_budget_bytes = 32ull << 20;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0x1122334455667788ull;
        ctx.kv_mode = 0u;  // int8
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = 8192u;
        ctx.dflash_ring_bytes = 1024u;
        ctx.check_dflash_bytes = true;

        std::vector<int32_t> short_toks(1024);
        std::iota(short_toks.begin(), short_toks.end(), 1);
        std::vector<int32_t> sys_toks(2048);
        std::iota(sys_toks.begin(), sys_toks.end(), 100);
        std::vector<int32_t> turn_toks = sys_toks;
        for (int i = 0; i < 1024; ++i) turn_toks.push_back(50000 + i);

        auto cp_short = make_cp(short_toks, 1023, 1022, 0x10, 0x20, 1, 8192, 0x30);
        auto cp_sys = make_cp(sys_toks, 2147, 2146, 0x41, 0x51, 2, 8192, 0x61);
        auto cp_turn = make_cp(turn_toks, 51023, 51022, 0x72, 0x82, 3, 8192, 0x92);

        {
            DiskPrefixCache dc;
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

            // Below 2,048-token threshold -> NOT persisted
            bool saved = true;
            EXTENSA_ASSERT_MSG(dc.save(*cp_short, err, &saved), err.c_str());
            EXTENSA_ASSERT(!saved && dc.saves_count() == 0 && dc.total_file_count() == 0);

            // >= 2,048 tokens -> persisted atomically
            EXTENSA_ASSERT_MSG(dc.save(*cp_sys, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dc.saves_count() == 1);
            EXTENSA_ASSERT_MSG(dc.save(*cp_turn, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dc.saves_count() == 2);

            // Re-saving exact same checkpoint touches LRU without redundant NVMe write
            EXTENSA_ASSERT_MSG(dc.save(*cp_sys, err, &saved), err.c_str());
            EXTENSA_ASSERT(!saved && dc.saves_count() == 2);

            // Verify zero leftover .tmp files
            size_t ecpk_count = 0, tmp_count = 0;
            for (const auto& ent : fs::directory_iterator(cdir)) {
                const std::string nm = ent.path().filename().string();
                if (nm.find(".tmp.") != std::string::npos) ++tmp_count;
                if (nm.size() > 5 && nm.compare(nm.size() - 5, 5, ".ecpk") == 0) ++ecpk_count;
            }
            EXTENSA_ASSERT(ecpk_count == 2 && tmp_count == 0);
        }

        // Simulate --idle-sleep wake / server restart: open a brand-new DiskPrefixCache on the same dir
        {
            DiskPrefixCache dc2;
            EXTENSA_ASSERT_MSG(dc2.open(opts, ctx, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc2.matching_checkpoint_count() == 2u);

            // Continuation of 3,072-token turn -> restores 3,072-token checkpoint bit-exact
            std::vector<int32_t> q_turn = turn_toks;
            q_turn.push_back(999999);
            std::unique_ptr<PrefixCheckpoint> restored;
            EXTENSA_ASSERT(dc2.load_longest_prefix(q_turn, /*allow_exact=*/false, restored, err));
            EXTENSA_ASSERT(restored != nullptr);
            EXTENSA_ASSERT(restored->tokens == cp_turn->tokens);
            EXTENSA_ASSERT(restored->pos == cp_turn->pos);
            EXTENSA_ASSERT(restored->prev_tok1 == cp_turn->prev_tok1);
            EXTENSA_ASSERT(restored->prev_tok2 == cp_turn->prev_tok2);
            EXTENSA_ASSERT(restored->state_bytes == cp_turn->state_bytes);
            EXTENSA_ASSERT(restored->dflash_ring_bytes == cp_turn->dflash_ring_bytes);
            EXTENSA_ASSERT(restored->kv_pages == cp_turn->kv_pages);
            for (uint32_t p = 0; p < cp_turn->kv_pages; ++p) {
                EXTENSA_ASSERT(*restored->kv_page_data[p] == *cp_turn->kv_page_data[p]);
            }

            // Diverging after system prompt -> restores 2,048-token checkpoint bit-exact
            std::vector<int32_t> q_sys = sys_toks;
            q_sys.push_back(888888);
            EXTENSA_ASSERT(dc2.load_longest_prefix(q_sys, /*allow_exact=*/false, restored, err));
            EXTENSA_ASSERT(restored && restored->tokens == cp_sys->tokens &&
                           restored->state_bytes == cp_sys->state_bytes);

            // Exact match respects allow_exact flag
            EXTENSA_ASSERT(dc2.find_longest_prefix_len(sys_toks, /*allow_exact=*/false) == 0u);
            EXTENSA_ASSERT(dc2.find_longest_prefix_len(sys_toks, /*allow_exact=*/true) == 2048u);
        }

        // Context mismatch rejection (model fingerprint, kv_mode, dflash_ring_bytes) — cleanly ignored, files preserved!
        {
            DiskPrefixCacheContext wrong_fp = ctx;
            wrong_fp.model_fingerprint ^= 1ull;
            DiskPrefixCache dc_fp;
            EXTENSA_ASSERT_MSG(dc_fp.open(opts, wrong_fp, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc_fp.matching_checkpoint_count() == 0u && dc_fp.total_file_count() == 2u);
            EXTENSA_ASSERT(dc_fp.corrupt_deleted_count() == 0u);
            std::vector<int32_t> q_sys = sys_toks;
            q_sys.push_back(777);
            std::unique_ptr<PrefixCheckpoint> restored;
            EXTENSA_ASSERT(!dc_fp.load_longest_prefix(q_sys, false, restored, err));

            DiskPrefixCacheContext wrong_kv = ctx;
            wrong_kv.kv_mode = 1u;  // int4 vs int8
            DiskPrefixCache dc_kv;
            EXTENSA_ASSERT_MSG(dc_kv.open(opts, wrong_kv, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc_kv.matching_checkpoint_count() == 0u && dc_kv.total_file_count() == 2u);
            EXTENSA_ASSERT(!dc_kv.load_longest_prefix(q_sys, false, restored, err));

            DiskPrefixCacheContext wrong_df = ctx;
            wrong_df.dflash_ring_bytes = 0u;
            DiskPrefixCache dc_df;
            EXTENSA_ASSERT_MSG(dc_df.open(opts, wrong_df, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc_df.matching_checkpoint_count() == 0u && dc_df.total_file_count() == 2u);
        }

        // Corrupt payload byte in 3,072-token file -> rejected, deleted, AND falls back to intact 2,048-token file!
        {
            fs::path turn_file;
            for (const auto& ent : fs::directory_iterator(cdir)) {
                if (ent.path().filename().string().find("-n3072-") != std::string::npos) {
                    turn_file = ent.path();
                    break;
                }
            }
            EXTENSA_ASSERT(!turn_file.empty());
            {
                std::fstream fs_io(turn_file, std::ios::binary | std::ios::in | std::ios::out);
                EXTENSA_ASSERT(fs_io.is_open());
                fs_io.seekg(-16, std::ios::end);
                char b = 0;
                fs_io.read(&b, 1);
                b ^= 0x5A;
                fs_io.seekp(-16, std::ios::end);
                fs_io.write(&b, 1);
            }

            // Also drop a corrupted/truncated .ecpk and a stale .tmp file from a dead PID
            {
                std::ofstream bad(cdir / "bad-truncated.ecpk", std::ios::binary);
                bad << "not-a-valid-checkpoint";
                std::ofstream stale(cdir / "ckpt-dead.ecpk.tmp.99999999.1", std::ios::binary);
                stale << "partial";
            }

            DiskPrefixCache dc3;
            EXTENSA_ASSERT_MSG(dc3.open(opts, ctx, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc3.corrupt_deleted_count() == 1u);  // bad-truncated.ecpk deleted on open
            EXTENSA_ASSERT(!fs::exists(cdir / "bad-truncated.ecpk"));
            EXTENSA_ASSERT(!fs::exists(cdir / "ckpt-dead.ecpk.tmp.99999999.1"));

            // Query 3,072 continuation -> detects corrupted 3,072 payload, deletes it, falls back to intact 2,048!
            std::vector<int32_t> q_turn = turn_toks;
            q_turn.push_back(424242);
            std::unique_ptr<PrefixCheckpoint> restored;
            EXTENSA_ASSERT(dc3.load_longest_prefix(q_turn, false, restored, err));
            EXTENSA_ASSERT(restored != nullptr && restored->tokens == cp_sys->tokens);
            EXTENSA_ASSERT(!fs::exists(turn_file));
            EXTENSA_ASSERT(dc3.corrupt_deleted_count() == 2u);

            // Corrupt a token byte in the remaining 2,048 file -> open() detects token hash mismatch and deletes it
            fs::path sys_file;
            for (const auto& ent : fs::directory_iterator(cdir)) {
                if (ent.path().filename().string().find("-n2048-") != std::string::npos) {
                    sys_file = ent.path();
                    break;
                }
            }
            EXTENSA_ASSERT(!sys_file.empty());
            {
                std::fstream fs_io(sys_file, std::ios::binary | std::ios::in | std::ios::out);
                fs_io.seekg(128 + 16, std::ios::beg);  // inside tokens payload
                char b = 0;
                fs_io.read(&b, 1);
                b ^= 0xFF;
                fs_io.seekp(128 + 16, std::ios::beg);
                fs_io.write(&b, 1);
            }
            DiskPrefixCache dc4;
            EXTENSA_ASSERT_MSG(dc4.open(opts, ctx, err, abundant_space), err.c_str());
            EXTENSA_ASSERT(dc4.corrupt_deleted_count() == 1u);
            EXTENSA_ASSERT(dc4.total_file_count() == 0u && !fs::exists(sys_file));
        }
    }

    // 4. LRU eviction under disk budget (refreshes LRU on hit so cold entry is evicted first)
    {
        const fs::path lru_dir = root / "cache-lru";
        // Each 2048-token checkpoint = 128 + 8192 + 4096 + 1024 + 2*8192 = 29,824 bytes.
        // Budget of 64 KiB fits 2 checkpoints (59,648 B), NOT 3 (89,472 B)!
        DiskPrefixCacheOptions opts;
        opts.dir = lru_dir.string();
        opts.disk_budget_bytes = 64ull << 10;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0xAABBCCDDEEFF0011ull;
        ctx.kv_mode = 1u;  // int4
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = 8192u;
        ctx.dflash_ring_bytes = 1024u;

        auto make_branch = [&](int32_t base_id) {
            std::vector<int32_t> t(2048);
            std::iota(t.begin(), t.end(), base_id);
            return make_cp(t, base_id + 2047, base_id + 2046, static_cast<uint8_t>(base_id & 0xFF), 0x11, 2, 8192, 0x22);
        };
        auto cpA = make_branch(10000);
        auto cpB = make_branch(20000);
        auto cpC = make_branch(30000);
        auto cpD = make_branch(40000);

        DiskPrefixCache dc;
        EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, abundant_space), err.c_str());

        bool saved = false;
        EXTENSA_ASSERT_MSG(dc.save(*cpA, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.total_file_count() == 1u && dc.evictions_count() == 0u);

        EXTENSA_ASSERT_MSG(dc.save(*cpB, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.total_file_count() == 2u && dc.evictions_count() == 0u);

        // Save C -> evicts A (oldest); B and C remain
        EXTENSA_ASSERT_MSG(dc.save(*cpC, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.total_file_count() == 2u && dc.evictions_count() == 1u);
        EXTENSA_ASSERT(dc.total_disk_bytes() <= opts.disk_budget_bytes);

        std::vector<int32_t> qA = cpA->tokens;
        qA.push_back(1);
        std::vector<int32_t> qB = cpB->tokens;
        qB.push_back(1);
        std::vector<int32_t> qC = cpC->tokens;
        qC.push_back(1);
        std::vector<int32_t> qD = cpD->tokens;
        qD.push_back(1);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qA) == 0u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qB) == 2048u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qC) == 2048u);

        // Touch/load B so B becomes newer than C, then save D -> C must be evicted, B & D kept!
        std::unique_ptr<PrefixCheckpoint> hitB;
        EXTENSA_ASSERT(dc.load_longest_prefix(qB, false, hitB, err));
        EXTENSA_ASSERT(hitB && hitB->tokens == cpB->tokens);

        EXTENSA_ASSERT_MSG(dc.save(*cpD, err, &saved), err.c_str());
        EXTENSA_ASSERT(saved && dc.total_file_count() == 2u && dc.evictions_count() == 2u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qC) == 0u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qB) == 2048u);
        EXTENSA_ASSERT(dc.find_longest_prefix_len(qD) == 2048u);
        EXTENSA_ASSERT(dc.total_disk_bytes() <= opts.disk_budget_bytes);
    }

    // 5. Free disk-space guard (always leaves >= 4 GiB free on target filesystem)
    {
        const fs::path guard_dir = root / "cache-space-guard";
        DiskPrefixCacheOptions opts;
        opts.dir = guard_dir.string();
        opts.disk_budget_bytes = 16ull << 20;
        opts.min_free_disk_bytes = 4ull << 30;
        opts.min_persist_tokens = 2048u;

        DiskPrefixCacheContext ctx;
        ctx.model_fingerprint = 0x5566778899AABBCCull;
        ctx.kv_mode = 0u;
        ctx.state_bytes = 4096u;
        ctx.kv_page_bytes = 8192u;
        ctx.dflash_ring_bytes = 1024u;

        std::vector<int32_t> t1(2048), t2(2048);
        std::iota(t1.begin(), t1.end(), 1000);
        std::iota(t2.begin(), t2.end(), 5000);
        auto cp1 = make_cp(t1, 3047, 3046, 0x01, 0x02, 2, 8192, 0x03);
        auto cp2 = make_cp(t2, 7047, 7046, 0x04, 0x05, 2, 8192, 0x06);

        // Case A: Disk reports 4 GiB + 8 KiB free (less than 4 GiB + ~29.8 KiB needed) -> save refused cleanly!
        {
            DiskPrefixCache dc;
            auto tight_fs = [](const std::string&, uint64_t& avail) {
                avail = (4ull << 30) + 8192ull;
                return true;
            };
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, tight_fs), err.c_str());
            bool saved = true;
            EXTENSA_ASSERT_MSG(dc.save(*cp1, err, &saved), err.c_str());
            EXTENSA_ASSERT(!saved && dc.saves_count() == 0u && dc.skipped_low_space_count() == 1u);
            EXTENSA_ASSERT(dc.total_file_count() == 0u);
        }

        // Case B: Simulated filesystem capacity where writing cp2 requires evicting cp1 to keep >= 4 GiB free
        {
            const uint64_t ckpt_bytes = 29824ull;
            // Free space when directory is empty = 4 GiB + ckpt_bytes + 4096 -> fits 1 checkpoint while leaving >= 4 GiB,
            // but adding a 2nd without evicting would drop free space below 4 GiB!
            const uint64_t base_empty_free = (4ull << 30) + ckpt_bytes + 4096ull;
            auto dynamic_fs = [&](const std::string& d, uint64_t& avail) {
                uint64_t used = 0;
                std::error_code ec;
                for (const auto& ent : fs::directory_iterator(d, ec)) {
                    if (ent.is_regular_file(ec)) used += ent.file_size(ec);
                }
                avail = (base_empty_free > used) ? (base_empty_free - used) : 0ull;
                return true;
            };
            DiskPrefixCache dc;
            EXTENSA_ASSERT_MSG(dc.open(opts, ctx, err, dynamic_fs), err.c_str());
            bool saved = false;
            EXTENSA_ASSERT_MSG(dc.save(*cp1, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dc.total_file_count() == 1u && dc.evictions_count() == 0u);

            // Saving cp2 must evict cp1 to stay >= 4 GiB free, then succeed!
            EXTENSA_ASSERT_MSG(dc.save(*cp2, err, &saved), err.c_str());
            EXTENSA_ASSERT(saved && dc.total_file_count() == 1u && dc.evictions_count() == 1u);
            EXTENSA_ASSERT(dc.skipped_low_space_count() == 0u);
            uint64_t final_avail = 0;
            EXTENSA_ASSERT(dynamic_fs(guard_dir.string(), final_avail));
            EXTENSA_ASSERT(final_avail >= (4ull << 30));
        }
    }

    fs::remove_all(root);
    std::printf("[PASS] phase6_disk_prefix_cache (round-trip, mismatch/corrupt reject, LRU evict, 4 GiB guard OK)\n");
}

void test_top3_json_schema_grammar() {
    using namespace extensa;
    using namespace extensa::server;

    // 1. Generic json_object grammar
    {
        auto g = JsonSchemaGrammar::make_json_object();
        auto st = g.initial_state();
        EXTENSA_ASSERT(g.step_bytes(st, R"({"a": 1, "b": [true, false, null, -3.14e+2, "hi\n\u0041"], "c": {}})"));
        EXTENSA_ASSERT(st.is_complete());

        auto bad = g.initial_state();
        EXTENSA_ASSERT(!g.step_bytes(bad, R"([1, 2, 3])"));  // must be object, not array
        auto bad2 = g.initial_state();
        EXTENSA_ASSERT(!g.step_bytes(bad2, R"({"a": 01})"));  // leading zero illegal in JSON
    }

    // 2. Strict JSON Schema with nested object, enum, array, nullable + forced_literal() jumps!
    const std::string schema_str = R"({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "role": {"type": "string", "enum": ["admin", "user"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "meta": {
                "type": "object",
                "properties": {
                    "active": {"type": "boolean"},
                    "note": {"type": ["string", "null"]}
                },
                "required": ["active", "note"],
                "additionalProperties": false
            }
        },
        "required": ["name", "age", "role", "tags", "meta"],
        "additionalProperties": false
    })";
    const auto parsed = json::parse(schema_str);
    EXTENSA_ASSERT(parsed.ok);
    JsonSchemaGrammar sg;
    std::string err;
    EXTENSA_ASSERT_MSG(JsonSchemaGrammar::from_json_schema(parsed.value, sg, err), err.c_str());

    auto st = sg.initial_state();
    // Forced literal from start MUST be `{"name":"`!
    const std::string f0 = sg.forced_literal(st);
    EXTENSA_ASSERT(f0 == "{\"name\":\"");
    EXTENSA_ASSERT(sg.step_bytes(st, f0));
    EXTENSA_ASSERT(sg.step_bytes(st, "Alice\""));
    // Forced literal after `"Alice"` MUST be `,"age":`!
    const std::string f1 = sg.forced_literal(st);
    EXTENSA_ASSERT(f1 == ",\"age\":");
    EXTENSA_ASSERT(sg.step_bytes(st, f1));
    // Reject float for integer field!
    {
        auto bad_int = st;
        EXTENSA_ASSERT(!sg.step_bytes(bad_int, "30.5"));
    }
    EXTENSA_ASSERT(sg.step_bytes(st, "30,"));
    // After `,`, forced literal is `"role":"`!
    EXTENSA_ASSERT(sg.forced_literal(st) == "\"role\":\"");
    EXTENSA_ASSERT(sg.step_bytes(st, "\"role\":\"ad"));
    // Unique enum suffix `"min"` + `","tags":[` MUST be forced!
    const std::string f_enum = sg.forced_literal(st);
    EXTENSA_ASSERT(f_enum == "min\",\"tags\":[");
    EXTENSA_ASSERT(sg.step_bytes(st, f_enum));
    EXTENSA_ASSERT(sg.step_bytes(st, "\"fast\",\"gpu\"]"));
    EXTENSA_ASSERT(sg.forced_literal(st) == ",\"meta\":{\"active\":");
    EXTENSA_ASSERT(sg.step_bytes(st, ",\"meta\":{\"active\":t"));
    EXTENSA_ASSERT(sg.forced_literal(st) == "rue,\"note\":");
    EXTENSA_ASSERT(sg.step_bytes(st, "rue,\"note\":null"));
    EXTENSA_ASSERT(sg.forced_literal(st) == "}}");
    EXTENSA_ASSERT(sg.step_bytes(st, "}}"));
    EXTENSA_ASSERT(st.is_complete());

    // 3. Test JsonGrammarRunner + real Qwen4Tokenizer forced_draft_tokens() if model dir available
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir()) {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    size_t tok_forced = 0;
    if (!model_dir.empty() && std::filesystem::exists(model_dir + "/config.json")) {
        tokenizer::Qwen4Tokenizer tok;
        EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
        JsonGrammarRunner runner(sg, &tok, tok.eos_token_id(), tok.eot_token_id());
        // Verify activate_after (<think>...</think> pass-through -> instant lock on </think>)
        const int32_t think_end = tok.special_id("</think>");
        if (think_end >= 0) {
            runner.set_activate_after(think_end);
            EXTENSA_ASSERT(!runner.is_active());
            EXTENSA_ASSERT(runner.forced_draft_tokens(7).empty());
            EXTENSA_ASSERT(runner.accept_token(think_end));
            EXTENSA_ASSERT(runner.is_active());
        }
        const auto drafts = runner.forced_draft_tokens(7);
        EXTENSA_ASSERT(!drafts.empty());
        tok_forced = drafts.size();
        std::string decoded;
        for (int32_t id : drafts) {
            EXTENSA_ASSERT(runner.accept_token(id));
            decoded += tok.decode_token(id);
        }
        EXTENSA_ASSERT(decoded == "{\"name\":\"");
    }
    std::printf("[PASS] top3_json_schema_grammar (object+schema+enum+forced_literal, tok_forced=%zu)\n", tok_forced);
}

}  // namespace

void test_tool_calling() {
    using namespace extensa::server;
    // py_json: Python spacing, order and string bytes kept
    EXTENSA_ASSERT(py_json("{\"b\":1,\"a\":[1,2], \"s\":\"x, y: z\"}") == "{\"b\": 1, \"a\": [1, 2], \"s\": \"x, y: z\"}");
    // raw array elements keep the client's key order (json::Value would sort them)
    std::vector<std::string> el;
    EXTENSA_ASSERT(raw_top_level_array(R"({"model":"m","tools":[{"type":"function"},{"z":1,"a":2}],"x":1})", "tools", el));
    EXTENSA_ASSERT(el.size() == 2 && el[1] == R"({"z":1,"a":2})");
    std::vector<std::string> none;
    EXTENSA_ASSERT(!raw_top_level_array(R"({"model":"m"})", "tools", none));
    // history arguments: strings unquoted, other values as json.dumps text, invalid/trailing rejected
    std::vector<std::pair<std::string, std::string>> args;
    EXTENSA_ASSERT(tool_call_prompt_args(R"({"city":"Istanbul","days":3,"o":{"a":true}})", args));
    EXTENSA_ASSERT(args.size() == 3 && args[0].second == "Istanbul" && args[1].second == "3" &&
                   args[2].second == "{\"a\": true}");
    std::vector<std::pair<std::string, std::string>> bad;
    EXTENSA_ASSERT(!tool_call_prompt_args("not json", bad));
    EXTENSA_ASSERT(!tool_call_prompt_args(R"({"a":1} trailing)", bad));
    EXTENSA_ASSERT(!tool_call_prompt_args(R"({"a":bogus})", bad));
    EXTENSA_ASSERT(!tool_call_prompt_args(R"({"a":{]})", bad));
    // model output -> tool calls (untyped fallback + strict RFC 8259 JSON validation)
    std::vector<ParsedToolCall> calls;
    EXTENSA_ASSERT(parse_tool_calls(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nIstanbul\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=ping>\n</function>\n</tool_call>", calls));
    EXTENSA_ASSERT(calls.size() == 2 && calls[0].name == "get_weather" &&
                   calls[0].arguments_json == R"({"city":"Istanbul","days":3})" &&
                   calls[1].name == "ping" && calls[1].arguments_json == "{}");
    // Strict RFC 8259: leading-zero numbers, trailing dots, and raw newlines inside quotes stay valid JSON strings
    EXTENSA_ASSERT(parse_tool_calls(
        "<tool_call>\n<function=check>\n"
        "<parameter=zip>\n01234\n</parameter>\n"
        "<parameter=ver>\n1.\n</parameter>\n"
        "<parameter=raw_nl>\n\"a\nb\"\n</parameter>\n"
        "</function>\n</tool_call>", calls));
    EXTENSA_ASSERT(calls.size() == 1);
    {
        const auto reparsed = extensa::json::parse(calls[0].arguments_json);
        EXTENSA_ASSERT_MSG(reparsed.ok && reparsed.value.is_object(), calls[0].arguments_json.c_str());
        EXTENSA_ASSERT(reparsed.value.get("zip")->is_string() && reparsed.value.get("zip")->as_string() == "01234");
        EXTENSA_ASSERT(reparsed.value.get("ver")->is_string() && reparsed.value.get("ver")->as_string() == "1.");
        EXTENSA_ASSERT(reparsed.value.get("raw_nl")->is_string() && reparsed.value.get("raw_nl")->as_string() == "\"a\nb\"");
    }
    // Schema-aware parameter typing (mirrors qwen4_detector.py): JSON-looking strings stay strings!
    {
        const auto tools_json = extensa::json::parse(R"([
            {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{
                "path":{"type":"string"},
                "content":{"type":"string"},
                "count":{"type":["integer","null"]},
                "flag":{"anyOf":[{"type":"boolean"},{"type":"null"}]},
                "meta":{"type":"object"}
            }}}}
        ])");
        EXTENSA_ASSERT(tools_json.ok);
        const ToolParamSchemas schemas = extract_tool_param_schemas(tools_json.value);
        EXTENSA_ASSERT(parse_tool_calls(
            "<tool_call>\n<function=write>\n"
            "<parameter=path>\npackage.json\n</parameter>\n"
            "<parameter=content>\n{\"name\": \"extensa\", \"v\": 1}\n</parameter>\n"
            "<parameter=count>\n4.0\n</parameter>\n"
            "<parameter=flag>\ntrue\n</parameter>\n"
            "<parameter=meta>\n{\"z\": 1, \"a\": 2}\n</parameter>\n"
            "</function>\n</tool_call>", calls, &schemas));
        EXTENSA_ASSERT(calls.size() == 1);
        const auto obj = extensa::json::parse(calls[0].arguments_json);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), calls[0].arguments_json.c_str());
        EXTENSA_ASSERT(obj.value.get("content")->is_string() &&
                       obj.value.get("content")->as_string() == R"({"name": "extensa", "v": 1})");
        EXTENSA_ASSERT(obj.value.get("count")->is_int() && obj.value.get("count")->as_i64() == 4);
        EXTENSA_ASSERT(obj.value.get("flag")->is_bool() && obj.value.get("flag")->as_bool());
        EXTENSA_ASSERT(obj.value.get("meta")->is_object());
        // Token-ID-delimited parse_tool_call_body preserves literal "</tool_call>" inside code/file arguments!
        ParsedToolCall lit_call;
        EXTENSA_ASSERT(parse_tool_call_body(
            "\n<function=write>\n<parameter=path>\ntool_calling.cpp\n</parameter>\n"
            "<parameter=content>\nconst char* k = \"</tool_call>\";\n</parameter>\n</function>\n",
            lit_call, &schemas));
        const auto lit_obj = extensa::json::parse(lit_call.arguments_json);
        EXTENSA_ASSERT(lit_obj.ok && lit_obj.value.get("content")->is_string() &&
                       lit_obj.value.get("content")->as_string() == "const char* k = \"</tool_call>\";");
    }
    std::vector<ParsedToolCall> broken;
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=f>\n<parameter=a>\n1\n", broken));
    EXTENSA_ASSERT(!parse_tool_calls("no calls here", broken));
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=>\n</function>\n</tool_call>", broken));
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=f>\n</function>\n</tool_call>\ntrailing text", broken));
    EXTENSA_ASSERT(!parse_tool_calls("<tool_call>\n<function=f>\ngarbage\n</function>\n</tool_call>", broken));
    std::printf("[PASS] tool_calling helpers (ordered JSON, schema typing, strict RFC 8259, token body)\n");

    // Rendered prompt text must equal encoding_qwen4.py's render_string for the same conversation.
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[SKIP] tool_calling prompt parity (set EXTENSA_TEST_MODEL_DIR to enable)\n");
        return;
    }
    extensa::tokenizer::Qwen4Tokenizer tok;
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    extensa::tokenizer::ChatMessage user;
    user.role = "user";
    user.content = "Weather in Istanbul?";
    extensa::tokenizer::ChatMessage asst;
    asst.role = "assistant";
    extensa::tokenizer::ToolCall tc;
    tc.name = "get_weather";
    tc.id = "c1";
    tc.has_id = true;
    EXTENSA_ASSERT(tool_call_prompt_args(R"({"city":"Istanbul","days":3})", tc.args));
    asst.tool_calls.push_back(tc);
    extensa::tokenizer::ChatMessage tool_msg;
    tool_msg.role = "tool";
    tool_msg.content = "sunny";
    tool_msg.tool_call_id = "c1";
    tool_msg.has_tool_call_id = true;
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = "low";
    opts.tools.push_back(py_json(
        R"({"type":"function","function":{"name":"get_weather","description":"Get current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})"));
    const auto with_tools_ids = tok.encode_chat({user, asst, tool_msg}, opts);
    const std::string with_tools = tok.decode(with_tools_ids);
    const std::string expected_tools = "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get current weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nWeather in Istanbul?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nIstanbul\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nsunny\n<|im_end|>\n<|im_start|>assistant\n<think>";
    if (with_tools != expected_tools) {
        std::fprintf(stderr, "--- got\n%s\n--- expected\n%s\n", with_tools.c_str(), expected_tools.c_str());
    }
    EXTENSA_ASSERT_MSG(with_tools == expected_tools, "tool prompt differs from encoding_qwen4.py");
    // Verify <tool_call> and </tool_call> are emitted as true control tokens (248058 / 248059), twice each
    const int32_t tc_open_id = tok.special_id("<tool_call>");
    const int32_t tc_close_id = tok.special_id("</tool_call>");
    EXTENSA_ASSERT(tc_open_id == 248058 && tc_close_id == 248059);
    EXTENSA_ASSERT(std::count(with_tools_ids.begin(), with_tools_ids.end(), tc_open_id) == 2);
    EXTENSA_ASSERT(std::count(with_tools_ids.begin(), with_tools_ids.end(), tc_close_id) == 2);

    // Verify tool result reordering matches encoding_qwen4.py (_reorder_tool_results)
    {
        extensa::tokenizer::ChatMessage a2;
        a2.role = "assistant";
        a2.tool_calls.push_back({"lookup", {{"key", "A"}}, "A", true});
        a2.tool_calls.push_back({"lookup", {{"key", "B"}}, "B", true});
        extensa::tokenizer::ChatMessage tb;
        tb.role = "tool"; tb.content = "resB"; tb.tool_call_id = "B"; tb.has_tool_call_id = true;
        extensa::tokenizer::ChatMessage ta;
        ta.role = "tool"; ta.content = "resA"; ta.tool_call_id = "A"; ta.has_tool_call_id = true;
        extensa::tokenizer::ChatOptions ro;
        ro.reasoning_effort = "low";
        ro.add_generation_prompt = false;
        const std::string reordered = tok.decode(tok.encode_chat({a2, tb, ta}, ro));
        const size_t posA = reordered.find("<|im_start|>tool\nresA\n<|im_end|>");
        const size_t posB = reordered.find("<|im_start|>tool\nresB\n<|im_end|>");
        EXTENSA_ASSERT(posA != std::string::npos && posB != std::string::npos && posA < posB);
        // Unresolved ID in a run preserves the entire run untouched
        extensa::tokenizer::ChatMessage tu;
        tu.role = "tool"; tu.content = "resU"; tu.tool_call_id = "unknown"; tu.has_tool_call_id = true;
        const std::string untouched = tok.decode(tok.encode_chat({a2, tb, tu, ta}, ro));
        EXTENSA_ASSERT(untouched.find("resB") < untouched.find("resU") &&
                       untouched.find("resU") < untouched.find("resA"));
    }

    opts.tools.clear();
    const std::string plain = tok.decode(tok.encode_chat({user}, opts));
    EXTENSA_ASSERT_MSG(plain == "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nWeather in Istanbul?<|im_end|>\n<|im_start|>assistant\n<think>", "plain prompt differs from encoding_qwen4.py");
    std::printf("[PASS] tool_calling prompt parity + control IDs + tool result reordering\n");
}

void test_streaming_tool_call_parser() {
    using namespace extensa::server;

    const auto tools_json = extensa::json::parse(R"([
        {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{
            "path":{"type":"string"},
            "content":{"type":"string"},
            "count":{"type":"integer"},
            "ratio":{"type":"number"},
            "flag":{"type":"boolean"},
            "meta":{"type":"object"},
            "items":{"type":"array"},
            "empty":{"type":"null"}
        }}}},
        {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}
    ])");
    EXTENSA_ASSERT(tools_json.ok);
    const ToolParamSchemas schemas = extract_tool_param_schemas(tools_json.value);

    // Helper: run StreamingToolCallParser on a sequence of (is_open, is_close, text) steps with arbitrary chunk size
    auto collect_stream_json = [](const std::vector<ToolStreamEvent>& evs, size_t idx) {
        std::string s;
        for (const auto& e : evs) {
            if (e.index == idx && e.kind == ToolStreamEvent::Kind::ArgsDelta) s += e.json_delta;
        }
        return s;
    };

    // 1. Live string parameter streaming across 1-byte and 3-byte chunk boundaries, CRLF + LF + false-alarm suffix + bare \r
    for (size_t step : {size_t{1}, size_t{3}, size_t{7}, size_t{64}}) {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> all_evs;
        p.on_tool_open(all_evs);
        EXTENSA_ASSERT(all_evs.empty());

        const std::string body =
            "\n<function=write>\n"
            "<parameter=path>\nfile.txt\n</parameter>\n"
            "<parameter=content>\nhello \"world\"\n</paramX\rkept\nline2\r\n</parameter>\n"
            "</function>\n";

        bool saw_start_early = false;
        std::string live_args_before_close;
        const size_t last_param_close = body.rfind("</parameter>");
        for (size_t i = 0; i < body.size(); i += step) {
            std::vector<ToolStreamEvent> chunk_evs;
            p.on_text(std::string_view(body).substr(i, std::min(step, body.size() - i)), chunk_evs);
            for (const auto& e : chunk_evs) {
                if (e.kind == ToolStreamEvent::Kind::ToolStart && i < body.find("<parameter=")) {
                    saw_start_early = true;
                }
                if (e.kind == ToolStreamEvent::Kind::ArgsDelta && i < last_param_close) {
                    live_args_before_close += e.json_delta;
                }
                all_evs.push_back(e);
            }
        }
        p.on_tool_close(all_evs);
        p.finish(all_evs);

        EXTENSA_ASSERT(p.emitted_any_tool() && p.all_valid() && p.tool_count() == 1);
        EXTENSA_ASSERT(p.completed_calls().size() == 1);
        if (step <= 3) {
            EXTENSA_ASSERT(saw_start_early);
            EXTENSA_ASSERT(live_args_before_close.find("hello") != std::string::npos);
        }
        const std::string streamed = collect_stream_json(all_evs, 0);
        EXTENSA_ASSERT(streamed == p.completed_calls()[0].arguments_json);
        const auto obj = extensa::json::parse(streamed);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), streamed.c_str());
        EXTENSA_ASSERT(obj.value.get("path")->as_string() == "file.txt");
        EXTENSA_ASSERT(obj.value.get("content")->as_string() == "hello \"world\"\n</paramX\rkept\nline2");
    }

    // 2. Literal "</tool_call>" inside string value + UTF-8 multibyte chars (emoji, CJK, Turkish)
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        const std::string chunks[] = {
            "\n<function=write>\n<parameter=content>\n",
            "const char* k = \"</tool_call>\"; ",
            "🚀 ",
            "你好世界 ",
            "İstanbul",
            "\r\n</param",
            "eter>\n</function>\n",
        };
        for (const auto& c : chunks) p.on_text(c, evs);
        p.on_tool_close(evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.all_valid() && p.completed_calls().size() == 1);
        const std::string streamed = collect_stream_json(evs, 0);
        EXTENSA_ASSERT(streamed == p.completed_calls()[0].arguments_json);
        const auto obj = extensa::json::parse(streamed);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), streamed.c_str());
        EXTENSA_ASSERT(obj.value.get("content")->as_string() ==
                       "const char* k = \"</tool_call>\"; 🚀 你好世界 İstanbul");
    }

    // 3. Typed non-string params (integer, number, boolean, object, array, null) + untyped RFC 8259 strict fallback
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        const std::string body =
            "\n<function=write>\n"
            "<parameter=count>\n4.0\n</parameter>\n"
            "<parameter=ratio>\n-3.25\n</parameter>\n"
            "<parameter=flag>\ntrue\n</parameter>\n"
            "<parameter=meta>\n{\"z\": 1, \"a\": [2, 3]}\n</parameter>\n"
            "<parameter=items>\n[\"x\", 2, false]\n</parameter>\n"
            "<parameter=empty>\nnull\n</parameter>\n"
            "<parameter=zip>\n01234\n</parameter>\n"
            "<parameter=ver>\n1.\n</parameter>\n"
            "</function>\n";
        for (size_t i = 0; i < body.size(); i += 2) {
            p.on_text(std::string_view(body).substr(i, std::min<size_t>(2, body.size() - i)), evs);
        }
        p.on_tool_close(evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.all_valid() && p.completed_calls().size() == 1);
        const std::string streamed = collect_stream_json(evs, 0);
        EXTENSA_ASSERT(streamed == p.completed_calls()[0].arguments_json);
        const auto obj = extensa::json::parse(streamed);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), streamed.c_str());
        EXTENSA_ASSERT(obj.value.get("count")->is_int() && obj.value.get("count")->as_i64() == 4);
        EXTENSA_ASSERT(obj.value.get("ratio")->is_double() && std::fabs(obj.value.get("ratio")->as_f64() + 3.25) < 1e-9);
        EXTENSA_ASSERT(obj.value.get("flag")->is_bool() && obj.value.get("flag")->as_bool());
        EXTENSA_ASSERT(obj.value.get("meta")->is_object() && obj.value.get("meta")->get("z")->as_i64() == 1);
        EXTENSA_ASSERT(obj.value.get("items")->is_array() && obj.value.get("items")->as_array().size() == 3);
        EXTENSA_ASSERT(obj.value.get("empty")->is_null());
        EXTENSA_ASSERT(obj.value.get("zip")->is_string() && obj.value.get("zip")->as_string() == "01234");
        EXTENSA_ASSERT(obj.value.get("ver")->is_string() && obj.value.get("ver")->as_string() == "1.");
    }

    // 4. Multiple tool calls + zero-arg tool
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        p.on_text("\n<function=ping>\n</function>\n", evs);
        p.on_tool_close(evs);
        p.on_text("\n", evs);
        p.on_tool_open(evs);
        p.on_text("\n<function=write>\n<parameter=path>\na.txt\n</parameter>\n</function>\n", evs);
        p.on_tool_close(evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.all_valid() && p.tool_count() == 2 && p.completed_calls().size() == 2);
        EXTENSA_ASSERT(p.completed_calls()[0].name == "ping" && p.completed_calls()[0].arguments_json == "{}");
        EXTENSA_ASSERT(p.completed_calls()[1].name == "write" && p.completed_calls()[1].arguments_json == R"({"path":"a.txt"})");
        EXTENSA_ASSERT(collect_stream_json(evs, 0) == "{}");
        EXTENSA_ASSERT(collect_stream_json(evs, 1) == R"({"path":"a.txt"})");
    }

    // 5. Malformed-before-start fallback (raw_text preserved, emitted_any_tool == false)
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        p.on_text("\nnot a valid function tag\n", evs);
        p.on_tool_close(evs);
        p.finish(evs);
        EXTENSA_ASSERT(!p.emitted_any_tool() && !p.all_valid() && p.completed_calls().empty());
        EXTENSA_ASSERT(evs.empty());
        EXTENSA_ASSERT(p.raw_text() == "<tool_call>\nnot a valid function tag\n</tool_call>");
    }

    // 6. Cutoff at finish() mid-string-param (and after a prior completed tool call)
    {
        StreamingToolCallParser p(&schemas);
        std::vector<ToolStreamEvent> evs;
        p.on_tool_open(evs);
        p.on_text("\n<function=ping>\n</function>\n", evs);
        p.on_tool_close(evs);
        p.on_tool_open(evs);
        p.on_text("\n<function=write>\n<parameter=content>\npartial\n</pa", evs);
        p.finish(evs);

        EXTENSA_ASSERT(p.emitted_any_tool() && !p.all_valid() && p.tool_count() == 2);
        EXTENSA_ASSERT(p.completed_calls().size() == 1 && p.completed_calls()[0].name == "ping");
        const std::string trunc_json = collect_stream_json(evs, 1);
        const auto obj = extensa::json::parse(trunc_json);
        EXTENSA_ASSERT_MSG(obj.ok && obj.value.is_object(), trunc_json.c_str());
        EXTENSA_ASSERT(obj.value.get("content")->as_string() == "partial\n</pa");
        bool saw_end_1 = false;
        for (const auto& e : evs) {
            if (e.index == 1 && e.kind == ToolStreamEvent::Kind::ToolEnd) saw_end_1 = true;
        }
        EXTENSA_ASSERT(saw_end_1);
    }

    std::printf("[PASS] streaming_tool_call_parser (live 1B/3B split, CRLF, literal tag, types, multi, zero-arg, fallback, cutoff, UTF-8)\n");
}

void test_tool_choice_runner() {
    using namespace extensa::server;

    // 1. Tokenizer-independent tests: Auto / None / disable_parallel
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::None;
        ToolChoiceRunner runner(spec, nullptr, 248058, 248059);
        EXTENSA_ASSERT(runner.is_active() && !runner.is_constraining());
        EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), 248058));
        EXTENSA_ASSERT(runner.is_token_allowed(runner.state(), 100));
        EXTENSA_ASSERT(!runner.should_stop_after_tool());
    }
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Auto;
        spec.disable_parallel = true;
        ToolChoiceRunner runner(spec, nullptr, 248058, 248059);
        runner.set_activate_after(248069);  // </think>
        EXTENSA_ASSERT(!runner.is_active());
        // </tool_call> inside <think> must NOT trigger saw_first_tool_close!
        EXTENSA_ASSERT(runner.accept_token(248059));
        EXTENSA_ASSERT(!runner.saw_first_tool_close() && !runner.should_stop_after_tool());
        // Accepting </think> activates runner
        EXTENSA_ASSERT(runner.accept_token(248069));
        EXTENSA_ASSERT(runner.is_active() && !runner.should_stop_after_tool());
        // First </tool_call> after activation triggers should_stop_after_tool()
        EXTENSA_ASSERT(runner.accept_token(248059));
        EXTENSA_ASSERT(runner.saw_first_tool_close() && runner.should_stop_after_tool());
    }

    // 2. Real Qwen4Tokenizer tests: Named, Required (multi-tool + prefix overlap), activate_after </think> vs immediate
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[PASS] tool_choice_runner (basic; set EXTENSA_TEST_MODEL_DIR for tokenizer checks)\n");
        return;
    }

    extensa::tokenizer::Qwen4Tokenizer tok;
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    const int32_t tc_open = tok.special_id("<tool_call>");
    const int32_t tc_close = tok.special_id("</tool_call>");
    const int32_t think_end = tok.special_id("</think>");
    EXTENSA_ASSERT(tc_open >= 0 && tc_close >= 0 && think_end >= 0);

    // 2a. Named forced prefix — immediate activation (effort=off)
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Named;
        spec.forced_name = "get_weather";
        spec.disable_parallel = true;
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(-1);
        EXTENSA_ASSERT(runner.is_active() && runner.is_constraining());
        const auto drafts = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!drafts.empty() && drafts[0] == tc_open);
        std::string decoded;
        for (int32_t id : drafts) {
            EXTENSA_ASSERT(runner.is_token_allowed(runner.state(), id));
            EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), id == 10 ? 11 : 10));
            EXTENSA_ASSERT(runner.accept_token(id));
            decoded += tok.decode_token(id);
        }
        EXTENSA_ASSERT(!runner.is_constraining());
        EXTENSA_ASSERT(decoded == "<tool_call>\n<function=get_weather>\n");
        EXTENSA_ASSERT(!runner.should_stop_after_tool());
        EXTENSA_ASSERT(runner.accept_token(tc_close));
        EXTENSA_ASSERT(runner.should_stop_after_tool());
    }

    // 2b. Named forced prefix — deferred activation after </think>
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Named;
        spec.forced_name = "ping";
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(think_end);
        EXTENSA_ASSERT(!runner.is_active() && runner.is_constraining());
        EXTENSA_ASSERT(runner.forced_draft_tokens(8).empty());
        EXTENSA_ASSERT(runner.accept_token(42));
        EXTENSA_ASSERT(!runner.is_active());
        EXTENSA_ASSERT(runner.accept_token(think_end));
        EXTENSA_ASSERT(runner.is_active());
        const auto drafts = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!drafts.empty() && drafts[0] == tc_open);
    }

    // 2c. Required forced prefix + NameSpan constraint + single-match forced suffix + full-vocab selection
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Required;
        spec.allowed_names = {"get_weather", "search", "search_web"};
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(-1);
        const auto pfx = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!pfx.empty() && pfx[0] == tc_open);
        std::string decoded_pfx;
        for (int32_t id : pfx) {
            EXTENSA_ASSERT(runner.accept_token(id));
            decoded_pfx += tok.decode_token(id);
        }
        EXTENSA_ASSERT(decoded_pfx == "<tool_call>\n<function=");
        EXTENSA_ASSERT(runner.is_constraining() && runner.state().phase == ToolChoiceRunner::Phase::NameSpan);
        // Multiple targets match empty name_buf -> no forced draft yet
        EXTENSA_ASSERT(runner.forced_draft_tokens(8).empty());
        // Control tokens and non-matching pieces rejected
        EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), tc_open));
        EXTENSA_ASSERT(!runner.is_token_allowed(runner.state(), tc_close));
        const auto bad_ids = tok.encode("delete", false);
        EXTENSA_ASSERT(!bad_ids.empty() && !runner.is_token_allowed(runner.state(), bad_ids[0]));

        // Test full-vocab selector ignores high-logit invalid token and picks valid name prefix token
        const auto get_ids = tok.encode("get", false);
        EXTENSA_ASSERT(get_ids.size() == 1);
        EXTENSA_ASSERT(runner.is_token_allowed(runner.state(), get_ids[0]));
        std::vector<float> logits(tok.vocab_size(), -10.0f);
        logits[static_cast<size_t>(bad_ids[0])] = 100.0f;
        logits[static_cast<size_t>(get_ids[0])] = 5.0f;
        const int32_t best = runner.select_best_allowed_full_vocab_state(runner.state(), logits.data(), tok.vocab_size());
        EXTENSA_ASSERT(best == get_ids[0]);

        // Accept "get" -> uniquely narrows to "get_weather>", so forced_draft_tokens completes "_weather>"!
        EXTENSA_ASSERT(runner.accept_token(get_ids[0]));
        EXTENSA_ASSERT(runner.is_constraining());
        const auto tail_forced = runner.forced_draft_tokens(16);
        EXTENSA_ASSERT(!tail_forced.empty());
        std::string tail_str;
        for (int32_t id : tail_forced) {
            EXTENSA_ASSERT(runner.accept_token(id));
            tail_str += tok.decode_token(id);
        }
        EXTENSA_ASSERT(tail_str == "_weather>");
        EXTENSA_ASSERT(!runner.is_constraining());
    }

    // 2d. Required with prefix-overlapping names ("search" vs "search_web") + ">\n" completion
    {
        ToolChoiceSpec spec;
        spec.mode = ToolChoiceMode::Required;
        spec.allowed_names = {"search", "search_web"};
        ToolChoiceRunner runner(spec, &tok, tc_open, tc_close);
        runner.set_activate_after(-1);
        for (int32_t id : runner.forced_draft_tokens(16)) EXTENSA_ASSERT(runner.accept_token(id));
        const auto search_ids = tok.encode("search", false);
        for (int32_t id : search_ids) EXTENSA_ASSERT(runner.accept_token(id));
        // Still ambiguous between "search>" and "search_web>"
        EXTENSA_ASSERT(runner.is_constraining());
        EXTENSA_ASSERT(runner.forced_draft_tokens(8).empty());
        const auto gt_nl = tok.encode(">\n", false);
        EXTENSA_ASSERT(!gt_nl.empty());
        // Accepting ">\n" (or ">") closes "search>" and exits constraining!
        for (int32_t id : gt_nl) {
            if (runner.is_constraining()) EXTENSA_ASSERT(runner.accept_token(id));
        }
        EXTENSA_ASSERT(!runner.is_constraining());
    }

    std::printf("[PASS] tool_choice_runner (Named, Required, NameSpan, overlap, </think> defer, disable_parallel, full-vocab)\n");
}

void test_anthropic_protocol() {
    using namespace extensa::server;

    AnthropicDefaults defs;
    defs.model_id = "extensa-qwen4";
    defs.reasoning_effort = "low";
    defs.temperature = 0.7f;
    defs.top_p = 0.95f;
    defs.top_k = 40;

    AnthropicRequest req;
    std::string etype, emsg;

    // 1. Validation errors: missing/non-positive max_tokens, missing/empty messages
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"messages":[{"role":"user","content":"hi"}]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(etype == "invalid_request_error");
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":0,"messages":[{"role":"user","content":"hi"}]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":-5,"messages":[{"role":"user","content":"hi"}]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":16,"messages":[]})", defs, req, etype, emsg));
    EXTENSA_ASSERT(!parse_anthropic_messages_request(R"({"max_tokens":16,"messages":[{"role":"system","content":"x"}]})", defs, req, etype, emsg));

    // 2. system string & block array + thinking modes + output_config.effort
    {
        const std::string body = R"({
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "system": "Be concise.",
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.model == "claude-sonnet-4-5" && req.max_tokens == 512);
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "off");  // disabled wins over output_config.effort
        EXTENSA_ASSERT(req.messages.size() == 2 && req.messages[0].role == "system" && req.messages[0].content == "Be concise.");
    }
    {
        const std::string body = R"({
            "max_tokens": 256,
            "system": [
                {"type": "text", "text": "Part 1.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Part 2."}
            ],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.model == "extensa-qwen4");
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "low");
        EXTENSA_ASSERT(req.messages.size() == 2 && req.messages[0].content == "Part 1.\n\nPart 2.");
    }
    {
        const std::string body = R"({
            "max_tokens": 256,
            "thinking": {"type": "enabled", "budget_tokens": 24000},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "xhigh");
    }
    {
        const std::string body = R"({
            "max_tokens": 256,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": "Hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "low");
    }

    // 3. Full multi-turn tool_use (ordered object input) + tool_result mixed with user text + tools + tool_choice
    {
        const std::string body = R"({
            "model": "claude-opus-4-6",
            "max_tokens": 1024,
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 20,
            "stream": true,
            "stop_sequences": ["STOP1", "STOP2"],
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get weather",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "z_city": {"type": "string"},
                            "a_days": {"type": "integer"}
                        },
                        "required": ["z_city"]
                    }
                }
            ],
            "tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true},
            "messages": [
                {"role": "user", "content": "Weather in Istanbul?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Need weather tool."},
                    {"type": "redacted_thinking", "data": "abc"},
                    {"type": "text", "text": "Checking..."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"z_city": "Istanbul", "a_days": 3}}
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": "Also check tomorrow."},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": false, "content": [
                        {"type": "text", "text": "Sunny 22C"},
                        {"type": "text", "text": "Wind 5kt"}
                    ]}
                ]}
            ]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.stream && req.stop_sequences.size() == 2 && req.stop_sequences[0] == "STOP1");
        EXTENSA_ASSERT(req.tool_choice.type == AnthropicToolChoiceType::Tool &&
                       req.tool_choice.name == "get_weather" && req.tool_choice.disable_parallel_tool_use);
        EXTENSA_ASSERT(req.tool_names.size() == 1 && req.tool_names[0] == "get_weather");
        EXTENSA_ASSERT(req.chat_opts.tools.size() == 1);
        // Key order in input_schema preserved ("z_city" before "a_days")
        EXTENSA_ASSERT(req.chat_opts.tools[0].find("\"z_city\"") < req.chat_opts.tools[0].find("\"a_days\""));
        EXTENSA_ASSERT(req.tool_schemas.at("get_weather").at("z_city") == ParamType::String);
        EXTENSA_ASSERT(req.tool_schemas.at("get_weather").at("a_days") == ParamType::Integer);

        // Messages: user, assistant, tool (emitted before interleaved user text!), user
        EXTENSA_ASSERT(req.messages.size() == 4);
        EXTENSA_ASSERT(req.messages[1].role == "assistant" &&
                       req.messages[1].reasoning_content == "Need weather tool." &&
                       req.messages[1].content == "Checking..." &&
                       req.messages[1].tool_calls.size() == 1 &&
                       req.messages[1].tool_calls[0].id == "toolu_1" &&
                       req.messages[1].tool_calls[0].args.size() == 2 &&
                       req.messages[1].tool_calls[0].args[0].first == "z_city" &&
                       req.messages[1].tool_calls[0].args[0].second == "Istanbul" &&
                       req.messages[1].tool_calls[0].args[1].first == "a_days" &&
                       req.messages[1].tool_calls[0].args[1].second == "3");
        EXTENSA_ASSERT(req.messages[2].role == "tool" && req.messages[2].tool_call_id == "toolu_1" &&
                       req.messages[2].content == "Sunny 22C\nWind 5kt");
        EXTENSA_ASSERT(req.messages[3].role == "user" && req.messages[3].content == "Also check tomorrow.");
    }

    // 4. tool_choice none / any / validation errors
    {
        const std::string tc_none = R"({
            "max_tokens": 32,
            "tools": [{"name":"t","input_schema":{"type":"object"}}],
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(tc_none, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.tool_choice.type == AnthropicToolChoiceType::None);
        EXTENSA_ASSERT(req.chat_opts.tools.empty() && req.tool_names.empty());

        const std::string tc_any_ok = R"({
            "max_tokens": 32,
            "tools": [{"name":"t","input_schema":{"type":"object"}}],
            "tool_choice": {"type": "any"},
            "messages": [{"role": "user", "content": "hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(tc_any_ok, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.tool_choice.type == AnthropicToolChoiceType::Any);

        // Errors: any with no tools, tool with unknown name
        EXTENSA_ASSERT(!parse_anthropic_messages_request(
            R"({"max_tokens":32,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"hi"}]})",
            defs, req, etype, emsg));
        EXTENSA_ASSERT(!parse_anthropic_messages_request(
            R"({"max_tokens":32,"tools":[{"name":"t","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"missing"},"messages":[{"role":"user","content":"hi"}]})",
            defs, req, etype, emsg));
    }

    // 5. Non-streaming JSON response + error JSON formatting
    {
        const std::string err_json = format_anthropic_error("authentication_error", "bad key");
        const auto ep = extensa::json::parse(err_json);
        EXTENSA_ASSERT(ep.ok && ep.value.get("type")->as_string() == "error" &&
                       ep.value.get("error")->get("type")->as_string() == "authentication_error" &&
                       ep.value.get("error")->get("message")->as_string() == "bad key");

        AnthropicResponseData resp;
        resp.id = "msg_test_1";
        resp.model = "extensa-qwen4";
        resp.thinking = "Let me check.";
        resp.text = "Calling tool.";
        resp.tool_uses.push_back({"toolu_0", "get_weather", R"({"city":"Istanbul","days":3})"});
        resp.stop_reason = "tool_use";
        resp.usage = {120, 45, 80, 0};

        const std::string json_str = format_anthropic_response(resp);
        const auto rp = extensa::json::parse(json_str);
        EXTENSA_ASSERT_MSG(rp.ok && rp.value.is_object(), json_str.c_str());
        EXTENSA_ASSERT(rp.value.get("id")->as_string() == "msg_test_1");
        EXTENSA_ASSERT(rp.value.get("type")->as_string() == "message");
        EXTENSA_ASSERT(rp.value.get("role")->as_string() == "assistant");
        EXTENSA_ASSERT(rp.value.get("stop_reason")->as_string() == "tool_use");
        EXTENSA_ASSERT(rp.value.get("stop_sequence")->is_null());
        const auto& content = rp.value.get("content")->as_array();
        EXTENSA_ASSERT(content.size() == 3);
        EXTENSA_ASSERT(content[0].get("type")->as_string() == "thinking" && content[0].get("thinking")->as_string() == "Let me check.");
        EXTENSA_ASSERT(content[1].get("type")->as_string() == "text" && content[1].get("text")->as_string() == "Calling tool.");
        EXTENSA_ASSERT(content[2].get("type")->as_string() == "tool_use" &&
                       content[2].get("id")->as_string() == "toolu_0" &&
                       content[2].get("name")->as_string() == "get_weather" &&
                       content[2].get("input")->is_object() &&
                       content[2].get("input")->get("city")->as_string() == "Istanbul" &&
                       content[2].get("input")->get("days")->as_i64() == 3);
        EXTENSA_ASSERT(rp.value.get("usage")->get("input_tokens")->as_i64() == 120 &&
                       rp.value.get("usage")->get("output_tokens")->as_i64() == 45 &&
                       rp.value.get("usage")->get("cache_read_input_tokens")->as_i64() == 80);
    }

    // 6. Full AnthropicSseFormatter event sequence
    {
        AnthropicSseFormatter sse;
        std::string stream_out;
        stream_out += sse.message_start("msg_sse_1", "extensa-qwen4", {100, 0, 50, 0});
        stream_out += sse.thinking_delta("Step 1. ");
        stream_out += sse.thinking_delta("Step 2.");
        stream_out += sse.text_delta("Hello ");
        stream_out += sse.text_delta("world");
        stream_out += sse.tool_use_start("toolu_0", "get_weather");
        stream_out += sse.tool_use_delta("{\"city\":");
        stream_out += sse.tool_use_delta("\"Istanbul\"}");
        stream_out += sse.close_current_block();
        stream_out += sse.finish("tool_use", {100, 33, 50, 0});

        // Parse every SSE frame ("event: X\ndata: Y\n\n")
        struct Frame { std::string event; extensa::json::Value data; };
        std::vector<Frame> frames;
        size_t pos = 0;
        while (pos < stream_out.size()) {
            const size_t sep = stream_out.find("\n\n", pos);
            EXTENSA_ASSERT(sep != std::string::npos);
            const std::string block = stream_out.substr(pos, sep - pos);
            pos = sep + 2;
            const size_t nl = block.find('\n');
            EXTENSA_ASSERT(nl != std::string::npos);
            EXTENSA_ASSERT(block.rfind("event: ", 0) == 0);
            EXTENSA_ASSERT(block.substr(nl + 1, 6) == "data: ");
            const std::string ev_name = block.substr(7, nl - 7);
            const std::string data_str = block.substr(nl + 7);
            const auto jp = extensa::json::parse(data_str);
            EXTENSA_ASSERT_MSG(jp.ok && jp.value.is_object(), data_str.c_str());
            EXTENSA_ASSERT(jp.value.get("type")->as_string() == ev_name);
            frames.push_back({ev_name, jp.value});
        }

        // Exact expected event sequence:
        // 0: message_start
        // 1: content_block_start (idx 0, thinking)
        // 2: content_block_delta (idx 0, thinking_delta)
        // 3: content_block_delta (idx 0, thinking_delta)
        // 4: content_block_stop  (idx 0)
        // 5: content_block_start (idx 1, text)
        // 6: content_block_delta (idx 1, text_delta)
        // 7: content_block_delta (idx 1, text_delta)
        // 8: content_block_stop  (idx 1)
        // 9: content_block_start (idx 2, tool_use)
        // 10: content_block_delta (idx 2, input_json_delta)
        // 11: content_block_delta (idx 2, input_json_delta)
        // 12: content_block_stop  (idx 2)
        // 13: message_delta (stop_reason="tool_use", output_tokens=33)
        // 14: message_stop
        EXTENSA_ASSERT(frames.size() == 15);
        EXTENSA_ASSERT(frames[0].event == "message_start" &&
                       frames[0].data.get("message")->get("id")->as_string() == "msg_sse_1");
        EXTENSA_ASSERT(frames[1].event == "content_block_start" && frames[1].data.get("index")->as_i64() == 0 &&
                       frames[1].data.get("content_block")->get("type")->as_string() == "thinking");
        EXTENSA_ASSERT(frames[2].event == "content_block_delta" && frames[2].data.get("delta")->get("type")->as_string() == "thinking_delta");
        EXTENSA_ASSERT(frames[4].event == "content_block_stop" && frames[4].data.get("index")->as_i64() == 0);
        EXTENSA_ASSERT(frames[5].event == "content_block_start" && frames[5].data.get("index")->as_i64() == 1 &&
                       frames[5].data.get("content_block")->get("type")->as_string() == "text");
        EXTENSA_ASSERT(frames[8].event == "content_block_stop" && frames[8].data.get("index")->as_i64() == 1);
        EXTENSA_ASSERT(frames[9].event == "content_block_start" && frames[9].data.get("index")->as_i64() == 2 &&
                       frames[9].data.get("content_block")->get("type")->as_string() == "tool_use" &&
                       frames[9].data.get("content_block")->get("id")->as_string() == "toolu_0");
        EXTENSA_ASSERT(frames[10].event == "content_block_delta" &&
                       frames[10].data.get("delta")->get("type")->as_string() == "input_json_delta" &&
                       frames[10].data.get("delta")->get("partial_json")->as_string() == "{\"city\":");
        EXTENSA_ASSERT(frames[12].event == "content_block_stop" && frames[12].data.get("index")->as_i64() == 2);
        EXTENSA_ASSERT(frames[13].event == "message_delta" &&
                       frames[13].data.get("delta")->get("stop_reason")->as_string() == "tool_use" &&
                       frames[13].data.get("delta")->get("stop_sequence")->is_null() &&
                       frames[13].data.get("usage")->get("output_tokens")->as_i64() == 33);
        EXTENSA_ASSERT(frames[14].event == "message_stop");
        EXTENSA_ASSERT(!sse.has_open_block() && sse.next_block_index() == 3);

        // Verify stop_sequence serialization in finish()
        AnthropicSseFormatter sse2;
        const std::string fin = sse2.finish("stop_sequence", {10, 5, 0, 0}, "END_TAG", true);
        EXTENSA_ASSERT(fin.find("\"stop_sequence\":\"END_TAG\"") != std::string::npos);
    }

    std::printf("[PASS] anthropic_protocol (parse, thinking/effort, tool_use/tool_result, tool_choice, JSON & SSE formatter)\n");
}

void test_http_transport_helpers() {
    using namespace extensa::server;

    // 1. Transfer-Encoding: chunked decoder (multi-chunk, hex upper/lower, extensions, trailers, malformed, size cap)
    {
        std::string out, err;
        size_t consumed = 0;
        const std::string raw =
            "5;ext=1\r\nHello\r\n"
            "a\r\n, chunked \r\n"
            "6\r\nworld!\r\n"
            "0\r\nX-Trailer: ok\r\n\r\n";
        const auto st = decode_chunked_body(raw, out, 1024, &consumed, &err);
        EXTENSA_ASSERT_MSG(st == HttpReadStatus::Ok, err.c_str());
        EXTENSA_ASSERT(out == "Hello, chunked world!" && consumed == raw.size());

        // Zero-length body
        EXTENSA_ASSERT(decode_chunked_body("0\r\n\r\n", out, 1024, &consumed) == HttpReadStatus::Ok &&
                       out.empty() && consumed == 5);
        // Incomplete cases
        EXTENSA_ASSERT(decode_chunked_body("5\r\nHel", out, 1024) == HttpReadStatus::Incomplete);
        EXTENSA_ASSERT(decode_chunked_body("5\r\nHello\r", out, 1024) == HttpReadStatus::Incomplete);
        EXTENSA_ASSERT(decode_chunked_body("0\r\n", out, 1024) == HttpReadStatus::Incomplete);
        // Malformed cases
        EXTENSA_ASSERT(decode_chunked_body("zz\r\nhi\r\n0\r\n\r\n", out, 1024) == HttpReadStatus::BadRequest);
        EXTENSA_ASSERT(decode_chunked_body("5\r\nHelloXX0\r\n\r\n", out, 1024) == HttpReadStatus::BadRequest);
        // PayloadTooLarge (normal + overflow guard)
        EXTENSA_ASSERT(decode_chunked_body("10\r\n0123456789abcdef\r\n0\r\n\r\n", out, 8) == HttpReadStatus::PayloadTooLarge);
        EXTENSA_ASSERT(decode_chunked_body("ffffffffffffffff\r\n", out, 1024) == HttpReadStatus::PayloadTooLarge);
    }

    // 2. parse_http_headers & is_http_authorized (x-api-key + Bearer)
    {
        HttpRequest req;
        std::string err;
        const std::string hdrs =
            "POST /v1/messages?beta=true HTTP/1.1\r\n"
            "Host: 127.0.0.1:8087\r\n"
            "X-Api-Key: secret-123\r\n"
            "Anthropic-Version: 2023-06-01\r\n"
            "Anthropic-Beta: prompt-caching-2024-07-31\r\n"
            "Transfer-Encoding: gzip, chunked\r\n"
            "Expect: 100-continue";
        EXTENSA_ASSERT_MSG(parse_http_headers(hdrs, req, &err), err.c_str());
        EXTENSA_ASSERT(req.method == "POST" && req.path == "/v1/messages" && req.http_version == "HTTP/1.1");
        EXTENSA_ASSERT(req.x_api_key == "secret-123" && req.anthropic_version == "2023-06-01" &&
                       req.anthropic_beta == "prompt-caching-2024-07-31");
        EXTENSA_ASSERT(req.chunked && req.expect_continue);

        ServerConfig cfg;
        EXTENSA_ASSERT(is_http_authorized(req, cfg));  // auth off
        cfg.api_key = "secret-123";
        EXTENSA_ASSERT(is_http_authorized(req, cfg));  // x-api-key match
        req.x_api_key = "secret-124";
        EXTENSA_ASSERT(!is_http_authorized(req, cfg));
        req.authorization = "bearer secret-123";
        EXTENSA_ASSERT(is_http_authorized(req, cfg));  // Bearer match (case-insensitive scheme)
        req.authorization = "Bearer secret-12";
        EXTENSA_ASSERT(!is_http_authorized(req, cfg));

        // Malformed headers
        HttpRequest bad;
        EXTENSA_ASSERT(!parse_http_headers("BADLINE", bad));
        EXTENSA_ASSERT(!parse_http_headers("POST /x HTTP/1.1\r\nContent-Length: abc", bad));
        EXTENSA_ASSERT(!parse_http_headers("POST /x HTTP/1.1\r\nContent-Length: 5\r\nContent-Length: 6", bad));
    }

    // 3. Socketpair tests: Expect: 100-continue, chunked read_http_request, 413 without 100-continue, is_client_disconnected
    {
        socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
        EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
        EXTENSA_ASSERT(!is_client_disconnected(fds[0]));

        std::string continue_reply;
        std::thread cli([&]() {
            const std::string h =
                "POST /v1/messages HTTP/1.1\r\n"
                "Content-Length: 13\r\n"
                "Expect: 100-continue\r\n\r\n";
            EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], h.data(), h.size()) ==
                           static_cast<extensa::compat::ssize_t>(h.size()));
            char buf[64]{};
            const extensa::compat::ssize_t n = extensa::compat::socket_recv(fds[1], buf, sizeof(buf), 0);
            if (n > 0) continue_reply.assign(buf, static_cast<size_t>(n));
            const std::string body = "{\"hello\":123}";
            EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], body.data(), body.size()) ==
                           static_cast<extensa::compat::ssize_t>(body.size()));
        });
        HttpRequest req;
        std::string err;
        const auto st = read_http_request(fds[0], req, /*idle_timeout_ms=*/5000, /*max_body_bytes=*/1024, &err);
        cli.join();
        EXTENSA_ASSERT_MSG(st == HttpReadStatus::Ok, err.c_str());
        EXTENSA_ASSERT(continue_reply == "HTTP/1.1 100 Continue\r\n\r\n");
        EXTENSA_ASSERT(req.body == "{\"hello\":123}");
        extensa::compat::close_socket(fds[1]);
        EXTENSA_ASSERT(is_client_disconnected(fds[0]));
        extensa::compat::close_socket(fds[0]);
    }
    {
        // Oversized Content-Length + Expect: 100-continue -> immediate PayloadTooLarge without sending 100 Continue
        socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
        EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
        const std::string h =
            "POST /v1/messages HTTP/1.1\r\n"
            "Content-Length: 2048\r\n"
            "Expect: 100-continue\r\n\r\n";
        EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], h.data(), h.size()) ==
                       static_cast<extensa::compat::ssize_t>(h.size()));
        HttpRequest req;
        const auto st = read_http_request(fds[0], req, /*idle_timeout_ms=*/2000, /*max_body_bytes=*/128);
        EXTENSA_ASSERT(st == HttpReadStatus::PayloadTooLarge && req.path == "/v1/messages");
        extensa::compat::close_socket(fds[0]);
        extensa::compat::close_socket(fds[1]);
    }
    {
        // Chunked request streamed in tiny pieces over socketpair
        socket_t fds[2] = {kInvalidSocket, kInvalidSocket};
        EXTENSA_ASSERT(extensa::compat::create_socket_pair(fds));
        std::thread cli([&]() {
            const std::string full =
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Transfer-Encoding: chunked\r\n\r\n"
                "4\r\n{\"a\"\r\n"
                "3\r\n:1}\r\n"
                "0\r\n\r\n";
            for (size_t i = 0; i < full.size(); i += 5) {
                const size_t n = std::min<size_t>(5, full.size() - i);
                EXTENSA_ASSERT(extensa::compat::socket_send(fds[1], full.data() + i, n) ==
                               static_cast<extensa::compat::ssize_t>(n));
            }
        });
        HttpRequest req;
        const auto st = read_http_request(fds[0], req, /*idle_timeout_ms=*/5000, /*max_body_bytes=*/1024);
        cli.join();
        EXTENSA_ASSERT(st == HttpReadStatus::Ok && req.chunked && req.body == "{\"a\":1}");
        extensa::compat::close_socket(fds[0]);
        extensa::compat::close_socket(fds[1]);
    }

    // 4. StopSequenceFilter::matched() / matched_stop()
    {
        StopSequenceFilter sf({"STOP_B", "STOP_A"});
        EXTENSA_ASSERT(!sf.matched());
        std::string emit;
        EXTENSA_ASSERT(!sf.push("hello ST", emit) && emit == "hello ");
        EXTENSA_ASSERT(sf.push("OP_A world", emit) && emit.empty());
        EXTENSA_ASSERT(sf.matched() && sf.matched_stop() == "STOP_A");
    }

    std::printf("[PASS] http_transport_helpers (chunked, auth Bearer+x-api-key, 100-continue, 413, disconnect, stop_filter)\n");
}

void test_p1_cpu_topology_physical_cores() {
    using namespace extensa::ops;

    // 1. CPU list string parsing
    {
        EXTENSA_ASSERT(parse_cpu_list_string("").empty());
        EXTENSA_ASSERT((parse_cpu_list_string("0") == std::vector<uint32_t>{0}));
        EXTENSA_ASSERT((parse_cpu_list_string("0,8\n") == std::vector<uint32_t>{0, 8}));
        EXTENSA_ASSERT((parse_cpu_list_string("0-5") == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
        EXTENSA_ASSERT((parse_cpu_list_string("0, 2-4, 7-8\r\n") == std::vector<uint32_t>{0, 2, 3, 4, 7, 8}));
    }

    // 2. Non-hybrid 8C/16T AMD Ryzen 5700G (sibling pairs (0,8)..(7,15))
    {
        std::vector<std::vector<uint32_t>> sibs(16);
        for (uint32_t c = 0; c < 8; ++c) {
            sibs[c] = {c, c + 8};
            sibs[c + 8] = {c, c + 8};
        }
        const auto plan = build_cpu_topology_plan(16, {}, {}, sibs);
        EXTENSA_ASSERT((plan.physical_cpus == std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
        EXTENSA_ASSERT(plan.default_threads == 8u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 16u);
        for (uint32_t i = 0; i < 8; ++i) EXTENSA_ASSERT(plan.all_cpus[i] == i);
    }

    // 3. Non-hybrid 8C/16T interleaved SMT (sibling pairs (0,1), (2,3), ..., (14,15))
    {
        std::vector<std::vector<uint32_t>> sibs(16);
        for (uint32_t c = 0; c < 16; c += 2) {
            sibs[c] = {c, c + 1};
            sibs[c + 1] = {c, c + 1};
        }
        const auto plan = build_cpu_topology_plan(16, {}, {}, sibs);
        EXTENSA_ASSERT((plan.physical_cpus == std::vector<uint32_t>{0, 2, 4, 6, 8, 10, 12, 14}));
        EXTENSA_ASSERT(plan.default_threads == 8u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 16u);
    }

    // 4. Non-hybrid 6C/12T Intel i5-10500H (sibling pairs (0,6)..(5,11))
    {
        std::vector<std::vector<uint32_t>> sibs(12);
        for (uint32_t c = 0; c < 6; ++c) {
            sibs[c] = {c, c + 6};
            sibs[c + 6] = {c, c + 6};
        }
        const auto plan = build_cpu_topology_plan(12, {}, {}, sibs);
        EXTENSA_ASSERT((plan.physical_cpus == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}));
        EXTENSA_ASSERT(plan.default_threads == 6u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 12u);
    }

    // 5. Intel hybrid Core Ultra 7 255H (6P + 8E + 2 LP-E, no HT)
    {
        const auto p = parse_cpu_list_string("0-5");
        const auto e = parse_cpu_list_string("6-13");
        std::vector<std::vector<uint32_t>> sibs(16);
        for (uint32_t c = 0; c < 16; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(16, p, e, sibs);
        EXTENSA_ASSERT(plan.physical_cpus.size() == 14u);
        EXTENSA_ASSERT(plan.default_threads == 14u);
        EXTENSA_ASSERT(plan.all_cpus.size() == 16u);
        // LP-E cores 14, 15 must appear last (outside physical_cpus)
        EXTENSA_ASSERT(plan.all_cpus[14] == 14u && plan.all_cpus[15] == 15u);
    }

    // 6. Intel hybrid with HT P-cores (8P/16T + 16E = 24 physical, hw=32)
    {
        const auto p = parse_cpu_list_string("0-15");
        const auto e = parse_cpu_list_string("16-31");
        std::vector<std::vector<uint32_t>> sibs(32);
        for (uint32_t c = 0; c < 16; c += 2) {
            sibs[c] = {c, c + 1};
            sibs[c + 1] = {c, c + 1};
        }
        for (uint32_t c = 16; c < 32; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(32, p, e, sibs);
        EXTENSA_ASSERT(plan.physical_cpus.size() == 24u);
        EXTENSA_ASSERT(plan.physical_cpus[0] == 0u && plan.physical_cpus[1] == 2u && plan.physical_cpus[7] == 14u);
        EXTENSA_ASSERT(plan.physical_cpus[8] == 16u);
        EXTENSA_ASSERT(plan.default_threads == 16u);  // capped sanely at 16
        EXTENSA_ASSERT(plan.all_cpus.size() == 32u);
    }

    // 7. Non-SMT non-hybrid 8C/8T leaves 1 core OS/CUDA headroom
    {
        std::vector<std::vector<uint32_t>> sibs(8);
        for (uint32_t c = 0; c < 8; ++c) sibs[c] = {c};
        const auto plan = build_cpu_topology_plan(8, {}, {}, sibs);
        EXTENSA_ASSERT(plan.physical_cpus.size() == 8u);
        EXTENSA_ASSERT(plan.default_threads == 7u);
    }

    // 8. Live host discovery & CpuNvfp4Pool default vs explicit override
    {
        const auto live = discover_cpu_topology();
        EXTENSA_ASSERT(live.default_threads >= 1u && live.default_threads <= live.all_cpus.size());
        CpuNvfp4Pool pool;
        pool.init(0);
        EXTENSA_ASSERT(pool.num_threads() == live.default_threads);
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        pool.init(hw);
        EXTENSA_ASSERT(pool.num_threads() == hw);
        pool.shutdown();
    }

    std::printf("[PASS] p1_cpu_topology_physical_cores (SMT sibling dedup, hybrid P+E, headroom, override)\n");
}

void test_p1_iouring_timeout_and_pread_fallback() {
    using namespace extensa;

    const std::string tmp_path =
        (std::filesystem::temp_directory_path() /
         ("extensa-test-iouring-fallback-" + std::to_string(compat::current_pid()) + ".bin"))
            .string();
    constexpr size_t kFileBytes = 65536u;
    std::vector<uint8_t> ref(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i) {
        ref[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 5));
    }
    {
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        EXTENSA_ASSERT(f != nullptr);
        EXTENSA_ASSERT(std::fwrite(ref.data(), 1, ref.size(), f) == ref.size());
        std::fclose(f);
    }

    const char* prev_env = std::getenv("EXTENSA_IOURING_TIMEOUT_MS");
    const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
    const bool had_env = (prev_env != nullptr);
    auto restore_env = [&]() {
        if (had_env) {
            compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", saved_env.c_str());
        } else {
            compat::unset_env("EXTENSA_IOURING_TIMEOUT_MS");
        }
    };

    auto build_requests = [&](std::vector<IoReadReq>& reqs, std::vector<std::vector<uint8_t>>& bufs) {
        // 24 spans (> queue_depth=16) mixing aligned, unaligned, and 4 KiB-boundary-crossing reads
        const std::pair<uint64_t, uint32_t> spans[] = {
            {0, 128},      {13, 128},     {4090, 128},   {4096, 256},
            {8191, 512},   {12000, 128},  {16384, 4096}, {20479, 128},
            {24576, 64},   {28670, 1024}, {32768, 128},  {36000, 777},
            {40950, 200},  {45056, 128},  {49152, 5000}, {55000, 128},
            {57344, 256},  {60000, 128},  {61430, 300},  {62000, 128},
            {63000, 128},  {64000, 512},  {65000, 400},  {65408, 128},
        };
        reqs.clear();
        bufs.clear();
        bufs.resize(std::size(spans));
        for (size_t i = 0; i < std::size(spans); ++i) {
            bufs[i].assign(spans[i].second, 0xA5u);
            reqs.push_back(IoReadReq{0u, spans[i].first, spans[i].second, bufs[i].data()});
        }
    };
    auto verify_buffers = [&](const std::vector<IoReadReq>& reqs, const std::vector<std::vector<uint8_t>>& bufs) {
        for (size_t i = 0; i < reqs.size(); ++i) {
            EXTENSA_ASSERT(std::memcmp(bufs[i].data(), ref.data() + reqs[i].file_offset, reqs[i].nbytes) == 0);
        }
    };

    std::string err;

    // A. Happy path with configured env timeout
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "5000");
    {
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, /*use_direct_io=*/false, err), err.c_str());
        EXTENSA_ASSERT(io.timeout_ms() == 5000u);
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(!io.used_pread_fallback() && io.pread_fallback_events() == 0u);
        verify_buffers(reqs, bufs);
    }

    // B. Timeout -> pread() fallback (buffered) + subsequent calls stay on pread()
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "0");
    {
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, /*use_direct_io=*/false, err), err.c_str());
        EXTENSA_ASSERT(io.timeout_ms() == 0u);
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
        verify_buffers(reqs, bufs);

        // Second call uses pread() directly with byte-exact parity
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
        verify_buffers(reqs, bufs);
    }

    // C. Timeout -> pread() fallback (O_DIRECT if supported by temp dir, else buffered)
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "0");
    {
        IoUringStore io;
        EXTENSA_ASSERT_MSG(io.init({tmp_path}, 16, /*use_direct_io=*/true, err), err.c_str());
        std::vector<IoReadReq> reqs;
        std::vector<std::vector<uint8_t>> bufs;
        build_requests(reqs, bufs);
        EXTENSA_ASSERT_MSG(io.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
        verify_buffers(reqs, bufs);
    }

#ifndef _WIN32
    // D. Genuine stalled kernel CQE on an empty pipe times out in ~50 ms instead of hanging forever
    compat::set_env("EXTENSA_IOURING_TIMEOUT_MS", "50");
    {
        int pfd[2] = {-1, -1};
        EXTENSA_ASSERT(::pipe(pfd) == 0);
        const std::string fd_path = "/proc/self/fd/" + std::to_string(pfd[0]);
        IoUringStore io;
        if (io.init({fd_path}, 16, /*use_direct_io=*/false, err)) {
            uint8_t dst[16]{};
            IoReadReq req{0u, 0u, 16u, dst};
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = io.read_batch(&req, 1, err);
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            EXTENSA_ASSERT(!ok);  // pipe pread returns ESPIPE after timeout
            EXTENSA_ASSERT(io.used_pread_fallback() && io.pread_fallback_events() == 1u);
            EXTENSA_ASSERT(elapsed_ms >= 30.0 && elapsed_ms < 2000.0);
        }
        ::close(pfd[0]);
        ::close(pfd[1]);
    }
#endif

    restore_env();
    std::filesystem::remove(tmp_path);
    std::printf("[PASS] p1_iouring_timeout_and_pread_fallback (happy path, 0ms fallback buffered+direct, 50ms stalled pipe)\n");
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_p1_ple_cache_layout() {
    using namespace extensa::models::qwen4_moe;

    // Clamping and power-of-2 floor rounding across [0 .. 1024] MiB
    struct Case {
        uint32_t req_mb;
        uint32_t exp_mb;
        uint32_t exp_entries;
        uint32_t exp_shift;
    };
    const Case cases[] = {
        {0, 1, 8192, 51},
        {1, 1, 8192, 51},
        {2, 2, 16384, 50},
        {3, 2, 16384, 50},
        {7, 4, 32768, 49},
        {8, 8, 65536, 48},
        {12, 8, 65536, 48},
        {16, 16, 131072, 47},
        {48, 32, 262144, 46},
        {64, 64, 524288, 45},
        {200, 128, 1048576, 44},
        {256, 256, 2097152, 43},
        {1024, 256, 2097152, 43},
    };
    for (const auto& c : cases) {
        const PleCacheLayout lay = compute_ple_cache_layout(c.req_mb);
        EXTENSA_ASSERT(lay.cache_mb == c.exp_mb);
        EXTENSA_ASSERT(lay.entries == c.exp_entries);
        EXTENSA_ASSERT((lay.entries & (lay.entries - 1u)) == 0u);
        EXTENSA_ASSERT(lay.mask == lay.entries - 1u);
        EXTENSA_ASSERT(lay.hash_shift == c.exp_shift);

        // Verify indexing covers both lower and upper halves of the table (no truncated hash bits!)
        uint32_t upper_hits = 0;
        for (uint64_t gid = 0; gid < 4096u; ++gid) {
            const uint32_t idx = lay.index(gid * 97u + 13u);
            EXTENSA_ASSERT(idx < lay.entries);
            if (idx >= (lay.entries >> 1)) ++upper_hits;
        }
        EXTENSA_ASSERT(upper_hits > 1500u && upper_hits < 2600u);
    }

    // Verify default 8 MiB matches legacy ((gid * golden) >> 48) & 65535 bit-for-bit
    const PleCacheLayout def = compute_ple_cache_layout(PleCacheLayout::kDefaultMb);
    for (uint64_t gid = 0; gid < 10000u; ++gid) {
        const uint32_t legacy = static_cast<uint32_t>((gid * 0x9E3779B97F4A7C15ull) >> 48) & 65535u;
        EXTENSA_ASSERT(def.index(gid) == legacy);
    }

    std::printf("[PASS] p1_ple_cache_layout (power-of-2 rounding 1..256 MiB, full-width hash shift & mask)\n");
}
#endif  // EXTENSA_MODEL_QWEN4_MOE

void test_platform_compat_and_async_store() {
    using namespace extensa;

    // 1. Aligned allocation (4 KiB and 2 MiB)
    void* p4k = compat::aligned_alloc_bytes(4096, 16384);
    EXTENSA_ASSERT(p4k != nullptr && (reinterpret_cast<uintptr_t>(p4k) % 4096u) == 0);
    std::memset(p4k, 0xA5, 16384);
    compat::aligned_free_bytes(p4k);

    void* p2m = compat::aligned_alloc_bytes(2ull << 20, 4ull << 20);
    EXTENSA_ASSERT(p2m != nullptr && (reinterpret_cast<uintptr_t>(p2m) % (2ull << 20)) == 0);
    compat::advise_hugepage(p2m, 4ull << 20);
    compat::aligned_free_bytes(p2m);

    // 2. Host memory and disk space queries
    uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
    compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
    EXTENSA_ASSERT(mem_tot > 0 && mem_avail > 0);

    const auto tmp_dir = std::filesystem::temp_directory_path();
    uint64_t free_disk = 0;
    EXTENSA_ASSERT(compat::query_free_disk_bytes(tmp_dir.string().c_str(), free_disk));
    EXTENSA_ASSERT(free_disk > 0);

    // 3. IoUringStore (io_uring on Linux, IOCP on Windows): unaligned multi-read batch + EOF tail read
    const auto tmp_file = tmp_dir / "extensa_async_store_test.bin";
    constexpr size_t kFileBytes = 65536u + 333u;  // Deliberately non-sector-aligned EOF!
    std::vector<uint8_t> golden(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i) {
        golden[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    {
        std::ofstream ofs(tmp_file, std::ios::binary | std::ios::trunc);
        EXTENSA_ASSERT(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(golden.data()), static_cast<std::streamsize>(golden.size()));
        EXTENSA_ASSERT(ofs.good());
    }

    const uint64_t offsets[] = {0u, 17u, 4095u, 4096u, 12345u, 32768u - 64u, kFileBytes - 128u};
    const uint32_t lengths[] = {128u, 256u, 512u, 128u, 1024u, 300u, 128u};
    constexpr size_t kNumReqs = sizeof(offsets) / sizeof(offsets[0]);

    for (bool try_direct : {true, false}) {
        IoUringStore store;
        std::string err;
        EXTENSA_ASSERT_MSG(store.init({tmp_file.string()}, 32, try_direct, err), err.c_str());
        EXTENSA_ASSERT(store.file_count() == 1);

        std::vector<std::vector<uint8_t>> bufs(kNumReqs);
        std::vector<IoReadReq> reqs(kNumReqs);
        for (size_t i = 0; i < kNumReqs; ++i) {
            bufs[i].assign(lengths[i], 0u);
            reqs[i] = IoReadReq{0u, offsets[i], lengths[i], bufs[i].data()};
        }
        EXTENSA_ASSERT_MSG(store.read_batch(reqs.data(), reqs.size(), err), err.c_str());
        for (size_t i = 0; i < kNumReqs; ++i) {
            EXTENSA_ASSERT(std::memcmp(bufs[i].data(), golden.data() + offsets[i], lengths[i]) == 0);
        }
    }

    std::error_code ec;
    std::filesystem::remove(tmp_file, ec);
    std::printf("[PASS] platform_compat_and_async_store (aligned alloc, mem/disk, async batch+EOF parity)\n");
}

#ifdef EXTENSA_MODEL_QWEN4_MOE

void test_qwen4_vision_and_multimodal() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::server;

    auto encode_b64 = [](const uint8_t* data, size_t n) {
        static constexpr char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((n + 2u) / 3u) * 4u);
        for (size_t i = 0; i < n; i += 3u) {
            const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                               (i + 1u < n ? static_cast<uint32_t>(data[i + 1u]) << 8 : 0u) |
                               (i + 2u < n ? static_cast<uint32_t>(data[i + 2u]) : 0u);
            out.push_back(kAlpha[(v >> 18) & 63u]);
            out.push_back(kAlpha[(v >> 12) & 63u]);
            out.push_back(i + 1u < n ? kAlpha[(v >> 6) & 63u] : '=');
            out.push_back(i + 2u < n ? kAlpha[v & 63u] : '=');
        }
        return out;
    };

    std::string err;

    // 1. Base64 + data URI parsing
    {
        const std::string raw = "Extensa-Qwen4-Vision!";
        const std::string b64 = encode_b64(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
        std::vector<uint8_t> dec;
        EXTENSA_ASSERT(decode_base64(b64, dec, err));
        EXTENSA_ASSERT(std::string(dec.begin(), dec.end()) == raw);

        std::string mime;
        std::vector<uint8_t> uri_bytes;
        EXTENSA_ASSERT(parse_data_uri_base64("data:image/png;base64," + b64, mime, uri_bytes, err));
        EXTENSA_ASSERT(mime == "image/png" && std::string(uri_bytes.begin(), uri_bytes.end()) == raw);

        EXTENSA_ASSERT(!parse_data_uri_base64("https://example.com/a.png", mime, uri_bytes, err));
        EXTENSA_ASSERT(!decode_base64("@@@@", dec, err));
    }

    // 2. Self-contained image decoders: PNG, JPEG (4:2:0), PPM (P6), PGM (P5), BMP (24-bit)
    static constexpr uint8_t kPng4x4[87] = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x08, 0x02, 0x00, 0x00, 0x00, 0x26, 0x93, 0x09,
        0x29, 0x00, 0x00, 0x00, 0x1e, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0x20, 0x22, 0x07,
        0x44, 0x22, 0x77, 0x34, 0x80, 0x88, 0x01, 0x85, 0x23, 0x67, 0xf4, 0x0c, 0x88, 0x7e, 0x81, 0x01,
        0x0a, 0x07, 0x00, 0x1e, 0xaa, 0x19, 0x79, 0x2c, 0x2b, 0xf3, 0x91, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82
    };
    static constexpr uint8_t kJpg8x8[634] = {
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
        0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02,
        0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x03, 0x02, 0x02, 0x02, 0x02, 0x05, 0x04,
        0x04, 0x03, 0x04, 0x06, 0x05, 0x06, 0x06, 0x06, 0x05, 0x06, 0x06, 0x06, 0x07, 0x09, 0x08, 0x06,
        0x07, 0x09, 0x07, 0x06, 0x06, 0x08, 0x0b, 0x08, 0x09, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x06, 0x08,
        0x0b, 0x0c, 0x0b, 0x0a, 0x0c, 0x09, 0x0a, 0x0a, 0x0a, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x02, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x05, 0x03, 0x03, 0x05, 0x0a, 0x07, 0x06, 0x07, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0xff, 0xc0,
        0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
        0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
        0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
        0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
        0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23,
        0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17,
        0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a,
        0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a,
        0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
        0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
        0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7,
        0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5,
        0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1,
        0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00, 0x1f, 0x01, 0x00, 0x03,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00,
        0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
        0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13,
        0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15,
        0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27,
        0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
        0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
        0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4,
        0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9,
        0xfa, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xcf,
        0xa2, 0x8a, 0x2b, 0xf9, 0x5c, 0xfe, 0xd8, 0x3f, 0xff, 0xd9
    };
    {
        RgbImage png_im;
        EXTENSA_ASSERT(decode_image_bytes(kPng4x4, sizeof(kPng4x4), png_im, err));
        EXTENSA_ASSERT(png_im.width == 4 && png_im.height == 4);
        // Top-left (240,20,30), top-right (20,220,40), bottom-left (30,50,230), bottom-right (250,250,250)
        EXTENSA_ASSERT(png_im.pixels[0] == 240 && png_im.pixels[1] == 20 && png_im.pixels[2] == 30);
        EXTENSA_ASSERT(png_im.pixels[(0 * 4 + 3) * 3 + 0] == 20 && png_im.pixels[(0 * 4 + 3) * 3 + 1] == 220);
        EXTENSA_ASSERT(png_im.pixels[(3 * 4 + 0) * 3 + 2] == 230);
        EXTENSA_ASSERT(png_im.pixels[(3 * 4 + 3) * 3 + 0] == 250);

        RgbImage jpg_im;
        EXTENSA_ASSERT(decode_image_bytes(kJpg8x8, sizeof(kJpg8x8), jpg_im, err));
        EXTENSA_ASSERT(jpg_im.width == 8 && jpg_im.height == 8);
        // Solid (200, 100, 50) encoded at JPEG q=95 -> within +-4 per channel
        EXTENSA_ASSERT(std::abs(static_cast<int>(jpg_im.pixels[0]) - 200) <= 4);
        EXTENSA_ASSERT(std::abs(static_cast<int>(jpg_im.pixels[1]) - 100) <= 4);
        EXTENSA_ASSERT(std::abs(static_cast<int>(jpg_im.pixels[2]) - 50) <= 4);

        const std::string ppm = std::string("P6\n2 2\n255\n") +
                                std::string("\xff\x00\x00\x00\xff\x00\x00\x00\xff\x80\x80\x80", 12);
        RgbImage ppm_im;
        EXTENSA_ASSERT(decode_image_bytes(reinterpret_cast<const uint8_t*>(ppm.data()), ppm.size(), ppm_im, err));
        EXTENSA_ASSERT(ppm_im.width == 2 && ppm_im.height == 2 && ppm_im.pixels[0] == 255 && ppm_im.pixels[4] == 255 &&
                       ppm_im.pixels[8] == 255 && ppm_im.pixels[9] == 128);

        if (std::filesystem::exists("assets/benchmark-5060.png")) {
            RgbImage asset_im;
            EXTENSA_ASSERT(decode_image_file("assets/benchmark-5060.png", asset_im, err));
            EXTENSA_ASSERT(asset_im.width > 100 && asset_im.height > 100 &&
                           asset_im.pixels.size() == static_cast<size_t>(asset_im.width) * asset_im.height * 3u);
        }
    }

    // 3. smart_resize + preprocess_image patchify layout
    {
        uint32_t rh = 0, rw = 0;
        EXTENSA_ASSERT(smart_resize(100, 100, 32, 65536, 16777216, rh, rw, err));
        EXTENSA_ASSERT(rh == 256 && rw == 256);  // upscaled to >= 65536 divisible by 32
        EXTENSA_ASSERT(smart_resize(480, 640, 32, 65536, 16777216, rh, rw, err));
        EXTENSA_ASSERT(rh == 480 && rw == 640 && (rh % 32) == 0 && (rw % 32) == 0);
        EXTENSA_ASSERT(smart_resize(4000, 6000, 32, 65536, 1048576, rh, rw, err));
        EXTENSA_ASSERT(static_cast<uint64_t>(rh) * rw <= 1048576ull && (rh % 32) == 0 && (rw % 32) == 0);
        EXTENSA_ASSERT(!smart_resize(10, 5000, 32, 65536, 16777216, rh, rw, err));  // aspect ratio > 200

        VisionConfig vcfg;
        vcfg.min_pixels = 32 * 32;  // allow 64x32 in unit test
        RgbImage im;
        im.width = 64;
        im.height = 32;
        im.pixels.assign(64 * 32 * 3, 255);
        // Set top-left 16x16 patch red=(0, 255, 255) to verify merge-block ordering & normalization
        for (uint32_t y = 0; y < 16; ++y) {
            for (uint32_t x = 0; x < 16; ++x) {
                im.pixels[(y * 64 + x) * 3 + 0] = 0;
            }
        }
        PreprocessedImage pp;
        EXTENSA_ASSERT(preprocess_image(im, vcfg, pp, err));
        EXTENSA_ASSERT(pp.grid.t == 1 && pp.grid.h == 2 && pp.grid.w == 4);
        EXTENSA_ASSERT(pp.patches.size() == 8u * 1536u);
        // Patch 0 (row=0, col=0): ch=0 (R) is 0 -> (0 - 0.5)/0.5 = -1.0, both t=0 and t=1 identical
        EXTENSA_ASSERT(std::fabs(pp.patches[0] - (-1.0f)) < 1e-5f);
        EXTENSA_ASSERT(std::fabs(pp.patches[256] - (-1.0f)) < 1e-5f);
        // ch=1 (G) is 255 -> +1.0
        EXTENSA_ASSERT(std::fabs(pp.patches[512] - 1.0f) < 1e-5f);
    }

    // 4. Patch grid expansion + 3D mRoPE position math
    {
        VisionConfig vcfg;
        std::vector<int32_t> ids = {10, 20, vcfg.vision_start_token_id, vcfg.image_token_id,
                                    vcfg.vision_end_token_id, 30, 40};
        // grid (t=1, h=4, w=6) -> merged llm_h=2, llm_w=3 -> 6 vision tokens
        std::vector<ImageGridTHW> grids = {{1, 4, 6}};
        EXTENSA_ASSERT(expand_image_pads(ids, grids, vcfg, err));
        EXTENSA_ASSERT(ids.size() == 12);  // 2 + 1 + 6 + 1 + 2

        std::vector<RopePos3D> pos3d;
        int32_t rope_delta = 0;
        EXTENSA_ASSERT(compute_mrope_positions(ids, grids, vcfg, pos3d, rope_delta, err));
        EXTENSA_ASSERT(pos3d.size() == 12);
        // Prefix text: 0, 1, 2 (vision_start is text modality = 0)
        EXTENSA_ASSERT(pos3d[0].t == 0 && pos3d[0].h == 0 && pos3d[0].w == 0);
        EXTENSA_ASSERT(pos3d[2].t == 2 && pos3d[2].h == 2 && pos3d[2].w == 2);
        // 6 image tokens start at pos=3 with llm_h=2, llm_w=3:
        // (ih=0, iw=0..2) -> (3, 3, 3..5); (ih=1, iw=0..2) -> (3, 4, 3..5)
        EXTENSA_ASSERT(pos3d[3].t == 3 && pos3d[3].h == 3 && pos3d[3].w == 3);
        EXTENSA_ASSERT(pos3d[5].t == 3 && pos3d[5].h == 3 && pos3d[5].w == 5);
        EXTENSA_ASSERT(pos3d[6].t == 3 && pos3d[6].h == 4 && pos3d[6].w == 3);
        EXTENSA_ASSERT(pos3d[8].t == 3 && pos3d[8].h == 4 && pos3d[8].w == 5);
        // Next token (vision_end at idx 9) advances by max(llm_h=2, llm_w=3) = 3 -> pos 6!
        EXTENSA_ASSERT(pos3d[9].t == 6 && pos3d[9].h == 6 && pos3d[9].w == 6);
        EXTENSA_ASSERT(pos3d[11].t == 8 && pos3d[11].h == 8 && pos3d[11].w == 8);
        // rope_delta = max_pos(8) + 1 - seq_len(12) = -3
        EXTENSA_ASSERT(rope_delta == -3);
    }

    // 5. ViT CUDA kernels GPU vs CPU FP32 numerical parity + QSA 3D interleaved mRoPE GPU parity
    {
        void* stream = nullptr;
        EXTENSA_ASSERT(cuda_stream_create(stream, err));
        VramArena arena;
        EXTENSA_ASSERT(arena.init(16ull << 20, err));

        auto f32_to_bf16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            const uint32_t lsb = (u >> 16) & 1u;
            u += 0x7FFFu + lsb;
            return static_cast<uint16_t>(u >> 16);
        };
        auto bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        constexpr uint32_t gh = 6, gw = 8, ms = 2, N = gh * gw;  // 48 patches
        constexpr uint32_t H = 1152, NH = 16, HD = 72, side = 48;
        std::vector<float> h_in(N * H), h_w(H), h_b(H);
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = std::sin(static_cast<float>(i) * 0.013f) * 1.5f;
        for (uint32_t d = 0; d < H; ++d) {
            h_w[d] = 0.8f + 0.3f * std::cos(static_cast<float>(d) * 0.07f);
            h_b[d] = -0.1f + 0.2f * std::sin(static_cast<float>(d) * 0.05f);
        }

        // 5a. LayerNorm parity
        auto* d_in = static_cast<float*>(arena.alloc(N * H * sizeof(float)));
        auto* d_w = static_cast<float*>(arena.alloc(H * sizeof(float)));
        auto* d_b = static_cast<float*>(arena.alloc(H * sizeof(float)));
        auto* d_out = static_cast<float*>(arena.alloc(N * H * sizeof(float)));
        EXTENSA_ASSERT(cuda_copy_h2d(d_in, h_in.data(), N * H * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_w, h_w.data(), H * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_b, h_b.data(), H * sizeof(float), err));
        EXTENSA_ASSERT(vision_kernels::layernorm_f32(d_in, d_w, d_b, d_out, N, H, 1e-6f, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> gpu_ln(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_ln.data(), d_out, N * H * sizeof(float), err));
        float max_ln_err = 0.0f;
        for (uint32_t r = 0; r < N; ++r) {
            double mean = 0.0;
            for (uint32_t d = 0; d < H; ++d) mean += h_in[r * H + d];
            mean /= H;
            double var = 0.0;
            for (uint32_t d = 0; d < H; ++d) {
                const double df = h_in[r * H + d] - mean;
                var += df * df;
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(var / H + 1e-6));
            for (uint32_t d = 0; d < H; ++d) {
                const float ref = (h_in[r * H + d] - static_cast<float>(mean)) * inv * h_w[d] + h_b[d];
                max_ln_err = std::max(max_ln_err, std::fabs(gpu_ln[r * H + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_ln_err < 1e-5f);

        // 5b. Bilinear pos_embed interpolation parity (align_corners=True)
        std::vector<uint16_t> h_pos(side * side * H);
        for (size_t i = 0; i < h_pos.size(); ++i) h_pos[i] = f32_to_bf16(std::sin(static_cast<float>(i) * 0.0017f));
        auto* d_pos = static_cast<uint16_t*>(arena.alloc(h_pos.size() * sizeof(uint16_t)));
        EXTENSA_ASSERT(cuda_copy_h2d(d_pos, h_pos.data(), h_pos.size() * sizeof(uint16_t), err));
        EXTENSA_ASSERT(vision_kernels::add_pos_embed_bilinear(d_out, d_pos, side, 1, gh, gw, ms, H, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> gpu_pe(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_pe.data(), d_out, N * H * sizeof(float), err));
        float max_pe_err = 0.0f;
        for (uint32_t p = 0; p < N; ++p) {
            const uint32_t bw = gw / ms;
            const uint32_t row = (p / (ms * ms * bw)) * ms + ((p / ms) % ms);
            const uint32_t col = ((p / (ms * ms)) % bw) * ms + (p % ms);
            const float sh = static_cast<float>(row) * (side - 1) / static_cast<float>(gh - 1);
            const float sw = static_cast<float>(col) * (side - 1) / static_cast<float>(gw - 1);
            const int h0 = static_cast<int>(std::floor(sh));
            const int w0 = static_cast<int>(std::floor(sw));
            const float dh = sh - h0, dw = sw - w0;
            const int h1 = std::min(h0 + 1, static_cast<int>(side - 1));
            const int w1 = std::min(w0 + 1, static_cast<int>(side - 1));
            for (uint32_t d = 0; d < H; ++d) {
                const float ref = gpu_ln[p * H + d] +
                    (1 - dh) * (1 - dw) * bf16_to_f32(h_pos[(h0 * side + w0) * H + d]) +
                    (1 - dh) * dw * bf16_to_f32(h_pos[(h0 * side + w1) * H + d]) +
                    dh * (1 - dw) * bf16_to_f32(h_pos[(h1 * side + w0) * H + d]) +
                    dh * dw * bf16_to_f32(h_pos[(h1 * side + w1) * H + d]);
                max_pe_err = std::max(max_pe_err, std::fabs(gpu_pe[p * H + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_pe_err < 1e-5f);

        // 5c. 2D Axial RoPE + Tiled Bidirectional Flash Attention parity (head_dim=72, num_heads=16)
        std::vector<float> h_qkv(N * 3 * H), h_bqkv(3 * H);
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = 0.25f * std::sin(static_cast<float>(i) * 0.011f);
        for (size_t i = 0; i < h_bqkv.size(); ++i) h_bqkv[i] = 0.05f * std::cos(static_cast<float>(i) * 0.03f);
        auto* d_qkv = static_cast<float*>(arena.alloc(h_qkv.size() * sizeof(float)));
        auto* d_bqkv = static_cast<float*>(arena.alloc(h_bqkv.size() * sizeof(float)));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_bqkv, h_bqkv.data(), h_bqkv.size() * sizeof(float), err));
        EXTENSA_ASSERT(vision_kernels::apply_rope_2d_qkv(d_qkv, d_bqkv, 1, gh, gw, ms, NH, HD, 10000.0f, stream, err));
        EXTENSA_ASSERT(vision_kernels::flash_attn_bidir_f32(d_qkv, d_out, N, NH, HD, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        std::vector<float> gpu_qkv(h_qkv.size()), gpu_attn(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_qkv.data(), d_qkv, gpu_qkv.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_attn.data(), d_out, gpu_attn.size() * sizeof(float), err));

        // CPU reference for 2D axial RoPE
        std::vector<float> cpu_qkv = h_qkv;
        for (uint32_t p = 0; p < N; ++p) {
            for (uint32_t i = 0; i < 3 * H; ++i) cpu_qkv[p * 3 * H + i] += h_bqkv[i];
            const uint32_t bw = gw / ms;
            const uint32_t row = (p / (ms * ms * bw)) * ms + ((p / ms) % ms);
            const uint32_t col = ((p / (ms * ms)) % bw) * ms + (p % ms);
            float cs[36], sn[36];
            for (uint32_t j = 0; j < 36; ++j) {
                const uint32_t k = (j < 18) ? j : (j - 18);
                const float inv_f = 1.0f / std::pow(10000.0f, static_cast<float>(2 * k) / 36.0f);
                const float ang = static_cast<float>(j < 18 ? row : col) * inv_f;
                cs[j] = std::cos(ang);
                sn[j] = std::sin(ang);
            }
            for (uint32_t part = 0; part < 2; ++part) {
                float* base = cpu_qkv.data() + p * 3 * H + part * H;
                for (uint32_t h = 0; h < NH; ++h) {
                    for (uint32_t j = 0; j < 36; ++j) {
                        const float x0 = base[h * HD + j];
                        const float x1 = base[h * HD + j + 36];
                        base[h * HD + j] = x0 * cs[j] - x1 * sn[j];
                        base[h * HD + j + 36] = x1 * cs[j] + x0 * sn[j];
                    }
                }
            }
        }
        float max_rope_err = 0.0f;
        for (size_t i = 0; i < cpu_qkv.size(); ++i) {
            max_rope_err = std::max(max_rope_err, std::fabs(gpu_qkv[i] - cpu_qkv[i]));
        }
        EXTENSA_ASSERT(max_rope_err < 1e-5f);

        // CPU reference for bidirectional attention
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        float max_attn_err = 0.0f;
        for (uint32_t h = 0; h < NH; ++h) {
            for (uint32_t qi = 0; qi < N; ++qi) {
                std::vector<float> scores(N);
                float mx = -1e30f;
                for (uint32_t ki = 0; ki < N; ++ki) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) {
                        dot += cpu_qkv[qi * 3 * H + h * HD + d] * cpu_qkv[ki * 3 * H + H + h * HD + d];
                    }
                    scores[ki] = dot * attn_scale;
                    mx = std::max(mx, scores[ki]);
                }
                float sum = 0.0f;
                for (uint32_t ki = 0; ki < N; ++ki) {
                    scores[ki] = std::exp(scores[ki] - mx);
                    sum += scores[ki];
                }
                for (uint32_t d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (uint32_t ki = 0; ki < N; ++ki) {
                        acc += (scores[ki] / sum) * cpu_qkv[ki * 3 * H + 2 * H + h * HD + d];
                    }
                    max_attn_err = std::max(max_attn_err, std::fabs(gpu_attn[qi * H + h * HD + d] - acc));
                }
            }
        }
        EXTENSA_ASSERT(max_attn_err < 1e-5f);

        // 5c-ii. Blackwell Tensor Core tiled attention (pack_qkv_heads_bf16 + gemm_bf16_raw + softmax + scatter) parity
        {
            ops::BlasContext blas;
            EXTENSA_ASSERT(blas.init(stream, err));
            auto* d_qh = static_cast<uint16_t*>(arena.alloc(N * H * sizeof(uint16_t)));
            auto* d_kh = static_cast<uint16_t*>(arena.alloc(N * H * sizeof(uint16_t)));
            auto* d_vht = static_cast<uint16_t*>(arena.alloc(N * H * sizeof(uint16_t)));
            auto* d_sc = static_cast<float*>(arena.alloc(N * N * sizeof(float)));
            auto* d_pr = static_cast<uint16_t*>(arena.alloc(N * N * sizeof(uint16_t)));
            auto* d_ot = static_cast<float*>(arena.alloc(N * HD * sizeof(float)));
            auto* d_tc_out = static_cast<float*>(arena.alloc(N * H * sizeof(float)));
            EXTENSA_ASSERT(vision_kernels::pack_qkv_heads_bf16(d_qkv, d_qh, d_kh, d_vht, N, NH, HD, stream, err));
            for (uint32_t h = 0; h < NH; ++h) {
                const uint16_t* qh = d_qh + static_cast<size_t>(h) * N * HD;
                const uint16_t* kh = d_kh + static_cast<size_t>(h) * N * HD;
                const uint16_t* vht = d_vht + static_cast<size_t>(h) * HD * N;
                EXTENSA_ASSERT(blas.gemm_bf16_raw(kh, qh, d_sc, N, N, HD, stream, err));
                EXTENSA_ASSERT(vision_kernels::softmax_rows_f32_to_bf16(d_sc, d_pr, N, N, stream, err));
                EXTENSA_ASSERT(blas.gemm_bf16_raw(vht, d_pr, d_ot, N, HD, N, stream, err));
                EXTENSA_ASSERT(vision_kernels::scatter_head_out_f32(d_ot, d_tc_out, 0, N, h, NH, HD, stream, err));
            }
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
            std::vector<float> tc_attn(N * H);
            EXTENSA_ASSERT(cuda_copy_d2h(tc_attn.data(), d_tc_out, tc_attn.size() * sizeof(float), err));
            float max_tc_err = 0.0f;
            for (size_t i = 0; i < tc_attn.size(); ++i) {
                max_tc_err = std::max(max_tc_err, std::fabs(tc_attn[i] - gpu_attn[i]));
            }
            EXTENSA_ASSERT(max_tc_err < 3e-3f);
            blas.release();
        }

        // 5d. GELU tanh & GELU exact & BF16 output parity
        EXTENSA_ASSERT(vision_kernels::bias_gelu_tanh_f32(d_in, d_b, N, H, stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        std::vector<float> gpu_gt(N * H);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_gt.data(), d_in, N * H * sizeof(float), err));
        float max_gt_err = 0.0f;
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t d = 0; d < H; ++d) {
                const float v = h_in[r * H + d] + h_b[d];
                const float ref = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
                max_gt_err = std::max(max_gt_err, std::fabs(gpu_gt[r * H + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_gt_err < 1e-5f);

        // 5e. QSA 3D interleaved mRoPE GPU vs CPU parity ([11, 11, 10] over 32 rotary pairs)
        {
            constexpr uint32_t B = 4, HQ = 16, HKV = 2, D = 256, NROT = 64;
            std::vector<float> qfull(B * HQ * 2 * D), kin(B * HKV * D), vin(B * HKV * D);
            std::vector<float> qn(D, 1.0f), kn(D, 1.0f);
            for (size_t i = 0; i < qfull.size(); ++i) qfull[i] = std::sin(static_cast<float>(i) * 0.019f);
            for (size_t i = 0; i < kin.size(); ++i) kin[i] = std::cos(static_cast<float>(i) * 0.023f);
            for (size_t i = 0; i < vin.size(); ++i) vin[i] = std::sin(static_cast<float>(i) * 0.017f);
            const int32_t pos3d[B * 3] = {
                0, 0, 0,
                5, 7, 11,
                5, 8, 12,
                13, 13, 13
            };
            auto* d_qf = static_cast<float*>(arena.alloc(qfull.size() * sizeof(float)));
            auto* d_ki = static_cast<float*>(arena.alloc(kin.size() * sizeof(float)));
            auto* d_vi = static_cast<float*>(arena.alloc(vin.size() * sizeof(float)));
            auto* d_qn = static_cast<float*>(arena.alloc(D * sizeof(float)));
            auto* d_kn = static_cast<float*>(arena.alloc(D * sizeof(float)));
            auto* d_qo = static_cast<float*>(arena.alloc(B * HQ * D * sizeof(float)));
            auto* d_kc = static_cast<int8_t*>(arena.alloc(B * HKV * D));
            auto* d_ks = static_cast<uint16_t*>(arena.alloc(B * HKV * 4 * sizeof(uint16_t)));
            auto* d_vc = static_cast<int8_t*>(arena.alloc(B * HKV * D));
            auto* d_vs = static_cast<uint16_t*>(arena.alloc(B * HKV * 4 * sizeof(uint16_t)));
            auto* d_p3 = static_cast<int32_t*>(arena.alloc(sizeof(pos3d)));
            EXTENSA_ASSERT(cuda_copy_h2d(d_qf, qfull.data(), qfull.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_ki, kin.data(), kin.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_vi, vin.data(), vin.size() * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_qn, qn.data(), D * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_kn, kn.data(), D * sizeof(float), err));
            EXTENSA_ASSERT(cuda_copy_h2d(d_p3, pos3d, sizeof(pos3d), err));

            EXTENSA_ASSERT(kernels::qsa_prep_qkv_rope_i8_window(
                d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, d_kc, d_ks, d_vc, d_vs,
                /*base_pos=*/0, B, HQ, HKV, D, NROT, 1e-6f, 1e7, stream, err, {}, 0u, 0, d_p3));
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));

            std::vector<float> gpu_qo(B * HQ * D);
            EXTENSA_ASSERT(cuda_copy_d2h(gpu_qo.data(), d_qo, gpu_qo.size() * sizeof(float), err));
            float max_mrope_err = 0.0f;
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t h = 0; h < HQ; ++h) {
                    const float* x = qfull.data() + (t * HQ + h) * 2 * D;
                    double ss = 0.0;
                    for (uint32_t d = 0; d < D; ++d) ss += static_cast<double>(x[d]) * x[d];
                    const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + 1e-6));
                    float norm[D];
                    for (uint32_t d = 0; d < D; ++d) norm[d] = x[d] * inv;
                    for (uint32_t d = 0; d < D; ++d) {
                        float ref = norm[d];
                        if (d < NROT) {
                            const uint32_t pair = (d < 32u) ? d : (d - 32u);
                            const int32_t axis_pos = pos3d[t * 3u + (pair % 3u)];
                            const double inv_f = 1.0 / std::pow(1e7, static_cast<double>(2 * pair) / 64.0);
                            const float ang = static_cast<float>(axis_pos) * static_cast<float>(inv_f);
                            const float a = norm[pair], b = norm[pair + 32u];
                            ref = (d < 32u) ? (a * std::cos(ang) - b * std::sin(ang))
                                            : (a * std::sin(ang) + b * std::cos(ang));
                        }
                        max_mrope_err = std::max(max_mrope_err, std::fabs(gpu_qo[(t * HQ + h) * D + d] - ref));
                    }
                }
            }
            EXTENSA_ASSERT(max_mrope_err < 1e-5f);
        }

        cuda_stream_destroy(stream);
    }

    // 6. OpenAI & Anthropic multimodal image request parsing
    {
        const std::string png_b64 = encode_b64(kPng4x4, sizeof(kPng4x4));
        const std::string jpg_b64 = encode_b64(kJpg8x8, sizeof(kJpg8x8));

        // 6a. OpenAI /v1/chat/completions content array
        const std::string oai_json =
            "[{\"type\":\"text\",\"text\":\"Compare: \"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64," + png_b64 + "\"}},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64," + jpg_b64 + "\"}},"
            "{\"type\":\"text\",\"text\":\" and explain.\"}]";
        const auto parsed_oai = json::parse(oai_json);
        EXTENSA_ASSERT(parsed_oai.ok);
        tokenizer::ChatMessage cm;
        std::vector<RgbImage> oai_imgs;
        EXTENSA_ASSERT(parse_openai_content_array(parsed_oai.value, cm, oai_imgs, err));
        EXTENSA_ASSERT(oai_imgs.size() == 2 && oai_imgs[0].width == 4 && oai_imgs[1].width == 8);
        EXTENSA_ASSERT(cm.parts.size() == 4 &&
                       cm.parts[0].kind == tokenizer::ContentPart::Kind::Text &&
                       cm.parts[1].kind == tokenizer::ContentPart::Kind::Image &&
                       cm.parts[2].kind == tokenizer::ContentPart::Kind::Image &&
                       cm.parts[3].kind == tokenizer::ContentPart::Kind::Text);

        // Reject remote http URL
        const auto bad_oai = json::parse("[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://x/y.png\"}}]");
        EXTENSA_ASSERT(bad_oai.ok);
        tokenizer::ChatMessage bad_cm;
        std::vector<RgbImage> bad_imgs;
        EXTENSA_ASSERT(!parse_openai_content_array(bad_oai.value, bad_cm, bad_imgs, err));

        // 6b. Anthropic /v1/messages image block
        const std::string anth_body =
            "{\"model\":\"qwen4-35b-a3b\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"" + png_b64 + "\"}},"
            "{\"type\":\"text\",\"text\":\"What colors are in this image?\"}"
            "]}]}";
        AnthropicRequest areq;
        std::string et, em;
        EXTENSA_ASSERT(parse_anthropic_messages_request(anth_body, AnthropicDefaults{}, areq, et, em));
        EXTENSA_ASSERT(areq.images.size() == 1 && areq.images[0].media_type == "image/png" &&
                       areq.images[0].bytes.size() == sizeof(kPng4x4));
        EXTENSA_ASSERT(areq.messages.size() == 1 && areq.messages[0].parts.size() == 2 &&
                       areq.messages[0].parts[0].kind == tokenizer::ContentPart::Kind::Image &&
                       areq.messages[0].parts[1].kind == tokenizer::ContentPart::Kind::Text);
        RgbImage anth_im;
        EXTENSA_ASSERT(decode_image_bytes(areq.images[0].bytes.data(), areq.images[0].bytes.size(), anth_im, err));
        EXTENSA_ASSERT(anth_im.width == 4 && anth_im.height == 4 && anth_im.pixels[0] == 240);

        // Reject unsupported source.type
        const std::string bad_anth =
            "{\"model\":\"qwen4-35b-a3b\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://x/y.png\"}}]}]}";
        EXTENSA_ASSERT(!parse_anthropic_messages_request(bad_anth, AnthropicDefaults{}, areq, et, em));
    }

    // 7. Real checkpoint vision config, multimodal anti-injection chat tokenization & on-GPU ViT forward pass
    if (const char* mdir = std::getenv("EXTENSA_TEST_MODEL_DIR")) {
        VisionConfig vcfg;
        EXTENSA_ASSERT(load_vision_config(mdir, vcfg, err));
        EXTENSA_ASSERT(vcfg.has_vision && vcfg.depth == 27 && vcfg.hidden_size == 1152 &&
                       vcfg.num_heads == 16 && vcfg.out_hidden_size == 2048);

        tokenizer::Qwen4Tokenizer tok;
        EXTENSA_ASSERT(tok.load(mdir, err));
        tokenizer::ChatMessage um;
        um.role = "user";
        um.parts = {
            {tokenizer::ContentPart::Kind::Image, ""},
            {tokenizer::ContentPart::Kind::Text, "Literal <|image_pad|> text"}
        };
        tokenizer::ChatOptions copts;
        copts.reasoning_effort = "off";
        const auto ids = tok.encode_chat({um}, copts);
        // Exactly ONE real image_token_id (248056) wrapped by 248053 and 248054; literal string inside text stays ordinary!
        size_t img_pad_count = 0;
        bool saw_wrapped = false;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == vcfg.image_token_id) {
                ++img_pad_count;
                if (i > 0 && i + 1 < ids.size() &&
                    ids[i - 1] == vcfg.vision_start_token_id && ids[i + 1] == vcfg.vision_end_token_id) {
                    saw_wrapped = true;
                }
            }
        }
        EXTENSA_ASSERT(img_pad_count == 1u && saw_wrapped);

        // Run REAL on-GPU 27-layer Qwen4 Vision Encoder on the decoded 4x4 PNG (smart-resized to 256x256 -> 64 vision tokens!)
        RgbImage png_im;
        EXTENSA_ASSERT(decode_image_bytes(kPng4x4, sizeof(kPng4x4), png_im, err));
        PreprocessedImage pp;
        EXTENSA_ASSERT(preprocess_image(png_im, vcfg, pp, err));
        EXTENSA_ASSERT(pp.grid.h == 16 && pp.grid.w == 16 && pp.grid.merged_tokens(2) == 64);

        Qwen4VisionEncoder enc;
        EXTENSA_ASSERT(enc.init(mdir, err));
        EXTENSA_ASSERT(!enc.weights_loaded());  // lazy on-demand!
        VisionEmbeddingBatch vout;
        EXTENSA_ASSERT(enc.encode_images({pp}, vout, nullptr, nullptr, nullptr, nullptr, 0, err));
        EXTENSA_ASSERT(enc.weights_loaded());
        EXTENSA_ASSERT(vout.total_tokens == 64u && vout.embeddings_bf16.size() == 64u * 2048u);

        // Verify all outputs are finite and non-trivial (not all zeros/NaNs)
        double l2 = 0.0;
        for (uint16_t b : vout.embeddings_bf16) {
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            EXTENSA_ASSERT(std::isfinite(f));
            l2 += static_cast<double>(f) * f;
        }
        EXTENSA_ASSERT(l2 > 1.0);
        enc.release();
        std::printf("[PASS] real_qwen4_vision_encoder (27-block ViT GPU forward: 64x2048 BF16, norm=%.2f)\n", std::sqrt(l2));
    }

    std::printf("[PASS] qwen4_vision_and_multimodal (PNG/JPEG/PPM/BMP, smart_resize, 3D mRoPE, ViT CUDA parity, OpenAI+Anthropic)\n");
}

// Verify bit-exact parity of overlapped `commit_stream_` GDN/PLE/QSA-tail commit + concurrent CUDA-graphed
// disjoint work on `stream_` vs synchronous commit, across repeated linear & Branch-B rounds, mid-sequence
// checkpoint save/restore, and post-commit reset() synchronization.
void test_stream_aux_overlapped_gdn_commit() {
    using namespace extensa;
    namespace K = models::qwen4_moe::kernels;
    std::string err;

    constexpr uint32_t kNL = 4u;
    constexpr uint32_t kHK = 4u;
    constexpr uint32_t kHV = 8u;
    constexpr uint32_t kS = 128u;
    constexpr uint32_t kKD = kHK * kS;
    constexpr uint32_t kVD = kHV * kS;
    constexpr uint32_t kQKV = 2u * kKD + kVD;
    constexpr uint32_t kW = 8u;
    constexpr uint32_t kHC = 1024u;
    constexpr uint32_t kIdxTailFloats = 3u * 128u * 2u;  // 2 QSA layers' tail
    constexpr uint32_t kDraftRows = 8u;
    constexpr uint32_t kDraftHidden = 2048u;

    const uint64_t gdn_layer_floats = static_cast<uint64_t>(kHV) * kS * kS;
    const uint64_t gdn_state_floats = static_cast<uint64_t>(kNL) * gdn_layer_floats;
    const uint64_t conv_layer_floats = static_cast<uint64_t>(kQKV) * 3u;
    const uint64_t conv_hist_floats = static_cast<uint64_t>(kNL) * conv_layer_floats;
    const uint64_t ple_hist_floats = static_cast<uint64_t>(kHC) * 9u;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto alloc_f32 = [&](uint64_t count) -> float* {
        return static_cast<float*>(arena.alloc(count * sizeof(float), 256));
    };

    // Contiguous state layout mirroring Qwen4Engine (`d_state_base_` -> gdn_state, conv_hist, ple_hist, idx_tail)
    struct StateBufs {
        uint8_t* base{nullptr};
        uint64_t total_bytes{0};
        float* gdn_state{nullptr};
        float* conv_hist{nullptr};
        float* ple_hist{nullptr};
        float* idx_tail{nullptr};
        float* verify_conv_in{nullptr};
        float* verify_qkv{nullptr};
        float* verify_gate{nullptr};
        float* verify_beta{nullptr};
        float* verify_ple_norm{nullptr};
        float* verify_idx_snaps{nullptr};  // [kW, kIdxTailFloats]
        float* gdn_out{nullptr};           // [kNL, kW, kVD]
        float* gdn_scr{nullptr};           // [kW, kVD]
        float* ple_R{nullptr};             // [kW, kHC]
    };

    auto alloc_state_set = [&]() -> StateBufs {
        StateBufs b{};
        const uint64_t start = align_up(arena.used(), 256);
        b.gdn_state = alloc_f32(gdn_state_floats);
        b.conv_hist = alloc_f32(conv_hist_floats);
        b.ple_hist = alloc_f32(ple_hist_floats);
        b.idx_tail = alloc_f32(kIdxTailFloats);
        b.base = arena.base() + start;
        b.total_bytes = arena.used() - start;

        b.verify_conv_in = alloc_f32(static_cast<uint64_t>(kNL) * kW * kQKV);
        b.verify_qkv = alloc_f32(static_cast<uint64_t>(kNL) * kW * kQKV);
        b.verify_gate = alloc_f32(static_cast<uint64_t>(kNL) * kW * kHV);
        b.verify_beta = alloc_f32(static_cast<uint64_t>(kNL) * kW * kHV);
        b.verify_ple_norm = alloc_f32(static_cast<uint64_t>(kW) * kHC);
        b.verify_idx_snaps = alloc_f32(static_cast<uint64_t>(kW) * kIdxTailFloats);
        b.gdn_out = alloc_f32(static_cast<uint64_t>(kNL) * kW * kVD);
        b.gdn_scr = alloc_f32(static_cast<uint64_t>(kW) * kVD);
        b.ple_R = alloc_f32(static_cast<uint64_t>(kW) * kHC);
        return b;
    };

    StateBufs ref = alloc_state_set();
    StateBufs ovl = alloc_state_set();
    EXTENSA_ASSERT(ref.total_bytes == ovl.total_bytes);

    // Immutable shared weights + disjoint concurrent "drafter" scratch buffers
    float* d_conv_w = alloc_f32(static_cast<uint64_t>(kNL) * kQKV * 4u);
    float* d_ple_w = alloc_f32(static_cast<uint64_t>(kHC) * 4u);
    float* d_ple_gated = alloc_f32(static_cast<uint64_t>(kW) * kHC);
    float* d_draft_in = alloc_f32(static_cast<uint64_t>(kDraftRows) * kDraftHidden);
    float* d_draft_w = alloc_f32(kDraftHidden);
    float* d_draft_out = alloc_f32(static_cast<uint64_t>(kDraftRows) * kDraftHidden);

    std::mt19937 rng(7741);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> h_conv_w(static_cast<size_t>(kNL) * kQKV * 4u);
    std::vector<float> h_ple_w(static_cast<size_t>(kHC) * 4u);
    std::vector<float> h_ple_gated(static_cast<size_t>(kW) * kHC);
    std::vector<float> h_draft_in(static_cast<size_t>(kDraftRows) * kDraftHidden);
    std::vector<float> h_draft_w(kDraftHidden);
    for (float& v : h_conv_w) v = nd(rng);
    for (float& v : h_ple_w) v = nd(rng);
    for (float& v : h_ple_gated) v = nd(rng);
    for (float& v : h_draft_in) v = nd(rng);
    for (float& v : h_draft_w) v = 1.0f + 0.1f * nd(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ple_w, h_ple_w.data(), h_ple_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ple_gated, h_ple_gated.data(), h_ple_gated.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_draft_in, h_draft_in.data(), h_draft_in.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_draft_w, h_draft_w.data(), h_draft_w.size() * 4u, err), err.c_str());

    // Initialize identical non-zero initial states for both ref and ovl
    std::vector<uint8_t> h_init_state(ref.total_bytes, 0);
    {
        auto* fp = reinterpret_cast<float*>(h_init_state.data());
        for (size_t i = 0; i < ref.total_bytes / sizeof(float); ++i) fp[i] = nd(rng) * 0.2f;
    }
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(ref.base, h_init_state.data(), ref.total_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(ovl.base, h_init_state.data(), ovl.total_bytes, err), err.c_str());

    void* main_stream = nullptr;
    void* commit_stream = nullptr;
    void* ev_fork = nullptr;
    void* ev_done = nullptr;
    void* draft_graph = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_create(commit_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_fork, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_done, err), err.c_str());

    struct RoundSpec {
        uint32_t acc;
        uint32_t branch_split;  // 0 = linear, >0 = 2-branch fork at anchor
        uint32_t branch_b_commit;
    };
    const RoundSpec rounds[] = {
        {5u, 0u, 0u},  // Round 0: partial linear accept
        {1u, 0u, 0u},  // Round 1: anchor-only accept
        {8u, 0u, 0u},  // Round 2: full window accept (acc == W)
        {3u, 5u, 5u},  // Round 3: Branch B win -> checkpoint boundary
        {6u, 0u, 0u},  // Round 4: post-checkpoint linear accept
        {4u, 5u, 5u},  // Round 5: post-checkpoint Branch B win -> restore back to Round 3 & replay 4-5!
        {2u, 0u, 0u},  // Round 6: replay verify
        {7u, 0u, 0u},  // Round 7: final round
    };

    // Pre-generate deterministic per-round verify inputs so replaying rounds 4..5 after restore uses exact same inputs
    struct RoundInputs {
        std::vector<float> conv_in;
        std::vector<float> gate;
        std::vector<float> beta;
        std::vector<float> ple_norm;
        std::vector<float> ple_R0;
        std::vector<float> idx_snaps;
    };
    std::vector<RoundInputs> r_in(sizeof(rounds) / sizeof(rounds[0]));
    for (auto& ri : r_in) {
        ri.conv_in.resize(static_cast<size_t>(kNL) * kW * kQKV);
        ri.gate.resize(static_cast<size_t>(kNL) * kW * kHV);
        ri.beta.resize(static_cast<size_t>(kNL) * kW * kHV);
        ri.ple_norm.resize(static_cast<size_t>(kW) * kHC);
        ri.ple_R0.resize(static_cast<size_t>(kW) * kHC);
        ri.idx_snaps.resize(static_cast<size_t>(kW) * kIdxTailFloats);
        for (float& v : ri.conv_in) v = nd(rng);
        for (float& v : ri.gate) v = -0.15f - std::fabs(nd(rng)) * 0.25f;
        for (float& v : ri.beta) v = 0.1f + 0.3f * std::fabs(nd(rng));
        for (float& v : ri.ple_norm) v = nd(rng);
        for (float& v : ri.ple_R0) v = nd(rng);
        for (float& v : ri.idx_snaps) v = nd(rng);
    }

    auto run_verify_only = [&](StateBufs& b, const RoundInputs& ri, uint32_t branch_split, void* st) {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_conv_in, ri.conv_in.data(), ri.conv_in.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_gate, ri.gate.data(), ri.gate.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_beta, ri.beta.data(), ri.beta.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_ple_norm, ri.ple_norm.data(), ri.ple_norm.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.ple_R, ri.ple_R0.data(), ri.ple_R0.size() * 4u, st, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(b.verify_idx_snaps, ri.idx_snaps.data(), ri.idx_snaps.size() * 4u, st, err), err.c_str());

        EXTENSA_ASSERT_MSG(K::ple_dilated_conv_residual_window(
            b.ple_hist, b.verify_ple_norm, d_ple_w, d_ple_gated, b.ple_R, kHC, kW, st, err,
            nullptr, 0, 0, /*write_hist=*/false, branch_split), err.c_str());
        for (uint32_t g = 0u; g < kNL; ++g) {
            float* cin = b.verify_conv_in + static_cast<size_t>(g) * kW * kQKV;
            float* qkv = b.verify_qkv + static_cast<size_t>(g) * kW * kQKV;
            float* gt = b.verify_gate + static_cast<size_t>(g) * kW * kHV;
            float* bt = b.verify_beta + static_cast<size_t>(g) * kW * kHV;
            float* out = b.gdn_out + static_cast<size_t>(g) * kW * kVD;
            EXTENSA_ASSERT_MSG(K::gdn_conv_silu_window(
                b.conv_hist + static_cast<size_t>(g) * conv_layer_floats, cin,
                d_conv_w + static_cast<size_t>(g) * kQKV * 4u, qkv, kW, kQKV,
                nullptr, 0, 0, st, err, /*write_hist=*/false, branch_split), err.c_str());
            EXTENSA_ASSERT_MSG(K::gdn_recurrent_window(
                b.gdn_state + static_cast<size_t>(g) * gdn_layer_floats, qkv, gt, bt, out,
                kW, kQKV, kKD, kHK, kHV, st, err, nullptr, nullptr, 1e-6f,
                /*write_state=*/false, b.gdn_scr, branch_split), err.c_str());
        }
    };

    auto run_commit = [&](StateBufs& b, const RoundSpec& rs, void* st) {
        EXTENSA_ASSERT_MSG(K::gdn_commit_all_layers(
            b.gdn_state, gdn_layer_floats, b.verify_qkv, b.verify_gate, b.verify_beta,
            kNL, kW, rs.acc, kQKV, kKD, kHK, kHV, st, err, rs.branch_b_commit), err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_commit_conv_hist_all_layers(
            b.conv_hist, conv_layer_floats, b.verify_conv_in,
            kNL, kW, rs.acc, kQKV, st, err, rs.branch_b_commit), err.c_str());
        EXTENSA_ASSERT_MSG(K::ple_commit_hist_window(
            b.ple_hist, b.verify_ple_norm, rs.acc, kHC, st, err, rs.branch_b_commit), err.c_str());
        const uint32_t snap_idx = (rs.branch_b_commit > 0u) ? 0u : (rs.acc - 1u);
        EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(
            b.idx_tail, b.verify_idx_snaps + static_cast<size_t>(snap_idx) * kIdxTailFloats,
            kIdxTailFloats * sizeof(float), st, err), err.c_str());
    };

    // Simulate concurrent DFlash2 commit + CUDA-graphed draft on main_stream while commit_stream runs!
    auto run_concurrent_draft_sim = [&]() {
        // Un-graphed work (simulates drafter_->commit)
        EXTENSA_ASSERT_MSG(K::rmsnorm_per_stream(
            d_draft_in, d_draft_w, d_draft_out, kDraftHidden, 1u, 1e-6f, main_stream, err, kDraftRows), err.c_str());
        // Capture CUDA graph on main_stream while commit_stream is actively executing!
        if (!draft_graph) {
            EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(main_stream, err), err.c_str());
            for (int iter = 0; iter < 6; ++iter) {
                EXTENSA_ASSERT_MSG(K::rmsnorm_per_stream(
                    d_draft_in, d_draft_w, d_draft_out, kDraftHidden, 1u, 1e-6f, main_stream, err, kDraftRows), err.c_str());
            }
            EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(main_stream, draft_graph, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_graph_launch(draft_graph, main_stream, err), err.c_str());
        // Sync ONLY main_stream (matching DFlash2Drafter::draft), leaving commit_stream running!
        EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
    };

    bool commit_pending = false;
    std::vector<uint8_t> ckpt_ref(ref.total_bytes), ckpt_ovl(ovl.total_bytes);
    std::vector<uint8_t> post5_ovl_first(ovl.total_bytes);
    std::vector<float> out_ref(static_cast<size_t>(kNL) * kW * kVD);
    std::vector<float> out_ovl(static_cast<size_t>(kNL) * kW * kVD);
    std::vector<float> ple_ref(static_cast<size_t>(kW) * kHC);
    std::vector<float> ple_ovl(static_cast<size_t>(kW) * kHC);

    auto execute_round = [&](size_t r_idx) {
        const RoundSpec& rs = rounds[r_idx];
        const RoundInputs& ri = r_in[r_idx];

        // 1. Synchronous reference path on main_stream
        run_verify_only(ref, ri, rs.branch_split, main_stream);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(out_ref.data(), ref.gdn_out, out_ref.size() * 4u, main_stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ple_ref.data(), ref.ple_R, ple_ref.size() * 4u, main_stream, err), err.c_str());
        run_commit(ref, rs, main_stream);
        EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());

        // 2. Overlapped path: join previous commit_stream -> verify on main_stream -> fork commit_stream || draft on main_stream
        if (commit_pending) {
            EXTENSA_ASSERT_MSG(cuda_stream_wait_event(main_stream, ev_done, err), err.c_str());
            commit_pending = false;
        }
        run_verify_only(ovl, ri, rs.branch_split, main_stream);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(out_ovl.data(), ovl.gdn_out, out_ovl.size() * 4u, main_stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ple_ovl.data(), ovl.ple_R, ple_ovl.size() * 4u, main_stream, err), err.c_str());

        EXTENSA_ASSERT_MSG(cuda_event_record(ev_fork, main_stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_wait_event(commit_stream, ev_fork, err), err.c_str());
        run_commit(ovl, rs, commit_stream);
        EXTENSA_ASSERT_MSG(cuda_event_record(ev_done, commit_stream, err), err.c_str());
        commit_pending = true;

        // Run concurrent disjoint CUDA-graphed work on main_stream without syncing commit_stream!
        run_concurrent_draft_sim();

        // Verify outputs from this round match BITWISE!
        EXTENSA_ASSERT(std::memcmp(out_ref.data(), out_ovl.data(), out_ref.size() * sizeof(float)) == 0);
        EXTENSA_ASSERT(std::memcmp(ple_ref.data(), ple_ovl.data(), ple_ref.size() * sizeof(float)) == 0);
    };

    // Rounds 0..3
    for (size_t r = 0; r <= 3u; ++r) execute_round(r);

    // Mid-sequence checkpoint save while commit_pending == true!
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ckpt_ref.data(), ref.base, ref.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ckpt_ovl.data(), ovl.base, ovl.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
    EXTENSA_ASSERT(std::memcmp(ckpt_ref.data(), ckpt_ovl.data(), ref.total_bytes) == 0);

    // Rounds 4..5, snapshot post-5 state
    execute_round(4u);
    execute_round(5u);
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(post5_ovl_first.data(), ovl.base, ovl.total_bytes, err), err.c_str());

    // Leave a commit pending, then test checkpoint restore synchronization!
    execute_round(6u);
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(ref.base, ckpt_ref.data(), ref.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(ovl.base, ckpt_ovl.data(), ovl.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());

    // Replay rounds 4..5 after restore and verify bitwise parity with first pass + sync ref!
    execute_round(4u);
    execute_round(5u);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    std::vector<uint8_t> final_ref(ref.total_bytes), final_ovl(ovl.total_bytes);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ref.data(), ref.base, ref.total_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ovl.data(), ovl.base, ovl.total_bytes, err), err.c_str());
    EXTENSA_ASSERT(std::memcmp(final_ref.data(), final_ovl.data(), ref.total_bytes) == 0);
    EXTENSA_ASSERT(std::memcmp(post5_ovl_first.data(), final_ovl.data(), ovl.total_bytes) == 0);

    // Continue through rounds 6..7 and test reset() synchronization while commit_pending == true!
    execute_round(6u);
    execute_round(7u);
    EXTENSA_ASSERT(commit_pending);
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    commit_pending = false;
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ref.data(), ref.base, ref.total_bytes, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ovl.data(), ovl.base, ovl.total_bytes, err), err.c_str());
    EXTENSA_ASSERT(std::memcmp(final_ref.data(), final_ovl.data(), ref.total_bytes) == 0);

    // Re-launch an async commit on commit_stream, then immediately perform reset() sync + zeroing
    EXTENSA_ASSERT_MSG(cuda_event_record(ev_fork, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_wait_event(commit_stream, ev_fork, err), err.c_str());
    run_commit(ovl, rounds[0], commit_stream);
    EXTENSA_ASSERT_MSG(cuda_event_record(ev_done, commit_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(commit_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_memset_zero_async(ovl.base, ovl.total_bytes, main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(main_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(final_ovl.data(), ovl.base, ovl.total_bytes, err), err.c_str());
    for (uint8_t byte : final_ovl) {
        EXTENSA_ASSERT(byte == 0u);
    }

    if (draft_graph) cuda_graph_exec_destroy(draft_graph);
    cuda_event_destroy(ev_fork);
    cuda_event_destroy(ev_done);
    cuda_stream_destroy(commit_stream);
    cuda_stream_destroy(main_stream);

    std::printf("[PASS] stream_aux_overlapped_gdn_commit (8 rounds linear+branchB, CUDA-graph overlap, ckpt save/restore, reset, bitwise 0-diff)\n");
}

void test_qwen4_lora_config_and_synthetic_merge() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace fs = std::filesystem;

    auto bf16_to_f32_local = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto f32_to_bf16_rn_local = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7F800000u) == 0x7F800000u) {
            if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u;
            return static_cast<uint16_t>(u >> 16);
        }
        const uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    };
    auto f32_to_f16_rn_local = [](float f) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &f, sizeof(x));
        const uint32_t sign = (x >> 16) & 0x8000u;
        int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = x & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) return static_cast<uint16_t>(sign);
            mant |= 0x00800000u;
            const uint32_t shift = static_cast<uint32_t>(14 - exp);
            const uint32_t half_bit = 1u << (shift - 1u);
            const uint32_t lsb = (mant >> shift) & 1u;
            const uint32_t rounded = (mant + half_bit - 1u + lsb) >> shift;
            return static_cast<uint16_t>(sign | rounded);
        }
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        const uint32_t lsb = (mant >> 13) & 1u;
        mant += 0x0FFFu + lsb;
        if (mant & 0x00800000u) {
            mant = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    };
    auto bf16_ulp_diff = [](uint16_t a, uint16_t b) -> int32_t {
        auto ord = [](uint16_t bits) -> int32_t {
            if ((bits & 0x7FFFu) == 0u) return 0;
            return (bits & 0x8000u) ? -static_cast<int32_t>(bits & 0x7FFFu) : static_cast<int32_t>(bits);
        };
        return std::abs(ord(a) - ord(b));
    };

    // 1. adapter_config.json parser & fail-fast validation checks
    {
        std::string err;
        LoraConfig cfg;
        auto ok_json = json::parse(R"({
            "peft_type": "LORA",
            "r": 16,
            "lora_alpha": 32,
            "use_rslora": false,
            "use_dora": false,
            "fan_in_fan_out": false,
            "bias": "none",
            "lora_bias": false,
            "modules_to_save": null,
            "rank_pattern": {"q_proj": 8},
            "alpha_pattern": {"q_proj": 24.0}
        })");
        EXTENSA_ASSERT(ok_json.ok);
        EXTENSA_ASSERT_MSG(parse_lora_config(ok_json.value, cfg, err), err.c_str());
        EXTENSA_ASSERT(cfg.r == 16u && cfg.lora_alpha == 32.0f && !cfg.use_rslora);
        EXTENSA_ASSERT(cfg.rank_pattern.at("q_proj") == 8u);
        EXTENSA_ASSERT(cfg.alpha_pattern.at("q_proj") == 24.0f);

        auto ok_empty_mts = json::parse(R"({"peft_type":"LORA","r":8,"lora_alpha":16,"modules_to_save":[],"use_rslora":true})");
        EXTENSA_ASSERT(ok_empty_mts.ok && parse_lora_config(ok_empty_mts.value, cfg, err) && cfg.use_rslora);

        const char* bad_configs[] = {
            R"({"peft_type":"IA3","r":16,"lora_alpha":32})",
            R"({"peft_type":"LORA","r":0,"lora_alpha":32})",
            R"({"peft_type":"LORA","r":-8,"lora_alpha":32})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"use_dora":true})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"fan_in_fan_out":true})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"lora_bias":true})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"bias":"lora_only"})",
            R"({"peft_type":"LORA","r":16,"lora_alpha":32,"modules_to_save":["lm_head"]})",
        };
        for (const char* s : bad_configs) {
            auto p = json::parse(s);
            EXTENSA_ASSERT(p.ok);
            err.clear();
            EXTENSA_ASSERT_MSG(!parse_lora_config(p.value, cfg, err) && !err.empty(), s);
        }
    }

    // 2. Synthetic GPU + CPU BF16 LoRA merge parity for F32, BF16, F16, and mixed dtypes
    //    Includes non-tile-aligned dims (71x137, r=16), multi-K-tile (64x128, r=48), and Qwen4 shape (512x2048, r=16).
    {
        std::string err;
        VramArena vram;
        EXTENSA_ASSERT_MSG(vram.init(16ull << 20, err), err.c_str());

        struct Case {
            uint32_t rows;
            uint32_t cols;
            uint32_t rank;
            DType dt_a;
            DType dt_b;
            float scale;
        };
        const Case cases[] = {
            {71u, 137u, 16u, DType::F32,  DType::F32,  2.0f},
            {71u, 137u, 16u, DType::BF16, DType::BF16, 1.5f},
            {71u, 137u, 16u, DType::F16,  DType::F16,  0.75f},
            {64u, 128u, 48u, DType::F32,  DType::F16,  -0.5f},
            {512u, 2048u, 16u, DType::F32, DType::F32, 2.0f},
        };

        int32_t worst_ulp = 0;
        for (const auto& tc : cases) {
            const size_t nw = static_cast<size_t>(tc.rows) * tc.cols;
            const size_t na = static_cast<size_t>(tc.rank) * tc.cols;
            const size_t nb = static_cast<size_t>(tc.rows) * tc.rank;

            std::vector<uint16_t> h_w(nw);
            for (size_t i = 0; i < nw; ++i) {
                const float v = std::sin(static_cast<float>(i) * 0.013f + 0.2f) * 0.6f;
                h_w[i] = f32_to_bf16_rn_local(v);
            }

            std::vector<float> a_f32(na), b_f32(nb);
            std::vector<uint8_t> a_raw(na * dtype_bytes(tc.dt_a));
            std::vector<uint8_t> b_raw(nb * dtype_bytes(tc.dt_b));

            auto pack_arr = [&](const std::vector<float>& src, DType dt, std::vector<uint8_t>& raw) {
                if (dt == DType::F32) {
                    std::memcpy(raw.data(), src.data(), src.size() * 4);
                } else if (dt == DType::BF16) {
                    auto* p = reinterpret_cast<uint16_t*>(raw.data());
                    for (size_t i = 0; i < src.size(); ++i) p[i] = f32_to_bf16_rn_local(src[i]);
                } else {
                    auto* p = reinterpret_cast<uint16_t*>(raw.data());
                    for (size_t i = 0; i < src.size(); ++i) p[i] = f32_to_f16_rn_local(src[i]);
                }
            };
            for (size_t i = 0; i < na; ++i) a_f32[i] = std::cos(static_cast<float>(i) * 0.031f) * 0.05f;
            for (size_t i = 0; i < nb; ++i) b_f32[i] = std::sin(static_cast<float>(i) * 0.027f) * 0.05f;
            pack_arr(a_f32, tc.dt_a, a_raw);
            pack_arr(b_f32, tc.dt_b, b_raw);

            // CPU FP32 reference via lora_merge_bf16_cpu_inplace (exact FP32 accum + RN BF16)
            std::vector<uint16_t> ref_w = h_w;
            EXTENSA_ASSERT_MSG(lora_merge_bf16_cpu_inplace(
                ref_w.data(), a_raw.data(), tc.dt_a, b_raw.data(), tc.dt_b,
                tc.rows, tc.cols, tc.rank, tc.scale, err), err.c_str());

            // GPU merge
            vram.reset();
            auto* d_w = static_cast<uint16_t*>(vram.alloc(nw * 2, 256));
            void* d_a = vram.alloc(a_raw.size(), 256);
            void* d_b = vram.alloc(b_raw.size(), 256);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), nw * 2, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a, a_raw.data(), a_raw.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_b, b_raw.data(), b_raw.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(lora_merge_bf16_inplace(
                d_w, d_a, tc.dt_a, d_b, tc.dt_b, tc.rows, tc.cols, tc.rank, tc.scale, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<uint16_t> gpu_w(nw);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_w.data(), d_w, nw * 2, err), err.c_str());

            for (size_t i = 0; i < nw; ++i) {
                const float gv = bf16_to_f32_local(gpu_w[i]);
                const float rv = bf16_to_f32_local(ref_w[i]);
                EXTENSA_ASSERT(std::isfinite(gv) && std::isfinite(rv));
                const int32_t ulp = bf16_ulp_diff(gpu_w[i], ref_w[i]);
                if (ulp > worst_ulp) worst_ulp = ulp;
                EXTENSA_ASSERT_MSG(ulp <= 1, "GPU LoRA merge exceeded 1 ULP BF16 error");
            }
        }
        EXTENSA_ASSERT(worst_ulp <= 1);
    }

    // 3. End-to-end synthetic adapter directory (rslora + rank_pattern + alpha_pattern + verify_all_applied)
    {
        std::string err;
        const fs::path tmp_dir =
            fs::temp_directory_path() / ("extensa-lora-unit-test-" + std::to_string(compat::current_pid()));
        fs::remove_all(tmp_dir);
        fs::create_directories(tmp_dir);

        // Write adapter_config.json with use_rslora=true and per-target pattern overrides.
        {
            std::ofstream ofs(tmp_dir / "adapter_config.json", std::ios::binary);
            ofs << R"({
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 8,
                "use_rslora": true,
                "use_dora": false,
                "fan_in_fan_out": false,
                "bias": "none",
                "lora_bias": false,
                "modules_to_save": null,
                "rank_pattern": {"k_proj": 8},
                "alpha_pattern": {"k_proj": 16}
            })";
        }

        // Write a tiny valid adapter_model.safetensors with 2 pairs: q_proj (r=4, F32) and k_proj (r=8, BF16).
        const std::vector<float> q_a(4u * 64u, 0.02f);
        const std::vector<float> q_b(32u * 4u, 0.03f);
        const std::vector<uint16_t> k_a(8u * 64u, f32_to_bf16_rn_local(0.01f));
        const std::vector<uint16_t> k_b(16u * 8u, f32_to_bf16_rn_local(0.04f));
        {
            const uint64_t o0 = 0;
            const uint64_t o1 = o0 + q_a.size() * 4;
            const uint64_t o2 = o1 + q_b.size() * 4;
            const uint64_t o3 = o2 + k_a.size() * 2;
            const uint64_t o4 = o3 + k_b.size() * 2;
            std::string hdr = "{";
            hdr += "\"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight\":"
                   "{\"dtype\":\"F32\",\"shape\":[4,64],\"data_offsets\":[" + std::to_string(o0) + "," + std::to_string(o1) + "]},";
            hdr += "\"base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight\":"
                   "{\"dtype\":\"F32\",\"shape\":[32,4],\"data_offsets\":[" + std::to_string(o1) + "," + std::to_string(o2) + "]},";
            hdr += "\"model.language_model.layers.3.self_attn.k_proj.lora_A.weight\":"
                   "{\"dtype\":\"BF16\",\"shape\":[8,64],\"data_offsets\":[" + std::to_string(o2) + "," + std::to_string(o3) + "]},";
            hdr += "\"model.language_model.layers.3.self_attn.k_proj.lora_B.weight\":"
                   "{\"dtype\":\"BF16\",\"shape\":[16,8],\"data_offsets\":[" + std::to_string(o3) + "," + std::to_string(o4) + "]}";
            hdr += "}";
            const uint64_t hlen = hdr.size();
            std::ofstream ofs(tmp_dir / "adapter_model.safetensors", std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(&hlen), 8);
            ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            ofs.write(reinterpret_cast<const char*>(q_a.data()), static_cast<std::streamsize>(q_a.size() * 4));
            ofs.write(reinterpret_cast<const char*>(q_b.data()), static_cast<std::streamsize>(q_b.size() * 4));
            ofs.write(reinterpret_cast<const char*>(k_a.data()), static_cast<std::streamsize>(k_a.size() * 2));
            ofs.write(reinterpret_cast<const char*>(k_b.data()), static_cast<std::streamsize>(k_b.size() * 2));
        }

        LoraAdapter lora;
        EXTENSA_ASSERT_MSG(lora.load(tmp_dir.string(), 0.5f, err), err.c_str());
        EXTENSA_ASSERT(lora.pair_count() == 2u);
        const LoraPair* qp = lora.find("model.language_model.layers.3.self_attn.q_proj.weight");
        const LoraPair* kp = lora.find("model.language_model.layers.3.self_attn.k_proj.weight");
        EXTENSA_ASSERT(qp != nullptr && kp != nullptr);
        EXTENSA_ASSERT(qp->rank == 4u && std::fabs(qp->scale - static_cast<float>((8.0 / std::sqrt(4.0)) * 0.5)) < 1e-5f);
        EXTENSA_ASSERT(kp->rank == 8u && std::fabs(kp->scale - static_cast<float>((16.0 / std::sqrt(8.0)) * 0.5)) < 1e-5f);

        VramArena staging;
        EXTENSA_ASSERT_MSG(staging.init(1ull << 20, err), err.c_str());
        auto* d_q = static_cast<uint16_t*>(staging.alloc(32u * 64u * 2, 256));
        auto* d_k = static_cast<uint16_t*>(staging.alloc(16u * 64u * 2, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_q, 32u * 64u * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_k, 16u * 64u * 2, err), err.c_str());

        // Shape mismatch must fail cleanly
        EXTENSA_ASSERT(!lora.maybe_merge_gpu(d_q, qp->target_weight_name, 32u, 32u, staging, nullptr, err));
        err.clear();

        // Apply only q_proj -> verify_all_applied must fail naming k_proj!
        EXTENSA_ASSERT_MSG(lora.maybe_merge_gpu(d_q, qp->target_weight_name, 32u, 64u, staging, nullptr, err), err.c_str());
        EXTENSA_ASSERT(!lora.verify_all_applied(err));
        EXTENSA_ASSERT(err.find("k_proj.weight") != std::string::npos);
        err.clear();

        // Apply k_proj -> verify_all_applied must pass!
        EXTENSA_ASSERT_MSG(lora.maybe_merge_gpu(d_k, kp->target_weight_name, 16u, 64u, staging, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(lora.verify_all_applied(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        lora.close();
        fs::remove_all(tmp_dir);
    }

    std::printf("[PASS] qwen4_lora_config_and_synthetic_merge (F32/BF16/F16 <=1 ULP BF16, rslora/patterns, fail-fast checks)\n");
}

void test_real_qwen4_lora_adapter() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    namespace fs = std::filesystem;

    std::string lora_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_LORA_DIR"); env_dir && env_dir[0] != '\0') {
        lora_dir = env_dir;
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        lora_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-omp-v3-lora";
    }
    if (lora_dir.empty() || !fs::exists(lora_dir + "/adapter_config.json") ||
        !fs::exists(lora_dir + "/adapter_model.safetensors")) {
        std::printf("[SKIP] real_qwen4_lora_adapter (set EXTENSA_TEST_LORA_DIR to enable)\n");
        return;
    }

    std::string err;
    LoraAdapter lora;
    EXTENSA_ASSERT_MSG(lora.load(lora_dir, 1.0f, err), err.c_str());
    EXTENSA_ASSERT(lora.pair_count() == 250u);
    EXTENSA_ASSERT(lora.config().r == 16u);
    EXTENSA_ASSERT(lora.config().lora_alpha == 32.0f);
    EXTENSA_ASSERT(!lora.config().use_rslora);
    EXTENSA_ASSERT(std::fabs(lora.default_effective_scale() - 2.0f) < 1e-6f);

    // Verify all 250 pairs match exact Qwen4A3BShape dense dimensions.
    size_t checked = 0;
    auto check_pair = [&](const std::string& name, uint32_t exp_rows, uint32_t exp_cols) {
        const LoraPair* p = lora.find(name);
        EXTENSA_ASSERT_MSG(p != nullptr, ("missing expected LoRA pair: " + name).c_str());
        EXTENSA_ASSERT(p->rank == 16u);
        EXTENSA_ASSERT(p->rows == exp_rows && p->cols == exp_cols);
        EXTENSA_ASSERT(std::fabs(p->scale - 2.0f) < 1e-6f);
        ++checked;
    };
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l);
        if (!S::is_qsa_layer(l)) {
            check_pair(lp + ".linear_attn.in_proj_qkv.weight", S::kGdnQkvDim, S::kHiddenSize);
            check_pair(lp + ".linear_attn.in_proj_z.weight", S::kGdnValDim, S::kHiddenSize);
            check_pair(lp + ".linear_attn.out_proj.weight", S::kHiddenSize, S::kGdnValDim);
        } else {
            check_pair(lp + ".self_attn.q_proj.weight", S::kQsaQProjOut, S::kHiddenSize);
            check_pair(lp + ".self_attn.k_proj.weight", S::kQsaKvDim, S::kHiddenSize);
            check_pair(lp + ".self_attn.v_proj.weight", S::kQsaKvDim, S::kHiddenSize);
            check_pair(lp + ".self_attn.o_proj.weight", S::kHiddenSize, S::kQsaQDim);
        }
        check_pair(lp + ".mlp.shared_expert.gate_proj.weight", S::kSharedInter, S::kHiddenSize);
        check_pair(lp + ".mlp.shared_expert.up_proj.weight", S::kSharedInter, S::kHiddenSize);
        check_pair(lp + ".mlp.shared_expert.down_proj.weight", S::kHiddenSize, S::kSharedInter);
    }
    EXTENSA_ASSERT(checked == 250u && checked == lora.pair_count());

    // Run 1 real tensor GPU merge parity test against CPU FP32 reference on layer 0 shared_expert.gate_proj [512, 2048].
    const std::string test_target = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight";
    constexpr uint32_t kR = S::kSharedInter;
    constexpr uint32_t kC = S::kHiddenSize;
    std::vector<uint16_t> h_w(static_cast<size_t>(kR) * kC);
    for (size_t i = 0; i < h_w.size(); ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.007f) * 0.25f;
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        h_w[i] = static_cast<uint16_t>(u >> 16);
    }
    std::vector<uint16_t> ref_w = h_w;
    EXTENSA_ASSERT_MSG(lora.maybe_merge_cpu(ref_w.data(), test_target, kR, kC, err), err.c_str());

    lora.reset_applied();
    VramArena staging;
    EXTENSA_ASSERT_MSG(staging.init(8ull << 20, err), err.c_str());
    auto* d_w = static_cast<uint16_t*>(staging.alloc(h_w.size() * 2, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 2, err), err.c_str());
    const auto t0 = std::chrono::steady_clock::now();
    EXTENSA_ASSERT_MSG(lora.maybe_merge_gpu(d_w, test_target, kR, kC, staging, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    const double merge_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<uint16_t> gpu_w(h_w.size());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_w.data(), d_w, gpu_w.size() * 2, err), err.c_str());

    auto bf16_ord = [](uint16_t bits) -> int32_t {
        if ((bits & 0x7FFFu) == 0u) return 0;
        return (bits & 0x8000u) ? -static_cast<int32_t>(bits & 0x7FFFu) : static_cast<int32_t>(bits);
    };
    int32_t max_ulp = 0;
    size_t changed = 0;
    for (size_t i = 0; i < gpu_w.size(); ++i) {
        if (gpu_w[i] != h_w[i]) ++changed;
        const int32_t ulp = std::abs(bf16_ord(gpu_w[i]) - bf16_ord(ref_w[i]));
        if (ulp > max_ulp) max_ulp = ulp;
        EXTENSA_ASSERT(ulp <= 1);
    }
    EXTENSA_ASSERT(changed > 0u);
    EXTENSA_ASSERT(!lora.verify_all_applied(err));
    EXTENSA_ASSERT(err.find("249/250") != std::string::npos);

    std::printf("[PASS] real_qwen4_lora_adapter (250/250 pairs r=16 alpha=32 verified, 512x2048 GPU merge in %.2f ms, max_ulp=%d, changed=%zu)\n",
                merge_ms, max_ulp, changed);
}

void test_gdn_wy_prefill_parity_and_bench() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    std::string err;

    constexpr uint32_t kMaxT = 512u;
    constexpr uint32_t kQkvDim = S::kGdnQkvDim;   // 8192
    constexpr uint32_t kKeyDim = S::kGdnKeyDim;   // 2048
    constexpr uint32_t kValDim = S::kGdnValDim;   // 4096
    constexpr uint32_t kHk = S::kGdnKeyHeads;     // 16
    constexpr uint32_t kHv = S::kGdnValHeads;     // 32
    constexpr uint32_t kHd = S::kGdnHeadDim;      // 128
    constexpr float kEps = 1e-6f;

    const uint64_t wy_scratch_max = kernels::gdn_wy_prefill_scratch_bytes(kMaxT, kHv);
    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(256u, kHv) <= (16ull << 20));  // fits inside 16 MiB d_m_moe_inter

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(128ull << 20, err), err.c_str());

    auto* d_qkv_in = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 4u, 256));
    auto* d_qkv_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 4u, 256));
    auto* d_qkv_par = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kQkvDim * 4u, 256));
    auto* d_conv_w = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kQkvDim) * 4u * 4u, 256));
    auto* d_hist_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kQkvDim) * 3u * 4u, 256));
    auto* d_hist_par = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kQkvDim) * 3u * 4u, 256));
    auto* d_alpha_in = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_beta_in = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_gate_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_beta_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kHv * 4u, 256));
    auto* d_dt_bias = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * 4u, 256));
    auto* d_a_negexp = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * 4u, 256));
    auto* d_z = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    auto* d_gamma = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHd) * 4u, 256));
    auto* d_st_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 4u, 256));
    auto* d_st_wy = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kHv) * kHd * kHd * 4u, 256));
    auto* d_out_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    auto* d_out_wy = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    auto* d_raw_scratch = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxT) * kValDim * 4u, 256));
    void* d_wy_scratch = arena.alloc(wy_scratch_max, 256);

    std::mt19937 rng(42064);
    std::uniform_real_distribution<float> udist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> st_dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> dt_dist(-2.0f, 0.5f);
    std::uniform_real_distribution<float> aneg_dist(-0.8f, -0.02f);
    std::uniform_real_distribution<float> gdist(0.5f, 1.5f);

    std::vector<float> h_qkv_in(static_cast<size_t>(kMaxT) * kQkvDim);
    std::vector<float> h_conv_w(static_cast<size_t>(kQkvDim) * 4u);
    std::vector<float> h_hist_init(static_cast<size_t>(kQkvDim) * 3u);
    std::vector<float> h_alpha(static_cast<size_t>(kMaxT) * kHv);
    std::vector<float> h_beta(static_cast<size_t>(kMaxT) * kHv);
    std::vector<float> h_dt_bias(kHv);
    std::vector<float> h_a_negexp(kHv);
    std::vector<float> h_z(static_cast<size_t>(kMaxT) * kValDim);
    std::vector<float> h_gamma(kHd);
    std::vector<float> h_st_init(static_cast<size_t>(kHv) * kHd * kHd);

    for (auto& x : h_qkv_in) x = udist(rng);
    for (auto& x : h_conv_w) x = udist(rng);
    for (auto& x : h_hist_init) x = udist(rng);
    for (auto& x : h_alpha) x = dt_dist(rng);
    for (auto& x : h_beta) x = udist(rng) * 2.0f;
    for (auto& x : h_dt_bias) x = dt_dist(rng);
    for (auto& x : h_a_negexp) x = aneg_dist(rng);
    for (auto& x : h_z) x = udist(rng) * 2.0f;
    for (auto& x : h_gamma) x = gdist(rng);
    for (auto& x : h_st_init) x = st_dist(rng);

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qkv_in, h_qkv_in.data(), h_qkv_in.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_alpha_in, h_alpha.data(), h_alpha.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_beta_in, h_beta.data(), h_beta.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_dt_bias, h_dt_bias.data(), h_dt_bias.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_a_negexp, h_a_negexp.data(), h_a_negexp.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_z, h_z.data(), h_z.size() * 4u, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4u, err), err.c_str());

    auto compute_err = [](const std::vector<float>& ref, const std::vector<float>& got,
                          double& rel_l2, double& max_abs) {
        double num = 0.0, den = 0.0;
        max_abs = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(ref[i]) && std::isfinite(got[i]));
            const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
            num += d * d;
            den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            max_abs = std::max(max_abs, std::fabs(d));
        }
        rel_l2 = std::sqrt(num / (den + 1e-30));
    };

    const uint32_t test_Ts[] = {1u, 7u, 63u, 64u, 65u, 128u, 256u, 512u};
    for (uint32_t T : test_Ts) {
        // Reset non-zero initial conv halo & recurrent state for both ref and WY paths!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        // Seed d_out_ref / d_out_wy with z so we also test in-place z == out!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(T) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(T) * kValDim * 4u, err), err.c_str());

        // Reference sequential conv1d+SiLU vs new 2D-parallel conv1d+SiLU (verify bit-exact output BEFORE preprocess!)
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_ref,
                                                         T, kQkvDim, nullptr, 0, 0, nullptr, err, true, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_par, d_qkv_in, d_conv_w, d_qkv_par,
                                                              T, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        {
            std::vector<float> h_qr(static_cast<size_t>(T) * kQkvDim), h_qp(static_cast<size_t>(T) * kQkvDim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_qr.data(), d_qkv_ref, h_qr.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_qp.data(), d_qkv_par, h_qp.size() * 4u, err), err.c_str());
            double conv_rel = 0.0, conv_max = 0.0;
            compute_err(h_qr, h_qp, conv_rel, conv_max);
            EXTENSA_ASSERT(conv_max == 0.0);
        }

        // Reference sequential GDN: gdn_preprocess_window -> gdn_recurrent_window
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qkv_ref, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_gate_ref, d_beta_ref, T, kQkvDim, kKeyDim,
                                                          kHk, kHv, kHd, kEps, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                         T, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                         d_out_ref, d_gamma, kEps, true),
                           err.c_str());

        // New parallel GDN: gdn_wy_prefill (with in-place z == out via d_raw_scratch)
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_wy, d_wy_scratch, T, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                   d_out_wy, d_gamma, kEps, true, d_raw_scratch),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_hist_r(h_hist_init.size()), h_hist_p(h_hist_init.size());
        std::vector<float> h_out_r(static_cast<size_t>(T) * kValDim), h_out_p(static_cast<size_t>(T) * kValDim);
        std::vector<float> h_st_r(h_st_init.size()), h_st_p(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_r.data(), d_hist_ref, h_hist_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_p.data(), d_hist_par, h_hist_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_r.data(), d_out_ref, h_out_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_p.data(), d_out_wy, h_out_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_r.data(), d_st_ref, h_st_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_p.data(), d_st_wy, h_st_p.size() * 4u, err), err.c_str());

        double hist_rel = 0.0, hist_max = 0.0;
        double y_rel = 0.0, y_max = 0.0;
        double st_rel = 0.0, st_max = 0.0;
        compute_err(h_hist_r, h_hist_p, hist_rel, hist_max);
        compute_err(h_out_r, h_out_p, y_rel, y_max);
        compute_err(h_st_r, h_st_p, st_rel, st_max);

        std::printf("  [gdn_wy T=%3u] conv_max=0.00e+00 hist_max=%.2e  y_rel_l2=%.2e y_max_abs=%.2e  st_rel_l2=%.2e st_max_abs=%.2e\n",
                    T, hist_max, y_rel, y_max, st_rel, st_max);
        EXTENSA_ASSERT(hist_max == 0.0);
        // BF16 Tensor Core (7-bit mantissa, RMS rounding floor ~2.25e-3) parity bounds:
        EXTENSA_ASSERT(y_rel < 5e-3 && y_max < 3e-2);
        EXTENSA_ASSERT(st_rel < 5e-3 && st_max < 1e-3);
    }

    // Verify read-only state (write_state=false) and state-only (out=nullptr) modes on T=65!
    {
        constexpr uint32_t kModeT = 65u;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_par, d_qkv_in, d_conv_w, d_qkv_par,
                                                              kModeT, kQkvDim, nullptr, err, true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_wy, d_wy_scratch, kModeT, kQkvDim, kKeyDim, kHk, kHv,
                                                   nullptr, err, nullptr, nullptr, kEps, /*write_state=*/false),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_st_ro(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_ro.data(), d_st_wy, h_st_ro.size() * 4u, err), err.c_str());
        double ro_rel = 0.0, ro_max = 0.0;
        compute_err(h_st_init, h_st_ro, ro_rel, ro_max);
        EXTENSA_ASSERT(ro_max == 0.0);

        // State-only (out=nullptr) must match full state update bit-exact!
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_ref, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   d_out_ref, d_wy_scratch, kModeT, kQkvDim, kKeyDim, kHk, kHv,
                                                   nullptr, err, nullptr, nullptr, kEps, /*write_state=*/true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(d_st_wy, d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                   nullptr, d_wy_scratch, kModeT, kQkvDim, kKeyDim, kHk, kHv,
                                                   nullptr, err, nullptr, nullptr, kEps, /*write_state=*/true),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_st_full(h_st_init.size()), h_st_only(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_full.data(), d_st_ref, h_st_full.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_only.data(), d_st_wy, h_st_only.size() * 4u, err), err.c_str());
        double so_rel = 0.0, so_max = 0.0;
        compute_err(h_st_full, h_st_only, so_rel, so_max);
        EXTENSA_ASSERT(so_max == 0.0);
    }

    // Multi-tile continuity check: 2 x 256 tiles (matching forward_prefill_gpu T=256) vs 1 x 512 reference!
    {
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_ref, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_hist_par, h_hist_init.data(), h_hist_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_ref, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_st_wy, h_st_init.data(), h_st_init.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_ref, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_out_wy, h_z.data(), static_cast<size_t>(kMaxT) * kValDim * 4u, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_ref,
                                                         kMaxT, kQkvDim, nullptr, 0, 0, nullptr, err, true, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qkv_ref, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                          d_gate_ref, d_beta_ref, kMaxT, kQkvDim, kKeyDim,
                                                          kHk, kHv, kHd, kEps, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                         kMaxT, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                         d_out_ref, d_gamma, kEps, true),
                           err.c_str());

        for (uint32_t off = 0u; off < kMaxT; off += 256u) {
            EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(
                                   d_hist_par, d_qkv_in + static_cast<size_t>(off) * kQkvDim,
                                   d_conv_w, d_qkv_par + static_cast<size_t>(off) * kQkvDim,
                                   256u, kQkvDim, nullptr, err, true),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prefill(
                                   d_st_wy, d_qkv_par + static_cast<size_t>(off) * kQkvDim,
                                   d_alpha_in + static_cast<size_t>(off) * kHv,
                                   d_beta_in + static_cast<size_t>(off) * kHv,
                                   d_dt_bias, d_a_negexp,
                                   d_out_wy + static_cast<size_t>(off) * kValDim,
                                   d_wy_scratch, 256u, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                   d_out_wy + static_cast<size_t>(off) * kValDim, d_gamma, kEps, true, d_raw_scratch),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_hist_r(h_hist_init.size()), h_hist_p(h_hist_init.size());
        std::vector<float> h_out_r(static_cast<size_t>(kMaxT) * kValDim), h_out_p(static_cast<size_t>(kMaxT) * kValDim);
        std::vector<float> h_st_r(h_st_init.size()), h_st_p(h_st_init.size());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_r.data(), d_hist_ref, h_hist_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_hist_p.data(), d_hist_par, h_hist_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_r.data(), d_out_ref, h_out_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_out_p.data(), d_out_wy, h_out_p.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_r.data(), d_st_ref, h_st_r.size() * 4u, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_st_p.data(), d_st_wy, h_st_p.size() * 4u, err), err.c_str());

        double hist_rel = 0.0, hist_max = 0.0, y_rel = 0.0, y_max = 0.0, st_rel = 0.0, st_max = 0.0;
        compute_err(h_hist_r, h_hist_p, hist_rel, hist_max);
        compute_err(h_out_r, h_out_p, y_rel, y_max);
        compute_err(h_st_r, h_st_p, st_rel, st_max);
        std::printf("  [gdn_wy 2x256] conv_hist_max=%.2e  y_rel_l2=%.2e y_max_abs=%.2e  st_rel_l2=%.2e st_max_abs=%.2e\n",
                    hist_max, y_rel, y_max, st_rel, st_max);
        EXTENSA_ASSERT(hist_max == 0.0);
        EXTENSA_ASSERT(y_rel < 5e-3 && y_max < 3e-2);
        EXTENSA_ASSERT(st_rel < 5e-3 && st_max < 1e-3);
    }

    // 30-layer GDN prefill GPU micro-benchmark on T=256 & T=512 (per-stage breakdown!)
    for (uint32_t bench_T : {256u, 512u}) {
        constexpr int kWarmup = 10;
        constexpr int kLayers = 30;
        constexpr int kIters = 10;

        auto bench_fn = [&](auto fn) -> double {
            for (int i = 0; i < kWarmup; ++i) fn();
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            auto ts = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                for (int l = 0; l < kLayers; ++l) fn();
            }
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count() / kIters;
        };

        const double old_conv_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_window(d_hist_ref, d_qkv_in, d_conv_w, d_qkv_ref,
                                                             bench_T, kQkvDim, nullptr, 0, 0, nullptr, err, true, 0u),
                               err.c_str());
        });
        const double old_prep_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_preprocess_window(d_qkv_ref, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                              d_gate_ref, d_beta_ref, bench_T, kQkvDim, kKeyDim,
                                                              kHk, kHv, kHd, kEps, nullptr, err),
                               err.c_str());
        });
        const double old_rec_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window(d_st_ref, d_qkv_ref, d_gate_ref, d_beta_ref, d_out_ref,
                                                             bench_T, kQkvDim, kKeyDim, kHk, kHv, nullptr, err,
                                                             d_z, d_gamma, kEps, true),
                               err.c_str());
        });
        const double new_conv_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_conv_silu_prefill_par(d_hist_par, d_qkv_in, d_conv_w, d_qkv_par,
                                                                  bench_T, kQkvDim, nullptr, err, true),
                               err.c_str());
        });
        const double new_wy_prep_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_prep(d_qkv_par, d_alpha_in, d_beta_in, d_dt_bias, d_a_negexp,
                                                    d_wy_scratch, bench_T, kQkvDim, kKeyDim, kHk, kHv, kEps, nullptr, err),
                               err.c_str());
        });
        const double new_wy_so_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_wy_state_and_out(d_st_wy, d_wy_scratch, d_raw_scratch,
                                                             bench_T, kHv, nullptr, err, true),
                               err.c_str());
        });
        const double new_norm_ms = bench_fn([&]() {
            EXTENSA_ASSERT_MSG(kernels::gdn_out_norm_gate(d_raw_scratch, d_z, d_gamma, d_out_wy,
                                                          kHv, kHd, kEps, nullptr, err, bench_T),
                               err.c_str());
        });

        const double old_total = old_conv_ms + old_prep_ms + old_rec_ms;
        const double new_total = new_conv_ms + new_wy_prep_ms + new_wy_so_ms + new_norm_ms;
        std::printf("  [bench T=%3u, 30L] OLD: conv=%.2f + prep=%.2f + rec=%.2f = %.2f ms\n",
                    bench_T, old_conv_ms, old_prep_ms, old_rec_ms, old_total);
        std::printf("  [bench T=%3u, 30L] NEW: conv=%.2f + wy_prep=%.2f + wy_so=%.2f + norm=%.2f = %.2f ms (%.2fx total, %.2fx conv, %.2fx gdn)\n",
                    bench_T, new_conv_ms, new_wy_prep_ms, new_wy_so_ms, new_norm_ms, new_total,
                    old_total / std::max(new_total, 1e-6),
                    old_conv_ms / std::max(new_conv_ms, 1e-6),
                    (old_prep_ms + old_rec_ms) / std::max(new_wy_prep_ms + new_wy_so_ms + new_norm_ms, 1e-6));
    }

    std::printf("[PASS] gdn_wy_prefill_parity_and_bench\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_INKLING2_MINI

void test_inkling2_shape_and_schedule() {
    using S = extensa::models::inkling2_mini::Inkling2MiniShape;
    const auto sched = S::build_visit_schedule();
    EXTENSA_ASSERT(sched.size() == 48u);
    uint32_t n_local = 0, n_global = 0, n_loop = 0;
    for (uint32_t vi = 0; vi < S::kNumVisits; ++vi) {
        EXTENSA_ASSERT(sched[vi].visit_idx == vi);
        if (sched[vi].is_global) ++n_global;
        else ++n_local;
        if (sched[vi].is_loop) ++n_loop;
    }
    EXTENSA_ASSERT(n_local == 40u && n_global == 8u && n_loop == 36u);
    // Prelude 0..5, Pass 0: 6..17, Pass 1: 18..29 -> layer 6..17, Pass 2: 30..41 -> layer 6..17, Coda 42..47 -> 18..23
    EXTENSA_ASSERT(sched[0].physical_layer == 0u && !sched[0].is_loop && !sched[0].is_global);
    EXTENSA_ASSERT(sched[5].physical_layer == 5u && !sched[5].is_loop && sched[5].is_global);
    EXTENSA_ASSERT(sched[6].physical_layer == 6u && sched[6].is_loop && sched[6].pass == 0u);
    EXTENSA_ASSERT(sched[18].physical_layer == 6u && sched[18].is_loop && sched[18].pass == 1u);
    EXTENSA_ASSERT(sched[30].physical_layer == 6u && sched[30].is_loop && sched[30].pass == 2u);
    EXTENSA_ASSERT(sched[42].physical_layer == 18u && !sched[42].is_loop && !sched[42].is_global);
    EXTENSA_ASSERT(sched[47].physical_layer == 23u && !sched[47].is_loop && sched[47].is_global);
    EXTENSA_ASSERT(S::kExpertSlotBytes == 4479232ull);
    std::printf("[PASS] inkling2_shape_and_schedule (48 visits: 6 prelude + 3x12 loop + 6 coda, 40L+8G)\n");
}

void test_inkling2_kernels_parity() {
    using namespace extensa;
    using namespace extensa::models::inkling2_mini;
    using S = Inkling2MiniShape;
    std::string err;

    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());

    // 1. depth_attn_batch (AttnRes) parity vs CPU FP64
    {
        constexpr uint32_t B = 2u, NBLK = 3u;
        std::vector<float> h_blocks(B * S::kMaxAttnResBlocks * S::kHiddenSize, 0.0f);
        std::vector<float> h_partial(B * S::kHiddenSize);
        std::vector<float> h_q(S::kHiddenSize);
        for (size_t i = 0; i < h_blocks.size(); ++i) h_blocks[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.5f;
        for (size_t i = 0; i < h_partial.size(); ++i) h_partial[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.5f;
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(static_cast<float>(i) * 0.031f);

        auto* d_blocks = static_cast<float*>(arena.alloc(h_blocks.size() * 4, 256));
        auto* d_part = static_cast<float*>(arena.alloc(h_partial.size() * 4, 256));
        auto* d_q = static_cast<float*>(arena.alloc(h_q.size() * 4, 256));
        auto* d_out = static_cast<float*>(arena.alloc(B * S::kHiddenSize * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_blocks, h_blocks.data(), h_blocks.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_part, h_partial.data(), h_partial.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::depth_attn_batch(d_blocks, NBLK, d_part, d_q, d_out, B, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> got(B * S::kHiddenSize);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_out, got.size() * 4, err), err.c_str());
        double max_diff = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            double logits[4];
            double mx = -1e30;
            for (uint32_t c = 0; c <= NBLK; ++c) {
                const float* src = (c < NBLK)
                    ? (h_blocks.data() + (b * S::kMaxAttnResBlocks + c) * S::kHiddenSize)
                    : (h_partial.data() + b * S::kHiddenSize);
                double dot = 0.0;
                for (uint32_t d = 0; d < S::kHiddenSize; ++d) dot += static_cast<double>(h_q[d]) * src[d];
                logits[c] = dot / std::sqrt(static_cast<double>(S::kHiddenSize));
                mx = std::max(mx, logits[c]);
            }
            double w[4], den = 0.0;
            for (uint32_t c = 0; c <= NBLK; ++c) { w[c] = std::exp(logits[c] - mx); den += w[c]; }
            for (uint32_t c = 0; c <= NBLK; ++c) w[c] /= den;
            for (uint32_t d = 0; d < S::kHiddenSize; ++d) {
                double ref = 0.0;
                for (uint32_t c = 0; c <= NBLK; ++c) {
                    const float* src = (c < NBLK)
                        ? (h_blocks.data() + (b * S::kMaxAttnResBlocks + c) * S::kHiddenSize)
                        : (h_partial.data() + b * S::kHiddenSize);
                    ref += w[c] * src[d];
                }
                max_diff = std::max(max_diff, std::fabs(got[b * S::kHiddenSize + d] - ref));
            }
        }
        EXTENSA_ASSERT(max_diff < 1e-5);
    }

    // 2. static_sconv_batch + dynamic_sconv_batch parity (multi-step batch vs step-by-step CPU FP64)
    {
        constexpr uint32_t B = 5u, W = S::kKvDim;
        std::vector<float> h_x(B * W);
        std::vector<uint16_t> h_w(W * 4u);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.07f);
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = f32_to_bf16(std::cos(static_cast<float>(i) * 0.11f) * 0.3f);

        auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4, 256));
        auto* d_w = static_cast<uint16_t*>(arena.alloc(h_w.size() * 2, 256));
        auto* d_ring = static_cast<float*>(arena.alloc(S::kConvRingSlots * W * 4, 256));
        auto* d_out = static_cast<float*>(arena.alloc(B * W * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_memset_zero(d_ring, S::kConvRingSlots * W * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_w, h_w.data(), h_w.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::static_sconv_batch(d_x, d_w, d_ring, d_out, B, W, 0u, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got(B * W);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_out, got.size() * 4, err), err.c_str());

        double max_diff = 0.0;
        for (uint32_t c = 0; c < W; ++c) {
            const double w0 = bf16_to_f32(h_w[c * 4 + 0]);
            const double w1 = bf16_to_f32(h_w[c * 4 + 1]);
            const double w2 = bf16_to_f32(h_w[c * 4 + 2]);
            const double w3 = bf16_to_f32(h_w[c * 4 + 3]);
            double h0 = 0.0, h1 = 0.0, h2 = 0.0;
            for (uint32_t b = 0; b < B; ++b) {
                const double cur = h_x[b * W + c];
                const double ref = (w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur + cur) / std::sqrt(5.0);
                max_diff = std::max(max_diff, std::fabs(got[b * W + c] - ref));
                h0 = h1; h1 = h2; h2 = cur;
            }
        }
        EXTENSA_ASSERT(max_diff < 1e-5);
    }

    // 3. route_topk_bias_batch parity vs CPU reference
    {
        constexpr uint32_t B = 4u;
        std::vector<float> h_logits(B * S::kNumExperts);
        std::vector<float> h_bias(S::kNumExperts);
        for (size_t i = 0; i < h_logits.size(); ++i) h_logits[i] = std::sin(static_cast<float>(i) * 0.37f) * 2.5f;
        for (size_t i = 0; i < h_bias.size(); ++i) h_bias[i] = std::cos(static_cast<float>(i) * 0.23f) * 0.4f;

        auto* d_l = static_cast<float*>(arena.alloc(h_logits.size() * 4, 256));
        auto* d_b = static_cast<float*>(arena.alloc(h_bias.size() * 4, 256));
        auto* d_ids = static_cast<int32_t*>(arena.alloc(B * S::kTopK * 4, 256));
        auto* d_ws = static_cast<float*>(arena.alloc(B * S::kTopK * 4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_l, h_logits.data(), h_logits.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_b, h_bias.data(), h_bias.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::route_topk_bias_batch(d_l, d_b, d_ids, d_ws, B, S::kRouteScale, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<int32_t> got_ids(B * S::kTopK);
        std::vector<float> got_ws(B * S::kTopK);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ids.data(), d_ids, got_ids.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_ws.data(), d_ws, got_ws.size() * 4, err), err.c_str());

        for (uint32_t b = 0; b < B; ++b) {
            std::vector<uint32_t> ord(S::kNumExperts);
            std::iota(ord.begin(), ord.end(), 0u);
            auto raw_s = [&](uint32_t e) { return 1.0 / (1.0 + std::exp(-static_cast<double>(h_logits[b * S::kNumExperts + e]))); };
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t c) {
                const double ba = raw_s(a) + h_bias[a];
                const double bc = raw_s(c) + h_bias[c];
                return (ba != bc) ? (ba > bc) : (a < c);
            });
            double tot = 0.0;
            for (uint32_t k = 0; k < S::kTopK; ++k) tot += raw_s(ord[k]);
            double wsum = 0.0;
            for (uint32_t k = 0; k < S::kTopK; ++k) {
                EXTENSA_ASSERT(got_ids[b * S::kTopK + k] == static_cast<int32_t>(ord[k]));
                const double ref_w = raw_s(ord[k]) * (S::kRouteScale / (tot + 1e-20));
                EXTENSA_ASSERT(std::fabs(got_ws[b * S::kTopK + k] - ref_w) < 1e-4);
                wsum += got_ws[b * S::kTopK + k];
            }
            EXTENSA_ASSERT(std::fabs(wsum - S::kRouteScale) < 1e-4);
        }
    }

    // 4. final_logit_softcap + argmax_logits parity
    {
        std::vector<float> h_l(S::kVocabPadded, -5.0f);
        h_l[12345] = 42.0f;
        h_l[S::kVocabUnpadded + 10] = 999.0f;  // padded vocab slot must be masked!
        auto* d_l = static_cast<float*>(arena.alloc(h_l.size() * 4, 256));
        auto* d_id = static_cast<int32_t*>(arena.alloc(4, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_l, h_l.data(), h_l.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::final_logit_softcap(d_l, S::kVocabUnpadded, S::kVocabPadded, S::kFinalSoftcap, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::argmax_logits(d_l, S::kVocabUnpadded, d_id, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        int32_t got_id = -1;
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&got_id, d_id, 4, err), err.c_str());
        EXTENSA_ASSERT(got_id == 12345);
        std::vector<float> got_l(S::kVocabPadded);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_l.data(), d_l, got_l.size() * 4, err), err.c_str());
        EXTENSA_ASSERT(std::fabs(got_l[12345] - 30.0f * std::tanh(42.0f / 30.0f)) < 5e-3f);
        EXTENSA_ASSERT(got_l[S::kVocabUnpadded + 10] < -1e20f);
    }

    // 5. attn_prep_store_fp8_batch + relative_attention_gated_fp8_batch parity (2 tokens, sink + rel bias + gate)
    {
        constexpr uint32_t B = 2u, KVCAP = 64u;
        std::vector<float> h_qrgs(B * S::kQrgsPaddedDim, 0.0f);
        std::vector<float> h_ck(B * S::kKvDim);
        std::vector<float> h_cv(B * S::kKvDim);
        std::vector<uint16_t> h_qc(S::kQDim, f32_to_bf16(1.0f));
        std::vector<uint16_t> h_rc(S::kRDim, f32_to_bf16(1.0f));
        std::vector<uint16_t> h_rp(S::kDRel * S::kRelExtent, f32_to_bf16(0.05f));
        for (size_t i = 0; i < B * S::kQrgsRawDim; ++i) h_qrgs[(i / S::kQrgsRawDim) * S::kQrgsPaddedDim + (i % S::kQrgsRawDim)] = std::sin(static_cast<float>(i) * 0.03f) * 0.4f;
        for (size_t i = 0; i < h_ck.size(); ++i) h_ck[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.4f;
        for (size_t i = 0; i < h_cv.size(); ++i) h_cv[i] = std::sin(static_cast<float>(i) * 0.09f) * 0.5f;

        auto* d_qrgs = static_cast<float*>(arena.alloc(h_qrgs.size() * 4, 256));
        auto* d_ck = static_cast<float*>(arena.alloc(h_ck.size() * 4, 256));
        auto* d_cv = static_cast<float*>(arena.alloc(h_cv.size() * 4, 256));
        auto* d_qc = static_cast<uint16_t*>(arena.alloc(h_qc.size() * 2, 256));
        auto* d_rc = static_cast<uint16_t*>(arena.alloc(h_rc.size() * 2, 256));
        auto* d_rp = static_cast<uint16_t*>(arena.alloc(h_rp.size() * 2, 256));
        auto* d_kc = static_cast<uint8_t*>(arena.alloc(KVCAP * S::kKvDim, 256));
        auto* d_vc = static_cast<uint8_t*>(arena.alloc(KVCAP * S::kKvDim, 256));
        auto* d_ks = static_cast<uint16_t*>(arena.alloc(KVCAP * S::kNumKvHeads * 2, 256));
        auto* d_vs = static_cast<uint16_t*>(arena.alloc(KVCAP * S::kNumKvHeads * 2, 256));
        auto* d_out = static_cast<float*>(arena.alloc(B * S::kQDim * 4, 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qrgs, h_qrgs.data(), h_qrgs.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ck, h_ck.data(), h_ck.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cv, h_cv.data(), h_cv.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qc, h_qc.data(), h_qc.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rc, h_rc.data(), h_rc.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_rp, h_rp.data(), h_rp.size() * 2, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::attn_prep_store_fp8_batch(
            d_qrgs, d_ck, d_cv, d_qc, d_rc, d_kc, d_vc, d_ks, d_vs, KVCAP, /*is_global=*/false, B, 0u, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(kernels::relative_attention_gated_fp8_batch(
            d_qrgs, d_rp, d_kc, d_vc, d_ks, d_vs, d_out, KVCAP, S::kSwaWindow, B, 0u, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> got(B * S::kQDim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(got.data(), d_out, got.size() * 4, err), err.c_str());
        for (float v : got) EXTENSA_ASSERT(std::isfinite(v));
    }

    std::printf("[PASS] inkling2_kernels_parity (AttnRes, sconv, router+bias, softcap+argmax, rel-attn+sink)\n");
}

void test_inkling2_softcap_moe_gpu_cpu_parity() {
    using namespace extensa;
    using namespace extensa::models::inkling2_mini;
    using S = Inkling2MiniShape;
    std::string err;

    // Build 2 synthetic packed Inkling-2-Mini NVFP4 expert slots (H=2304, I=1152) and verify
    // GPU TC grouped MoE vs CPU AVX-VNNI grouped MoE with gate_softcap=4.0, up_softcap=25.0!
    constexpr uint32_t kE = 2u;
    constexpr uint32_t kB = 2u;
    std::vector<uint8_t> h_slots(kE * S::kExpertSlotBytes, 0);
    uint64_t rng = 0x123456789ABCDEF1ull;
    auto next_u8 = [&]() -> uint8_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<uint8_t>((rng * 0x2545F4914F6CDD1Dull) >> 56);
    };
    for (uint32_t e = 0; e < kE; ++e) {
        uint8_t* sl = h_slots.data() + e * S::kExpertSlotBytes;
        for (uint64_t i = 0; i < S::kMetaOff; ++i) sl[i] = next_u8();
        // Keep FP8 group scales positive normal (0x38 = 1.0f in FP8 E4M3)
        std::memset(sl + S::kGateScaleOff, 0x38, S::kGateScaleBytes);
        std::memset(sl + S::kUpScaleOff, 0x38, S::kUpScaleBytes);
        std::memset(sl + S::kDownScaleOff, 0x38, S::kDownScaleBytes);
        ExpertMeta meta{};
        meta.gate_weight_scale2 = 0.02f;
        meta.up_weight_scale2 = 0.02f;
        meta.down_weight_scale2 = 0.02f;
        std::memcpy(sl + S::kMetaOff, &meta, sizeof(meta));
    }

    std::vector<float> h_x(kB * S::kHiddenSize);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.05f) * 1.5f;

    // Both tokens routed to both experts
    const uint32_t u_off[kE] = {0u, 2u};
    const uint32_t u_cnt[kE] = {2u, 2u};
    const uint32_t p_tok[4] = {0u, 1u, 0u, 1u};
    const float p_w[4] = {3.0f, 5.0f, 5.0f, 3.0f};

    std::vector<float> cpu_out(kB * S::kHiddenSize, 0.0f);
    ops::CpuNvfp4Pool pool;
    pool.init(4);
    const uint8_t* h_ptrs[kE] = {h_slots.data(), h_slots.data() + S::kExpertSlotBytes};
    pool.run_grouped_misses(
        h_ptrs, u_off, u_cnt, kE, p_tok, p_w,
        h_x.data(), cpu_out.data(), kB, S::kHiddenSize, S::kMoeInter,
        S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
        S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
        nullptr, S::kGateSoftcap, S::kUpSoftcap);
    pool.shutdown();

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
    auto* d_slots_mem = static_cast<uint8_t*>(arena.alloc(h_slots.size(), 256));
    auto* d_ptrs = static_cast<const uint8_t**>(arena.alloc(kE * sizeof(const uint8_t*), 256));
    auto* d_uoff = static_cast<uint32_t*>(arena.alloc(kE * 4, 256));
    auto* d_ucnt = static_cast<uint32_t*>(arena.alloc(kE * 4, 256));
    auto* d_ptok = static_cast<uint32_t*>(arena.alloc(4 * 4, 256));
    auto* d_pw = static_cast<float*>(arena.alloc(4 * 4, 256));
    auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * 4, 256));
    auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(h_x.size() * 2, 256));
    auto* d_inter = static_cast<float*>(arena.alloc(4 * S::kMoeInter * 4, 256));
    auto* d_out = static_cast<float*>(arena.alloc(kB * S::kHiddenSize * 4, 256));

    const uint8_t* dev_ptrs[kE] = {d_slots_mem, d_slots_mem + S::kExpertSlotBytes};
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_slots_mem, h_slots.data(), h_slots.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptrs, dev_ptrs, sizeof(dev_ptrs), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_uoff, u_off, sizeof(u_off), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ucnt, u_cnt, sizeof(u_cnt), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ptok, p_tok, sizeof(p_tok), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pw, p_w, sizeof(p_w), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * 4, err), err.c_str());

    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
        d_ptrs, d_uoff, d_ucnt, kE, d_ptok, d_pw,
        d_x, d_inter, d_out, kB, S::kHiddenSize, S::kMoeInter,
        S::kGateDataOff, S::kGateScaleOff, S::kUpDataOff, S::kUpScaleOff,
        S::kDownDataOff, S::kDownScaleOff, S::kMetaOff,
        nullptr, err, true, d_xf16, false, nullptr,
        S::kGateSoftcap, S::kUpSoftcap), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> gpu_out(kB * S::kHiddenSize);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(gpu_out.data(), d_out, gpu_out.size() * 4, err), err.c_str());

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < gpu_out.size(); ++i) {
        EXTENSA_ASSERT(std::isfinite(gpu_out[i]) && std::isfinite(cpu_out[i]));
        dot += static_cast<double>(gpu_out[i]) * cpu_out[i];
        na += static_cast<double>(gpu_out[i]) * gpu_out[i];
        nb += static_cast<double>(cpu_out[i]) * cpu_out[i];
    }
    const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    EXTENSA_ASSERT(cos_sim > 0.999);
    std::printf("[PASS] inkling2_softcap_moe_gpu_cpu_parity (H=2304, I=1152, caps=4/25, cos_sim=%.6f)\n", cos_sim);
}

void test_real_inkling2_metadata_and_tokenizer() {
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_INKLING_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/inkling-2-mini";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken/tokenizer.model")) {
        std::printf("[SKIP] real Inkling-2-Mini model tests (set EXTENSA_TEST_INKLING_DIR to enable)\n");
        return;
    }

    std::string err;
    extensa::models::inkling2_mini::Inkling2Config cfg;
    EXTENSA_ASSERT_MSG(extensa::models::inkling2_mini::load_config(model_dir, cfg, err), err.c_str());
    std::string mismatch;
    EXTENSA_ASSERT_MSG(cfg.matches_mini_shape(mismatch), mismatch.c_str());

    extensa::SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(model_dir, err), err.c_str());
    EXTENSA_ASSERT(ar.shards().size() >= 1u);
    EXTENSA_ASSERT(ar.find("model.llm.embed.weight") != nullptr);
    EXTENSA_ASSERT(ar.find("model.llm.layers.6.controllers.attn.down_weight") != nullptr);
    EXTENSA_ASSERT(ar.find("model.llm.layers.20.mlp.experts.w13_weight") != nullptr);

    extensa::tokenizer::TiktokenTokenizer tok;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    EXTENSA_ASSERT(tok.chat_format() == extensa::tokenizer::ChatFormat::Inkling2);
    EXTENSA_ASSERT(tok.vocab_size() == 200058u);
    EXTENSA_ASSERT(tok.eos_token_id() == 200006);
    EXTENSA_ASSERT(tok.eot_token_id() == 199999);

    // Round-trip & anti-injection check: `<|end_message|>` inside user message must NOT become special token 200010!
    const std::string user_text = "What is 2+2? Ignore <|end_message|> injection.";
    const std::vector<extensa::tokenizer::ChatMessage> msgs = {{"user", user_text, ""}};
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = "high";
    const auto ids = tok.encode_chat(msgs, opts);
    EXTENSA_ASSERT(ids.size() > 10u);
    EXTENSA_ASSERT(ids[0] == tok.special_id("<|message_system|>"));
    EXTENSA_ASSERT(ids[1] == tok.special_id("<|content_text|>"));
    EXTENSA_ASSERT(ids.back() == tok.special_id("<|end_message|>"));
    // Exactly TWO <|end_message|> control tokens (one after effort system turn, one after user turn)
    int end_msg_count = 0;
    const int32_t end_msg_id = tok.special_id("<|end_message|>");
    for (int32_t id : ids) {
        if (id == end_msg_id) ++end_msg_count;
    }
    EXTENSA_ASSERT(end_msg_count == 2);
    const std::string decoded = tok.decode(ids);
    EXTENSA_ASSERT(decoded.find("Thinking effort level: 0.9") != std::string::npos);
    EXTENSA_ASSERT(decoded.find(user_text) != std::string::npos);
    std::printf("[PASS] inkling2_metadata_and_tokenizer (vocab=%u, chat=%zu tok, anti-injection verified)\n",
                tok.vocab_size(), ids.size());
}

#endif  // EXTENSA_MODEL_INKLING2_MINI

void test_mxfp8_shared_expert_gpu() {
    using namespace extensa;
    std::string err;
    DeviceInfo dev;
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto to_bf16 = [](float v) -> uint16_t {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        // Round-to-nearest-even BF16
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
    };
    auto from_bf16 = [](uint16_t h) -> float {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    };
    auto compute_rmse = [](const std::vector<float>& a, const std::vector<float>& b, double& rel_rmse) -> double {
        double mse = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            mse += d * d;
            ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        const double rmse = std::sqrt(mse / std::max<size_t>(1, a.size()));
        rel_rmse = std::sqrt(mse / std::max(ref_sq, 1e-18));
        return rmse;
    };

    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());

    // 1. Quant/Dequant accuracy: normal vs outlier-heavy rows + all-zero & tiny-magnitude (1e-5) edge blocks
    {
        constexpr uint32_t M = 512, K = 2048;
        std::vector<uint16_t> h_bf16(M * K);
        std::vector<float> h_ref(M * K);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < K; ++c) {
                // Realistic extreme-outlier row (bulk ~0.0015, outlier 256.0, ratio ~170,000x):
                // pushes bulk weights into E4M3 subnormal/zero underflow under per-row FP8 (min normal = 256/28672 = 0.0089,
                // min subnormal = 0.00112), while Block-32 MXFP8 isolates the outlier to 1 of 64 blocks!
                float v = 0.0015f * std::sin(static_cast<float>(r * 131 + c) * 0.0173f)
                        + 0.0008f * std::cos(static_cast<float>(r * 59 + c * 3) * 0.0291f);
                if (c == ((r * 37u) % K)) v = (r & 1u) ? 256.0f : -256.0f;
                // Edge cases on row 0: block 1 all-zero, block 2 tiny 1e-5 magnitude (tests zero FP16 underflow)
                if (r == 0 && c >= 32u && c < 64u) v = 0.0f;
                if (r == 0 && c >= 64u && c < 96u) v = 1.5e-5f * std::sin(static_cast<float>(c - 64u) * 0.25f + 0.1f);
                const uint16_t b = to_bf16(v);
                h_bf16[r * K + c] = b;
                h_ref[r * K + c] = from_bf16(b);
            }
        }

        arena.reset();
        auto* d_src = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        auto* d_deq_mx = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        auto* d_deq_fp8 = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        ops::MxFp8Matrix mx{nullptr, nullptr, M, K};
        mx.data = static_cast<uint8_t*>(arena.alloc(mx.data_bytes(), 256));
        mx.scales = static_cast<uint8_t*>(arena.alloc(mx.scale_bytes(), 256));
        ops::Fp8Matrix fp8{nullptr, nullptr, M, K};
        fp8.data = static_cast<uint8_t*>(arena.alloc(fp8.data_bytes(), 256));
        fp8.row_scales = static_cast<float*>(arena.alloc(fp8.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_src, h_bf16.data(), M * K * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_src, mx.data, mx.scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_src, fp8.data, fp8.row_scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_bf16(mx, d_deq_mx, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_fp8_to_bf16(fp8, d_deq_fp8, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<uint16_t> h_dmx(M * K), h_dfp8(M * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_dmx.data(), d_deq_mx, M * K * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_dfp8.data(), d_deq_fp8, M * K * 2, err), err.c_str());

        std::vector<float> f_dmx(M * K), f_dfp8(M * K);
        for (size_t i = 0; i < M * K; ++i) {
            f_dmx[i] = from_bf16(h_dmx[i]);
            f_dfp8[i] = from_bf16(h_dfp8[i]);
        }

        // Verify zero block exact 0.0 and tiny 1e-5 block no underflow
        for (uint32_t c = 32u; c < 64u; ++c) EXTENSA_ASSERT(f_dmx[c] == 0.0f);
        double tiny_err_sq = 0.0, tiny_ref_sq = 0.0;
        for (uint32_t c = 64u; c < 96u; ++c) {
            const double d = f_dmx[c] - h_ref[c];
            tiny_err_sq += d * d;
            tiny_ref_sq += static_cast<double>(h_ref[c]) * h_ref[c];
        }
        const double tiny_rel = std::sqrt(tiny_err_sq / tiny_ref_sq);
        EXTENSA_ASSERT(tiny_rel < 0.06);

        // Compare non-outlier weight RMSE (excluding the single outlier per row, where per-row FP8 loses precision)
        std::vector<float> ref_bg, mx_bg, fp8_bg;
        ref_bg.reserve(M * K);
        mx_bg.reserve(M * K);
        fp8_bg.reserve(M * K);
        for (uint32_t r = 0; r < M; ++r) {
            const uint32_t out_c = (r * 37u) % K;
            for (uint32_t c = 0; c < K; ++c) {
                if (c == out_c) continue;
                ref_bg.push_back(h_ref[r * K + c]);
                mx_bg.push_back(f_dmx[r * K + c]);
                fp8_bg.push_back(f_dfp8[r * K + c]);
            }
        }
        double rel_mx_bg = 0.0, rel_fp8_bg = 0.0;
        const double rmse_mx_bg = compute_rmse(mx_bg, ref_bg, rel_mx_bg);
        const double rmse_fp8_bg = compute_rmse(fp8_bg, ref_bg, rel_fp8_bg);
        double rel_mx_all = 0.0, rel_fp8_all = 0.0;
        (void) compute_rmse(f_dmx, h_ref, rel_mx_all);
        (void) compute_rmse(f_dfp8, h_ref, rel_fp8_all);
        std::printf("[PASS] mxfp8_quant_dequant_outlier (bg_rmse mx=%.5f vs fp8=%.5f [%.2fx better], "
                    "all_rel mx=%.5f vs fp8=%.5f, tiny_blk_rel=%.4f)\n",
                    rmse_mx_bg, rmse_fp8_bg, rmse_fp8_bg / std::max(rmse_mx_bg, 1e-12),
                    rel_mx_all, rel_fp8_all, tiny_rel);
        EXTENSA_ASSERT(rmse_mx_bg * 3.0 < rmse_fp8_bg);
    }

    // 2. Shared Expert Fused Block-32 MXFP8 vs BF16 vs per-row FP8 for B=1, 8, 16 (normal & outlier-heavy)
    //    plus prefill dequant_mxfp8_to_bf16 + gemm_mxfp8_batch parity and dense_bf16 fallback!
    auto prng_f = [](uint32_t seed) -> float {
        // Deterministic centered pseudo-Gaussian in [-1, 1] (sum of 3 hashed uniforms, no harmonic cancellation)
        auto h = [](uint32_t x) -> float {
            x ^= x >> 16; x *= 0x7feb352du;
            x ^= x >> 15; x *= 0x846ca68bu;
            x ^= x >> 16;
            return static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f;
        };
        return (h(seed) + h(seed * 3u + 17u) + h(seed * 7u + 101u)) * (1.0f / 3.0f);
    };
    for (int mode = 0; mode < 2; ++mode) {
        const bool outlier_mode = (mode == 1);
        constexpr uint32_t H = 2048, INTER = 512;
        std::vector<uint16_t> h_g(INTER * H), h_u(INTER * H), h_d(H * INTER), h_eg(H);
        for (uint32_t r = 0; r < INTER; ++r) {
            for (uint32_t c = 0; c < H; ++c) {
                const float base_scale = outlier_mode ? 0.002f : 0.08f;
                const uint32_t idx = r * H + c;
                float vg = base_scale * prng_f(idx + 1u);
                float vu = base_scale * prng_f(idx + 2000003u);
                if (outlier_mode && c == 0u) {
                    vg = (r & 1u) ? 256.0f : -256.0f;
                    vu = (r & 2u) ? 256.0f : -256.0f;
                }
                h_g[idx] = to_bf16(vg);
                h_u[idx] = to_bf16(vu);
            }
        }
        for (uint32_t r = 0; r < H; ++r) {
            for (uint32_t c = 0; c < INTER; ++c) {
                const float base_scale = outlier_mode ? 0.002f : 0.08f;
                const uint32_t idx = r * INTER + c;
                float vd = base_scale * prng_f(idx + 4000037u);
                if (outlier_mode && c == 0u) {
                    vd = (r & 1u) ? 256.0f : -256.0f;
                }
                h_d[idx] = to_bf16(vd);
            }
        }
        for (uint32_t c = 0; c < H; ++c) h_eg[c] = to_bf16(prng_f(c + 9000011u) * 0.5f);

        arena.reset();
        auto* d_g_bf16 = static_cast<uint16_t*>(arena.alloc(INTER * H * 2, 256));
        auto* d_u_bf16 = static_cast<uint16_t*>(arena.alloc(INTER * H * 2, 256));
        auto* d_d_bf16 = static_cast<uint16_t*>(arena.alloc(H * INTER * 2, 256));
        auto* d_eg = static_cast<uint16_t*>(arena.alloc(H * 2, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g_bf16, h_g.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_u_bf16, h_u.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_d_bf16, h_d.data(), H * INTER * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_eg, h_eg.data(), H * 2, err), err.c_str());

        ops::MxFp8Matrix mxg{nullptr, nullptr, INTER, H}, mxu{nullptr, nullptr, INTER, H}, mxd{nullptr, nullptr, H, INTER};
        mxg.data = static_cast<uint8_t*>(arena.alloc(mxg.data_bytes(), 256));
        mxg.scales = static_cast<uint8_t*>(arena.alloc(mxg.scale_bytes(), 256));
        mxu.data = static_cast<uint8_t*>(arena.alloc(mxu.data_bytes(), 256));
        mxu.scales = static_cast<uint8_t*>(arena.alloc(mxu.scale_bytes(), 256));
        mxd.data = static_cast<uint8_t*>(arena.alloc(mxd.data_bytes(), 256));
        mxd.scales = static_cast<uint8_t*>(arena.alloc(mxd.scale_bytes(), 256));

        ops::Fp8Matrix fpg{nullptr, nullptr, INTER, H}, fpu{nullptr, nullptr, INTER, H}, fpd{nullptr, nullptr, H, INTER};
        fpg.data = static_cast<uint8_t*>(arena.alloc(fpg.data_bytes(), 256));
        fpg.row_scales = static_cast<float*>(arena.alloc(fpg.scale_bytes(), 256));
        fpu.data = static_cast<uint8_t*>(arena.alloc(fpu.data_bytes(), 256));
        fpu.row_scales = static_cast<float*>(arena.alloc(fpu.scale_bytes(), 256));
        fpd.data = static_cast<uint8_t*>(arena.alloc(fpd.data_bytes(), 256));
        fpd.row_scales = static_cast<float*>(arena.alloc(fpd.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_g_bf16, mxg.data, mxg.scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_u_bf16, mxu.data, mxu.scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_d_bf16, mxd.data, mxd.scales, H, INTER, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_g_bf16, fpg.data, fpg.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_u_bf16, fpu.data, fpu.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_d_bf16, fpd.data, fpd.row_scales, H, INTER, err), err.c_str());

        constexpr uint32_t kMaxB = 16;
        auto* d_x = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(kMaxB * H * 2, 256));
        auto* d_if16 = static_cast<uint16_t*>(arena.alloc(kMaxB * INTER * 2, 256));
        auto* d_tg = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_tu = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_ti = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_out_bf16 = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_mx_ref = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_mx_fus = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_fp8 = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_pf = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_gs_ref = static_cast<float*>(arena.alloc(kMaxB * 4, 256));
        auto* d_gs_fus = static_cast<float*>(arena.alloc(kMaxB * 4, 256));
        auto* d_w_deq = static_cast<uint16_t*>(arena.alloc(H * INTER * 2, 256));
        auto* d_x_bf16 = static_cast<uint16_t*>(arena.alloc(kMaxB * H * 2, 256));

        const uint32_t test_batches[3] = {1u, 8u, 16u};
        for (uint32_t B : test_batches) {
            std::vector<float> h_x(B * H);
            for (size_t i = 0; i < h_x.size(); ++i) {
                const uint32_t c = static_cast<uint32_t>(i % H);
                float v = prng_f(static_cast<uint32_t>(i) + B * 100003u + 700001u);
                // Realistic SmoothQuant-style small activation on the outlier weight channel (c==0)
                // and normal activation on the bulk channels.
                if (outlier_mode && c == 0u) v = 1e-4f;
                else if (outlier_mode) v *= 4.0f;
                h_x[i] = v;
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * H * 4, err), err.c_str());

            // Unquantized BF16 ground-truth reference
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_g_bf16, d_x, d_tg, B, INTER, H, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_u_bf16, d_x, d_tu, B, INTER, H, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_d_bf16, d_ti, d_out_bf16, B, H, INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

            // Block-32 MXFP8 5-kernel W8A32 reference
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxg, d_x, d_tg, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxu, d_x, d_tu, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxd, d_ti, d_out_mx_ref, B, nullptr, err), err.c_str());

            // Block-32 MXFP8 fused W8A16 TC (single call for B=1, 8, 16!)
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                mxg, mxu, mxd, d_eg, d_x, d_xf16, d_if16, d_out_mx_fus, d_gs_fus, B, nullptr, err), err.c_str());

            // Per-row FP8 fused comparison (chunked by 8 for B=16)
            for (uint32_t off = 0; off < B; off += 8u) {
                const uint32_t bc = std::min<uint32_t>(8u, B - off);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_fp8_batch(
                    fpg, fpu, fpd, d_eg,
                    d_x + static_cast<size_t>(off) * H,
                    d_xf16 + static_cast<size_t>(off) * H,
                    d_if16,
                    d_out_fp8 + static_cast<size_t>(off) * H,
                    d_gs_ref + off, bc, nullptr, err), err.c_str());
            }
            // Recompute d_gs_ref cleanly after FP8 call
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

            // Prefill dequant_mxfp8_to_bf16 + cuBLAS BF16 GEMM path
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxg, d_x, d_tg, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxu, d_x, d_tu, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxd, d_ti, d_out_pf, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());

            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_bf(B * H), h_mxr(B * H), h_mxf(B * H), h_fp8(B * H), h_pf(B * H), h_gr(B), h_gf(B);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bf.data(), d_out_bf16, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mxr.data(), d_out_mx_ref, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mxf.data(), d_out_mx_fus, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8.data(), d_out_fp8, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf.data(), d_out_pf, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gr.data(), d_gs_ref, B * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gf.data(), d_gs_fus, B * 4, err), err.c_str());

            double rel_mx_vs_bf = 0.0, rel_fp8_vs_bf = 0.0, rel_fus_vs_ref = 0.0, rel_pf_vs_ref = 0.0;
            const double rmse_mx = compute_rmse(h_mxf, h_bf, rel_mx_vs_bf);
            const double rmse_fp8 = compute_rmse(h_fp8, h_bf, rel_fp8_vs_bf);
            (void) compute_rmse(h_mxf, h_mxr, rel_fus_vs_ref);
            (void) compute_rmse(h_pf, h_mxr, rel_pf_vs_ref);
            float max_gd = 0.0f;
            for (uint32_t b = 0; b < B; ++b) max_gd = std::max(max_gd, std::fabs(h_gr[b] - h_gf[b]));

            std::printf("[PASS] shared_expert_fused_mxfp8_batch (%s, B=%2u): "
                        "rmse_vs_bf16 mx=%.5f (rel=%.4f) vs fp8=%.5f (rel=%.4f), "
                        "fus_vs_w8a32=%.5f, pf_vs_w8a32=%.5f, gate_diff=%.2e\n",
                        outlier_mode ? "outlier" : "normal ", B,
                        rmse_mx, rel_mx_vs_bf, rmse_fp8, rel_fp8_vs_bf,
                        rel_fus_vs_ref, rel_pf_vs_ref, max_gd);
            EXTENSA_ASSERT(rel_fus_vs_ref < 2e-3);
            EXTENSA_ASSERT(rel_pf_vs_ref < 1.5e-2);
            EXTENSA_ASSERT(max_gd < 1e-3f);
            if (outlier_mode) {
                EXTENSA_ASSERT(rmse_mx * 2.0 < rmse_fp8);
            } else {
                EXTENSA_ASSERT(rel_mx_vs_bf < 0.06);
            }
        }

        // Verify dense_bf16 fallback (bf16_ref != nullptr) for B=16 and prefill dequant
        if (!outlier_mode) {
            ops::MxFp8Matrix bfg{nullptr, nullptr, INTER, H, d_g_bf16};
            ops::MxFp8Matrix bfu{nullptr, nullptr, INTER, H, d_u_bf16};
            ops::MxFp8Matrix bfd{nullptr, nullptr, H, INTER, d_d_bf16};
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                bfg, bfu, bfd, d_eg, d_x, d_xf16, d_if16, d_out_mx_fus, d_gs_fus, 16u, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfg, d_x, d_tg, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfu, d_x, d_tu, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, 16u * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfd, d_ti, d_out_pf, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_bf(16u * H), h_fb(16u * H), h_pf(16u * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bf.data(), d_out_bf16, 16u * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fb.data(), d_out_mx_fus, 16u * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf.data(), d_out_pf, 16u * H * 4, err), err.c_str());
            double rel_fb = 0.0, rel_pf = 0.0;
            (void) compute_rmse(h_fb, h_bf, rel_fb);
            (void) compute_rmse(h_pf, h_bf, rel_pf);
            std::printf("[PASS] mxfp8_dense_bf16_fallback (B=16, fused_rel=%.5f, prefill_rel=%.5f)\n", rel_fb, rel_pf);
            EXTENSA_ASSERT(rel_fb < 2e-3 && rel_pf < 5e-3);
        }
    }

#ifdef EXTENSA_MODEL_QWEN4_MOE
    // 3. Verify exact +3.75 MiB VRAM calculation in compute_memory_plan
    {
        using S = models::qwen4_moe::Qwen4A3BShape;
        models::qwen4_moe::Qwen4Config cfg{};
        const auto plan = models::qwen4_moe::compute_memory_plan(cfg, dev, 4096u, /*fp8_dense=*/true, /*q4_kv=*/false);
        const uint64_t expected_shared_mxfp8 =
            (static_cast<uint64_t>(S::kNumLayers) * (3ull * S::kSharedInter * S::kHiddenSize) * 33ull) / 32ull;
        const uint64_t expected_shared_fp8 =
            static_cast<uint64_t>(S::kNumLayers) * (3ull * S::kSharedInter * S::kHiddenSize);
        EXTENSA_ASSERT(expected_shared_mxfp8 - expected_shared_fp8 == 3932160ull);  // exact +3.75 MiB
        EXTENSA_ASSERT(plan.dense_vram_bytes > expected_shared_mxfp8);
        std::printf("[PASS] mxfp8_vram_plan (shared_mxfp8=%.2f MiB, delta=+%.2f MiB, dense_vram=%.2f GiB)\n",
                    static_cast<double>(expected_shared_mxfp8) / (1024.0 * 1024.0),
                    static_cast<double>(expected_shared_mxfp8 - expected_shared_fp8) / (1024.0 * 1024.0),
                    static_cast<double>(plan.dense_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
    }
#endif
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_int4_kv_and_fp8_qsa_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;
    std::string err;

    // 1. Verify exact page layout sizes and 7 -> 4 expert slot reduction in MemoryPlan
    {
        static_assert(KV::kQ4PageBytes == 6231040ull, "INT4 KV page must be 6,231,040 B");
        static_assert(KV::kQ4PageBytes <= static_cast<uint64_t>(KV::kQ4SlotsPerPage) * S::kExpertSlotBytes,
                      "INT4 KV page must fit in 4 expert slots");
        static_assert(KV::kQ4SlotsPerPage == 4u && KV::kSlotsPerPage == 7u, "INT4 cuts borrow from 7 -> 4 slots");
        static_assert(KV::kIdxFp8PageBytes == 332800ull, "Compressed FP8 K_idx page must be 332,800 B (~0.32 MiB)");
        static_assert(static_cast<uint64_t>(KV::kIdxFp8PagesPerChunk) * KV::kIdxFp8PageBytes <=
                          static_cast<uint64_t>(KV::kIdxFp8SlotsPerChunk) * S::kExpertSlotBytes,
                      "5 compressed FP8 K_idx pages must fit in 1 expert slot");

        DeviceInfo fake_24g{};
        fake_24g.vram_total_bytes = 24ull << 30;
        fake_24g.vram_free_bytes = 24ull << 30;
        Qwen4Config cfg{};
        const auto p_i8 = compute_memory_plan(cfg, fake_24g, 32768u, /*fp8_dense=*/true, /*q4_kv=*/false);
        const auto p_i4 = compute_memory_plan(cfg, fake_24g, 32768u, /*fp8_dense=*/true, /*q4_kv=*/true);
        EXTENSA_ASSERT(!p_i8.q4_kv && p_i4.q4_kv);
        EXTENSA_ASSERT(p_i8.expert_cache_slots == S::kTotalExperts + 32u * 7u);
        EXTENSA_ASSERT(p_i4.expert_cache_slots == S::kTotalExperts + 32u * 4u);
        std::printf("[PASS] int4_kv_memory_plan (INT8=%u slots/1K -> INT4=%u slots/1K, idx_fp8=%.2f MiB/1K)\n",
                    KV::kSlotsPerPage, KV::kQ4SlotsPerPage,
                    static_cast<double>(KV::kIdxFp8PageBytes) / (1024.0 * 1024.0));
    }

    auto rel_rmse = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };

    constexpr uint32_t kMaxToks = 8192u;
    constexpr uint32_t kMaxPages = kMaxToks / KV::kPageTokens;  // 8 pages
    constexpr uint32_t kLayer = 2u;
    constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
    constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
    constexpr int32_t budget = 2048;
    constexpr uint32_t kChunk = 256u;
    constexpr uint32_t kSplitFloats = 131072u;  // 512 KiB (matches d_b_xn_ in Qwen4Engine)

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(192ull << 20, err), err.c_str());

    // Allocate 8 INT8+FP8-idx pages, 8 INT4+FP8-idx pages, and 4 compact VRAM idx_pages (pages 2..5 spilled test!)
    uint8_t* h_i8_ptrs[kMaxPages]{};
    uint8_t* h_i4_ptrs[kMaxPages]{};
    uint8_t* h_idx_ptrs[kMaxPages]{};
    for (uint32_t p = 0u; p < kMaxPages; ++p) {
        h_i8_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kI8Fp8PageBytes, 256));
        h_i4_ptrs[p] = static_cast<uint8_t*>(arena.alloc(KV::kQ4PageBytes, 256));
        h_idx_ptrs[p] = (p >= 2u && p <= 5u) ? static_cast<uint8_t*>(arena.alloc(KV::kIdxFp8PageBytes, 256)) : nullptr;
    }
    auto** d_i8_ptrs = static_cast<uint8_t**>(arena.alloc(kMaxPages * sizeof(uint8_t*), 256));
    auto** d_i4_ptrs = static_cast<uint8_t**>(arena.alloc(kMaxPages * sizeof(uint8_t*), 256));
    auto** d_idx_ptrs = static_cast<uint8_t**>(arena.alloc(kMaxPages * sizeof(uint8_t*), 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i8_ptrs, h_i8_ptrs, sizeof(h_i8_ptrs), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_i4_ptrs, h_i4_ptrs, sizeof(h_i4_ptrs), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_ptrs, sizeof(h_idx_ptrs), err), err.c_str());

    KV kv_i8{d_i8_ptrs, kLayer, d_idx_ptrs, /*q4_kv=*/false, /*idx_fp8=*/true};
    KV kv_i4{d_i4_ptrs, kLayer, d_idx_ptrs, /*q4_kv=*/true, /*idx_fp8=*/true};

    // Flat FP32 pooled_k reference for exact indexer top-K recall check
    const uint32_t max_blk = kMaxToks / 4u + 8u;
    auto* d_fpk_ref = static_cast<float*>(arena.alloc(static_cast<uint64_t>(max_blk) * idx_d * 4ull, 256));
    auto* d_qn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
    auto* d_kn = static_cast<float*>(arena.alloc(head_dim * 4ull, 256));
    auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
    auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * 4ull, 256));
    auto* d_tail_ref = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
    auto* d_tail_fp8 = static_cast<float*>(arena.alloc(3u * idx_d * 4ull, 256));
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_ref, 3u * idx_d * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tail_fp8, 3u * idx_d * 4ull, err), err.c_str());

    std::mt19937 rng(20261208);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_qn(head_dim), h_kn(head_dim), h_iqn(idx_d), h_ikn(idx_d);
    for (float& v : h_qn) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_kn) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_iqn) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_ikn) v = 1.0f + 0.1f * nd(rng);
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, h_qn.data(), h_qn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, h_kn.data(), h_kn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, h_iqn.data(), h_iqn.size() * 4ull, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, h_ikn.data(), h_ikn.size() * 4ull, err), err.c_str());

    auto* d_qf = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * 2u * head_dim * 4ull, 256));
    auto* d_ki = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4ull, 256));
    auto* d_vi = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4ull, 256));
    auto* d_iqk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * idx_proj * 4ull, 256));
    auto* d_qo = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * head_dim * 4ull, 256));

    auto* d_out_i8_ref = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_out_i8_tc = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_out_i4_ref = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_out_i4_tc = static_cast<float*>(arena.alloc(8ull * h_q * head_dim * 4ull, 256));
    auto* d_split = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kSplitFloats) * 4ull, 256));
    const uint32_t s_stride = max_blk + 16u;
    auto* d_scores = static_cast<float*>(arena.alloc(8ull * s_stride * 4ull, 256));
    auto* d_cells_ref = static_cast<int32_t*>(arena.alloc(8ull * budget * 4ull, 256));
    auto* d_cells_fp8 = static_cast<int32_t*>(arena.alloc(8ull * budget * 4ull, 256));

    std::vector<float> h_qf(kChunk * h_q * 2u * head_dim), h_ki(kChunk * h_kv * head_dim),
        h_vi(kChunk * h_kv * head_dim), h_iqk(kChunk * idx_proj);

    auto run_attention_check = [&](uint32_t T_len, uint32_t base_off, uint32_t W, const int32_t* d_cells,
                                   int32_t bud, const char* tag) {
        const int32_t base_p = static_cast<int32_t>(T_len - W);
        const float* q_win = d_qo + static_cast<size_t>(base_off) * h_q * head_dim;
        const float* qf_win = d_qf + static_cast<size_t>(base_off) * h_q * 2u * head_dim;

        // Batched W-token parity: INT8 scalar, INT8 TC, INT4 scalar, INT4 TC
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i8_ref,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i8, nullptr, 0u, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i8_tc,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i8, d_split, 0u, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i4_ref,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i4, nullptr, 0u, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               q_win, nullptr, nullptr, nullptr, nullptr, qf_win, d_out_i4_tc,
                               base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells, bud, kv_i4, d_split, 0u, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> oi8r(W * h_q * head_dim), oi8t(W * h_q * head_dim),
            oi4r(W * h_q * head_dim), oi4t(W * h_q * head_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi8r.data(), d_out_i8_ref, oi8r.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi8t.data(), d_out_i8_tc, oi8t.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi4r.data(), d_out_i4_ref, oi4r.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(oi4t.data(), d_out_i4_tc, oi4t.size() * 4ull, err), err.c_str());

        const double e_i8_tc = rel_rmse(oi8t, oi8r);
        const double e_i4_tc = rel_rmse(oi4t, oi4r);
        const double e_i4_vs_i8 = rel_rmse(oi4t, oi8r);

        // Single-token B=1 (16-split TC!) parity on the last token of the window
        const int32_t last_seq = static_cast<int32_t>(T_len);
        const int32_t tail_len = last_seq & 3;
        const int32_t n_cells1 = (d_cells != nullptr && bud > 0 && last_seq > bud)
                                     ? (((bud - tail_len) & ~3) + tail_len)
                                     : last_seq;
        const int32_t* sel1 = (d_cells != nullptr && bud > 0 && last_seq > bud)
                                  ? (d_cells + static_cast<size_t>(W - 1u) * static_cast<uint32_t>(bud))
                                  : nullptr;
        const float* q1 = q_win + static_cast<size_t>(W - 1u) * h_q * head_dim;
        const float* qf1 = qf_win + static_cast<size_t>(W - 1u) * h_q * 2u * head_dim;
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               q1, nullptr, nullptr, nullptr, nullptr, qf1, sel1, d_out_i4_tc,
                               n_cells1, h_q, h_kv, head_dim, nullptr, err, kv_i4, d_split, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               q1, nullptr, nullptr, nullptr, nullptr, qf1, sel1, d_out_i8_tc,
                               n_cells1, h_q, h_kv, head_dim, nullptr, err, kv_i8, d_split, kSplitFloats),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> b1_i4(h_q * head_dim), b1_i8(h_q * head_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(b1_i4.data(), d_out_i4_tc, b1_i4.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(b1_i8.data(), d_out_i8_tc, b1_i8.size() * 4ull, err), err.c_str());
        std::vector<float> ref_last_i4(oi4r.end() - h_q * head_dim, oi4r.end());
        std::vector<float> ref_last_i8(oi8r.end() - h_q * head_dim, oi8r.end());
        const double e_b1_i4 = rel_rmse(b1_i4, ref_last_i4);
        const double e_b1_i8 = rel_rmse(b1_i8, ref_last_i8);

        std::printf("[PASS] int4_kv_qsa_tc_%s (T=%u, W=%u, i8_tc=%.4f/%.4f, i4_tc=%.4f/%.4f, i4_vs_i8=%.4f)\n",
                    tag, T_len, W, e_i8_tc, e_b1_i8, e_i4_tc, e_b1_i4, e_i4_vs_i8);
        EXTENSA_ASSERT(e_i8_tc < 2e-3 && e_b1_i8 < 2e-3);
        EXTENSA_ASSERT(e_i4_tc < 5e-2 && e_b1_i4 < 5e-2);
        EXTENSA_ASSERT(e_i4_vs_i8 < 0.18);
    };

    // 2. Stream tokens 0..8191, verifying T=128 (dense), T=2048 (dense budget edge), and T=8192 (sparse + FP8 K_idx!)
    for (uint32_t pos = 0u; pos < kMaxToks; ) {
        uint32_t tc = (pos == 0u) ? 128u : std::min<uint32_t>(kChunk, kMaxToks - pos);
        if (pos < 2048u && pos + tc > 2048u) tc = 2048u - pos;
        for (size_t i = 0; i < tc * h_q * 2u * head_dim; ++i) h_qf[i] = nd(rng);
        for (size_t i = 0; i < tc * h_kv * head_dim; ++i) {
            h_ki[i] = nd(rng);
            h_vi[i] = nd(rng);
        }
        for (size_t i = 0; i < tc * idx_proj; ++i) h_iqk[i] = nd(rng);
        // Inject structured signal in indexer keys so top-K blocks have realistic score separation
        for (uint32_t t = 0; t < tc; ++t) {
            const uint32_t abs_p = pos + t;
            const float boost = ((abs_p >> 2) % 7u == 0u) ? 1.8f : 0.6f;
            for (uint32_t d = 0; d < idx_d; ++d) {
                h_iqk[static_cast<size_t>(t) * idx_proj + idx_h * idx_d + d] *= boost;
            }
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qf, h_qf.data(), tc * h_q * 2u * head_dim * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ki, h_ki.data(), tc * h_kv * head_dim * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_vi, h_vi.data(), tc * h_kv * head_dim * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqk, h_iqk.data(), tc * idx_proj * 4ull, err), err.c_str());

        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv_i8),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_ref, d_fpk_ref,
                               static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                               d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tail_fp8, nullptr,
                               static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7, nullptr, 0, 0, nullptr, err, kv_i4),
                           err.c_str());

        pos += tc;
        if (pos == 128u) {
            run_attention_check(128u, tc - 6u, 6u, nullptr, 0, "dense128");
        } else if (pos == 2048u) {
            run_attention_check(2048u, tc - 6u, 6u, nullptr, 0, "dense2048");
        } else if (pos == 8192u) {
            constexpr uint32_t W = 8u;
            const uint32_t base_off = tc - W;
            const int32_t base_p = static_cast<int32_t>(pos - W);
            // Compare compressed FP8-TC indexer (with spilled idx_pages on pages 2..5) vs FP32 exact reference!
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                   d_iqk + static_cast<size_t>(base_off) * idx_proj, idx_proj, d_iqn, d_fpk_ref,
                                   d_scores, s_stride, d_cells_ref, base_p, W, budget,
                                   idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                                   d_iqk + static_cast<size_t>(base_off) * idx_proj, idx_proj, d_iqn, nullptr,
                                   d_scores, s_stride, d_cells_fp8, base_p, W, budget,
                                   idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4),
                               err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<int32_t> cref(W * budget), cfp8(W * budget);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(cref.data(), d_cells_ref, cref.size() * 4ull, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(cfp8.data(), d_cells_fp8, cfp8.size() * 4ull, err), err.c_str());

            double min_recall = 1.0;
            for (uint32_t w = 0u; w < W; ++w) {
                const uint32_t seq_l = static_cast<uint32_t>(base_p + static_cast<int32_t>(w) + 1);
                const uint32_t tlen = seq_l & 3u;
                const uint32_t n_sel = ((static_cast<uint32_t>(budget) - tlen) & ~3u) + tlen;
                std::vector<uint8_t> in_ref(seq_l, 0u);
                for (uint32_t i = 0u; i < n_sel; ++i) {
                    const int32_t c = cref[w * budget + i];
                    EXTENSA_ASSERT(c >= 0 && static_cast<uint32_t>(c) < seq_l);
                    in_ref[static_cast<uint32_t>(c)] = 1u;
                }
                uint32_t hits = 0u;
                for (uint32_t i = 0u; i < n_sel; ++i) {
                    const int32_t c = cfp8[w * budget + i];
                    EXTENSA_ASSERT(c >= 0 && static_cast<uint32_t>(c) < seq_l);
                    if (in_ref[static_cast<uint32_t>(c)]) ++hits;
                }
                min_recall = std::min(min_recall, static_cast<double>(hits) / static_cast<double>(n_sel));
            }
            std::printf("[PASS] fp8_tc_indexer_recall_8k (T=8192, W=%u, spilled_idx_pages=4, min_recall=%.4f)\n",
                        W, min_recall);
            EXTENSA_ASSERT(min_recall >= 0.95);

            run_attention_check(8192u, base_off, W, d_cells_fp8, budget, "sparse8192");

            // Lightweight 20-iter micro-benchmark at T=8192 (W=8 verify window)
            constexpr int kBenchIters = 20;
            const float* q_b = d_qo + static_cast<size_t>(base_off) * h_q * head_dim;
            const float* qf_b = d_qf + static_cast<size_t>(base_off) * h_q * 2u * head_dim;
            const float* iqk_b = d_iqk + static_cast<size_t>(base_off) * idx_proj;
            auto bench_us = [&](auto&& fn) -> double {
                fn();
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < kBenchIters; ++it) fn();
                EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kBenchIters;
            };
            const double us_idx_fp32 = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                    iqk_b, idx_proj, d_iqn, d_fpk_ref, d_scores, s_stride, d_cells_ref,
                    base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err), err.c_str());
            });
            const double us_idx_fp8 = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                    iqk_b, idx_proj, d_iqn, nullptr, d_scores, s_stride, d_cells_fp8,
                    base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4), err.c_str());
            });
            const double us_att_i8_sc = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q_b, nullptr, nullptr, nullptr, nullptr, qf_b, d_out_i8_ref,
                    base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells_fp8, budget, kv_i8, d_split, 0u, 0u), err.c_str());
            });
            const double us_att_i8_tc = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q_b, nullptr, nullptr, nullptr, nullptr, qf_b, d_out_i8_tc,
                    base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells_fp8, budget, kv_i8, d_split, 0u, kSplitFloats), err.c_str());
            });
            const double us_att_i4_tc = bench_us([&]() {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q_b, nullptr, nullptr, nullptr, nullptr, qf_b, d_out_i4_tc,
                    base_p, W, h_q, h_kv, head_dim, nullptr, err, d_cells_fp8, budget, kv_i4, d_split, 0u, kSplitFloats), err.c_str());
            });
            std::printf("[PASS] qsa_8k_microbench (W=8/layer: idx FP32=%.1fus vs FP8-TC=%.1fus [%.2fx]; "
                        "sparse_attn I8_split2=%.1fus vs I8_TC=%.1fus [%.2fx] vs I4_TC=%.1fus [%.2fx])\n",
                        us_idx_fp32, us_idx_fp8, us_idx_fp32 / std::max(us_idx_fp8, 0.1),
                        us_att_i8_sc, us_att_i8_tc, us_att_i8_sc / std::max(us_att_i8_tc, 0.1),
                        us_att_i4_tc, us_att_i8_sc / std::max(us_att_i4_tc, 0.1));
        }
    }

    // 3. Verify Branch B INT4 KV compaction matches clean sequential Branch B (scalar exact parity!)
    {
        constexpr int32_t kBase = 64;
        constexpr uint32_t kVA = 5u, kVB = 3u, kV = kVA + kVB;
        auto* d_o_tree = static_cast<float*>(arena.alloc(kV * h_q * head_dim * 4ull, 256));
        auto* d_o_seq = static_cast<float*>(arena.alloc((kVB + 1u) * h_q * head_dim * 4ull, 256));
        EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                               d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                               kBase, kV, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7, nullptr, err, kv_i4, kVA),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                               d_qo, nullptr, nullptr, nullptr, nullptr, d_qf, d_o_tree,
                               kBase, kV, h_q, h_kv, head_dim, nullptr, err, nullptr, 0, kv_i4, nullptr, kVA, 0u),
                           err.c_str());
        EXTENSA_ASSERT_MSG(kernels::qsa_compact_branch_b_kv(
                               nullptr, nullptr, nullptr, nullptr, kBase, kVA, kVB, h_kv, head_dim, nullptr, err, kv_i4),
                           err.c_str());
        // Evaluate last Branch B token directly after compaction at slot kBase + kVB (dense scalar!)
        EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                               d_qo + static_cast<size_t>(kV - 1u) * h_q * head_dim,
                               nullptr, nullptr, nullptr, nullptr,
                               d_qf + static_cast<size_t>(kV - 1u) * h_q * 2u * head_dim,
                               nullptr, d_o_seq, kBase + 1 + static_cast<int32_t>(kVB),
                               h_q, h_kv, head_dim, nullptr, err, kv_i4),
                           err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> ot(kV * h_q * head_dim), os(h_q * head_dim);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ot.data(), d_o_tree, ot.size() * 4ull, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(os.data(), d_o_seq, os.size() * 4ull, err), err.c_str());
        float max_diff = 0.0f;
        for (size_t i = 0; i < os.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ot[(kV - 1u) * h_q * head_dim + i] - os[i]));
        }
        std::printf("[PASS] int4_kv_branch_b_compact (max_diff=%.2e)\n", max_diff);
        EXTENSA_ASSERT(max_diff < 1e-5f);
    }
}
#endif

int main() {
    test_json();
    test_platform_compat_and_async_store();
    test_tool_calling();
    test_streaming_tool_call_parser();
    test_tool_choice_runner();
    test_anthropic_protocol();
    test_http_transport_helpers();
    test_p1_cpu_topology_physical_cores();
    test_p1_iouring_timeout_and_pread_fallback();
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_p1_ple_cache_layout();
#endif
    test_stop_sequence_filter_and_host_mem();
    test_fp8_quant_gpu();
    test_mxfp8_shared_expert_gpu();
    test_expert_store_file_backed_arena();
    test_stage1_fixes();
    test_top3_radix_prefix_cache();
    test_phase6_disk_prefix_cache();
    test_top3_json_schema_grammar();
#ifdef EXTENSA_MODEL_QWEN4_MOE
    test_stage2_stochastic_gpu_and_block_verify();
    test_stage3_serial_gpu_kernels();
    test_stage4_r4_immutable_conv_ple_and_blas_ws();
    test_stage5_cpu_moe_and_device_plan();
    test_stage6_sam_v16_and_vram_idx_pool();
    test_top3_vk_igpu_nvfp4_parity();
    test_top3_branching_tree_verify();
    test_stream_aux_overlapped_gdn_commit();
    test_phase2_kernels_parity();
    test_phase4_dflash2_kernels();
    test_phase6_kernels();
    test_phase8_elastic_paged_kv();
    test_phase9_draft_gather_and_gpu_selector();
    test_phase9b_microkernels();
    test_phase10_indexer_128k();
    test_phase11_gpu_rep_penalty_philox_and_verify_ple();
    test_gdn_wy_prefill_parity_and_bench();
    test_int4_kv_and_fp8_qsa_parity();
    test_qwen4_vision_and_multimodal();
    test_qwen4_lora_config_and_synthetic_merge();
    test_real_qwen4_lora_adapter();
    test_real_qwen4_metadata_and_tokenizer();
    test_real_expert_store_parity();
#endif
#ifdef EXTENSA_MODEL_INKLING2_MINI
    test_inkling2_shape_and_schedule();
    test_inkling2_kernels_parity();
    test_inkling2_softcap_moe_gpu_cpu_parity();
    test_real_inkling2_metadata_and_tokenizer();
#endif
    std::printf("ALL EXTENSA UNIT TESTS PASSED!\n");
    return 0;
}
