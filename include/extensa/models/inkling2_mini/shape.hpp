#pragma once

#include <array>
#include <cstdint>

namespace extensa::models::inkling2_mini {

struct VisitInfo {
    uint32_t visit_idx{0};
    uint32_t physical_layer{0};
    uint32_t pass{0};       // 0 for prelude/coda, 0..2 for looped core
    bool is_loop{false};
    bool is_global{false};
};

// Compile-time geometry for Inkling-2-Mini (`inkling2_loop`, 26.4B MoE).
// Shared by host C++20, CUDA Blackwell kernels, and AVX-VNNI CPU workers.
struct Inkling2MiniShape {
    static constexpr uint32_t kHiddenSize = 2304;
    static constexpr uint32_t kNumLayers = 24;
    static constexpr uint32_t kNumVisits = 48;
    static constexpr uint32_t kLoopStart = 6;
    static constexpr uint32_t kLoopEnd = 18;
    static constexpr uint32_t kLoopPasses = 3;
    static constexpr uint32_t kBlockLayers = 6;
    static constexpr uint32_t kGateRank = 64;
    static constexpr uint32_t kMaxAttnResBlocks = 4;

    // Attention (24 Q heads, 8 KV heads, GQA 3:1, head_dim=128, relative pos bias + sinks)
    static constexpr uint32_t kNumHeads = 24;
    static constexpr uint32_t kNumKvHeads = 8;
    static constexpr uint32_t kHeadDim = 128;
    static constexpr uint32_t kGqaRatio = kNumHeads / kNumKvHeads;  // 3
    static constexpr uint32_t kQDim = kNumHeads * kHeadDim;         // 3072
    static constexpr uint32_t kKvDim = kNumKvHeads * kHeadDim;      // 1024
    static constexpr uint32_t kDRel = 16;
    static constexpr uint32_t kRDim = kNumHeads * kDRel;            // 384
    static constexpr uint32_t kRelExtent = 1024;
    static constexpr uint32_t kSwaWindow = 1024;
    static constexpr uint32_t kQrgsRawDim = kQDim + kRDim + kQDim + kNumHeads;  // 6552
    static constexpr uint32_t kQrgsPaddedDim = 6560;  // 16-row-aligned for Blackwell TC GEMV
    static constexpr uint32_t kConvTaps = 4;
    static constexpr uint32_t kConvRingSlots = 16;

    // Mixture of Experts (128 experts, top-8, NVFP4 L0..19 + on-load MXFP8->NVFP4 L20..23)
    static constexpr uint32_t kNumExperts = 128;
    static constexpr uint32_t kTopK = 8;
    static constexpr uint32_t kTotalExperts = kNumLayers * kNumExperts;  // 3,072
    static constexpr uint32_t kMoeInter = 1152;
    static constexpr uint32_t kNvfp4GroupSize = 16;

    // Vocabulary
    static constexpr uint32_t kVocabPadded = 201024;
    static constexpr uint32_t kVocabUnpadded = 200058;
    static constexpr int32_t kEosTokenId = 200006;  // <|content_model_end_sampling|>
    static constexpr int32_t kEotTokenId = 199999;  // <|endoftext|>

    // Mathematical constants
    static constexpr float kRmsEps = 1e-6f;
    static constexpr float kQkClip = 22.627416997969522f;
    static constexpr float kRelClip = 8.0f;
    static constexpr uint32_t kLogScaleFloor = 8192;
    static constexpr float kLogScaleAlpha = 0.1f;
    static constexpr float kRouteScale = 8.0f;
    static constexpr float kGateSoftcap = 4.0f;
    static constexpr float kUpSoftcap = 25.0f;
    static constexpr float kFinalSoftcap = 30.0f;
    static constexpr float kInvSqrtHeadDim = 0.08838834764831845f;  // 1/sqrt(128)
    static constexpr float kInvSqrtHidden = 0.020833333333333332f;  // 1/sqrt(2304) = 1/48
    static constexpr float kInvSqrt5 = 0.4472135954999579f;         // 1/sqrt(5)
    static constexpr float kInvSqrt9 = 0.3333333333333333f;         // 1/sqrt(9)

    // Uniform 256-byte-aligned NVFP4 expert slot layout (deinterleaved gate/up + down + ExpertMeta).
    // Directly consumed by Extensa's model-agnostic GPU TC + CPU AVX-VNNI dual-bus MoE kernels!
    static constexpr uint64_t kGateDataBytes = static_cast<uint64_t>(kMoeInter) * (kHiddenSize / 2);     // 1,327,104
    static constexpr uint64_t kGateScaleBytes = static_cast<uint64_t>(kMoeInter) * (kHiddenSize / 16);   //   165,888
    static constexpr uint64_t kUpDataBytes = kGateDataBytes;                                             // 1,327,104
    static constexpr uint64_t kUpScaleBytes = kGateScaleBytes;                                           //   165,888
    static constexpr uint64_t kDownDataBytes = static_cast<uint64_t>(kHiddenSize) * (kMoeInter / 2);     // 1,327,104
    static constexpr uint64_t kDownScaleBytes = static_cast<uint64_t>(kHiddenSize) * (kMoeInter / 16);   //   165,888
    static constexpr uint64_t kScalesMetaBytes = 256;

    static constexpr uint64_t kGateDataOff = 0;
    static constexpr uint64_t kGateScaleOff = kGateDataOff + kGateDataBytes;
    static constexpr uint64_t kUpDataOff = kGateScaleOff + kGateScaleBytes;
    static constexpr uint64_t kUpScaleOff = kUpDataOff + kUpDataBytes;
    static constexpr uint64_t kDownDataOff = kUpScaleOff + kUpScaleBytes;
    static constexpr uint64_t kDownScaleOff = kDownDataOff + kDownDataBytes;
    static constexpr uint64_t kMetaOff = kDownScaleOff + kDownScaleBytes;
    static constexpr uint64_t kExpertSlotBytes = kMetaOff + kScalesMetaBytes;  // 4,479,232 B (~4.272 MiB)

    static constexpr bool is_global_layer(uint32_t physical_layer) {
        return ((physical_layer + 1u) % kBlockLayers) == 0u;  // 5, 11, 17, 23
    }

    static constexpr bool is_nvfp4_ckpt_layer(uint32_t physical_layer) {
        return physical_layer < 20u;  // 0..19 NVFP4, 20..23 MXFP8
    }

    static constexpr std::array<VisitInfo, kNumVisits> build_visit_schedule() {
        std::array<VisitInfo, kNumVisits> out{};
        uint32_t idx = 0;
        for (uint32_t l = 0; l < kLoopStart; ++l) {
            out[idx] = {idx, l, 0u, false, is_global_layer(l)};
            ++idx;
        }
        for (uint32_t p = 0; p < kLoopPasses; ++p) {
            for (uint32_t l = kLoopStart; l < kLoopEnd; ++l) {
                out[idx] = {idx, l, p, true, is_global_layer(l)};
                ++idx;
            }
        }
        for (uint32_t l = kLoopEnd; l < kNumLayers; ++l) {
            out[idx] = {idx, l, 0u, false, is_global_layer(l)};
            ++idx;
        }
        return out;
    }

    static constexpr uint32_t kNumGlobalVisits = 8;
    static constexpr uint32_t kNumLocalVisits = 40;

    static_assert(kLoopStart + (kLoopEnd - kLoopStart) * kLoopPasses + (kNumLayers - kLoopEnd) == kNumVisits);
    static_assert(kNumGlobalVisits + kNumLocalVisits == kNumVisits);
    static_assert(kHiddenSize % 64 == 0 && kMoeInter % 64 == 0);
    static_assert(kQrgsPaddedDim % 16 == 0 && kQrgsPaddedDim >= kQrgsRawDim);
    static_assert(kGateScaleOff % 256 == 0 && kUpDataOff % 256 == 0 && kUpScaleOff % 256 == 0);
    static_assert(kDownDataOff % 256 == 0 && kDownScaleOff % 256 == 0 && kMetaOff % 256 == 0);
    static_assert(kExpertSlotBytes % 256 == 0);
};

}  // namespace extensa::models::inkling2_mini
