#pragma once

#include <cstdint>

namespace extensa {

struct CancelCheck {
    bool (*fn)(void*){nullptr};
    void* ctx{nullptr};
    bool is_cancelled() const { return fn && fn(ctx); }
};

struct SamplingParams {
    float temperature{0.0f};
    float top_p{0.95f};
    int32_t top_k{40};
    float repetition_penalty{1.0f};
    uint64_t seed{42};
};

}  // namespace extensa
