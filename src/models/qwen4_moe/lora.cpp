#include "extensa/models/qwen4_moe/lora.hpp"

#include "extensa/core/assert.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <regex>
#include <vector>

namespace extensa::models::qwen4_moe {
namespace {

inline bool is_supported_lora_dtype(DType dt) {
    return dt == DType::F32 || dt == DType::BF16 || dt == DType::F16;
}

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u;  // quiet NaN
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline float load_host_as_f32(const void* ptr, size_t idx, DType dt) {
    if (dt == DType::F32) return static_cast<const float*>(ptr)[idx];
    if (dt == DType::BF16) return bf16_bits_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    return f16_bits_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
}

bool has_regex_meta(std::string_view s) {
    return s.find_first_of("\\[]()*+?^$|") != std::string_view::npos;
}

template <typename T>
T resolve_pattern_value(const std::map<std::string, T, std::less<>>& pattern,
                        std::string_view target_module,
                        T default_val) {
    if (pattern.empty()) return default_val;
    if (auto it = pattern.find(target_module); it != pattern.end()) {
        return it->second;
    }
    // PEFT suffix match on dot boundary (prefer longest matching suffix).
    size_t best_len = 0;
    const T* best_val = nullptr;
    for (const auto& [k, v] : pattern) {
        if (k.empty()) continue;
        if (target_module.size() > k.size() &&
            target_module[target_module.size() - k.size() - 1] == '.' &&
            target_module.ends_with(k)) {
            if (k.size() > best_len) {
                best_len = k.size();
                best_val = &v;
            }
        }
    }
    if (best_val != nullptr) return *best_val;

    // Regex fallback matching PEFT's pattern semantics.
    const std::string target_str(target_module);
    for (const auto& [k, v] : pattern) {
        if (!has_regex_meta(k)) continue;
        try {
            const std::regex re(k);
            if (std::regex_search(target_str, re)) {
                return v;
            }
        } catch (const std::regex_error&) {
            // Ignore invalid regex keys when falling back.
        }
    }
    return default_val;
}

bool parse_positive_rank(const json::Value& v, uint32_t& out_r) {
    if (v.is_int()) {
        const int64_t val = v.as_i64();
        if (val <= 0 || val > 65536) return false;
        out_r = static_cast<uint32_t>(val);
        return true;
    }
    if (v.is_double()) {
        const double d = v.as_f64();
        if (!std::isfinite(d) || d <= 0.0 || d > 65536.0 || std::floor(d) != d) return false;
        out_r = static_cast<uint32_t>(d);
        return true;
    }
    return false;
}

}  // namespace

bool parse_lora_config(const json::Value& root, LoraConfig& out, std::string& err) {
    out = LoraConfig{};
    if (!root.is_object()) {
        err = "adapter_config.json root must be a JSON object";
        return false;
    }

    const auto* peft_v = root.get("peft_type");
    if (!peft_v || !peft_v->is_string()) {
        err = "adapter_config.json missing string field 'peft_type'";
        return false;
    }
    out.peft_type = peft_v->as_string();
    if (out.peft_type != "LORA") {
        err = "unsupported LoRA peft_type '" + out.peft_type + "' (only \"LORA\" is supported)";
        return false;
    }

    const auto* r_v = root.get("r");
    if (!r_v || !parse_positive_rank(*r_v, out.r)) {
        err = "adapter_config.json requires positive integer 'r' (> 0)";
        return false;
    }

    const auto* alpha_v = root.get("lora_alpha");
    if (!alpha_v || !alpha_v->is_number()) {
        err = "adapter_config.json missing numeric field 'lora_alpha'";
        return false;
    }
    const double alpha_d = alpha_v->as_f64();
    if (!std::isfinite(alpha_d)) {
        err = "adapter_config.json 'lora_alpha' must be finite";
        return false;
    }
    out.lora_alpha = static_cast<float>(alpha_d);

    if (const auto* rs_v = root.get("use_rslora"); rs_v && !rs_v->is_null()) {
        if (!rs_v->is_bool()) {
            err = "adapter_config.json 'use_rslora' must be a boolean";
            return false;
        }
        out.use_rslora = rs_v->as_bool();
    }

    // Fail-fast on unsupported PEFT LoRA variants / options.
    if (const auto* dora_v = root.get("use_dora"); dora_v && !dora_v->is_null()) {
        if (!dora_v->is_bool()) {
            err = "adapter_config.json 'use_dora' must be a boolean";
            return false;
        }
        if (dora_v->as_bool()) {
            err = "unsupported LoRA feature: use_dora=true is not supported";
            return false;
        }
    }
    if (const auto* fifo_v = root.get("fan_in_fan_out"); fifo_v && !fifo_v->is_null()) {
        if (!fifo_v->is_bool()) {
            err = "adapter_config.json 'fan_in_fan_out' must be a boolean";
            return false;
        }
        if (fifo_v->as_bool()) {
            err = "unsupported LoRA feature: fan_in_fan_out=true is not supported";
            return false;
        }
    }
    if (const auto* lbias_v = root.get("lora_bias"); lbias_v && !lbias_v->is_null()) {
        if (!lbias_v->is_bool()) {
            err = "adapter_config.json 'lora_bias' must be a boolean";
            return false;
        }
        if (lbias_v->as_bool()) {
            err = "unsupported LoRA feature: lora_bias=true is not supported";
            return false;
        }
    }
    if (const auto* bias_v = root.get("bias"); bias_v && !bias_v->is_null()) {
        if (!bias_v->is_string() || bias_v->as_string() != "none") {
            err = "unsupported LoRA feature: bias='" +
                  (bias_v->is_string() ? bias_v->as_string() : std::string("<non-string>")) +
                  "' (only \"none\" is supported)";
            return false;
        }
    }
    if (const auto* mts_v = root.get("modules_to_save"); mts_v && !mts_v->is_null()) {
        if (!mts_v->is_array() || !mts_v->as_array().empty()) {
            err = "unsupported LoRA feature: modules_to_save is non-empty";
            return false;
        }
    }
    if (const auto* qa_v = root.get("use_qalora"); qa_v && !qa_v->is_null()) {
        if (qa_v->is_bool() && qa_v->as_bool()) {
            err = "unsupported LoRA feature: use_qalora=true is not supported";
            return false;
        }
    }
    if (const auto* bd_v = root.get("use_bdlora"); bd_v && !bd_v->is_null()) {
        if (bd_v->is_bool() && bd_v->as_bool()) {
            err = "unsupported LoRA feature: use_bdlora=true is not supported";
            return false;
        }
    }

    if (const auto* rp_v = root.get("rank_pattern"); rp_v && !rp_v->is_null()) {
        if (!rp_v->is_object()) {
            err = "adapter_config.json 'rank_pattern' must be an object";
            return false;
        }
        for (const auto& [k, v] : rp_v->as_object()) {
            uint32_t pr = 0;
            if (!parse_positive_rank(v, pr)) {
                err = "adapter_config.json rank_pattern['" + k + "'] must be a positive integer";
                return false;
            }
            out.rank_pattern.emplace(k, pr);
        }
    }

    if (const auto* ap_v = root.get("alpha_pattern"); ap_v && !ap_v->is_null()) {
        if (!ap_v->is_object()) {
            err = "adapter_config.json 'alpha_pattern' must be an object";
            return false;
        }
        for (const auto& [k, v] : ap_v->as_object()) {
            if (!v.is_number() || !std::isfinite(v.as_f64())) {
                err = "adapter_config.json alpha_pattern['" + k + "'] must be a finite number";
                return false;
            }
            out.alpha_pattern.emplace(k, static_cast<float>(v.as_f64()));
        }
    }

    if (const auto* bm_v = root.get("base_model_name_or_path"); bm_v && bm_v->is_string()) {
        out.base_model_name_or_path = bm_v->as_string();
    }
    if (const auto* pv_v = root.get("peft_version"); pv_v && pv_v->is_string()) {
        out.peft_version = pv_v->as_string();
    }
    return true;
}

bool lora_merge_bf16_cpu_inplace(uint16_t* h_W,
                                 const void* h_A,
                                 DType dtype_A,
                                 const void* h_B,
                                 DType dtype_B,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint32_t rank,
                                 float scale,
                                 std::string& err) {
    if (!is_supported_lora_dtype(dtype_A) || !is_supported_lora_dtype(dtype_B)) {
        err = std::string("unsupported LoRA dtype in CPU merge: A=") + dtype_name(dtype_A) +
              ", B=" + dtype_name(dtype_B);
        return false;
    }
    if (!std::isfinite(scale)) {
        err = "LoRA merge scale must be finite";
        return false;
    }
    if (rows == 0 || cols == 0 || rank == 0 || scale == 0.0f) return true;
    EXTENSA_ASSERT(h_W != nullptr && h_A != nullptr && h_B != nullptr);

    std::vector<float> a_f32(static_cast<size_t>(rank) * cols);
    for (size_t i = 0; i < a_f32.size(); ++i) {
        a_f32[i] = load_host_as_f32(h_A, i, dtype_A);
    }
    std::vector<float> b_row(rank);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t k = 0; k < rank; ++k) {
            b_row[k] = load_host_as_f32(h_B, static_cast<size_t>(r) * rank + k, dtype_B);
        }
        uint16_t* w_row = h_W + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < rank; ++k) {
                acc += b_row[k] * a_f32[static_cast<size_t>(k) * cols + c];
            }
            const float w = bf16_bits_to_f32(w_row[c]);
            w_row[c] = f32_to_bf16_rn(w + scale * acc);
        }
    }
    return true;
}

void LoraAdapter::close() {
    archive_.close();
    pairs_.clear();
    dir_.clear();
    cfg_ = LoraConfig{};
    lora_scale_ = 1.0f;
    applied_count_ = 0;
    max_ab_bytes_ = 0;
    merge_sec_ = 0.0;
    loaded_ = false;
}

float LoraAdapter::default_effective_scale() const {
    if (cfg_.r == 0) return 0.0f;
    const double denom = cfg_.use_rslora ? std::sqrt(static_cast<double>(cfg_.r))
                                         : static_cast<double>(cfg_.r);
    return static_cast<float>((static_cast<double>(cfg_.lora_alpha) / denom) * static_cast<double>(lora_scale_));
}

bool LoraAdapter::load(const std::string& lora_dir, float lora_scale, std::string& err) {
    close();
    if (!std::isfinite(lora_scale)) {
        err = "--lora-scale must be a finite float";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::string cfg_path = lora_dir + "/adapter_config.json";
    const auto parsed = json::parse_file(cfg_path);
    if (!parsed.ok) {
        err = "failed to parse " + cfg_path + ": " + parsed.error;
        return false;
    }
    if (!parse_lora_config(parsed.value, cfg_, err)) {
        return false;
    }

    if (!archive_.open(lora_dir, err)) {
        err = "failed to open LoRA safetensors in " + lora_dir + ": " + err;
        close();
        return false;
    }

    constexpr std::string_view kBasePrefix = "base_model.model.";
    constexpr std::string_view kSuffixA = ".lora_A.weight";
    constexpr std::string_view kSuffixB = ".lora_B.weight";

    for (const auto& t : archive_.tensors()) {
        std::string_view key = t.name;
        if (key.starts_with(kBasePrefix)) {
            key.remove_prefix(kBasePrefix.size());
        }

        bool is_a = false;
        std::string_view target_mod;
        if (key.ends_with(kSuffixA)) {
            is_a = true;
            target_mod = key.substr(0, key.size() - kSuffixA.size());
        } else if (key.ends_with(kSuffixB)) {
            is_a = false;
            target_mod = key.substr(0, key.size() - kSuffixB.size());
        } else {
            err = "unexpected tensor key in LoRA adapter: '" + t.name +
                  "' (expected [base_model.model.]<target>.lora_{A,B}.weight)";
            close();
            return false;
        }

        if (target_mod.empty()) {
            err = "empty target module name for LoRA tensor: '" + t.name + "'";
            close();
            return false;
        }
        if (!is_supported_lora_dtype(t.dtype)) {
            err = "unsupported dtype " + std::string(dtype_name(t.dtype)) + " for LoRA tensor '" + t.name +
                  "' (supported: F32, BF16, F16)";
            close();
            return false;
        }
        if (t.shape.size() != 2 || t.shape[0] <= 0 || t.shape[1] <= 0 ||
            t.shape[0] > std::numeric_limits<uint32_t>::max() ||
            t.shape[1] > std::numeric_limits<uint32_t>::max()) {
            err = "LoRA tensor '" + t.name + "' must be a non-empty 2D matrix";
            close();
            return false;
        }
        const uint64_t expected_bytes = static_cast<uint64_t>(t.numel()) * dtype_bytes(t.dtype);
        if (t.nbytes != expected_bytes) {
            err = "byte size mismatch for LoRA tensor '" + t.name + "'";
            close();
            return false;
        }

        std::string weight_name(target_mod);
        weight_name += ".weight";
        auto& pair = pairs_[weight_name];
        if (pair.target_weight_name.empty()) {
            pair.target_weight_name = weight_name;
            pair.target_module_name = std::string(target_mod);
        }
        if (is_a) {
            if (pair.a != nullptr) {
                err = "duplicate lora_A tensor for target '" + weight_name + "'";
                close();
                return false;
            }
            pair.a = &t;
        } else {
            if (pair.b != nullptr) {
                err = "duplicate lora_B tensor for target '" + weight_name + "'";
                close();
                return false;
            }
            pair.b = &t;
        }
    }

    if (pairs_.empty()) {
        err = "LoRA adapter in " + lora_dir + " contains 0 LoRA pairs";
        close();
        return false;
    }

    lora_scale_ = lora_scale;
    max_ab_bytes_ = 0;

    for (auto& [weight_name, pair] : pairs_) {
        if (pair.a == nullptr || pair.b == nullptr) {
            err = "incomplete LoRA pair for target '" + weight_name + "' (missing " +
                  (pair.a == nullptr ? "lora_A.weight" : "lora_B.weight") + ")";
            close();
            return false;
        }
        const uint32_t r_a = static_cast<uint32_t>(pair.a->shape[0]);
        const uint32_t cols = static_cast<uint32_t>(pair.a->shape[1]);
        const uint32_t rows = static_cast<uint32_t>(pair.b->shape[0]);
        const uint32_t r_b = static_cast<uint32_t>(pair.b->shape[1]);
        if (r_a != r_b) {
            err = "rank mismatch between lora_A [" + std::to_string(r_a) + ", " + std::to_string(cols) +
                  "] and lora_B [" + std::to_string(rows) + ", " + std::to_string(r_b) +
                  "] for '" + weight_name + "'";
            close();
            return false;
        }

        const uint32_t expected_r = resolve_pattern_value(cfg_.rank_pattern, pair.target_module_name, cfg_.r);
        if (r_a != expected_r) {
            err = "LoRA rank mismatch for '" + weight_name + "': adapter_config.json expects r=" +
                  std::to_string(expected_r) + ", tensor has r=" + std::to_string(r_a);
            close();
            return false;
        }

        const float alpha = resolve_pattern_value(cfg_.alpha_pattern, pair.target_module_name, cfg_.lora_alpha);
        const double denom = cfg_.use_rslora ? std::sqrt(static_cast<double>(r_a))
                                             : static_cast<double>(r_a);

        pair.rank = r_a;
        pair.rows = rows;
        pair.cols = cols;
        pair.alpha = alpha;
        pair.scale = static_cast<float>((static_cast<double>(alpha) / denom) * static_cast<double>(lora_scale_));
        pair.applied = false;

        const uint64_t ab_bytes = align_up(pair.a->nbytes, 256) + align_up(pair.b->nbytes, 256);
        max_ab_bytes_ = std::max(max_ab_bytes_, ab_bytes);
    }

    dir_ = lora_dir;
    applied_count_ = 0;
    merge_sec_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    loaded_ = true;
    return true;
}

const LoraPair* LoraAdapter::find(std::string_view weight_name) const {
    auto it = pairs_.find(weight_name);
    return it == pairs_.end() ? nullptr : &it->second;
}

void LoraAdapter::reset_applied() {
    for (auto& [_, pair] : pairs_) {
        pair.applied = false;
    }
    applied_count_ = 0;
    merge_sec_ = 0.0;
}

bool LoraAdapter::maybe_merge_gpu(uint16_t* d_W,
                                  std::string_view weight_name,
                                  uint32_t rows,
                                  uint32_t cols,
                                  VramArena& staging,
                                  void* stream,
                                  std::string& err) {
    if (!loaded_) return true;
    auto it = pairs_.find(weight_name);
    if (it == pairs_.end()) return true;

    auto& pair = it->second;
    if (pair.applied) {
        err = "LoRA target applied more than once: " + pair.target_weight_name;
        return false;
    }
    if (pair.rows != rows || pair.cols != cols) {
        err = "LoRA shape mismatch for '" + pair.target_weight_name + "': base weight is [" +
              std::to_string(rows) + ", " + std::to_string(cols) + "], adapter expects [" +
              std::to_string(pair.rows) + ", " + std::to_string(pair.cols) + "]";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t need = align_up(pair.a->nbytes, 256) + align_up(pair.b->nbytes, 256) + 256;
    if (staging.remaining() < need) {
        err = "transient staging VRAM too small for LoRA '" + pair.target_weight_name + "' (need " +
              std::to_string(need) + " B, remaining " + std::to_string(staging.remaining()) + " B)";
        return false;
    }

    const uint8_t* h_a = archive_.tensor_ptr(*pair.a, err);
    if (!h_a) return false;
    const uint8_t* h_b = archive_.tensor_ptr(*pair.b, err);
    if (!h_b) return false;

    void* d_a = staging.alloc(pair.a->nbytes, 256);
    void* d_b = staging.alloc(pair.b->nbytes, 256);
    if (stream == nullptr) {
        if (!cuda_copy_h2d(d_a, h_a, pair.a->nbytes, err)) return false;
        if (!cuda_copy_h2d(d_b, h_b, pair.b->nbytes, err)) return false;
    } else {
        if (!cuda_copy_h2d_async(d_a, h_a, pair.a->nbytes, stream, err)) return false;
        if (!cuda_copy_h2d_async(d_b, h_b, pair.b->nbytes, stream, err)) return false;
    }

    if (!lora_merge_bf16_inplace(d_W, d_a, pair.a->dtype, d_b, pair.b->dtype,
                                 rows, cols, pair.rank, pair.scale, stream, err)) {
        return false;
    }

    pair.applied = true;
    ++applied_count_;
    merge_sec_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool LoraAdapter::maybe_merge_cpu(uint16_t* h_W,
                                  std::string_view weight_name,
                                  uint32_t rows,
                                  uint32_t cols,
                                  std::string& err) {
    if (!loaded_) return true;
    auto it = pairs_.find(weight_name);
    if (it == pairs_.end()) return true;

    auto& pair = it->second;
    if (pair.applied) {
        err = "LoRA target applied more than once: " + pair.target_weight_name;
        return false;
    }
    if (pair.rows != rows || pair.cols != cols) {
        err = "LoRA shape mismatch for '" + pair.target_weight_name + "': base weight is [" +
              std::to_string(rows) + ", " + std::to_string(cols) + "], adapter expects [" +
              std::to_string(pair.rows) + ", " + std::to_string(pair.cols) + "]";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint8_t* h_a = archive_.tensor_ptr(*pair.a, err);
    if (!h_a) return false;
    const uint8_t* h_b = archive_.tensor_ptr(*pair.b, err);
    if (!h_b) return false;

    if (!lora_merge_bf16_cpu_inplace(h_W, h_a, pair.a->dtype, h_b, pair.b->dtype,
                                     rows, cols, pair.rank, pair.scale, err)) {
        return false;
    }

    pair.applied = true;
    ++applied_count_;
    merge_sec_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool LoraAdapter::verify_all_applied(std::string& err) const {
    if (!loaded_ || applied_count_ == pairs_.size()) return true;
    std::vector<std::string> missing;
    missing.reserve(pairs_.size() - applied_count_);
    for (const auto& [name, pair] : pairs_) {
        if (!pair.applied) missing.push_back(name);
    }
    err = "LoRA adapter has " + std::to_string(missing.size()) + "/" + std::to_string(pairs_.size()) +
          " unapplied target tensor(s) (e.g. routed-expert/vision target or architecture mismatch): ";
    const size_t show = std::min<size_t>(missing.size(), 5u);
    for (size_t i = 0; i < show; ++i) {
        if (i > 0) err += ", ";
        err += missing[i];
    }
    if (missing.size() > show) {
        err += " (and " + std::to_string(missing.size() - show) + " more)";
    }
    return false;
}

}  // namespace extensa::models::qwen4_moe
