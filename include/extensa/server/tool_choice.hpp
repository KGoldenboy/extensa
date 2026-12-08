#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace extensa::server {

enum class ToolChoiceMode : uint8_t {
    Auto = 0,
    None = 1,
    Required = 2,
    Named = 3,
};

struct ToolChoiceSpec {
    ToolChoiceMode mode{ToolChoiceMode::Auto};
    std::string forced_name;
    std::vector<std::string> allowed_names;
    bool disable_parallel{false};
};

// Concrete, header-only, zero-virtual token-level controller for forced tool_choice
// (OpenAI `tool_choice` / `parallel_tool_calls` and Anthropic `tool_choice` / `disable_parallel_tool_use`).
// Mirrors JsonGrammarRunner so Qwen4Engine can inject forced prefixes at 0 ms draft cost
// and run 100% unconstrained at full speed once the function name is emitted.
class ToolChoiceRunner {
public:
    enum class Phase : uint8_t {
        Prefix = 0,         // Emitting exact pre-computed prefix_ids_[prefix_pos]
        NameSpan = 1,       // ToolChoiceMode::Required: constraining function name bytes up to '>'
        Unconstrained = 2,  // Constraint complete; decoding runs 100% unconstrained
    };

    struct State {
        Phase phase{Phase::Unconstrained};
        uint32_t prefix_pos{0};
        std::string name_buf;  // Accumulated function-name bytes during Phase::NameSpan

        bool is_constraining() const { return phase != Phase::Unconstrained; }
    };

    ToolChoiceRunner(ToolChoiceSpec spec,
                     const tokenizer::Qwen4Tokenizer* tok,
                     int32_t tool_call_open_id,
                     int32_t tool_call_close_id)
        : spec_(std::move(spec)),
          tok_(tok),
          tool_call_open_id_(tool_call_open_id),
          tool_call_close_id_(tool_call_close_id) {
        if (spec_.mode == ToolChoiceMode::Named) {
            if (tok_ != nullptr && !spec_.forced_name.empty()) {
                append_open_tag();
                const std::string lit = "\n<function=" + spec_.forced_name + ">\n";
                const auto tail = tok_->encode(lit, /*allow_special=*/false);
                prefix_ids_.insert(prefix_ids_.end(), tail.begin(), tail.end());
            }
            state_.phase = prefix_ids_.empty() ? Phase::Unconstrained : Phase::Prefix;
        } else if (spec_.mode == ToolChoiceMode::Required) {
            targets_.reserve(spec_.allowed_names.size());
            for (const auto& name : spec_.allowed_names) {
                if (!name.empty()) {
                    targets_.push_back(name + ">");
                }
            }
            if (tok_ != nullptr) {
                append_open_tag();
                const auto tail = tok_->encode("\n<function=", /*allow_special=*/false);
                prefix_ids_.insert(prefix_ids_.end(), tail.begin(), tail.end());
            }
            if (!prefix_ids_.empty()) {
                state_.phase = Phase::Prefix;
            } else if (!targets_.empty()) {
                state_.phase = Phase::NameSpan;
            } else {
                state_.phase = Phase::Unconstrained;
            }
        } else {
            state_.phase = Phase::Unconstrained;
        }
    }

    // Defer activation until `tok_id` (e.g. `</think>`) is accepted; activates immediately when `tok_id < 0`.
    void set_activate_after(int32_t tok_id) {
        activate_after_tok_ = tok_id;
        active_ = (tok_id < 0);
    }

    bool is_active() const { return active_; }
    bool is_constraining() const { return state_.is_constraining(); }
    int32_t activate_after_tok() const { return activate_after_tok_; }

    bool saw_first_tool_close() const { return saw_first_tool_close_; }
    bool disable_parallel() const { return spec_.disable_parallel; }
    bool should_stop_after_tool() const { return spec_.disable_parallel && saw_first_tool_close_; }

    int32_t tool_call_open_id() const { return tool_call_open_id_; }
    int32_t tool_call_close_id() const { return tool_call_close_id_; }
    const ToolChoiceSpec& spec() const { return spec_; }
    const State& state() const { return state_; }
    const std::vector<int32_t>& prefix_ids() const { return prefix_ids_; }

    uint64_t forced_tokens_emitted() const { return forced_tokens_emitted_; }
    void add_forced_tokens_emitted(uint64_t n) { forced_tokens_emitted_ += n; }

    bool is_token_allowed(const State& st, int32_t token_id) const {
        if (st.phase == Phase::Unconstrained) {
            if (spec_.mode == ToolChoiceMode::None && tool_call_open_id_ >= 0 && token_id == tool_call_open_id_) {
                return false;
            }
            return true;
        }
        if (st.phase == Phase::Prefix) {
            EXTENSA_ASSERT(st.prefix_pos < prefix_ids_.size());
            return token_id == prefix_ids_[st.prefix_pos];
        }
        // Phase::NameSpan
        if (!tok_ || token_id < 0 || static_cast<uint32_t>(token_id) >= tok_->vocab_size()) return false;
        if (token_id == tool_call_open_id_ || token_id == tool_call_close_id_) return false;
        const std::string piece = tok_->decode_token(token_id);
        return match_name_piece(st.name_buf, piece) != MatchResult::Reject;
    }

    bool advance_state(State& st, int32_t token_id) const {
        if (st.phase == Phase::Unconstrained) {
            if (spec_.mode == ToolChoiceMode::None && tool_call_open_id_ >= 0 && token_id == tool_call_open_id_) {
                return false;
            }
            return true;
        }
        if (st.phase == Phase::Prefix) {
            EXTENSA_ASSERT(st.prefix_pos < prefix_ids_.size());
            if (token_id != prefix_ids_[st.prefix_pos]) return false;
            ++st.prefix_pos;
            if (st.prefix_pos == prefix_ids_.size()) {
                st.phase = (spec_.mode == ToolChoiceMode::Required && !targets_.empty())
                               ? Phase::NameSpan
                               : Phase::Unconstrained;
            }
            return true;
        }
        // Phase::NameSpan
        if (!tok_ || token_id < 0 || static_cast<uint32_t>(token_id) >= tok_->vocab_size()) return false;
        if (token_id == tool_call_open_id_ || token_id == tool_call_close_id_) return false;
        const std::string piece = tok_->decode_token(token_id);
        const MatchResult res = match_name_piece(st.name_buf, piece);
        if (res == MatchResult::Reject) return false;
        if (res == MatchResult::Complete) {
            st.name_buf.clear();
            st.phase = Phase::Unconstrained;
            return true;
        }
        st.name_buf.append(piece);
        return true;
    }

    bool accept_token(int32_t token_id) {
        if (!active_) {
            if (activate_after_tok_ >= 0 && token_id == activate_after_tok_) {
                active_ = true;
            }
            return true;
        }
        if (tool_call_close_id_ >= 0 && token_id == tool_call_close_id_) {
            saw_first_tool_close_ = true;
        }
        return advance_state(state_, token_id);
    }

    std::vector<int32_t> forced_draft_tokens_from(const State& st, uint32_t max_k) const {
        std::vector<int32_t> out;
        if (!active_ || max_k == 0u || !st.is_constraining()) return out;

        if (st.phase == Phase::Prefix) {
            EXTENSA_ASSERT(st.prefix_pos <= prefix_ids_.size());
            const size_t avail = prefix_ids_.size() - st.prefix_pos;
            const size_t take = std::min<size_t>(avail, static_cast<size_t>(max_k));
            out.reserve(take);
            for (size_t i = 0; i < take; ++i) {
                out.push_back(prefix_ids_[st.prefix_pos + i]);
            }
            return out;
        }

        // Phase::NameSpan: if narrowed to a single matching target, force its remaining suffix up to '>'.
        if (st.phase == Phase::NameSpan && tok_ != nullptr) {
            uint32_t match_cnt = 0u;
            const std::string* only = nullptr;
            for (const auto& t : targets_) {
                if (t.size() >= st.name_buf.size() && t.compare(0, st.name_buf.size(), st.name_buf) == 0) {
                    only = &t;
                    ++match_cnt;
                    if (match_cnt > 1u) break;
                }
            }
            if (match_cnt == 1u && only != nullptr && st.name_buf.size() < only->size()) {
                const std::string_view rem = std::string_view(*only).substr(st.name_buf.size());
                const std::vector<int32_t> ids = tok_->encode(rem, /*allow_special=*/false);
                State sim = st;
                out.reserve(std::min<size_t>(ids.size(), static_cast<size_t>(max_k)));
                for (int32_t id : ids) {
                    if (out.size() >= max_k) break;
                    if (!advance_state(sim, id)) break;
                    out.push_back(id);
                }
            }
        }
        return out;
    }

    std::vector<int32_t> forced_draft_tokens(uint32_t max_k) const {
        return forced_draft_tokens_from(state_, max_k);
    }

    int32_t select_best_allowed_full_vocab_state(const State& st,
                                                 const float* logits,
                                                 uint32_t vocab_size) const {
        if (st.phase == Phase::Prefix) {
            EXTENSA_ASSERT(st.prefix_pos < prefix_ids_.size());
            return prefix_ids_[st.prefix_pos];
        }
        if (logits == nullptr || vocab_size == 0u) return -1;

        if (st.phase == Phase::Unconstrained) {
            int32_t best_id = -1;
            float best_v = -std::numeric_limits<float>::infinity();
            for (uint32_t i = 0u; i < vocab_size; ++i) {
                const int32_t id = static_cast<int32_t>(i);
                if (spec_.mode == ToolChoiceMode::None && tool_call_open_id_ >= 0 && id == tool_call_open_id_) {
                    continue;
                }
                if (best_id < 0 || logits[i] > best_v) {
                    best_v = logits[i];
                    best_id = id;
                }
            }
            return best_id;
        }

        // Phase::NameSpan: zero-allocation single pass with logit short-circuit.
        if (tok_ == nullptr) return -1;
        const uint32_t limit = std::min<uint32_t>(vocab_size, tok_->vocab_size());
        int32_t best_id = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0u; i < limit; ++i) {
            if (best_id >= 0 && logits[i] <= best_v) continue;
            const int32_t id = static_cast<int32_t>(i);
            if (is_token_allowed(st, id)) {
                best_v = logits[i];
                best_id = id;
            }
        }
        return best_id;
    }

    int32_t select_best_allowed_full_vocab(const float* logits, uint32_t vocab_size) const {
        return select_best_allowed_full_vocab_state(state_, logits, vocab_size);
    }

private:
    enum class MatchResult : uint8_t {
        Reject = 0,
        Prefix = 1,
        Complete = 2,
    };

    void append_open_tag() {
        if (tool_call_open_id_ >= 0) {
            prefix_ids_.push_back(tool_call_open_id_);
        } else if (tok_ != nullptr) {
            const auto open_ids = tok_->encode("<tool_call>", /*allow_special=*/false);
            prefix_ids_.insert(prefix_ids_.end(), open_ids.begin(), open_ids.end());
        }
    }

    // Zero-allocation match of `cur_buf + piece` against any `target` in `targets_` (`name + ">"`).
    // Also allows trailing newlines immediately after `>` (e.g. Qwen4's native `">\n"` BPE token).
    MatchResult match_name_piece(const std::string& cur_buf, std::string_view piece) const {
        if (piece.empty()) return MatchResult::Reject;
        const size_t cur_len = cur_buf.size();
        bool any_prefix = false;
        for (const auto& target : targets_) {
            if (target.size() < cur_len) continue;
            if (target.compare(0, cur_len, cur_buf) != 0) continue;
            const size_t rem = target.size() - cur_len;
            if (piece.size() < rem) {
                if (target.compare(cur_len, piece.size(), piece.data(), piece.size()) == 0) {
                    any_prefix = true;
                }
            } else if (piece.size() == rem) {
                if (target.compare(cur_len, rem, piece.data(), rem) == 0) {
                    return MatchResult::Complete;
                }
            } else {
                // Allow exact `name + ">"` followed solely by newline(s) (e.g. `">\n"`).
                if (target.compare(cur_len, rem, piece.data(), rem) == 0) {
                    bool all_nl = true;
                    for (size_t i = rem; i < piece.size(); ++i) {
                        if (piece[i] != '\n') {
                            all_nl = false;
                            break;
                        }
                    }
                    if (all_nl) return MatchResult::Complete;
                }
            }
        }
        return any_prefix ? MatchResult::Prefix : MatchResult::Reject;
    }

    ToolChoiceSpec spec_;
    const tokenizer::Qwen4Tokenizer* tok_{nullptr};
    int32_t tool_call_open_id_{-1};
    int32_t tool_call_close_id_{-1};
    int32_t activate_after_tok_{-1};
    bool active_{true};
    bool saw_first_tool_close_{false};
    std::vector<int32_t> prefix_ids_;
    std::vector<std::string> targets_;
    State state_{};
    uint64_t forced_tokens_emitted_{0};
};

}  // namespace extensa::server
