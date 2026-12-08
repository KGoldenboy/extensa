#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace extensa::tokenizer {

struct ToolCall {
    std::string name;
    // (key, value text) in call order; strings are unquoted, other values are JSON text.
    std::vector<std::pair<std::string, std::string>> args;
    std::string id{};       // optional call ID for matching tool responses
    bool has_id{false};
};

struct ContentPart {
    enum class Kind : uint8_t { Text = 0, Image = 1 };
    Kind kind{Kind::Text};
    std::string text;
};

struct ChatMessage {
    std::string role;               // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;  // optional assistant thinking
    std::vector<ToolCall> tool_calls{};  // assistant turns only
    std::string tool_call_id{};     // tool turns only: matches assistant tool_calls[].id
    bool has_tool_call_id{false};
    std::vector<ContentPart> parts{};    // optional ordered multimodal parts (overrides `content` when non-empty)
};

struct ChatOptions {
    std::string reasoning_effort{"high"};  // "xhigh", "high", "low", "off"
    bool add_generation_prompt{true};
    bool preserve_thinking{true};
    // One JSON object per tool, as {"type": "function", "function": {...}} with Python json.dumps spacing.
    std::vector<std::string> tools;
};

// Native C++20 tiktoken BPE tokenizer with PCRE2-JIT Unicode pre-tokenization
// and Qwen4's exact anti-injection chat protocol.
class Qwen4Tokenizer {
public:
    Qwen4Tokenizer() = default;
    ~Qwen4Tokenizer();

    Qwen4Tokenizer(const Qwen4Tokenizer&) = delete;
    Qwen4Tokenizer& operator=(const Qwen4Tokenizer&) = delete;

    bool load(const std::string& model_dir, std::string& err);

    // Encode raw text. When allow_special=false (user/assistant data), special token
    // substrings like "<think>" are tokenized as ordinary bytes (anti-injection!).
    std::vector<int32_t> encode(std::string_view text, bool allow_special = false) const;

    // Exact Qwen4 chat framing matching encoding_qwen4.py.
    std::vector<int32_t> encode_chat(const std::vector<ChatMessage>& messages,
                                     const ChatOptions& opts = {}) const;

    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_bytes_.size()); }
    int32_t special_id(std::string_view tok) const;

private:
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t> bytes_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> specials_sorted_;  // longest-first
    void* pcre2_code_{nullptr};  // pcre2_code* (kept opaque in header)
};

}  // namespace extensa::tokenizer
