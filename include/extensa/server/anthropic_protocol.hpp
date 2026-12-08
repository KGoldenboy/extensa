#pragma once
// Pure Anthropic Messages API (/v1/messages) protocol translation and SSE/JSON formatting.
// Zero socket or engine dependencies.
#include "extensa/core/json.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::server {

struct AnthropicDefaults {
    std::string model_id{"qwen4-35b-a3b"};
    std::string reasoning_effort{"low"};
    float temperature{0.7f};
    float top_p{0.95f};
    int32_t top_k{40};
};

enum class AnthropicToolChoiceType : uint8_t {
    Auto = 0,
    None,
    Any,
    Tool,
};

struct AnthropicToolChoice {
    AnthropicToolChoiceType type{AnthropicToolChoiceType::Auto};
    std::string name;  // populated when type == AnthropicToolChoiceType::Tool
    bool disable_parallel_tool_use{false};
};

struct AnthropicImageBlock {
    std::string media_type;
    std::vector<uint8_t> bytes;
};

struct AnthropicRequest {
    std::string model;
    std::vector<tokenizer::ChatMessage> messages;
    std::vector<AnthropicImageBlock> images;  // decoded base64 image payloads in reading order
    tokenizer::ChatOptions chat_opts;
    ToolParamSchemas tool_schemas;
    std::vector<std::string> tool_names;  // declared tool names (empty if tool_choice == None)
    AnthropicToolChoice tool_choice;
    uint32_t max_tokens{4096};
    float temperature{0.7f};
    float top_p{0.95f};
    int32_t top_k{40};
    std::vector<std::string> stop_sequences;
    bool stream{false};
};

// Parses and validates an Anthropic POST /v1/messages JSON request body into Qwen4 chat messages,
// tool schemas, tool choice, thinking/effort config, and sampling parameters.
// Returns false with `err_type` (e.g. "invalid_request_error") and `err_msg` on validation error.
bool parse_anthropic_messages_request(std::string_view body,
                                      const AnthropicDefaults& defaults,
                                      AnthropicRequest& out,
                                      std::string& err_type,
                                      std::string& err_msg);

struct AnthropicUsage {
    uint32_t input_tokens{0};
    uint32_t output_tokens{0};
    uint32_t cache_read_input_tokens{0};
    uint32_t cache_creation_input_tokens{0};
};

struct AnthropicToolUseBlock {
    std::string id;
    std::string name;
    std::string input_json;  // compact RFC 8259 JSON object text
};

struct AnthropicResponseData {
    std::string id;
    std::string model;
    std::string thinking;
    std::string text;
    std::vector<AnthropicToolUseBlock> tool_uses;
    std::string stop_reason;    // "end_turn" | "max_tokens" | "stop_sequence" | "tool_use"
    std::string stop_sequence;  // rendered as null when empty and !has_stop_sequence
    bool has_stop_sequence{false};
    AnthropicUsage usage;
};

// Formats an Anthropic JSON error body: {"type":"error","error":{"type":...,"message":...}}
std::string format_anthropic_error(std::string_view err_type, std::string_view msg);

// Formats a non-streaming Anthropic Messages API response JSON body.
std::string format_anthropic_response(const AnthropicResponseData& resp);

// Stateful formatter producing exact Anthropic Messages API SSE frames ("event: ...\ndata: ...\n\n").
// Automatically tracks content block indices (0, 1, 2, ...) and closes open blocks on transitions/finish.
class AnthropicSseFormatter {
public:
    AnthropicSseFormatter() = default;

    // Emit `message_start` SSE frame.
    std::string message_start(std::string_view msg_id,
                              std::string_view model,
                              const AnthropicUsage& initial_usage);

    // Emit `thinking_delta` (auto-opening a thinking block and closing any prior non-thinking block).
    std::string thinking_delta(std::string_view delta);

    // Emit `text_delta` (auto-opening a text block and closing any prior non-text block).
    std::string text_delta(std::string_view delta);

    // Open a new `tool_use` content block (auto-closing any currently open block).
    std::string tool_use_start(std::string_view tool_use_id, std::string_view name);

    // Emit `input_json_delta` for the currently open `tool_use` block.
    std::string tool_use_delta(std::string_view partial_json);

    // Close the currently open content block (returns empty string if no block is open).
    std::string close_current_block();

    // Auto-close any open block, then emit `message_delta` and `message_stop`.
    std::string finish(std::string_view stop_reason,
                       const AnthropicUsage& final_usage,
                       std::string_view stop_sequence = {},
                       bool has_stop_sequence = false);

    size_t next_block_index() const { return next_index_; }
    bool has_open_block() const { return open_kind_ != BlockKind::None; }

private:
    enum class BlockKind : uint8_t { None = 0, Thinking, Text, ToolUse };

    static std::string sse_frame(std::string_view event_name, std::string_view data_json);

    BlockKind open_kind_{BlockKind::None};
    size_t current_index_{0};
    size_t next_index_{0};
};

}  // namespace extensa::server
