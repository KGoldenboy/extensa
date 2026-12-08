#pragma once
// OpenAI-style tool calling for the Qwen4 chat protocol (see encoding_qwen4.py and qwen4_detector.py).
#include "extensa/core/json.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace extensa::server {

// Raw text of every element of the top-level array `key` in a JSON object.
// Raw text keeps the client's key order, which json::Value (a std::map) loses.
bool raw_top_level_array(std::string_view body, std::string_view key, std::vector<std::string>& out);

// Ordered (key, raw value text) pairs of a JSON object.
bool raw_object_members(std::string_view obj, std::vector<std::pair<std::string, std::string>>& out);

// Re-spaces JSON like Python's json.dumps (", " and ": "), keeping order and string bytes.
std::string py_json(std::string_view raw);

// Arguments of an OpenAI assistant tool call, as (key, text) pairs ready for the prompt.
// `arguments` is the JSON string from the request. Strings are unquoted, other values
// are rendered like json.dumps, as in encoding_qwen4.py.
bool tool_call_prompt_args(std::string_view arguments, std::vector<std::pair<std::string, std::string>>& out);

enum class ParamType : uint8_t {
    Any = 0,
    String,
    Integer,
    Number,
    Boolean,
    Object,
    Array,
    Null,
};

// Maps function_name -> (parameter_name -> expected JSON-Schema parameter type).
using ToolParamSchemas = std::unordered_map<std::string, std::unordered_map<std::string, ParamType>>;

// Extract parameter type hints from a single JSON Schema object (`parameters` or `input_schema`).
std::unordered_map<std::string, ParamType> extract_param_schema_types(const extensa::json::Value& params_schema);

// Extract parameter type hints from an OpenAI `tools` JSON array (mirrors qwen4_detector.py).
ToolParamSchemas extract_tool_param_schemas(const extensa::json::Value& tools_array);

struct ParsedToolCall {
    std::string name;
    std::string arguments_json;  // compact RFC 8259 JSON object text
};

// Parses the body inside one <tool_call>...</tool_call> block.
bool parse_tool_call_body(std::string_view inner,
                          ParsedToolCall& out,
                          const ToolParamSchemas* schemas = nullptr);

// Parses text containing only <tool_call>...</tool_call> blocks (with optional whitespace).
// Returns false when any block is malformed or non-whitespace text appears outside blocks,
// so the caller can fall back to plain content.
bool parse_tool_calls(std::string_view text,
                      std::vector<ParsedToolCall>& out,
                      const ToolParamSchemas* schemas = nullptr);

struct ToolStreamEvent {
    enum class Kind { ToolStart, ArgsDelta, ToolEnd };
    Kind kind{Kind::ToolStart};
    size_t index{0};
    std::string name;
    std::string json_delta;
};

// Incremental streaming state machine for Qwen4 <tool_call>...</tool_call> blocks.
// Driven by control token events (<tool_call> / </tool_call>) and decoded UTF-8 text chunks.
class StreamingToolCallParser {
public:
    explicit StreamingToolCallParser(const ToolParamSchemas* schemas = nullptr);

    // Called on <tool_call> control token.
    void on_tool_open(std::vector<ToolStreamEvent>& out);

    // Called on decoded valid UTF-8 text inside or between tool blocks.
    void on_text(std::string_view utf8_chunk, std::vector<ToolStreamEvent>& out);

    // Called on </tool_call> control token.
    void on_tool_close(std::vector<ToolStreamEvent>& out);

    // Called at end of generation (closes any truncated in-progress tool call cleanly).
    void finish(std::vector<ToolStreamEvent>& out);

    bool emitted_any_tool() const { return emitted_tool_count_ > 0; }
    bool all_valid() const { return all_valid_; }
    size_t tool_count() const { return emitted_tool_count_; }
    const std::vector<ParsedToolCall>& completed_calls() const { return completed_calls_; }
    const std::string& raw_text() const { return raw_text_; }

private:
    enum class State : uint8_t {
        OutsideBlock = 0,
        AwaitFunction,
        BetweenParams,
        ParamHeaderKey,
        ParamHeaderAfterGt,
        InStringParam,
        InBufferedParam,
        AfterFunctionEnd,
        BlockInvalid,
    };

    void begin_param_value(std::vector<ToolStreamEvent>& out);
    void process_text_internal(std::string_view chunk, std::vector<ToolStreamEvent>& out);
    void close_open_tool_truncated(std::vector<ToolStreamEvent>& out);
    void reset_block_state();

    const ToolParamSchemas* schemas_{nullptr};
    const std::unordered_map<std::string, ParamType>* cur_fn_schema_{nullptr};

    State state_{State::OutsideBlock};
    bool all_valid_{true};
    bool finished_{false};

    size_t emitted_tool_count_{0};
    size_t cur_idx_{0};
    bool cur_tool_started_{false};
    bool cur_first_param_{true};
    bool cur_string_open_{false};
    bool saw_header_cr_{false};

    std::string cur_name_;
    std::string cur_args_json_;
    std::string tag_buf_;
    std::string cur_key_;
    ParamType cur_param_type_{ParamType::Any};
    std::string param_buf_;  // holdback buffer in InStringParam, value buffer in InBufferedParam

    std::vector<ParsedToolCall> completed_calls_;
    std::string raw_text_;
};

}  // namespace extensa::server
