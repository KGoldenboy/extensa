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

}  // namespace extensa::server
