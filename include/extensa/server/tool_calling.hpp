#pragma once
// OpenAI-style tool calling for the Qwen4 chat protocol (see encoding_qwen4.py in the model dir).
#include <string>
#include <string_view>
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

struct ParsedToolCall {
    std::string name;
    std::string arguments_json;  // compact JSON object text
};

// Parses text that starts at the first "<tool_call>" and holds only tool-call blocks.
// Returns false when any block is malformed, so the caller can fall back to plain content.
bool parse_tool_calls(std::string_view text, std::vector<ParsedToolCall>& out);

}  // namespace extensa::server
