#include "extensa/server/tool_calling.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

namespace extensa::server {
namespace {

constexpr size_t kNpos = std::string_view::npos;

size_t skip_ws(std::string_view s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    return i;
}

// `i` is at the opening quote. Returns the index after the closing quote.
size_t skip_string(std::string_view s, size_t i) {
    for (++i; i < s.size(); ++i) {
        if (s[i] == '\\') {
            ++i;
        } else if (s[i] == '"') {
            return i + 1;
        }
    }
    return kNpos;
}

size_t skip_value(std::string_view s, size_t i) {
    if (i >= s.size()) return kNpos;
    if (s[i] == '"') return skip_string(s, i);
    if (s[i] == '{' || s[i] == '[') {
        std::vector<char> stack;
        for (; i < s.size(); ++i) {
            const char c = s[i];
            if (c == '"') {
                i = skip_string(s, i);
                if (i == kNpos) return kNpos;
                --i;
            } else if (c == '{') {
                stack.push_back('}');
            } else if (c == '[') {
                stack.push_back(']');
            } else if (c == '}' || c == ']') {
                if (stack.empty() || stack.back() != c) return kNpos;
                stack.pop_back();
                if (stack.empty()) return i + 1;
            }
        }
        return kNpos;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\t' &&
           s[i] != '\n' && s[i] != '\r') {
        ++i;
    }
    return i;
}

// f(key_with_quotes, raw_value) for every member of the object text `obj`.
template <class F>
bool each_member(std::string_view obj, F f) {
    size_t i = skip_ws(obj, 0);
    if (i >= obj.size() || obj[i] != '{') return false;
    i = skip_ws(obj, i + 1);
    if (i < obj.size() && obj[i] == '}') return skip_ws(obj, i + 1) == obj.size();
    while (i < obj.size()) {
        if (obj[i] != '"') return false;
        const size_t ke = skip_string(obj, i);
        if (ke == kNpos) return false;
        const std::string_view key = obj.substr(i, ke - i);
        i = skip_ws(obj, ke);
        if (i >= obj.size() || obj[i] != ':') return false;
        i = skip_ws(obj, i + 1);
        const size_t ve = skip_value(obj, i);
        if (ve == kNpos || ve == i) return false;
        f(key, obj.substr(i, ve - i));
        i = skip_ws(obj, ve);
        if (i < obj.size() && obj[i] == ',') {
            i = skip_ws(obj, i + 1);
            continue;
        }
        if (i < obj.size() && obj[i] == '}') {
            return skip_ws(obj, i + 1) == obj.size();
        }
        return false;
    }
    return false;
}

template <class F>
bool each_element(std::string_view arr, F f) {
    size_t i = skip_ws(arr, 0);
    if (i >= arr.size() || arr[i] != '[') return false;
    i = skip_ws(arr, i + 1);
    if (i < arr.size() && arr[i] == ']') return skip_ws(arr, i + 1) == arr.size();
    while (i < arr.size()) {
        const size_t ve = skip_value(arr, i);
        if (ve == kNpos || ve == i) return false;
        f(arr.substr(i, ve - i));
        i = skip_ws(arr, ve);
        if (i < arr.size() && arr[i] == ',') {
            i = skip_ws(arr, i + 1);
            continue;
        }
        if (i < arr.size() && arr[i] == ']') {
            return skip_ws(arr, i + 1) == arr.size();
        }
        return false;
    }
    return false;
}

std::string json_escape_content(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 10);
    out.push_back('"');
    out += json_escape_content(s);
    out.push_back('"');
    return out;
}

constexpr bool is_ws_char(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

constexpr std::string_view kParamEndLF = "\n</parameter>";
constexpr std::string_view kParamEndCRLF = "\r\n</parameter>";

size_t suffix_holdback_len(std::string_view s) {
    const size_t max_len = std::min<size_t>(s.size(), kParamEndCRLF.size() - 1);
    for (size_t len = max_len; len > 0; --len) {
        const std::string_view suf = s.substr(s.size() - len);
        if (suf == kParamEndCRLF.substr(0, len)) return len;
        if (len < kParamEndLF.size() && suf == kParamEndLF.substr(0, len)) return len;
    }
    return 0;
}

std::string_view trim(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}

// Verify strict RFC 8259 string and number tokens on text that already passed extensa::json::parse.
// Rejects unescaped control characters (< 0x20) in strings, leading-zero numbers (0123), and trailing dots (1.).
bool is_strict_rfc8259_tokens(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
            c == '{' || c == '}' || c == '[' || c == ']' || c == ',' || c == ':') {
            ++i;
            continue;
        }
        if (c == '"') {
            ++i;
            while (i < s.size()) {
                const unsigned char ch = static_cast<unsigned char>(s[i]);
                if (ch < 0x20) return false;
                if (ch == '\\') {
                    i += 2;
                    continue;
                }
                if (ch == '"') {
                    ++i;
                    break;
                }
                ++i;
            }
            continue;
        }
        if (c == 't') {
            i += 4;
            continue;
        }
        if (c == 'f') {
            i += 5;
            continue;
        }
        if (c == 'n') {
            i += 4;
            continue;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (s[i] == '-') ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
            if (s[i] == '0') {
                ++i;
                if (i < s.size() && s[i] >= '0' && s[i] <= '9') return false;
            } else {
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            }
            if (i < s.size() && s[i] == '.') {
                ++i;
                if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            }
            if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
                ++i;
                if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
                if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            }
            continue;
        }
        return false;
    }
    return true;
}

std::string compact_json(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        if (c == '"') {
            const size_t e = skip_string(raw, i);
            if (e == kNpos) {
                out.append(raw.substr(i));
                break;
            }
            out.append(raw.substr(i, e - i));
            i = e - 1;
        } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            continue;
        } else {
            out += c;
        }
    }
    return out;
}

ParamType parse_type_name(std::string_view name) {
    std::string lower(name);
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower == "string") return ParamType::String;
    if (lower == "integer") return ParamType::Integer;
    if (lower == "number") return ParamType::Number;
    if (lower == "boolean") return ParamType::Boolean;
    if (lower == "object") return ParamType::Object;
    if (lower == "array") return ParamType::Array;
    if (lower == "null") return ParamType::Null;
    return ParamType::Any;
}

ParamType infer_schema_type(const extensa::json::Value& schema, int depth = 0) {
    if (!schema.is_object() || depth > 16) return ParamType::Any;
    if (const auto* direct = schema.get("type")) {
        if (direct->is_string()) {
            return parse_type_name(direct->as_string());
        }
        if (direct->is_array()) {
            for (const auto& item : direct->as_array()) {
                if (item.is_string()) {
                    const ParamType t = parse_type_name(item.as_string());
                    if (t != ParamType::Any && t != ParamType::Null) return t;
                }
            }
            return ParamType::Null;
        }
    }
    for (const char* union_key : {"anyOf", "oneOf"}) {
        if (const auto* choices = schema.get(union_key); choices && choices->is_array()) {
            for (const auto& choice : choices->as_array()) {
                const ParamType t = infer_schema_type(choice, depth + 1);
                if (t != ParamType::Any && t != ParamType::Null) return t;
            }
        }
    }
    if (schema.get("properties") != nullptr) return ParamType::Object;
    if (schema.get("items") != nullptr) return ParamType::Array;
    if (const auto* en = schema.get("enum"); en && en->is_array()) {
        bool any_non_null = false;
        bool all_str = true, all_bool = true, all_int = true, all_num = true;
        for (const auto& item : en->as_array()) {
            if (item.is_null()) continue;
            any_non_null = true;
            if (!item.is_string()) all_str = false;
            if (!item.is_bool()) all_bool = false;
            if (!item.is_int()) all_int = false;
            if (!item.is_number()) all_num = false;
        }
        if (!any_non_null) return ParamType::Null;
        if (all_str) return ParamType::String;
        if (all_bool) return ParamType::Boolean;
        if (all_int) return ParamType::Integer;
        if (all_num) return ParamType::Number;
    }
    return ParamType::Any;
}

// Mirrors qwen4_detector.py's _decode_value(raw, schema), returning guaranteed-valid RFC 8259 JSON.
std::string decode_param_value(std::string_view raw, ParamType expected) {
    if (expected == ParamType::String) {
        return json_quote(raw);
    }
    const auto parsed = extensa::json::parse(raw);
    if (!parsed.ok || !is_strict_rfc8259_tokens(raw)) {
        return json_quote(raw);
    }
    const auto& v = parsed.value;
    switch (expected) {
        case ParamType::Integer:
            if (v.is_int()) return std::string(trim(raw));
            if (v.is_double()) {
                const double d = v.as_f64();
                if (std::isfinite(d) && std::trunc(d) == d &&
                    d >= -9007199254740992.0 && d <= 9007199254740992.0) {
                    return std::to_string(static_cast<int64_t>(d));
                }
            }
            return json_quote(raw);
        case ParamType::Number:
            return v.is_number() ? std::string(trim(raw)) : json_quote(raw);
        case ParamType::Boolean:
            return v.is_bool() ? (v.as_bool() ? "true" : "false") : json_quote(raw);
        case ParamType::Object:
            return v.is_object() ? compact_json(trim(raw)) : json_quote(raw);
        case ParamType::Array:
            return v.is_array() ? compact_json(trim(raw)) : json_quote(raw);
        case ParamType::Null:
            return v.is_null() ? "null" : json_quote(raw);
        case ParamType::Any:
        case ParamType::String:
            break;
    }
    if (v.is_null()) return "null";
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_number()) return std::string(trim(raw));
    if (v.is_string()) return json_quote(v.as_string());
    return compact_json(trim(raw));
}

}  // namespace

std::unordered_map<std::string, ParamType> extract_param_schema_types(const extensa::json::Value& params_schema) {
    std::unordered_map<std::string, ParamType> fn_map;
    if (!params_schema.is_object()) return fn_map;
    const auto* props = params_schema.get("properties");
    if (!props || !props->is_object()) return fn_map;
    for (const auto& [pname, pschema] : props->as_object()) {
        const ParamType pt = infer_schema_type(pschema);
        if (pt != ParamType::Any) {
            fn_map[pname] = pt;
        }
    }
    return fn_map;
}

ToolParamSchemas extract_tool_param_schemas(const extensa::json::Value& tools_array) {
    ToolParamSchemas out;
    if (!tools_array.is_array()) return out;
    for (const auto& tool : tools_array.as_array()) {
        if (!tool.is_object()) continue;
        const auto* ty = tool.get("type");
        if (!ty || !ty->is_string() || ty->as_string() != "function") continue;
        const auto* fn = tool.get("function");
        if (!fn || !fn->is_object()) continue;
        const auto* name = fn->get("name");
        if (!name || !name->is_string() || name->as_string().empty()) continue;
        const auto* params = fn->get("parameters");
        if (!params || !params->is_object()) continue;
        auto fn_map = extract_param_schema_types(*params);
        if (!fn_map.empty()) {
            out[name->as_string()] = std::move(fn_map);
        }
    }
    return out;
}

bool raw_top_level_array(std::string_view body, std::string_view key, std::vector<std::string>& out) {
    out.clear();
    const std::string quoted = "\"" + std::string(key) + "\"";
    bool found = false;
    bool ok_arr = true;
    const bool ok = each_member(body, [&](std::string_view k, std::string_view v) {
        if (found) return;
        bool match = (k == quoted);
        if (!match && k.find('\\') != kNpos) {
            const auto parsed = extensa::json::parse(k);
            match = parsed.ok && parsed.value.is_string() && parsed.value.as_string() == key;
        }
        if (!match) return;
        found = true;
        ok_arr = each_element(v, [&](std::string_view e) { out.emplace_back(e); });
    });
    return ok && found && ok_arr;
}

bool raw_object_members(std::string_view obj, std::vector<std::pair<std::string, std::string>>& out) {
    out.clear();
    bool ok_keys = true;
    const bool ok = each_member(obj, [&](std::string_view k, std::string_view v) {
        const auto parsed = extensa::json::parse(k);
        if (!parsed.ok || !parsed.value.is_string()) {
            ok_keys = false;
            return;
        }
        out.emplace_back(parsed.value.as_string(), std::string(v));
    });
    return ok && ok_keys;
}

std::string py_json(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 8);
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        if (c == '"') {
            const size_t e = skip_string(raw, i);
            if (e == kNpos) {
                out.append(raw.substr(i));
                break;
            }
            out.append(raw.substr(i, e - i));
            i = e - 1;
        } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            continue;
        } else if (c == ',') {
            out += ", ";
        } else if (c == ':') {
            out += ": ";
        } else {
            out += c;
        }
    }
    return out;
}

bool tool_call_prompt_args(std::string_view arguments, std::vector<std::pair<std::string, std::string>>& out) {
    out.clear();
    arguments = trim(arguments);
    if (arguments.empty()) return true;
    const auto check = extensa::json::parse(arguments);
    if (!check.ok || !check.value.is_object()) return false;
    std::vector<std::pair<std::string, std::string>> members;
    if (!raw_object_members(arguments, members)) return false;
    for (auto& [k, raw] : members) {
        if (!raw.empty() && raw[0] == '"') {
            const auto parsed = extensa::json::parse(raw);
            if (!parsed.ok || !parsed.value.is_string()) return false;
            out.emplace_back(std::move(k), parsed.value.as_string());
        } else {
            out.emplace_back(std::move(k), py_json(raw));
        }
    }
    return true;
}

bool parse_tool_call_body(std::string_view inner,
                          ParsedToolCall& call,
                          const ToolParamSchemas* schemas) {
    inner = trim(inner);
    constexpr std::string_view kFn = "<function=";
    constexpr std::string_view kFnEnd = "</function>";
    if (inner.substr(0, kFn.size()) != kFn) return false;
    if (inner.size() < kFnEnd.size() || inner.substr(inner.size() - kFnEnd.size()) != kFnEnd) return false;
    const size_t name_end = inner.find('>', kFn.size());
    if (name_end == kNpos || name_end + 1 > inner.size() - kFnEnd.size()) return false;
    const std::string_view name = trim(inner.substr(kFn.size(), name_end - kFn.size()));
    if (name.empty() || name.find('\n') != kNpos || name.find('\r') != kNpos) return false;
    call.name = std::string(name);

    const std::unordered_map<std::string, ParamType>* param_types = nullptr;
    if (schemas != nullptr) {
        auto it = schemas->find(call.name);
        if (it != schemas->end()) param_types = &it->second;
    }

    const std::string_view body = inner.substr(name_end + 1, inner.size() - kFnEnd.size() - name_end - 1);
    std::string args = "{";
    size_t pos = 0;
    bool first = true;
    while (true) {
        const size_t p = body.find("<parameter=", pos);
        if (p == kNpos) {
            if (!trim(body.substr(pos)).empty()) return false;
            break;
        }
        if (!trim(body.substr(pos, p - pos)).empty()) return false;
        const size_t key_end = body.find('>', p);
        if (key_end == kNpos) return false;
        const std::string_view key = body.substr(p + 11, key_end - (p + 11));
        if (key.empty() || key.find('\n') != kNpos || key.find('\r') != kNpos) return false;
        size_t vs = key_end + 1;
        if (vs < body.size() && body[vs] == '\r') ++vs;
        if (vs < body.size() && body[vs] == '\n') ++vs;
        const size_t ve = body.find("\n</parameter>", vs);
        if (ve == kNpos) return false;
        std::string_view value = body.substr(vs, ve - vs);
        if (!value.empty() && value.back() == '\r') value.remove_suffix(1);

        ParamType expected = ParamType::Any;
        if (param_types != nullptr) {
            auto pit = param_types->find(std::string(key));
            if (pit != param_types->end()) expected = pit->second;
        }
        const std::string value_json = decode_param_value(value, expected);
        if (!first) args += ',';
        first = false;
        args += json_quote(key) + ":" + value_json;
        pos = ve + 13;
    }
    args += '}';
    call.arguments_json = std::move(args);
    return true;
}

bool parse_tool_calls(std::string_view text,
                      std::vector<ParsedToolCall>& out,
                      const ToolParamSchemas* schemas) {
    out.clear();
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    size_t pos = 0;
    while (true) {
        const size_t o = text.find(kOpen, pos);
        if (o == kNpos) {
            if (!trim(text.substr(pos)).empty()) {
                out.clear();
                return false;
            }
            break;
        }
        if (!trim(text.substr(pos, o - pos)).empty()) {
            out.clear();
            return false;
        }
        const size_t c = text.find(kClose, o + kOpen.size());
        if (c == kNpos) {
            out.clear();
            return false;
        }
        ParsedToolCall call;
        if (!parse_tool_call_body(text.substr(o + kOpen.size(), c - (o + kOpen.size())), call, schemas)) {
            out.clear();
            return false;
        }
        out.push_back(std::move(call));
        pos = c + kClose.size();
    }
    return !out.empty();
}

StreamingToolCallParser::StreamingToolCallParser(const ToolParamSchemas* schemas)
    : schemas_(schemas) {}

void StreamingToolCallParser::reset_block_state() {
    cur_fn_schema_ = nullptr;
    cur_tool_started_ = false;
    cur_first_param_ = true;
    cur_string_open_ = false;
    saw_header_cr_ = false;
    cur_name_.clear();
    cur_args_json_.clear();
    tag_buf_.clear();
    cur_key_.clear();
    cur_param_type_ = ParamType::Any;
    param_buf_.clear();
}

void StreamingToolCallParser::close_open_tool_truncated(std::vector<ToolStreamEvent>& out) {
    if (!cur_tool_started_) return;
    if (cur_string_open_) {
        std::string tail = json_escape_content(param_buf_);
        tail.push_back('"');
        cur_args_json_ += tail;
        out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ArgsDelta, cur_idx_, {}, std::move(tail)});
        cur_string_open_ = false;
        param_buf_.clear();
    }
    cur_args_json_.push_back('}');
    out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ArgsDelta, cur_idx_, {}, "}"});
    out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ToolEnd, cur_idx_, {}, {}});
    cur_tool_started_ = false;
}

void StreamingToolCallParser::begin_param_value(std::vector<ToolStreamEvent>& out) {
    param_buf_.clear();
    if (cur_param_type_ == ParamType::String) {
        std::string delta = (cur_first_param_ ? std::string{} : std::string{","}) + json_quote(cur_key_) + ":\"";
        cur_first_param_ = false;
        cur_args_json_ += delta;
        cur_string_open_ = true;
        out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ArgsDelta, cur_idx_, {}, std::move(delta)});
        state_ = State::InStringParam;
    } else {
        state_ = State::InBufferedParam;
    }
}

void StreamingToolCallParser::on_tool_open(std::vector<ToolStreamEvent>& out) {
    raw_text_ += "<tool_call>";
    if (state_ != State::OutsideBlock) {
        all_valid_ = false;
        close_open_tool_truncated(out);
    }
    reset_block_state();
    state_ = State::AwaitFunction;
}

void StreamingToolCallParser::on_text(std::string_view utf8_chunk, std::vector<ToolStreamEvent>& out) {
    if (utf8_chunk.empty()) return;
    raw_text_.append(utf8_chunk.data(), utf8_chunk.size());
    process_text_internal(utf8_chunk, out);
}

void StreamingToolCallParser::process_text_internal(std::string_view chunk, std::vector<ToolStreamEvent>& out) {
    constexpr std::string_view kFnPrefix = "<function=";
    constexpr std::string_view kParamPrefix = "<parameter=";
    constexpr std::string_view kFnEnd = "</function>";

    size_t i = 0;
    while (i < chunk.size()) {
        switch (state_) {
            case State::OutsideBlock: {
                while (i < chunk.size()) {
                    if (!is_ws_char(chunk[i++])) {
                        all_valid_ = false;
                    }
                }
                break;
            }
            case State::BlockInvalid: {
                return;
            }
            case State::AwaitFunction: {
                if (tag_buf_.empty()) {
                    while (i < chunk.size() && is_ws_char(chunk[i])) ++i;
                    if (i >= chunk.size()) break;
                }
                while (i < chunk.size()) {
                    const char c = chunk[i++];
                    if (tag_buf_.size() < kFnPrefix.size()) {
                        tag_buf_.push_back(c);
                        if (tag_buf_.back() != kFnPrefix[tag_buf_.size() - 1]) {
                            all_valid_ = false;
                            state_ = State::BlockInvalid;
                            break;
                        }
                    } else if (c == '>') {
                        const std::string_view name = trim(std::string_view(tag_buf_).substr(kFnPrefix.size()));
                        if (name.empty() || name.find('\n') != kNpos || name.find('\r') != kNpos) {
                            all_valid_ = false;
                            state_ = State::BlockInvalid;
                            break;
                        }
                        cur_name_ = std::string(name);
                        cur_idx_ = emitted_tool_count_++;
                        cur_tool_started_ = true;
                        cur_first_param_ = true;
                        cur_args_json_ = "{";
                        cur_fn_schema_ = nullptr;
                        if (schemas_ != nullptr) {
                            auto it = schemas_->find(cur_name_);
                            if (it != schemas_->end()) cur_fn_schema_ = &it->second;
                        }
                        out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ToolStart, cur_idx_, cur_name_, {}});
                        out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ArgsDelta, cur_idx_, {}, "{"});
                        tag_buf_.clear();
                        state_ = State::BetweenParams;
                        break;
                    } else {
                        tag_buf_.push_back(c);
                    }
                }
                break;
            }
            case State::BetweenParams: {
                if (tag_buf_.empty()) {
                    while (i < chunk.size() && is_ws_char(chunk[i])) ++i;
                    if (i >= chunk.size()) break;
                }
                while (i < chunk.size()) {
                    tag_buf_.push_back(chunk[i++]);
                    const bool match_param =
                        (tag_buf_.size() <= kParamPrefix.size() &&
                         kParamPrefix.substr(0, tag_buf_.size()) == tag_buf_);
                    const bool match_fn_end =
                        (tag_buf_.size() <= kFnEnd.size() &&
                         kFnEnd.substr(0, tag_buf_.size()) == tag_buf_);
                    if (!match_param && !match_fn_end) {
                        all_valid_ = false;
                        state_ = State::BlockInvalid;
                        break;
                    }
                    if (tag_buf_ == kFnEnd) {
                        tag_buf_.clear();
                        state_ = State::AfterFunctionEnd;
                        break;
                    }
                    if (tag_buf_ == kParamPrefix) {
                        tag_buf_.clear();
                        state_ = State::ParamHeaderKey;
                        break;
                    }
                }
                break;
            }
            case State::ParamHeaderKey: {
                while (i < chunk.size()) {
                    const char c = chunk[i++];
                    if (c == '\n' || c == '\r') {
                        all_valid_ = false;
                        state_ = State::BlockInvalid;
                        break;
                    }
                    if (c == '>') {
                        if (tag_buf_.empty()) {
                            all_valid_ = false;
                            state_ = State::BlockInvalid;
                            break;
                        }
                        cur_key_ = std::move(tag_buf_);
                        tag_buf_.clear();
                        cur_param_type_ = ParamType::Any;
                        if (cur_fn_schema_ != nullptr) {
                            auto it = cur_fn_schema_->find(cur_key_);
                            if (it != cur_fn_schema_->end()) cur_param_type_ = it->second;
                        }
                        saw_header_cr_ = false;
                        state_ = State::ParamHeaderAfterGt;
                        break;
                    }
                    tag_buf_.push_back(c);
                }
                break;
            }
            case State::ParamHeaderAfterGt: {
                const char c = chunk[i];
                if (!saw_header_cr_) {
                    if (c == '\r') {
                        saw_header_cr_ = true;
                        ++i;
                    } else if (c == '\n') {
                        ++i;
                        begin_param_value(out);
                    } else {
                        begin_param_value(out);
                    }
                } else {
                    if (c == '\n') {
                        ++i;
                    }
                    begin_param_value(out);
                }
                break;
            }
            case State::InStringParam: {
                const std::string_view rem = chunk.substr(i);
                const size_t prev_size = param_buf_.size();
                param_buf_.append(rem.data(), rem.size());
                i = chunk.size();

                const size_t search_from =
                    (prev_size > kParamEndLF.size() - 1) ? (prev_size - (kParamEndLF.size() - 1)) : 0;
                const size_t pos = param_buf_.find(kParamEndLF, search_from);
                if (pos != kNpos) {
                    size_t val_end = pos;
                    if (val_end > 0 && param_buf_[val_end - 1] == '\r') --val_end;
                    std::string delta = json_escape_content(std::string_view(param_buf_.data(), val_end));
                    delta.push_back('"');
                    cur_args_json_ += delta;
                    out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ArgsDelta, cur_idx_, {}, std::move(delta)});
                    cur_string_open_ = false;

                    std::string leftover = param_buf_.substr(pos + kParamEndLF.size());
                    param_buf_.clear();
                    state_ = State::BetweenParams;
                    if (!leftover.empty()) {
                        process_text_internal(leftover, out);
                    }
                } else {
                    const size_t hold = suffix_holdback_len(param_buf_);
                    const size_t flush_len = param_buf_.size() - hold;
                    if (flush_len > 0) {
                        std::string delta = json_escape_content(std::string_view(param_buf_.data(), flush_len));
                        cur_args_json_ += delta;
                        out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ArgsDelta, cur_idx_, {}, std::move(delta)});
                        param_buf_.erase(0, flush_len);
                    }
                }
                break;
            }
            case State::InBufferedParam: {
                const std::string_view rem = chunk.substr(i);
                const size_t prev_size = param_buf_.size();
                param_buf_.append(rem.data(), rem.size());
                i = chunk.size();

                const size_t search_from =
                    (prev_size > kParamEndLF.size() - 1) ? (prev_size - (kParamEndLF.size() - 1)) : 0;
                const size_t pos = param_buf_.find(kParamEndLF, search_from);
                if (pos != kNpos) {
                    size_t val_end = pos;
                    if (val_end > 0 && param_buf_[val_end - 1] == '\r') --val_end;
                    const std::string val_json =
                        decode_param_value(std::string_view(param_buf_.data(), val_end), cur_param_type_);
                    std::string delta =
                        (cur_first_param_ ? std::string{} : std::string{","}) + json_quote(cur_key_) + ":" + val_json;
                    cur_first_param_ = false;
                    cur_args_json_ += delta;
                    out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ArgsDelta, cur_idx_, {}, std::move(delta)});

                    std::string leftover = param_buf_.substr(pos + kParamEndLF.size());
                    param_buf_.clear();
                    state_ = State::BetweenParams;
                    if (!leftover.empty()) {
                        process_text_internal(leftover, out);
                    }
                }
                break;
            }
            case State::AfterFunctionEnd: {
                while (i < chunk.size()) {
                    if (!is_ws_char(chunk[i++])) {
                        all_valid_ = false;
                        state_ = State::BlockInvalid;
                        break;
                    }
                }
                break;
            }
        }
    }
}

void StreamingToolCallParser::on_tool_close(std::vector<ToolStreamEvent>& out) {
    raw_text_ += "</tool_call>";
    if (state_ == State::OutsideBlock) {
        all_valid_ = false;
        return;
    }
    if (state_ == State::AfterFunctionEnd && cur_tool_started_) {
        cur_args_json_.push_back('}');
        out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ArgsDelta, cur_idx_, {}, "}"});
        out.push_back(ToolStreamEvent{ToolStreamEvent::Kind::ToolEnd, cur_idx_, {}, {}});
        completed_calls_.push_back(ParsedToolCall{std::move(cur_name_), std::move(cur_args_json_)});
        reset_block_state();
        state_ = State::OutsideBlock;
        return;
    }
    all_valid_ = false;
    close_open_tool_truncated(out);
    reset_block_state();
    state_ = State::OutsideBlock;
}

void StreamingToolCallParser::finish(std::vector<ToolStreamEvent>& out) {
    if (finished_) return;
    finished_ = true;
    if (state_ != State::OutsideBlock) {
        all_valid_ = false;
        close_open_tool_truncated(out);
        reset_block_state();
        state_ = State::OutsideBlock;
    }
}

}  // namespace extensa::server
