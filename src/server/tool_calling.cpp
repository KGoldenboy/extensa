#include "extensa/server/tool_calling.hpp"

#include "extensa/core/json.hpp"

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
        int depth = 0;
        for (; i < s.size(); ++i) {
            const char c = s[i];
            if (c == '"') {
                i = skip_string(s, i);
                if (i == kNpos) return kNpos;
                --i;
            } else if (c == '{' || c == '[') {
                ++depth;
            } else if (c == '}' || c == ']') {
                if (--depth == 0) return i + 1;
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
    if (i < obj.size() && obj[i] == '}') return true;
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
        return i < obj.size() && obj[i] == '}';
    }
    return false;
}

template <class F>
bool each_element(std::string_view arr, F f) {
    size_t i = skip_ws(arr, 0);
    if (i >= arr.size() || arr[i] != '[') return false;
    i = skip_ws(arr, i + 1);
    if (i < arr.size() && arr[i] == ']') return true;
    while (i < arr.size()) {
        const size_t ve = skip_value(arr, i);
        if (ve == kNpos || ve == i) return false;
        f(arr.substr(i, ve - i));
        i = skip_ws(arr, ve);
        if (i < arr.size() && arr[i] == ',') {
            i = skip_ws(arr, i + 1);
            continue;
        }
        return i < arr.size() && arr[i] == ']';
    }
    return false;
}

std::string json_quote(std::string_view s) {
    std::string out = "\"";
    for (const unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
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
    out += '"';
    return out;
}

std::string_view trim(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}

// One <tool_call> body: "<function=NAME>\n(<parameter=K>\nV\n</parameter>\n)*</function>".
bool parse_one_call(std::string_view inner, ParsedToolCall& call) {
    inner = trim(inner);
    constexpr std::string_view kFn = "<function=";
    constexpr std::string_view kFnEnd = "</function>";
    if (inner.substr(0, kFn.size()) != kFn) return false;
    if (inner.size() < kFnEnd.size() || inner.substr(inner.size() - kFnEnd.size()) != kFnEnd) return false;
    const size_t name_end = inner.find('>', kFn.size());
    if (name_end == kNpos || name_end + 1 > inner.size() - kFnEnd.size()) return false;
    call.name = std::string(inner.substr(kFn.size(), name_end - kFn.size()));
    const std::string_view body = inner.substr(name_end + 1, inner.size() - kFnEnd.size() - name_end - 1);

    std::string args = "{";
    size_t pos = 0;
    bool first = true;
    while (true) {
        const size_t p = body.find("<parameter=", pos);
        if (p == kNpos) break;
        const size_t key_end = body.find('>', p);
        if (key_end == kNpos) return false;
        const std::string_view key = body.substr(p + 11, key_end - (p + 11));
        size_t vs = key_end + 1;
        if (vs < body.size() && body[vs] == '\r') ++vs;
        if (vs < body.size() && body[vs] == '\n') ++vs;
        const size_t ve = body.find("\n</parameter>", vs);
        if (ve == kNpos) return false;
        std::string_view value = body.substr(vs, ve - vs);
        if (!value.empty() && value.back() == '\r') value.remove_suffix(1);
        // Same rule as the reference parser: JSON when it parses, otherwise a plain string.
        const std::string value_json = extensa::json::parse(value).ok ? py_json(trim(value)) : json_quote(value);
        if (!first) args += ',';
        first = false;
        args += json_quote(key) + ":" + value_json;
        pos = ve + 13;
    }
    args += '}';
    call.arguments_json = std::move(args);
    return true;
}

}  // namespace

bool raw_top_level_array(std::string_view body, std::string_view key, std::vector<std::string>& out) {
    const std::string quoted = "\"" + std::string(key) + "\"";
    bool found = false;
    bool ok_arr = true;
    const bool ok = each_member(body, [&](std::string_view k, std::string_view v) {
        if (found || k != quoted) return;
        found = true;
        ok_arr = each_element(v, [&](std::string_view e) { out.emplace_back(e); });
    });
    return ok && found && ok_arr;
}

bool raw_object_members(std::string_view obj, std::vector<std::pair<std::string, std::string>>& out) {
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
    arguments = trim(arguments);
    if (arguments.empty()) return true;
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

bool parse_tool_calls(std::string_view text, std::vector<ParsedToolCall>& out) {
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    size_t pos = 0;
    bool any = false;
    while (true) {
        const size_t o = text.find(kOpen, pos);
        if (o == kNpos) break;
        const size_t c = text.find(kClose, o + kOpen.size());
        if (c == kNpos) return false;
        ParsedToolCall call;
        if (!parse_one_call(text.substr(o + kOpen.size(), c - (o + kOpen.size())), call)) return false;
        out.push_back(std::move(call));
        any = true;
        pos = c + kClose.size();
    }
    return any;
}

}  // namespace extensa::server
