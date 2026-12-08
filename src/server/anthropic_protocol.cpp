#include "extensa/server/anthropic_protocol.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <unordered_set>

namespace extensa::server {
namespace {

std::string json_escape(std::string_view s) {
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
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 10);
    out.push_back('"');
    out += json_escape(s);
    out.push_back('"');
    return out;
}

std::string normalize_effort(std::string_view raw, std::string_view fallback) {
    std::string s(raw);
    for (char& ch : s) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (s == "off" || s == "none" || s == "disabled") return "off";
    if (s == "minimal" || s == "low") return "low";
    if (s == "medium" || s == "high") return "high";
    if (s == "xhigh" || s == "max") return "xhigh";
    return std::string(fallback);
}

bool fail(std::string& err_type, std::string& err_msg, std::string_view msg,
          std::string_view type = "invalid_request_error") {
    err_type = std::string(type);
    err_msg = std::string(msg);
    return false;
}

bool find_raw_member(std::string_view obj_raw, std::string_view key, std::string& out_val) {
    std::vector<std::pair<std::string, std::string>> members;
    if (!raw_object_members(obj_raw, members)) return false;
    bool found = false;
    for (auto& [k, v] : members) {
        if (k == key) {
            out_val = std::move(v);
            found = true;
        }
    }
    return found;
}

bool extract_tool_result_content(const json::Value* content, std::string& out, std::string& err_msg) {
    out.clear();
    if (!content || content->is_null()) return true;
    if (content->is_string()) {
        out = content->as_string();
        return true;
    }
    if (content->is_array()) {
        for (const auto& item : content->as_array()) {
            if (!item.is_object()) {
                err_msg = "tool_result.content array items must be objects";
                return false;
            }
            const auto* ty = item.get("type");
            if (!ty || !ty->is_string()) {
                err_msg = "tool_result.content block requires string type";
                return false;
            }
            if (ty->as_string() != "text") {
                err_msg = "unsupported tool_result.content block type: " + ty->as_string();
                return false;
            }
            const auto* txt = item.get("text");
            if (!txt || !txt->is_string()) {
                err_msg = "tool_result.content text block requires string text";
                return false;
            }
            if (!out.empty() && !txt->as_string().empty()) out.push_back('\n');
            out += txt->as_string();
        }
        return true;
    }
    err_msg = "tool_result.content must be a string or an array of content blocks";
    return false;
}

bool decode_anthropic_base64(std::string_view b64, std::vector<uint8_t>& out, std::string& err_msg) {
    static const auto kTab = []() {
        std::array<int8_t, 256> t;
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        t[static_cast<size_t>('-')] = 62;
        t[static_cast<size_t>('_')] = 63;
        return t;
    }();
    out.clear();
    out.reserve((b64.size() * 3u) / 4u);
    uint32_t acc = 0;
    int bits = 0;
    bool saw_pad = false;
    for (unsigned char ch : b64) {
        if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') continue;
        if (ch == '=') {
            saw_pad = true;
            continue;
        }
        if (saw_pad) {
            err_msg = "image.source.data contains non-padding characters after '='";
            return false;
        }
        const int8_t val = kTab[ch];
        if (val < 0) {
            err_msg = "image.source.data contains invalid base64 character";
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    if (out.empty()) {
        err_msg = "image.source.data decoded to 0 bytes";
        return false;
    }
    return true;
}

std::string format_usage_full(const AnthropicUsage& u) {
    return "{\"input_tokens\":" + std::to_string(u.input_tokens) +
           ",\"output_tokens\":" + std::to_string(u.output_tokens) +
           ",\"cache_read_input_tokens\":" + std::to_string(u.cache_read_input_tokens) +
           ",\"cache_creation_input_tokens\":" + std::to_string(u.cache_creation_input_tokens) + "}";
}

}  // namespace

bool parse_anthropic_messages_request(std::string_view body,
                                      const AnthropicDefaults& defaults,
                                      AnthropicRequest& out,
                                      std::string& err_type,
                                      std::string& err_msg) {
    out = AnthropicRequest{};
    err_type.clear();
    err_msg.clear();

    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        return fail(err_type, err_msg, "invalid JSON body");
    }
    const auto& root = parsed.value;

    // 1. Validate required `max_tokens` (positive integer).
    const auto* mt = root.get("max_tokens");
    if (!mt || !mt->is_int() || mt->as_i64() <= 0) {
        return fail(err_type, err_msg, "max_tokens is required and must be a positive integer");
    }
    const int64_t mt_i64 = mt->as_i64();
    out.max_tokens = static_cast<uint32_t>(
        std::min<int64_t>(mt_i64, static_cast<int64_t>(std::numeric_limits<uint32_t>::max())));

    // 2. Model name (fallback to configured server model_id if omitted/empty).
    out.model = defaults.model_id;
    if (const auto* mv = root.get("model"); mv && !mv->is_null()) {
        if (!mv->is_string()) {
            return fail(err_type, err_msg, "model must be a string");
        }
        if (!mv->as_string().empty()) {
            out.model = mv->as_string();
        }
    }

    // 3. Sampling parameters & stream flag.
    out.temperature = defaults.temperature;
    out.top_p = defaults.top_p;
    out.top_k = defaults.top_k;
    if (const auto* tv = root.get("temperature"); tv && !tv->is_null()) {
        if (!tv->is_number()) return fail(err_type, err_msg, "temperature must be a number");
        out.temperature = static_cast<float>(tv->as_f64(out.temperature));
    }
    if (const auto* tpv = root.get("top_p"); tpv && !tpv->is_null()) {
        if (!tpv->is_number()) return fail(err_type, err_msg, "top_p must be a number");
        out.top_p = static_cast<float>(tpv->as_f64(out.top_p));
    }
    if (const auto* tkv = root.get("top_k"); tkv && !tkv->is_null()) {
        if (!tkv->is_number()) return fail(err_type, err_msg, "top_k must be a number");
        out.top_k = static_cast<int32_t>(tkv->as_i64(out.top_k));
    }
    if (const auto* sv = root.get("stream"); sv && !sv->is_null()) {
        if (!sv->is_bool()) return fail(err_type, err_msg, "stream must be a boolean");
        out.stream = sv->as_bool();
    }
    if (const auto* stop_v = root.get("stop_sequences"); stop_v && !stop_v->is_null()) {
        if (!stop_v->is_array()) return fail(err_type, err_msg, "stop_sequences must be an array of strings");
        for (const auto& s : stop_v->as_array()) {
            if (!s.is_string()) return fail(err_type, err_msg, "stop_sequences entries must be strings");
            if (!s.as_string().empty()) out.stop_sequences.push_back(s.as_string());
        }
    }

    // 4. Thinking + output_config.effort -> Qwen4 reasoning_effort ("off" | "low" | "high" | "xhigh").
    out.chat_opts.reasoning_effort = normalize_effort(defaults.reasoning_effort, "low");
    out.chat_opts.add_generation_prompt = true;
    out.chat_opts.preserve_thinking = true;
    bool thinking_disabled = false;
    if (const auto* th = root.get("thinking"); th && !th->is_null()) {
        if (!th->is_object()) return fail(err_type, err_msg, "thinking must be an object");
        const auto* ty = th->get("type");
        if (!ty || !ty->is_string()) return fail(err_type, err_msg, "thinking.type must be a string");
        const std::string& ttype = ty->as_string();
        if (ttype == "disabled") {
            out.chat_opts.reasoning_effort = "off";
            thinking_disabled = true;
        } else if (ttype == "enabled") {
            if (const auto* bt = th->get("budget_tokens"); bt && !bt->is_null()) {
                if (!bt->is_int() || bt->as_i64() <= 0) {
                    return fail(err_type, err_msg, "thinking.budget_tokens must be a positive integer");
                }
                const int64_t budget = bt->as_i64();
                if (budget <= 2048) {
                    out.chat_opts.reasoning_effort = "low";
                } else if (budget <= 16384) {
                    out.chat_opts.reasoning_effort = "high";
                } else {
                    out.chat_opts.reasoning_effort = "xhigh";
                }
            } else {
                out.chat_opts.reasoning_effort = "high";
            }
        } else if (ttype == "adaptive") {
            out.chat_opts.reasoning_effort = "high";
        } else {
            return fail(err_type, err_msg, "unsupported thinking.type: " + ttype);
        }
    }
    if (const auto* oc = root.get("output_config"); oc && !oc->is_null()) {
        if (!oc->is_object()) return fail(err_type, err_msg, "output_config must be an object");
        if (const auto* ef = oc->get("effort"); ef && !ef->is_null()) {
            if (!ef->is_string()) return fail(err_type, err_msg, "output_config.effort must be a string");
            if (!thinking_disabled) {
                out.chat_opts.reasoning_effort =
                    normalize_effort(ef->as_string(), out.chat_opts.reasoning_effort);
            }
        }
    }

    // 5. System prompt (optional string or array of {type:"text", text:...} blocks).
    if (const auto* sys_v = root.get("system"); sys_v && !sys_v->is_null()) {
        std::string sys_text;
        if (sys_v->is_string()) {
            sys_text = sys_v->as_string();
        } else if (sys_v->is_array()) {
            for (const auto& blk : sys_v->as_array()) {
                if (!blk.is_object()) return fail(err_type, err_msg, "system array entries must be objects");
                const auto* ty = blk.get("type");
                if (!ty || !ty->is_string() || ty->as_string() != "text") {
                    return fail(err_type, err_msg, "system blocks must have type \"text\"");
                }
                const auto* txt = blk.get("text");
                if (!txt || !txt->is_string()) {
                    return fail(err_type, err_msg, "system text block requires string text");
                }
                if (!sys_text.empty() && !txt->as_string().empty()) sys_text += "\n\n";
                sys_text += txt->as_string();
            }
        } else {
            return fail(err_type, err_msg, "system must be a string or an array of text blocks");
        }
        if (!sys_text.empty()) {
            tokenizer::ChatMessage sm;
            sm.role = "system";
            sm.content = std::move(sys_text);
            out.messages.push_back(std::move(sm));
        }
    }

    // 6. Validate and parse `messages` (non-empty array).
    const auto* msgs_val = root.get("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
        return fail(err_type, err_msg, "messages must be a non-empty array");
    }
    std::vector<std::string> raw_msgs;
    const bool have_raw_msgs =
        raw_top_level_array(body, "messages", raw_msgs) && raw_msgs.size() == msgs_val->as_array().size();

    for (size_t mi = 0; mi < msgs_val->as_array().size(); ++mi) {
        const auto& m = msgs_val->as_array()[mi];
        if (!m.is_object()) return fail(err_type, err_msg, "each messages entry must be an object");
        const auto* rv = m.get("role");
        if (!rv || !rv->is_string()) return fail(err_type, err_msg, "message role must be a string");
        const std::string& role = rv->as_string();
        if (role != "user" && role != "assistant") {
            return fail(err_type, err_msg, "message role must be \"user\" or \"assistant\"");
        }
        const auto* cv = m.get("content");
        if (!cv || cv->is_null()) {
            return fail(err_type, err_msg, "message content is required");
        }

        if (cv->is_string()) {
            tokenizer::ChatMessage cm;
            cm.role = role;
            cm.content = cv->as_string();
            out.messages.push_back(std::move(cm));
            continue;
        }
        if (!cv->is_array()) {
            return fail(err_type, err_msg, "message content must be a string or array of content blocks");
        }

        std::vector<std::string> raw_blocks;
        const bool have_raw_blocks =
            have_raw_msgs && raw_top_level_array(raw_msgs[mi], "content", raw_blocks) &&
            raw_blocks.size() == cv->as_array().size();

        if (role == "assistant") {
            tokenizer::ChatMessage cm;
            cm.role = "assistant";
            for (size_t bi = 0; bi < cv->as_array().size(); ++bi) {
                const auto& blk = cv->as_array()[bi];
                if (!blk.is_object()) return fail(err_type, err_msg, "content block must be an object");
                const auto* btv = blk.get("type");
                if (!btv || !btv->is_string()) return fail(err_type, err_msg, "content block requires string type");
                const std::string& btype = btv->as_string();

                if (btype == "text") {
                    const auto* tv = blk.get("text");
                    if (!tv || !tv->is_string()) return fail(err_type, err_msg, "text block requires string text");
                    cm.content += tv->as_string();
                } else if (btype == "thinking") {
                    const auto* tv = blk.get("thinking");
                    if (!tv || !tv->is_string()) {
                        return fail(err_type, err_msg, "thinking block requires string thinking");
                    }
                    if (!cm.reasoning_content.empty() && !tv->as_string().empty()) {
                        cm.reasoning_content.push_back('\n');
                    }
                    cm.reasoning_content += tv->as_string();
                } else if (btype == "redacted_thinking") {
                    // Accepted and ignored for Qwen4 prompt encoding.
                } else if (btype == "tool_use") {
                    const auto* nv = blk.get("name");
                    if (!nv || !nv->is_string() || nv->as_string().empty()) {
                        return fail(err_type, err_msg, "tool_use block requires non-empty string name");
                    }
                    tokenizer::ToolCall tc;
                    tc.name = nv->as_string();
                    if (const auto* idv = blk.get("id"); idv && !idv->is_null()) {
                        if (!idv->is_string()) {
                            return fail(err_type, err_msg, "tool_use.id must be a string");
                        }
                        tc.id = idv->as_string();
                        tc.has_id = !tc.id.empty();
                    }
                    const auto* iv = blk.get("input");
                    if (iv && !iv->is_null()) {
                        if (!iv->is_object()) {
                            return fail(err_type, err_msg, "tool_use.input must be a JSON object");
                        }
                        std::string raw_input;
                        if (have_raw_blocks && find_raw_member(raw_blocks[bi], "input", raw_input)) {
                            if (!tool_call_prompt_args(raw_input, tc.args)) {
                                return fail(err_type, err_msg, "invalid tool_use.input JSON object");
                            }
                        } else {
                            return fail(err_type, err_msg, "failed to extract raw tool_use.input object");
                        }
                    }
                    cm.tool_calls.push_back(std::move(tc));
                } else {
                    return fail(err_type, err_msg, "unsupported assistant content block type: " + btype);
                }
            }
            out.messages.push_back(std::move(cm));
        } else {
            // role == "user": may contain tool_result, text, and image blocks.
            // Emit role="tool" messages first (preserving consecutive run for tool_call_id matching),
            // followed by any user text/image message.
            std::vector<tokenizer::ChatMessage> tool_msgs;
            std::string user_text;
            std::vector<tokenizer::ContentPart> user_parts;
            bool has_user_text = false;
            bool has_user_image = false;
            for (const auto& blk : cv->as_array()) {
                if (!blk.is_object()) return fail(err_type, err_msg, "content block must be an object");
                const auto* btv = blk.get("type");
                if (!btv || !btv->is_string()) return fail(err_type, err_msg, "content block requires string type");
                const std::string& btype = btv->as_string();

                if (btype == "tool_result") {
                    const auto* tuid = blk.get("tool_use_id");
                    if (!tuid || !tuid->is_string() || tuid->as_string().empty()) {
                        return fail(err_type, err_msg, "tool_result block requires non-empty string tool_use_id");
                    }
                    tokenizer::ChatMessage tm;
                    tm.role = "tool";
                    tm.tool_call_id = tuid->as_string();
                    tm.has_tool_call_id = true;
                    std::string tr_err;
                    if (!extract_tool_result_content(blk.get("content"), tm.content, tr_err)) {
                        return fail(err_type, err_msg, tr_err);
                    }
                    tool_msgs.push_back(std::move(tm));
                } else if (btype == "text") {
                    const auto* tv = blk.get("text");
                    if (!tv || !tv->is_string()) return fail(err_type, err_msg, "text block requires string text");
                    if (has_user_text && !user_text.empty() && !tv->as_string().empty()) {
                        user_text.push_back('\n');
                    }
                    user_text += tv->as_string();
                    has_user_text = true;
                    user_parts.push_back({tokenizer::ContentPart::Kind::Text, tv->as_string()});
                } else if (btype == "image") {
                    const auto* src = blk.get("source");
                    if (!src || !src->is_object()) {
                        return fail(err_type, err_msg, "image block requires object source");
                    }
                    const auto* st = src->get("type");
                    if (!st || !st->is_string() || st->as_string() != "base64") {
                        return fail(err_type, err_msg, "image.source.type must be \"base64\"");
                    }
                    const auto* mt_v = src->get("media_type");
                    if (!mt_v || !mt_v->is_string() || mt_v->as_string().empty()) {
                        return fail(err_type, err_msg, "image.source.media_type must be a non-empty string");
                    }
                    const auto* dv = src->get("data");
                    if (!dv || !dv->is_string() || dv->as_string().empty()) {
                        return fail(err_type, err_msg, "image.source.data must be a non-empty base64 string");
                    }
                    AnthropicImageBlock ib;
                    ib.media_type = mt_v->as_string();
                    std::string b64_err;
                    if (!decode_anthropic_base64(dv->as_string(), ib.bytes, b64_err)) {
                        return fail(err_type, err_msg, b64_err);
                    }
                    out.images.push_back(std::move(ib));
                    user_parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
                    has_user_image = true;
                } else {
                    return fail(err_type, err_msg, "unsupported user content block type: " + btype);
                }
            }
            for (auto& tm : tool_msgs) {
                out.messages.push_back(std::move(tm));
            }
            if (has_user_text || has_user_image || tool_msgs.empty()) {
                tokenizer::ChatMessage um;
                um.role = "user";
                um.content = std::move(user_text);
                if (has_user_image) {
                    um.parts = std::move(user_parts);
                }
                out.messages.push_back(std::move(um));
            }
        }
    }

    // 7. Parse `tools` into Qwen4-formatted py_json OpenAI wrappers + ToolParamSchemas.
    std::vector<std::string> parsed_tool_wrappers;
    std::vector<std::string> declared_tool_names;
    std::unordered_set<std::string> declared_tool_set;
    ToolParamSchemas parsed_schemas;

    if (const auto* tl = root.get("tools"); tl && !tl->is_null()) {
        if (!tl->is_array()) {
            return fail(err_type, err_msg, "tools must be an array");
        }
        if (!tl->as_array().empty()) {
            std::vector<std::string> raw_tools;
            if (!raw_top_level_array(body, "tools", raw_tools) || raw_tools.size() != tl->as_array().size()) {
                return fail(err_type, err_msg, "failed to parse raw tools array");
            }
            for (size_t i = 0; i < tl->as_array().size(); ++i) {
                const auto& t = tl->as_array()[i];
                if (!t.is_object()) {
                    return fail(err_type, err_msg, "each tools entry must be an object");
                }
                const auto* nv = t.get("name");
                if (!nv || !nv->is_string() || nv->as_string().empty()) {
                    return fail(err_type, err_msg, "each tool requires a non-empty string name");
                }
                std::string desc;
                if (const auto* dv = t.get("description"); dv && !dv->is_null()) {
                    if (!dv->is_string()) {
                        return fail(err_type, err_msg, "tool.description must be a string");
                    }
                    desc = dv->as_string();
                }
                const auto* schema_v = t.get("input_schema");
                if (!schema_v || !schema_v->is_object()) {
                    return fail(err_type, err_msg, "each tool requires an object input_schema");
                }
                std::string raw_schema;
                if (!find_raw_member(raw_tools[i], "input_schema", raw_schema)) {
                    return fail(err_type, err_msg, "failed to extract raw tool input_schema");
                }
                const std::string& name = nv->as_string();
                const std::string wrapper =
                    "{\"type\":\"function\",\"function\":{\"name\":" + json_quote(name) +
                    ",\"description\":" + json_quote(desc) +
                    ",\"parameters\":" + raw_schema + "}}";
                parsed_tool_wrappers.push_back(py_json(wrapper));

                auto fn_types = extract_param_schema_types(*schema_v);
                if (!fn_types.empty()) {
                    parsed_schemas[name] = std::move(fn_types);
                }
                if (declared_tool_set.insert(name).second) {
                    declared_tool_names.push_back(name);
                }
            }
        }
    }

    // 8. Parse and validate `tool_choice`.
    out.tool_choice = AnthropicToolChoice{};
    if (const auto* tc = root.get("tool_choice"); tc && !tc->is_null()) {
        if (!tc->is_object()) {
            return fail(err_type, err_msg, "tool_choice must be an object");
        }
        const auto* ty = tc->get("type");
        if (!ty || !ty->is_string()) {
            return fail(err_type, err_msg, "tool_choice.type must be a string");
        }
        if (const auto* dp = tc->get("disable_parallel_tool_use"); dp && !dp->is_null()) {
            if (!dp->is_bool()) {
                return fail(err_type, err_msg, "tool_choice.disable_parallel_tool_use must be a boolean");
            }
            out.tool_choice.disable_parallel_tool_use = dp->as_bool();
        }
        const std::string& ttype = ty->as_string();
        if (ttype == "auto") {
            out.tool_choice.type = AnthropicToolChoiceType::Auto;
        } else if (ttype == "none") {
            out.tool_choice.type = AnthropicToolChoiceType::None;
        } else if (ttype == "any") {
            if (declared_tool_names.empty()) {
                return fail(err_type, err_msg, "tool_choice type \"any\" requires non-empty tools");
            }
            out.tool_choice.type = AnthropicToolChoiceType::Any;
        } else if (ttype == "tool") {
            const auto* nv = tc->get("name");
            if (!nv || !nv->is_string() || nv->as_string().empty()) {
                return fail(err_type, err_msg, "tool_choice type \"tool\" requires a non-empty string name");
            }
            if (declared_tool_names.empty() || declared_tool_set.find(nv->as_string()) == declared_tool_set.end()) {
                return fail(err_type, err_msg,
                            "tool_choice.name \"" + nv->as_string() + "\" is not present in tools");
            }
            out.tool_choice.type = AnthropicToolChoiceType::Tool;
            out.tool_choice.name = nv->as_string();
        } else {
            return fail(err_type, err_msg, "unsupported tool_choice.type: " + ttype);
        }
    }

    if (out.tool_choice.type != AnthropicToolChoiceType::None) {
        out.chat_opts.tools = std::move(parsed_tool_wrappers);
        out.tool_schemas = std::move(parsed_schemas);
        out.tool_names = std::move(declared_tool_names);
    }

    return true;
}

std::string format_anthropic_error(std::string_view err_type, std::string_view msg) {
    return "{\"type\":\"error\",\"error\":{\"type\":" + json_quote(err_type) +
           ",\"message\":" + json_quote(msg) + "}}";
}

std::string format_anthropic_response(const AnthropicResponseData& resp) {
    std::string out;
    out.reserve(256 + resp.thinking.size() + resp.text.size());
    out += "{\"id\":";
    out += json_quote(resp.id);
    out += ",\"type\":\"message\",\"role\":\"assistant\",\"model\":";
    out += json_quote(resp.model);
    out += ",\"content\":[";

    bool first_block = true;
    auto push_comma = [&]() {
        if (!first_block) out.push_back(',');
        first_block = false;
    };

    if (!resp.thinking.empty()) {
        push_comma();
        out += "{\"type\":\"thinking\",\"thinking\":";
        out += json_quote(resp.thinking);
        out.push_back('}');
    }
    if (!resp.text.empty()) {
        push_comma();
        out += "{\"type\":\"text\",\"text\":";
        out += json_quote(resp.text);
        out.push_back('}');
    }
    for (const auto& tu : resp.tool_uses) {
        push_comma();
        out += "{\"type\":\"tool_use\",\"id\":";
        out += json_quote(tu.id);
        out += ",\"name\":";
        out += json_quote(tu.name);
        out += ",\"input\":";
        out += tu.input_json.empty() ? std::string_view{"{}"} : std::string_view{tu.input_json};
        out.push_back('}');
    }

    out += "],\"stop_reason\":";
    out += resp.stop_reason.empty() ? std::string{"null"} : json_quote(resp.stop_reason);
    out += ",\"stop_sequence\":";
    if (resp.has_stop_sequence || !resp.stop_sequence.empty()) {
        out += json_quote(resp.stop_sequence);
    } else {
        out += "null";
    }
    out += ",\"usage\":";
    out += format_usage_full(resp.usage);
    out.push_back('}');
    return out;
}

std::string AnthropicSseFormatter::sse_frame(std::string_view event_name, std::string_view data_json) {
    std::string out;
    out.reserve(event_name.size() + data_json.size() + 18);
    out += "event: ";
    out.append(event_name.data(), event_name.size());
    out += "\ndata: ";
    out.append(data_json.data(), data_json.size());
    out += "\n\n";
    return out;
}

std::string AnthropicSseFormatter::message_start(std::string_view msg_id,
                                                 std::string_view model,
                                                 const AnthropicUsage& initial_usage) {
    const std::string data =
        "{\"type\":\"message_start\",\"message\":{\"id\":" + json_quote(msg_id) +
        ",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":" + json_quote(model) +
        ",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":" + format_usage_full(initial_usage) + "}}";
    return sse_frame("message_start", data);
}

std::string AnthropicSseFormatter::close_current_block() {
    if (open_kind_ == BlockKind::None) return {};
    const size_t idx = current_index_;
    open_kind_ = BlockKind::None;
    return sse_frame("content_block_stop",
                     "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(idx) + "}");
}

std::string AnthropicSseFormatter::thinking_delta(std::string_view delta) {
    if (delta.empty()) return {};
    std::string out;
    if (open_kind_ != BlockKind::Thinking) {
        out += close_current_block();
        current_index_ = next_index_++;
        open_kind_ = BlockKind::Thinking;
        out += sse_frame("content_block_start",
                         "{\"type\":\"content_block_start\",\"index\":" + std::to_string(current_index_) +
                             ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}");
    }
    out += sse_frame("content_block_delta",
                     "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(current_index_) +
                         ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":" + json_quote(delta) + "}}");
    return out;
}

std::string AnthropicSseFormatter::text_delta(std::string_view delta) {
    if (delta.empty()) return {};
    std::string out;
    if (open_kind_ != BlockKind::Text) {
        out += close_current_block();
        current_index_ = next_index_++;
        open_kind_ = BlockKind::Text;
        out += sse_frame("content_block_start",
                         "{\"type\":\"content_block_start\",\"index\":" + std::to_string(current_index_) +
                             ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
    }
    out += sse_frame("content_block_delta",
                     "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(current_index_) +
                         ",\"delta\":{\"type\":\"text_delta\",\"text\":" + json_quote(delta) + "}}");
    return out;
}

std::string AnthropicSseFormatter::tool_use_start(std::string_view tool_use_id, std::string_view name) {
    std::string out = close_current_block();
    current_index_ = next_index_++;
    open_kind_ = BlockKind::ToolUse;
    out += sse_frame("content_block_start",
                     "{\"type\":\"content_block_start\",\"index\":" + std::to_string(current_index_) +
                         ",\"content_block\":{\"type\":\"tool_use\",\"id\":" + json_quote(tool_use_id) +
                         ",\"name\":" + json_quote(name) + ",\"input\":{}}}");
    return out;
}

std::string AnthropicSseFormatter::tool_use_delta(std::string_view partial_json) {
    if (partial_json.empty() || open_kind_ != BlockKind::ToolUse) return {};
    return sse_frame("content_block_delta",
                     "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(current_index_) +
                         ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":" +
                         json_quote(partial_json) + "}}");
}

std::string AnthropicSseFormatter::finish(std::string_view stop_reason,
                                          const AnthropicUsage& final_usage,
                                          std::string_view stop_sequence,
                                          bool has_stop_sequence) {
    std::string out = close_current_block();
    std::string stop_seq_json =
        (has_stop_sequence || !stop_sequence.empty()) ? json_quote(stop_sequence) : std::string{"null"};
    std::string stop_reason_json =
        stop_reason.empty() ? std::string{"null"} : json_quote(stop_reason);
    out += sse_frame("message_delta",
                     "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":" + stop_reason_json +
                         ",\"stop_sequence\":" + stop_seq_json + "},\"usage\":{\"output_tokens\":" +
                         std::to_string(final_usage.output_tokens) + "}}");
    out += sse_frame("message_stop", "{\"type\":\"message_stop\"}");
    return out;
}

}  // namespace extensa::server
