#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"

#include "extensa/core/json.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace extensa::server {
namespace {

std::atomic<bool> g_stop{false};
std::atomic<uint64_t> g_req_seq{0};

void handle_signal(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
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

bool send_all(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        const ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

void send_json_response(int fd, int status, const char* status_text, const std::string& body) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text +
                      "\r\nContent-Type: application/json\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                      "Connection: close\r\n"
                      "Content-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n";
    send_str(fd, hdr);
    send_str(fd, body);
}

bool send_sse_chunk(int fd, const std::string& json_payload) {
    std::string line = "data: " + json_payload + "\n\n";
    char hex_len[32];
    std::snprintf(hex_len, sizeof(hex_len), "%zx\r\n", line.size());
    if (!send_str(fd, hex_len)) return false;
    if (!send_str(fd, line)) return false;
    return send_str(fd, "\r\n");
}

bool send_sse_done(int fd) {
    static constexpr std::string_view kDone = "data: [DONE]\n\n";
    char hex_len[32];
    std::snprintf(hex_len, sizeof(hex_len), "%zx\r\n", kDone.size());
    if (!send_str(fd, hex_len)) return false;
    if (!send_str(fd, kDone)) return false;
    return send_str(fd, "\r\n0\r\n\r\n");
}

// Extract the longest complete valid UTF-8 prefix of `buf`, leaving any incomplete trailing bytes in `buf`.
std::string drain_valid_utf8(std::string& buf) {
    size_t i = 0;
    const size_t n = buf.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(buf[i]);
        size_t need = 1;
        if ((c & 0x80u) == 0x00u) need = 1;
        else if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else {
            ++i;  // invalid lead byte: emit as-is
            continue;
        }
        if (i + need > n) break;  // incomplete trailing codepoint
        i += need;
    }
    std::string out = buf.substr(0, i);
    buf.erase(0, i);
    return out;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string authorization;
    std::string body;
};

std::string trim_ws(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

bool is_authorized(const HttpRequest& req, const ServerConfig& cfg) {
    if (cfg.api_key.empty()) return true;
    const std::string expected = "Bearer " + cfg.api_key;
    if (req.authorization.size() != expected.size()) return false;
    uint8_t diff = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        diff |= static_cast<uint8_t>(req.authorization[i] ^ expected[i]);
    }
    return diff == 0;
}

std::string normalize_reasoning_effort(const std::string& raw, const std::string& fallback) {
    std::string s = raw;
    for (char& ch : s) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (s == "off" || s == "none" || s == "disabled") return "off";
    if (s == "minimal" || s == "low") return "low";
    if (s == "medium" || s == "high") return "high";
    if (s == "xhigh" || s == "max") return "xhigh";
    return fallback;
}

bool read_http_request(int fd, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        raw.append(tmp, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > (16u << 20)) return false;
    }

    const std::string hdrs = raw.substr(0, hdr_end);
    const size_t line_end = hdrs.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    const size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    if (const size_t q = req.path.find('?'); q != std::string::npos) {
        req.path.resize(q);
    }

    // Parse Content-Length (case-insensitive).
    size_t content_length = 0;
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : line_end + 2;
    while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        if (next == std::string::npos) next = hdrs.size();
        const std::string line = hdrs.substr(pos, next - pos);
        const size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string key = line.substr(0, colon);
            for (char& ch : key) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            if (key == "content-length") {
                std::string val = line.substr(colon + 1);
                content_length = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
            } else if (key == "authorization") {
                req.authorization = trim_ws(std::string_view(line).substr(colon + 1));
            }
        }
        pos = next + 2;
    }

    req.body = raw.substr(hdr_end + 4);
    while (req.body.size() < content_length) {
        const ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_length - req.body.size()), 0);
        if (n <= 0) return false;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_length && content_length > 0) {
        req.body.resize(content_length);
    }
    return true;
}

void handle_chat_completions(int fd,
                             const std::string& body,
                             models::qwen4_moe::Qwen4Engine& engine,
                             const tokenizer::Qwen4Tokenizer& tok,
                             const ServerConfig& cfg) {
    using namespace extensa::models::qwen4_moe;
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        send_json_response(fd, 400, "Bad Request",
                           R"({"error":{"message":"invalid JSON body","type":"invalid_request_error"}})");
        return;
    }
    const auto& root = parsed.value;
    const auto* msgs_val = root.get("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
        send_json_response(fd, 400, "Bad Request",
                           R"({"error":{"message":"messages array is required","type":"invalid_request_error"}})");
        return;
    }

    auto json_id_to_string = [](const json::Value* v, std::string& out) -> bool {
        if (!v || v->is_null()) return false;
        if (v->is_string()) {
            out = v->as_string();
            return true;
        }
        if (v->is_int()) {
            out = std::to_string(v->as_i64());
            return true;
        }
        if (v->is_double()) {
            out = std::to_string(v->as_f64());
            return true;
        }
        return false;
    };

    std::vector<tokenizer::ChatMessage> msgs;
    for (const auto& m : msgs_val->as_array()) {
        if (!m.is_object()) continue;
        tokenizer::ChatMessage cm;
        cm.role = m.get("role") ? m.get("role")->as_string_or("user") : "user";
        if (cm.role == "developer") cm.role = "system";
        if (const auto* c = m.get("content")) {
            if (c->is_string()) {
                cm.content = c->as_string();
            } else if (c->is_array()) {
                for (const auto& part : c->as_array()) {
                    if (part.is_object() && part.get("text") && part.get("text")->is_string()) {
                        cm.content += part.get("text")->as_string();
                    }
                }
            }
        }
        if (const auto* rc = m.get("reasoning_content"); rc && rc->is_string()) {
            cm.reasoning_content = rc->as_string();
        } else if (const auto* r = m.get("reasoning"); r && r->is_string()) {
            cm.reasoning_content = r->as_string();
        }
        if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc : tcs->as_array()) {
                const auto* fn = tc.is_object() ? tc.get("function") : nullptr;
                const auto* name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
                const auto* args = (fn && fn->is_object()) ? fn->get("arguments") : nullptr;
                const bool args_present = args && !args->is_null();
                tokenizer::ToolCall call;
                if (!name || !name->is_string() || (args_present && !args->is_string()) ||
                    !tool_call_prompt_args(args_present ? args->as_string() : std::string_view{}, call.args)) {
                    send_json_response(fd, 400, "Bad Request",
                                       R"({"error":{"message":"invalid tool_calls entry: function.name and a JSON-object string function.arguments are required","type":"invalid_request_error"}})");
                    return;
                }
                call.name = name->as_string();
                call.has_id = json_id_to_string(tc.get("id"), call.id);
                cm.tool_calls.push_back(std::move(call));
            }
        }
        if (cm.role == "tool") {
            if (const auto* tcid = m.get("tool_call_id")) {
                cm.has_tool_call_id = json_id_to_string(tcid, cm.tool_call_id);
            } else if (const auto* legacy_id = m.get("id")) {
                cm.has_tool_call_id = json_id_to_string(legacy_id, cm.tool_call_id);
            }
        }
        msgs.push_back(std::move(cm));
    }

    const bool stream = root.get("stream") ? root.get("stream")->as_bool(false) : false;
    uint32_t max_tokens = cfg.default_max_tokens;
    if (const auto* mt = root.get("max_completion_tokens"); mt && mt->is_number()) {
        max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, mt->as_i64(max_tokens)));
    } else if (const auto* mt2 = root.get("max_tokens"); mt2 && mt2->is_number()) {
        max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, mt2->as_i64(max_tokens)));
    }

    SamplingParams sp;
    {
        static thread_local std::mt19937_64 seed_rng{std::random_device{}()};
        sp.seed = seed_rng() ^ (g_req_seq.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull);
    }
    sp.temperature = cfg.default_temperature;
    sp.top_p = cfg.default_top_p;
    sp.top_k = cfg.default_top_k;
    if (const auto* t = root.get("temperature"); t && t->is_number()) {
        sp.temperature = static_cast<float>(t->as_f64(sp.temperature));
    }
    if (const auto* tp = root.get("top_p"); tp && tp->is_number()) {
        sp.top_p = static_cast<float>(tp->as_f64(sp.top_p));
    }
    if (const auto* tk = root.get("top_k"); tk && tk->is_number()) {
        sp.top_k = static_cast<int32_t>(tk->as_i64(sp.top_k));
    }
    if (const auto* rp = root.get("repetition_penalty"); rp && rp->is_number()) {
        sp.repetition_penalty = static_cast<float>(rp->as_f64(1.0));
    }
    if (const auto* sd = root.get("seed"); sd && sd->is_number()) {
        sp.seed = static_cast<uint64_t>(sd->as_i64(0));
    }

    bool include_stream_usage = true;
    if (const auto* so = root.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage")) {
            include_stream_usage = iu->as_bool(true);
        }
    }

    std::vector<std::string> stop_seqs;
    if (const auto* st = root.get("stop")) {
        if (st->is_string() && !st->as_string().empty()) {
            stop_seqs.push_back(st->as_string());
        } else if (st->is_array()) {
            for (const auto& s : st->as_array()) {
                if (s.is_string() && !s.as_string().empty()) stop_seqs.push_back(s.as_string());
            }
        }
    }

    tokenizer::ChatOptions chat_opts;
    chat_opts.reasoning_effort = normalize_reasoning_effort(cfg.default_effort, "low");
    if (const auto* re = root.get("reasoning_effort"); re && re->is_string()) {
        chat_opts.reasoning_effort = normalize_reasoning_effort(re->as_string(), chat_opts.reasoning_effort);
    }
    if (const auto* ctk = root.get("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->get("enable_thinking"); et && !et->as_bool(true)) {
            chat_opts.reasoning_effort = "off";
        }
    }

    // OpenAI `tools`: rendered into the system turn; `tool_choice: "none"` hides them.
    // shortcut: a named tool_choice is not forced, only "none" is honored; add forcing if a client needs it.
    ToolParamSchemas tool_schemas;
    if (const auto* tl = root.get("tools"); tl && !tl->is_null()) {
        if (!tl->is_array()) {
            send_json_response(fd, 400, "Bad Request",
                               R"({"error":{"message":"tools must be an array","type":"invalid_request_error"}})");
            return;
        }
        if (!tl->as_array().empty()) {
            const auto* choice = root.get("tool_choice");
            const bool hide = choice && choice->is_string() && choice->as_string() == "none";
            if (!hide) {
                std::vector<std::string> raw;
                bool ok = raw_top_level_array(body, "tools", raw) && raw.size() == tl->as_array().size();
                for (size_t i = 0; ok && i < raw.size(); ++i) {
                    const auto& t = tl->as_array()[i];
                    const auto* ty = t.is_object() ? t.get("type") : nullptr;
                    const auto* fn = t.is_object() ? t.get("function") : nullptr;
                    ok = ty && ty->is_string() && ty->as_string() == "function" && fn && fn->is_object();
                    if (ok) chat_opts.tools.push_back(py_json(raw[i]));
                }
                if (!ok) {
                    send_json_response(fd, 400, "Bad Request",
                                       R"({"error":{"message":"each tools entry must be {\"type\":\"function\",\"function\":{...}}","type":"invalid_request_error"}})");
                    return;
                }
                tool_schemas = extract_tool_param_schemas(*tl);
            }
        }
    }
    const bool tools_enabled = !chat_opts.tools.empty();

    // Parse OpenAI `response_format` (`json_object` or `json_schema`) for grammar-guided speculation!
    std::unique_ptr<JsonGrammarRunner> grammar_runner;
    if (const auto* rf = root.get("response_format"); rf && rf->is_object()) {
        const std::string rf_type = rf->get("type") ? rf->get("type")->as_string_or("text") : "text";
        if (rf_type == "json_object") {
            grammar_runner = std::make_unique<JsonGrammarRunner>(
                JsonSchemaGrammar::make_json_object(), &tok,
                Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        } else if (rf_type == "json_schema") {
            const json::Value* schema_val = nullptr;
            if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
                schema_val = js->get("schema");
                if (!schema_val) schema_val = js;
            } else {
                schema_val = rf->get("schema");
            }
            if (!schema_val || !schema_val->is_object()) {
                send_json_response(fd, 400, "Bad Request",
                                   R"({"error":{"message":"response_format.json_schema.schema object is required","type":"invalid_request_error"}})");
                return;
            }
            JsonSchemaGrammar gram;
            std::string gerr;
            if (!JsonSchemaGrammar::from_json_schema(*schema_val, gram, gerr)) {
                send_json_response(fd, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"invalid json_schema: " + json_escape(gerr) +
                                       "\",\"type\":\"invalid_request_error\"}}");
                return;
            }
            grammar_runner = std::make_unique<JsonGrammarRunner>(
                std::move(gram), &tok,
                Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        } else if (rf_type != "text") {
            send_json_response(fd, 400, "Bad Request",
                               R"json({"error":{"message":"unsupported response_format.type (expected text, json_object, or json_schema)","type":"invalid_request_error"}})json");
            return;
        }
    }

    const auto prompt_ids = tok.encode_chat(msgs, chat_opts);
    if (prompt_ids.empty() || prompt_ids.size() >= engine.max_ctx()) {
        send_json_response(fd, 400, "Bad Request",
                           R"({"error":{"message":"prompt empty or exceeds context length","type":"invalid_request_error"}})");
        return;
    }
    max_tokens = std::min<uint32_t>(max_tokens, engine.max_ctx() - static_cast<uint32_t>(prompt_ids.size()));

    // Compute exact token boundary after all leading system/developer turns AND multi-turn assistant boundaries
    // so the Radix Tree prefix cache can branch instantaneously from any shared prefix or earlier turn!
    uint32_t sys_prefix_hint = 0;
    std::vector<uint32_t> extra_ckpt_hints;
    size_t leading_sys = 0;
    while (leading_sys < msgs.size() && msgs[leading_sys].role == "system") ++leading_sys;
    if ((leading_sys > 0 || tools_enabled) && leading_sys < msgs.size()) {
        tokenizer::ChatOptions sys_opts = chat_opts;
        sys_opts.add_generation_prompt = false;
        std::vector<tokenizer::ChatMessage> sys_msgs(msgs.begin(), msgs.begin() + static_cast<ptrdiff_t>(leading_sys));
        const auto sys_ids = tok.encode_chat(sys_msgs, sys_opts);
        if (sys_ids.size() < prompt_ids.size() &&
            std::equal(sys_ids.begin(), sys_ids.end(), prompt_ids.begin())) {
            sys_prefix_hint = static_cast<uint32_t>(sys_ids.size());
        }
    }
    if (msgs.size() > leading_sys + 2u) {
        tokenizer::ChatOptions sub_opts = chat_opts;
        sub_opts.add_generation_prompt = false;
        for (size_t k = leading_sys + 1u; k < msgs.size(); ++k) {
            if (msgs[k - 1u].role != "assistant") continue;
            std::vector<tokenizer::ChatMessage> sub_msgs(msgs.begin(), msgs.begin() + static_cast<ptrdiff_t>(k));
            const auto sub_ids = tok.encode_chat(sub_msgs, sub_opts);
            if (sub_ids.size() > sys_prefix_hint + 64u && sub_ids.size() < prompt_ids.size() &&
                std::equal(sub_ids.begin(), sub_ids.end(), prompt_ids.begin())) {
                extra_ckpt_hints.push_back(static_cast<uint32_t>(sub_ids.size()));
            }
        }
    }

    std::string err;
    uint32_t cached_tokens = 0;

    // Batched + Radix Tree prefix-cached prefill!
    const auto t_pf0 = std::chrono::steady_clock::now();
    if (!engine.prefill_cached(prompt_ids, cached_tokens, err, sys_prefix_hint, extra_ckpt_hints)) {
        send_json_response(fd, 500, "Internal Server Error",
                           "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
        return;
    }
    const double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    const uint32_t new_pf_tokens = static_cast<uint32_t>(prompt_ids.size()) - cached_tokens;

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = g_req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string req_id = "chatcmpl-extensa-" + std::to_string(created) + "-" + std::to_string(seq_no);

    // Determine whether generation starts inside <think> (when reasoning_effort != "off")
    const int32_t think_start_id = tok.special_id("<think>");
    const int32_t think_end_id = tok.special_id("</think>");
    bool in_think = (chat_opts.reasoning_effort != "off" && think_start_id >= 0);
    if (grammar_runner && in_think && think_end_id >= 0) {
        // Keep <think>...</think> reasoning unconstrained; lock JSON Schema immediately on first token after </think>!
        grammar_runner->set_activate_after(think_end_id);
    }

    if (stream) {
        const std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: close\r\n\r\n";
        if (!send_str(fd, hdr)) return;

        // Initial role chunk
        const std::string role_chunk =
            "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
            "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}";
        if (!send_sse_chunk(fd, role_chunk)) return;
    }

    std::string full_reasoning;
    // With tools on, everything from the <tool_call> control token on is held back and parsed at the end.
    // Delimit blocks by control token IDs (<tool_call> / </tool_call>) so literal "</tool_call>" inside
    // code/file arguments never prematurely closes a call (matches encoding_qwen4.py).
    const int32_t tool_call_open_id = tools_enabled ? tok.special_id("<tool_call>") : -1;
    const int32_t tool_call_close_id = tools_enabled ? tok.special_id("</tool_call>") : -1;
    bool in_tool = false;
    bool in_tool_block = false;
    bool tool_blocks_valid = true;
    std::string tool_raw_buf;
    std::string cur_tool_body;
    std::vector<std::string> raw_tool_bodies;
    std::string full_content;
    std::string utf8_pending;
    StopSequenceFilter stop_filter(std::move(stop_seqs));
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);
    std::string finish_reason = "length";

    const auto t_dec0 = std::chrono::steady_clock::now();
    const uint64_t spec_rounds_before = engine.stats().spec_rounds;
    const uint64_t spec_acc_before = engine.stats().spec_accepted;
    bool client_alive = true;

    auto send_delta_text = [&](bool reasoning, std::string_view text) -> bool {
        if (text.empty()) return true;
        if (reasoning) full_reasoning.append(text.data(), text.size());
        else full_content.append(text.data(), text.size());
        if (stream) {
            const char* field = reasoning ? "reasoning_content" : "content";
            const std::string chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field) + "\":\"" +
                json_escape(text) + "\"},\"finish_reason\":null}]}";
            if (!send_sse_chunk(fd, chunk)) {
                client_alive = false;
                return false;
            }
        }
        return true;
    };

    auto emit_generated_tok = [&](int32_t next_tok) -> bool {
        generated.push_back(next_tok);
        if (grammar_runner) {
            (void) grammar_runner->accept_token(next_tok);
        }
        if (!in_tool && think_end_id >= 0 && next_tok == think_end_id) {
            in_think = false;
            return true;
        }
        if (!in_tool && think_start_id >= 0 && next_tok == think_start_id) {
            in_think = true;
            return true;
        }
        if (!in_think && tool_call_open_id >= 0 && next_tok == tool_call_open_id) {
            if (!in_tool) {
                std::string held;
                stop_filter.flush(held);
                if (!held.empty() && !send_delta_text(/*reasoning=*/false, held)) return false;
                in_tool = true;
            }
            if (in_tool_block) {
                tool_blocks_valid = false;
            } else {
                in_tool_block = true;
                cur_tool_body.clear();
            }
            tool_raw_buf += tok.decode_token(next_tok);
            return true;
        }
        if (in_tool && tool_call_close_id >= 0 && next_tok == tool_call_close_id) {
            if (!utf8_pending.empty()) {
                tool_raw_buf += utf8_pending;
                if (in_tool_block) cur_tool_body += utf8_pending;
                utf8_pending.clear();
            }
            tool_raw_buf += tok.decode_token(next_tok);
            if (in_tool_block) {
                raw_tool_bodies.push_back(std::move(cur_tool_body));
                cur_tool_body.clear();
                in_tool_block = false;
            } else {
                tool_blocks_valid = false;
            }
            return true;
        }
        utf8_pending += tok.decode_token(next_tok);
        const std::string ready = drain_valid_utf8(utf8_pending);
        if (!ready.empty()) {
            if (in_think) {
                return send_delta_text(/*reasoning=*/true, ready);
            }
            if (in_tool) {
                tool_raw_buf += ready;
                if (in_tool_block) {
                    cur_tool_body += ready;
                } else {
                    for (char c : ready) {
                        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                            tool_blocks_valid = false;
                            break;
                        }
                    }
                }
                return true;
            }
            std::string safe_out;
            const bool matched_stop = stop_filter.push(ready, safe_out);
            if (!safe_out.empty() && !send_delta_text(/*reasoning=*/false, safe_out)) {
                return false;
            }
            if (matched_stop) {
                finish_reason = "stop";
                return false;
            }
        }
        return true;
    };

    if (max_tokens > 0 && !g_stop.load(std::memory_order_relaxed)) {
        int32_t cur_tok = -1;
        if (!engine.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
            finish_reason = "error";
        } else if (cur_tok == Qwen4A3BShape::kEosTokenId || cur_tok == Qwen4A3BShape::kEotTokenId) {
            finish_reason = "stop";
        } else if (emit_generated_tok(cur_tok)) {
            std::vector<int32_t> step_toks;
            while (generated.size() < max_tokens && !g_stop.load(std::memory_order_relaxed) && client_alive) {
                if (engine.has_drafter()) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (!engine.speculative_step(cur_tok, rem, sp, generated, step_toks, err, grammar_runner.get())) {
                        finish_reason = "error";
                        break;
                    }
                    bool hit_eos = false;
                    for (int32_t t : step_toks) {
                        if (t == Qwen4A3BShape::kEosTokenId || t == Qwen4A3BShape::kEotTokenId) {
                            finish_reason = "stop";
                            hit_eos = true;
                            break;
                        }
                        if (!emit_generated_tok(t)) {
                            hit_eos = true;
                            break;
                        }
                        cur_tok = t;
                        if (generated.size() >= max_tokens) break;
                    }
                    if (hit_eos) break;
                } else {
                    if (!engine.forward_token(cur_tok, /*compute_logits=*/true, err)) {
                        finish_reason = "error";
                        break;
                    }
                    if (!engine.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
                        finish_reason = "error";
                        break;
                    }
                    if (cur_tok == Qwen4A3BShape::kEosTokenId || cur_tok == Qwen4A3BShape::kEotTokenId) {
                        finish_reason = "stop";
                        break;
                    }
                    if (!emit_generated_tok(cur_tok)) break;
                }
            }
        }
    }

    // Flush any held-back stop-filter suffix when generation ended without matching a stop sequence.
    if (client_alive) {
        std::string tail;
        stop_filter.flush(tail);
        if (!tail.empty()) {
            send_delta_text(/*reasoning=*/false, tail);
        }
    }

    std::vector<ParsedToolCall> calls;
    if (in_tool) {
        if (!utf8_pending.empty()) {
            tool_raw_buf += utf8_pending;
            if (in_tool_block) cur_tool_body += utf8_pending;
            utf8_pending.clear();
        }
        bool parsed_ok = false;
        if (tool_call_close_id >= 0) {
            if (tool_blocks_valid && !in_tool_block && !raw_tool_bodies.empty()) {
                parsed_ok = true;
                for (const auto& body : raw_tool_bodies) {
                    ParsedToolCall call;
                    if (!parse_tool_call_body(body, call, &tool_schemas)) {
                        parsed_ok = false;
                        calls.clear();
                        break;
                    }
                    calls.push_back(std::move(call));
                }
            }
        } else {
            parsed_ok = parse_tool_calls(tool_raw_buf, calls, &tool_schemas);
        }
        if (parsed_ok) {
            finish_reason = "tool_calls";
        } else if (client_alive) {
            // Malformed or cut-off call: return the raw text instead of dropping it.
            send_delta_text(/*reasoning=*/false, tool_raw_buf);
        }
    }
    auto tool_call_json = [&](size_t i, bool with_index) {
        return std::string("{") + (with_index ? "\"index\":" + std::to_string(i) + "," : std::string()) +
               "\"id\":\"call_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(i) +
               "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(calls[i].name) +
               "\",\"arguments\":\"" + json_escape(calls[i].arguments_json) + "\"}}";
    };
    if (stream && client_alive) {
        for (size_t i = 0; i < calls.size(); ++i) {
            const std::string chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[" + tool_call_json(i, true) +
                "]},\"finish_reason\":null}]}";
            if (!send_sse_chunk(fd, chunk)) {
                client_alive = false;
                break;
            }
        }
    }

    const double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const uint64_t sr = engine.stats().spec_rounds - spec_rounds_before;
    const uint64_t sa = engine.stats().spec_accepted - spec_acc_before;
    std::fprintf(stderr,
                 "[extensa-srv] req=%s prompt=%zu/%uc (%.1f tok/s) gen=%zu (%.2f tok/s%s) finish=%s\n",
                 req_id.c_str(), prompt_ids.size(), cached_tokens,
                 new_pf_tokens / std::max(pf_sec, 1e-6),
                 generated.size(), generated.size() / std::max(dec_sec, 1e-6),
                 sr > 0 ? (", dflash2=" + std::to_string(1.0 + static_cast<double>(sa) / sr).substr(0, 4) + "/r").c_str() : "",
                 finish_reason.c_str());

    const std::string usage_json =
        "{\"prompt_tokens\":" + std::to_string(prompt_ids.size()) +
        ",\"completion_tokens\":" + std::to_string(generated.size()) +
        ",\"total_tokens\":" + std::to_string(prompt_ids.size() + generated.size()) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) + "}}";

    const std::string sys_fp = "seed-" + std::to_string(sp.seed);
    if (stream) {
        if (client_alive) {
            std::string final_chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"system_fingerprint\":\"" + sys_fp +
                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]";
            if (include_stream_usage) {
                final_chunk += ",\"usage\":" + usage_json;
            }
            final_chunk += "}";
            send_sse_chunk(fd, final_chunk);
            send_sse_done(fd);
        }
    } else {
        std::string msg_json = "{\"role\":\"assistant\",\"content\":" +
                               ((calls.empty() || !full_content.empty()) ? "\"" + json_escape(full_content) + "\""
                                                                        : std::string("null"));
        if (!calls.empty()) {
            msg_json += ",\"tool_calls\":[";
            for (size_t i = 0; i < calls.size(); ++i) {
                if (i > 0) msg_json += ",";
                msg_json += tool_call_json(i, false);
            }
            msg_json += "]";
        }
        if (!full_reasoning.empty()) {
            msg_json += ",\"reasoning_content\":\"" + json_escape(full_reasoning) + "\"";
        }
        msg_json += "}";

        const std::string resp =
            "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
            "\",\"system_fingerprint\":\"" + sys_fp +
            "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
            ",\"finish_reason\":\"" + finish_reason +
            "\"}],\"usage\":" + usage_json + "}";
        send_json_response(fd, 200, "OK", resp);
    }
}

std::string format_metrics_json(const ServerHooks& hooks, const ServerConfig& cfg) {
    const models::qwen4_moe::Qwen4Engine* eng = hooks.peek_engine ? hooks.peek_engine() : nullptr;
    const bool awake = (eng != nullptr);
    char buf[2048];
    if (!awake) {
        std::snprintf(buf, sizeof(buf),
                      "{\"status\":\"sleeping\",\"model\":\"%s\",\"max_ctx\":%u,\"requests_total\":%llu}",
                      json_escape(cfg.model_id).c_str(), cfg.max_ctx,
                      static_cast<unsigned long long>(g_req_seq.load(std::memory_order_relaxed)));
        return std::string(buf);
    }
    const auto& st = eng->stats();
    const auto rc = eng->radix_cache_stats();
    const uint64_t exp_tot = st.expert_cache_hits + st.expert_cache_misses;
    const double exp_hr = exp_tot > 0 ? (100.0 * static_cast<double>(st.expert_cache_hits) / exp_tot) : 0.0;
    const uint64_t dec_tot = st.decode_expert_hits + st.decode_expert_misses;
    const double dec_hr = dec_tot > 0 ? (100.0 * static_cast<double>(st.decode_expert_hits) / dec_tot) : 0.0;
    const double avg_al = st.spec_rounds > 0 ? (1.0 + static_cast<double>(st.spec_accepted) / st.spec_rounds) : 0.0;
    const double uniq_mib = static_cast<double>(rc.unique_ram_bytes) / (1024.0 * 1024.0);
    const double logi_mib = static_cast<double>(rc.logical_ram_bytes) / (1024.0 * 1024.0);
    const double saved_mib = std::max(0.0, logi_mib - uniq_mib);

    std::snprintf(
        buf, sizeof(buf),
        "{\"status\":\"awake\",\"model\":\"%s\",\"max_ctx\":%u,\"current_pos\":%d,"
        "\"active_expert_slots\":%u,\"requests_total\":%llu,\"tokens_processed\":%llu,"
        "\"expert_cache\":{\"hits\":%llu,\"misses\":%llu,\"hit_rate_pct\":%.2f,"
        "\"decode_hits\":%llu,\"decode_misses\":%llu,\"decode_hit_rate_pct\":%.2f},"
        "\"speculative\":{\"enabled\":%s,\"rounds\":%llu,\"drafted\":%llu,\"accepted\":%llu,"
        "\"avg_tokens_per_round\":%.3f,\"branch_b_wins\":%llu,\"grammar_forced_tokens\":%llu},"
        "\"radix_prefix_cache\":{\"nodes\":%u,\"checkpoints\":%u,\"unique_kv_pages\":%u,"
        "\"logical_kv_pages\":%u,\"unique_ram_mib\":%.2f,\"logical_ram_mib\":%.2f,"
        "\"dedup_saved_mib\":%.2f,\"hits\":%llu,\"misses\":%llu,\"tokens_saved\":%llu,\"evictions\":%llu}}",
        json_escape(cfg.model_id).c_str(), cfg.max_ctx, eng->current_pos(),
        eng->active_expert_slots(),
        static_cast<unsigned long long>(g_req_seq.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(st.tokens_processed),
        static_cast<unsigned long long>(st.expert_cache_hits),
        static_cast<unsigned long long>(st.expert_cache_misses), exp_hr,
        static_cast<unsigned long long>(st.decode_expert_hits),
        static_cast<unsigned long long>(st.decode_expert_misses), dec_hr,
        eng->has_drafter() ? "true" : "false",
        static_cast<unsigned long long>(st.spec_rounds),
        static_cast<unsigned long long>(st.spec_drafted),
        static_cast<unsigned long long>(st.spec_accepted), avg_al,
        static_cast<unsigned long long>(st.spec_branch_b_wins),
        static_cast<unsigned long long>(st.grammar_forced_tokens),
        rc.radix_nodes, rc.checkpoints, rc.unique_kv_pages, rc.logical_kv_pages,
        uniq_mib, logi_mib, saved_mib,
        static_cast<unsigned long long>(rc.hits),
        static_cast<unsigned long long>(rc.misses),
        static_cast<unsigned long long>(rc.cached_tokens_total),
        static_cast<unsigned long long>(rc.evictions));
    return std::string(buf);
}

bool is_fast_path_peek(std::string_view peek) {
    const size_t line_end = peek.find("\r\n");
    const std::string_view req_line = (line_end == std::string_view::npos) ? peek : peek.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) return false;
    const std::string_view method = req_line.substr(0, sp1);
    if (method == "OPTIONS") return true;
    if (method != "GET") return false;
    const std::string_view rest = req_line.substr(sp1 + 1);
    const size_t sp2 = rest.find(' ');
    std::string_view path = (sp2 == std::string_view::npos) ? rest : rest.substr(0, sp2);
    if (const size_t q = path.find('?'); q != std::string_view::npos) path = path.substr(0, q);
    return path == "/health" || path == "/" || path == "/v1/models";
}

bool pipe_write_fd(int pipe_fd, int client_fd) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&client_fd);
    size_t off = 0;
    while (off < sizeof(client_fd)) {
        const ssize_t n = ::write(pipe_fd, p + off, sizeof(client_fd) - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool pipe_read_fd(int pipe_fd, int& out_fd) {
    uint8_t* p = reinterpret_cast<uint8_t*>(&out_fd);
    size_t off = 0;
    while (off < sizeof(out_fd)) {
        const ssize_t n = ::read(pipe_fd, p + off, sizeof(out_fd) - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

}  // namespace

int run_openai_server(const ServerHooks& hooks,
                      const tokenizer::Qwen4Tokenizer& tokenizer,
                      const ServerConfig& cfg,
                      std::string& err) {
    g_stop.store(false);
    ::signal(SIGINT, handle_signal);
    ::signal(SIGTERM, handle_signal);
    ::signal(SIGPIPE, SIG_IGN);

    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        err = "socket() failed: " + std::string(std::strerror(errno));
        return 1;
    }
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        ::close(sfd);
        err = "invalid bind host: " + cfg.host;
        return 1;
    }
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(sfd);
        err = "bind(" + cfg.host + ":" + std::to_string(cfg.port) + ") failed: " + std::strerror(errno);
        return 1;
    }
    if (::listen(sfd, 32) < 0) {
        ::close(sfd);
        err = "listen() failed: " + std::string(std::strerror(errno));
        return 1;
    }

    int work_pipe[2] = {-1, -1};
    if (::pipe(work_pipe) != 0) {
        ::close(sfd);
        err = "pipe() failed: " + std::string(std::strerror(errno));
        return 1;
    }

    std::atomic<bool> sleeping_flag{hooks.is_awake ? !hooks.is_awake() : false};

    // Dedicated accept/fast-path thread so /health, /v1/models, and OPTIONS never block behind long prefills.
    std::thread accept_thread([&]() {
        const timeval peek_tv{2, 0};
        const timeval work_tv{30, 0};
        while (!g_stop.load(std::memory_order_acquire)) {
            pollfd pfd{sfd, POLLIN, 0};
            const int prc = ::poll(&pfd, 1, 500);
            if (prc == 0) continue;
            if (prc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            sockaddr_in cli{};
            socklen_t clilen = sizeof(cli);
            const int cfd = ::accept(sfd, reinterpret_cast<sockaddr*>(&cli), &clilen);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                if (g_stop.load(std::memory_order_acquire)) break;
                continue;
            }
            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
            ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &peek_tv, sizeof(peek_tv));
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &peek_tv, sizeof(peek_tv));

            char peek_buf[256];
            const ssize_t pn = ::recv(cfd, peek_buf, sizeof(peek_buf), MSG_PEEK);
            if (pn <= 0) {
                ::close(cfd);
                continue;
            }
            if (is_fast_path_peek(std::string_view(peek_buf, static_cast<size_t>(pn)))) {
                HttpRequest req;
                if (read_http_request(cfd, req)) {
                    if (req.method == "OPTIONS") {
                        send_json_response(cfd, 200, "OK", "{}");
                    } else if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
                        const bool sleeping = sleeping_flag.load(std::memory_order_acquire);
                        send_json_response(cfd, 200, "OK",
                                           std::string("{\"status\":\"ok\",\"sleeping\":") + (sleeping ? "true" : "false") +
                                               ",\"model\":\"" + json_escape(cfg.model_id) +
                                               "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}");
                    } else if (!is_authorized(req, cfg)) {
                        send_json_response(cfd, 401, "Unauthorized",
                                           R"({"error":{"message":"invalid or missing Bearer token","type":"authentication_error"}})");
                    } else if (req.method == "GET" && req.path == "/v1/models") {
                        send_json_response(cfd, 200, "OK",
                                           "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.model_id) +
                                               "\",\"object\":\"model\",\"owned_by\":\"extensa\",\"max_model_len\":" +
                                               std::to_string(cfg.max_ctx) + "}]}");
                    } else {
                        send_json_response(cfd, 404, "Not Found", R"({"error":{"message":"not found"}})");
                    }
                }
                ::close(cfd);
                continue;
            }

            ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &work_tv, sizeof(work_tv));
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &work_tv, sizeof(work_tv));
            if (!pipe_write_fd(work_pipe[1], cfd)) {
                ::close(cfd);
                break;
            }
        }
        ::close(work_pipe[1]);
    });

    std::fprintf(stderr, "[extensa-srv] listening on http://%s:%u (model=%s, max_ctx=%u, idle_sleep=%us, auth=%s)\n",
                 cfg.host.c_str(), cfg.port, cfg.model_id.c_str(), cfg.max_ctx, cfg.idle_sleep_sec,
                 cfg.api_key.empty() ? "off" : "bearer");

    using Clock = std::chrono::steady_clock;
    auto last_activity = Clock::now();

    while (!g_stop.load(std::memory_order_acquire)) {
        pollfd wpfd{work_pipe[0], POLLIN, 0};
        const int prc = ::poll(&wpfd, 1, 1000);
        if (prc == 0) {
            if (cfg.idle_sleep_sec > 0 && hooks.is_awake && hooks.sleep_now && hooks.is_awake()) {
                const auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - last_activity).count();
                if (idle_s >= static_cast<int64_t>(cfg.idle_sleep_sec)) {
                    hooks.sleep_now();
                    sleeping_flag.store(true, std::memory_order_release);
                }
            }
            continue;
        }
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int cfd = -1;
        if (!pipe_read_fd(work_pipe[0], cfd)) break;

        HttpRequest req;
        if (read_http_request(cfd, req)) {
            if (req.method == "OPTIONS") {
                send_json_response(cfd, 200, "OK", "{}");
            } else if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
                const bool sleeping = hooks.is_awake ? !hooks.is_awake() : false;
                send_json_response(cfd, 200, "OK",
                                   std::string("{\"status\":\"ok\",\"sleeping\":") + (sleeping ? "true" : "false") +
                                       ",\"model\":\"" + json_escape(cfg.model_id) +
                                       "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}");
            } else if (!is_authorized(req, cfg)) {
                send_json_response(cfd, 401, "Unauthorized",
                                   R"({"error":{"message":"invalid or missing Bearer token","type":"authentication_error"}})");
            } else if (req.method == "GET" && req.path == "/v1/models") {
                send_json_response(cfd, 200, "OK",
                                   "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.model_id) +
                                       "\",\"object\":\"model\",\"owned_by\":\"extensa\",\"max_model_len\":" +
                                       std::to_string(cfg.max_ctx) + "}]}");
            } else if (req.method == "GET" && req.path == "/metrics") {
                send_json_response(cfd, 200, "OK", format_metrics_json(hooks, cfg));
            } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
                last_activity = Clock::now();
                std::string wake_err;
                models::qwen4_moe::Qwen4Engine* eng = hooks.ensure_awake ? hooks.ensure_awake(wake_err) : nullptr;
                sleeping_flag.store(hooks.is_awake ? !hooks.is_awake() : false, std::memory_order_release);
                if (!eng) {
                    send_json_response(cfd, 503, "Service Unavailable",
                                       "{\"error\":{\"message\":\"" + json_escape(wake_err) + "\",\"type\":\"server_error\"}}");
                } else {
                    handle_chat_completions(cfd, req.body, *eng, tokenizer, cfg);
                    last_activity = Clock::now();
                }
            } else {
                send_json_response(cfd, 404, "Not Found", R"({"error":{"message":"not found"}})");
            }
        }
        ::close(cfd);
    }

    g_stop.store(true, std::memory_order_release);
    ::close(sfd);
    if (accept_thread.joinable()) accept_thread.join();
    ::close(work_pipe[0]);
    std::fprintf(stderr, "[extensa-srv] stopped cleanly.\n");
    return 0;
}

}  // namespace extensa::server
