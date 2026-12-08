#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"

#include "extensa/core/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
static_assert(sizeof(extensa::server::socket_t) == sizeof(SOCKET), "socket_t must match Winsock2 SOCKET");
#endif

namespace extensa::server {
namespace {

std::atomic<bool> g_stop{false};
std::atomic<uint64_t> g_req_seq{0};

void on_stop_signal() {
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

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        if (ch >= 'A' && ch <= 'Z') out.push_back(static_cast<char>(ch - 'A' + 'a'));
        else out.push_back(ch);
    }
    return out;
}

bool iequals_ascii(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

bool constant_time_eq(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    volatile uint8_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(a[i] ^ b[i]));
    }
    return diff == 0;
}

bool send_all(socket_t fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        const compat::ssize_t n = compat::socket_send(fd, p, len);
        if (n < 0) {
            if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
            return false;
        }
        if (n == 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool send_str(socket_t fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

void send_json_response(socket_t fd, int status, const char* status_text, const std::string& body) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text +
                      "\r\nContent-Type: application/json\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                      "Connection: close\r\n"
                      "Content-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n";
    send_str(fd, hdr);
    send_str(fd, body);
}

void send_error_response(socket_t fd,
                         bool anthropic_format,
                         int status,
                         const char* status_text,
                         std::string_view err_type,
                         std::string_view msg) {
    if (anthropic_format) {
        send_json_response(fd, status, status_text, format_anthropic_error(err_type, msg));
    } else {
        const std::string body =
            "{\"error\":{\"message\":\"" + json_escape(msg) +
            "\",\"type\":\"" + json_escape(err_type) + "\"}}";
        send_json_response(fd, status, status_text, body);
    }
}

bool send_chunked_frame(socket_t fd, std::string_view payload) {
    if (payload.empty()) return true;
    char hex_len[32];
    std::snprintf(hex_len, sizeof(hex_len), "%zx\r\n", payload.size());
    if (!send_str(fd, hex_len)) return false;
    if (!send_str(fd, payload)) return false;
    return send_str(fd, "\r\n");
}

bool send_chunked_eof(socket_t fd) {
    return send_str(fd, "0\r\n\r\n");
}

bool send_sse_chunk(socket_t fd, const std::string& json_payload) {
    std::string line = "data: " + json_payload + "\n\n";
    return send_chunked_frame(fd, line);
}

bool send_sse_done(socket_t fd) {
    if (!send_chunked_frame(fd, "data: [DONE]\n\n")) return false;
    return send_chunked_eof(fd);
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

std::string trim_ws(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

bool parse_decimal_size(std::string_view sv, size_t& out) {
    const std::string trimmed = trim_ws(sv);
    if (trimmed.empty()) return false;
    size_t val = 0;
    for (char c : trimmed) {
        if (c < '0' || c > '9') return false;
        const size_t d = static_cast<size_t>(c - '0');
        if (val > (std::numeric_limits<size_t>::max() - d) / 10u) return false;
        val = val * 10u + d;
    }
    out = val;
    return true;
}

bool parse_hex_size(std::string_view sv, size_t& out) {
    const std::string trimmed = trim_ws(sv);
    if (trimmed.empty()) return false;
    size_t val = 0;
    for (char c : trimmed) {
        size_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<size_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<size_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') d = static_cast<size_t>(10 + (c - 'A'));
        else return false;
        if (val > (std::numeric_limits<size_t>::max() - d) / 16u) return false;
        val = (val << 4u) | d;
    }
    out = val;
    return true;
}

struct ChunkedDecoder {
    enum class State : uint8_t { SizeLine, Data, DataCrlf, Trailers, Done };
    State state{State::SizeLine};
    size_t current_chunk_rem{0};
    size_t trailer_bytes{0};
    size_t max_bytes{kMaxHttpBodyBytes};

    HttpReadStatus feed(std::string_view in, size_t& consumed, std::string& out_body, std::string* err) {
        consumed = 0;
        while (state != State::Done) {
            if (state == State::SizeLine) {
                const std::string_view rem = in.substr(consumed);
                const size_t crlf = rem.find("\r\n");
                if (crlf == std::string_view::npos) {
                    if (rem.size() > 4096u) {
                        if (err) *err = "chunk size line too long";
                        return HttpReadStatus::BadRequest;
                    }
                    return HttpReadStatus::Incomplete;
                }
                const std::string_view line = rem.substr(0, crlf);
                const size_t semi = line.find(';');
                const std::string_view size_part = (semi == std::string_view::npos) ? line : line.substr(0, semi);
                size_t chunk_size = 0;
                if (!parse_hex_size(size_part, chunk_size)) {
                    if (err) *err = "invalid chunk size";
                    return HttpReadStatus::BadRequest;
                }
                consumed += crlf + 2u;
                if (chunk_size == 0) {
                    trailer_bytes = 0;
                    state = State::Trailers;
                } else {
                    if (chunk_size > max_bytes || out_body.size() > max_bytes - chunk_size) {
                        if (err) *err = "request body exceeds maximum allowed size";
                        return HttpReadStatus::PayloadTooLarge;
                    }
                    current_chunk_rem = chunk_size;
                    state = State::Data;
                }
            } else if (state == State::Data) {
                const size_t avail = in.size() - consumed;
                if (avail == 0) return HttpReadStatus::Incomplete;
                const size_t take = std::min(avail, current_chunk_rem);
                out_body.append(in.data() + consumed, take);
                consumed += take;
                current_chunk_rem -= take;
                if (current_chunk_rem == 0) {
                    state = State::DataCrlf;
                }
            } else if (state == State::DataCrlf) {
                const size_t avail = in.size() - consumed;
                if (avail < 2u) {
                    if (avail == 1u && in[consumed] != '\r') {
                        if (err) *err = "missing CRLF after chunk payload";
                        return HttpReadStatus::BadRequest;
                    }
                    return HttpReadStatus::Incomplete;
                }
                if (in[consumed] != '\r' || in[consumed + 1u] != '\n') {
                    if (err) *err = "missing CRLF after chunk payload";
                    return HttpReadStatus::BadRequest;
                }
                consumed += 2u;
                state = State::SizeLine;
            } else if (state == State::Trailers) {
                const std::string_view rem = in.substr(consumed);
                const size_t crlf = rem.find("\r\n");
                if (crlf == std::string_view::npos) {
                    if (trailer_bytes + rem.size() > kMaxHttpHeaderBytes) {
                        if (err) *err = "chunked trailers too large";
                        return HttpReadStatus::PayloadTooLarge;
                    }
                    return HttpReadStatus::Incomplete;
                }
                consumed += crlf + 2u;
                if (crlf == 0) {
                    state = State::Done;
                } else {
                    trailer_bytes += crlf + 2u;
                    if (trailer_bytes > kMaxHttpHeaderBytes) {
                        if (err) *err = "chunked trailers too large";
                        return HttpReadStatus::PayloadTooLarge;
                    }
                }
            }
        }
        return HttpReadStatus::Ok;
    }
};

compat::ssize_t recv_with_timeout(socket_t fd, char* buf, size_t cap, int idle_timeout_ms) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    while (!g_stop.load(std::memory_order_acquire)) {
        int wait_ms = 250;
        if (idle_timeout_ms > 0) {
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
            if (elapsed_ms >= idle_timeout_ms) {
                errno = ETIMEDOUT;
                return -1;
            }
            const int rem = static_cast<int>(idle_timeout_ms - elapsed_ms);
            wait_ms = std::min(wait_ms, std::max(1, rem));
        }
        const int prc = compat::socket_poll_read(fd, wait_ms);
        if (prc == 0) continue;
        if (prc < 0) {
            if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
            return -1;
        }
        const compat::ssize_t n = compat::socket_recv(fd, buf, cap, 0);
        if (n < 0) {
            const int serr = compat::socket_last_error();
            if (compat::socket_err_is_eintr(serr)) continue;
            if (compat::socket_err_is_wouldblock(serr)) continue;
            return -1;
        }
        return n;
    }
    errno = EINTR;
    return -1;
}

std::string normalize_reasoning_effort(const std::string& raw, const std::string& fallback) {
    const std::string s = to_lower_ascii(raw);
    if (s == "off" || s == "none" || s == "disabled") return "off";
    if (s == "minimal" || s == "low") return "low";
    if (s == "medium" || s == "high") return "high";
    if (s == "xhigh" || s == "max") return "xhigh";
    return fallback;
}

void compute_prefix_hints(const std::vector<tokenizer::ChatMessage>& msgs,
                          const tokenizer::ChatOptions& chat_opts,
                          bool tools_enabled,
                          const std::vector<int32_t>& prompt_ids,
                          const tokenizer::Qwen4Tokenizer& tok,
                          uint32_t& sys_prefix_hint,
                          std::vector<uint32_t>& extra_ckpt_hints) {
    sys_prefix_hint = 0;
    extra_ckpt_hints.clear();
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
}

}  // namespace

bool parse_http_headers(std::string_view raw_headers, HttpRequest& req, std::string* err) {
    req = HttpRequest{};
    if (raw_headers.empty()) {
        if (err) *err = "empty HTTP request";
        return false;
    }

    const size_t line_end = raw_headers.find("\r\n");
    const std::string_view req_line =
        (line_end == std::string_view::npos) ? raw_headers : raw_headers.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0) {
        if (err) *err = "malformed HTTP request line";
        return false;
    }
    const size_t sp2 = req_line.find(' ', sp1 + 1u);
    if (sp2 == std::string_view::npos || sp2 <= sp1 + 1u) {
        if (err) *err = "malformed HTTP request line";
        return false;
    }
    const std::string_view version = req_line.substr(sp2 + 1u);
    if (version.size() < 5u || version.substr(0, 5u) != "HTTP/" || version.find(' ') != std::string_view::npos) {
        if (err) *err = "invalid HTTP version";
        return false;
    }

    req.method = std::string(req_line.substr(0, sp1));
    req.path = std::string(req_line.substr(sp1 + 1u, sp2 - sp1 - 1u));
    if (const size_t q = req.path.find('?'); q != std::string::npos) {
        req.path.resize(q);
    }
    req.http_version = std::string(version);

    size_t pos = (line_end == std::string_view::npos) ? raw_headers.size() : line_end + 2u;
    while (pos < raw_headers.size()) {
        size_t next = raw_headers.find("\r\n", pos);
        if (next == std::string_view::npos) next = raw_headers.size();
        const std::string_view line = raw_headers.substr(pos, next - pos);
        pos = (next == raw_headers.size()) ? raw_headers.size() : next + 2u;
        if (line.empty()) break;

        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            if (err) *err = "malformed HTTP header line";
            return false;
        }
        const std::string key = to_lower_ascii(line.substr(0, colon));
        const std::string val = trim_ws(line.substr(colon + 1u));

        if (key == "content-length") {
            size_t cl = 0;
            if (!parse_decimal_size(val, cl)) {
                if (err) *err = "invalid Content-Length header";
                return false;
            }
            if (req.has_content_length && req.content_length != cl) {
                if (err) *err = "conflicting Content-Length headers";
                return false;
            }
            req.has_content_length = true;
            req.content_length = cl;
        } else if (key == "transfer-encoding") {
            size_t start = 0;
            while (start <= val.size()) {
                size_t comma = val.find(',', start);
                if (comma == std::string::npos) comma = val.size();
                const std::string tok = to_lower_ascii(trim_ws(std::string_view(val).substr(start, comma - start)));
                if (tok == "chunked") req.chunked = true;
                if (comma == val.size()) break;
                start = comma + 1u;
            }
        } else if (key == "expect") {
            if (iequals_ascii(val, "100-continue")) {
                req.expect_continue = true;
            }
        } else if (key == "authorization") {
            req.authorization = val;
        } else if (key == "x-api-key") {
            req.x_api_key = val;
        } else if (key == "anthropic-version") {
            req.anthropic_version = val;
        } else if (key == "anthropic-beta") {
            req.anthropic_beta = val;
        } else if (key == "content-type") {
            req.content_type = val;
        }
    }

    return true;
}

HttpReadStatus decode_chunked_body(std::string_view raw,
                                   std::string& out_body,
                                   size_t max_bytes,
                                   size_t* bytes_consumed,
                                   std::string* err) {
    out_body.clear();
    ChunkedDecoder dec;
    dec.max_bytes = max_bytes;
    size_t consumed = 0;
    const HttpReadStatus st = dec.feed(raw, consumed, out_body, err);
    if (bytes_consumed) *bytes_consumed = consumed;
    return st;
}

HttpReadStatus read_http_request(socket_t fd,
                                 HttpRequest& req,
                                 int idle_timeout_ms,
                                 size_t max_body_bytes,
                                 std::string* err) {
    req = HttpRequest{};
    std::string raw;
    raw.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        const compat::ssize_t n = recv_with_timeout(fd, tmp, sizeof(tmp), idle_timeout_ms);
        if (n <= 0) {
            if (err) *err = "connection closed or timed out reading headers";
            return HttpReadStatus::IoError;
        }
        raw.append(tmp, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHttpHeaderBytes) {
            if (err) *err = "HTTP headers too large";
            return HttpReadStatus::PayloadTooLarge;
        }
    }

    if (!parse_http_headers(std::string_view(raw.data(), hdr_end), req, err)) {
        return HttpReadStatus::BadRequest;
    }

    if (!req.chunked && req.has_content_length && req.content_length > max_body_bytes) {
        if (err) *err = "request body exceeds maximum allowed size";
        return HttpReadStatus::PayloadTooLarge;
    }

    std::string leftover = raw.substr(hdr_end + 4u);

    if (req.expect_continue) {
        const bool need_more_body =
            req.chunked || (req.has_content_length && leftover.size() < req.content_length);
        if (need_more_body) {
            if (!send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) {
                if (err) *err = "failed sending 100 Continue";
                return HttpReadStatus::IoError;
            }
        }
    }

    if (req.chunked) {
        ChunkedDecoder dec;
        dec.max_bytes = max_body_bytes;
        req.body.clear();
        std::string buf = std::move(leftover);
        while (true) {
            size_t consumed = 0;
            const HttpReadStatus st = dec.feed(buf, consumed, req.body, err);
            if (consumed > 0) buf.erase(0, consumed);
            if (st != HttpReadStatus::Incomplete) return st;
            const compat::ssize_t n = recv_with_timeout(fd, tmp, sizeof(tmp), idle_timeout_ms);
            if (n <= 0) {
                if (err) *err = "connection closed or timed out reading chunked body";
                return HttpReadStatus::IoError;
            }
            buf.append(tmp, static_cast<size_t>(n));
        }
    }

    if (req.has_content_length && req.content_length > 0) {
        req.body = std::move(leftover);
        req.body.reserve(req.content_length);
        while (req.body.size() < req.content_length) {
            const size_t need = req.content_length - req.body.size();
            const compat::ssize_t n = recv_with_timeout(fd, tmp, std::min(sizeof(tmp), need), idle_timeout_ms);
            if (n <= 0) {
                if (err) *err = "connection closed or timed out reading request body";
                return HttpReadStatus::IoError;
            }
            req.body.append(tmp, static_cast<size_t>(n));
        }
        if (req.body.size() > req.content_length) {
            req.body.resize(req.content_length);
        }
    } else {
        req.body.clear();
    }
    return HttpReadStatus::Ok;
}

bool is_http_authorized(const HttpRequest& req, const ServerConfig& cfg) {
    if (cfg.api_key.empty()) return true;

    bool bearer_ok = false;
    if (req.authorization.size() > 7u &&
        iequals_ascii(std::string_view(req.authorization).substr(0, 7u), "Bearer ")) {
        const std::string_view token = std::string_view(req.authorization).substr(7u);
        bearer_ok = constant_time_eq(token, cfg.api_key);
    }

    const bool x_api_key_ok = !req.x_api_key.empty() && constant_time_eq(req.x_api_key, cfg.api_key);
    return bearer_ok || x_api_key_ok;
}

bool is_client_disconnected(socket_t fd) {
    return compat::socket_is_disconnected(fd);
}

namespace {

enum class StopReasonKind : uint8_t {
    Eos = 0,
    MaxTokens,
    StopSequence,
    ToolCalls,
    Cancelled,
    Error,
};

struct GenerationParams {
    std::string req_id;
    std::vector<tokenizer::ChatMessage> messages;
    std::vector<RawImagePayload> images;
    tokenizer::ChatOptions chat_opts;
    ToolParamSchemas tool_schemas;
    bool tools_enabled{false};
    uint32_t max_tokens{4096};
    SamplingParams sampling;
    std::vector<std::string> stop_sequences;
    std::unique_ptr<JsonGrammarRunner> grammar_runner;
    std::unique_ptr<ToolChoiceRunner> tool_choice_runner;
};

struct GenerationCallbacks {
    std::function<bool(uint32_t prompt_tokens, uint32_t cached_tokens)> on_prefill_done;
    std::function<bool(bool is_reasoning, std::string_view text)> on_text_delta;
    std::function<bool(const ToolStreamEvent& ev)> on_tool_event;
};

struct GenerationResult {
    uint32_t prompt_tokens{0};
    uint32_t cached_tokens{0};
    uint32_t completion_tokens{0};
    double prefill_sec{0.0};
    double decode_sec{0.0};
    uint64_t spec_rounds{0};
    uint64_t spec_accepted{0};
    std::string full_reasoning;
    std::string full_content;
    std::vector<ParsedToolCall> tool_calls;
    std::string matched_stop_sequence;
    bool has_matched_stop{false};
    StopReasonKind stop_reason{StopReasonKind::MaxTokens};
    bool client_alive{true};
    bool prefill_failed{false};
    bool prefill_cancelled{false};
    bool prompt_invalid{false};
    std::string err;
};

uint64_t next_random_seed() {
    static thread_local std::mt19937_64 seed_rng{std::random_device{}()};
    return seed_rng() ^ (g_req_seq.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull);
}

const char* stop_reason_log_label(StopReasonKind k) {
    switch (k) {
        case StopReasonKind::Eos: return "stop";
        case StopReasonKind::MaxTokens: return "length";
        case StopReasonKind::StopSequence: return "stop_sequence";
        case StopReasonKind::ToolCalls: return "tool_calls";
        case StopReasonKind::Cancelled: return "cancelled";
        case StopReasonKind::Error: return "error";
    }
    return "unknown";
}

// Shared prefill + speculative/token decode + cancellation + stop-filter + incremental tool-call core.
void run_generation(socket_t fd,
                    GenerationParams& params,
                    ServeEngine& engine,
                    const tokenizer::TiktokenTokenizer& tok,
                    const GenerationCallbacks& cb,
                    GenerationResult& res) {
    res = GenerationResult{};

    const auto prompt_ids = tok.encode_chat(params.messages, params.chat_opts);
    if (prompt_ids.empty() || prompt_ids.size() >= engine.max_ctx()) {
        res.prompt_invalid = true;
        res.err = "prompt empty or exceeds context length";
        return;
    }

    uint32_t sys_prefix_hint = 0;
    std::vector<uint32_t> extra_ckpt_hints;
    compute_prefix_hints(params.messages, params.chat_opts, params.tools_enabled, prompt_ids, tok,
                         sys_prefix_hint, extra_ckpt_hints);

    struct SocketCancelCtx {
        socket_t fd;
    };
    SocketCancelCtx cancel_ctx{fd};
    CancelCheck cancel_check{
        [](void* p) -> bool {
            if (g_stop.load(std::memory_order_acquire)) return true;
            return is_client_disconnected(static_cast<SocketCancelCtx*>(p)->fd);
        },
        &cancel_ctx,
    };

    // Batched + Radix Tree prefix-cached prefill with mid-prefill disconnect cancellation.
    const auto t_pf0 = std::chrono::steady_clock::now();
    std::vector<int32_t> expanded_ids;
    bool pf_ok = false;
    if (!params.images.empty()) {
        pf_ok = engine.prefill_multimodal_raw(prompt_ids, params.images, expanded_ids, res.cached_tokens, res.err,
                                              sys_prefix_hint, cancel_check, &res.prefill_cancelled);
        res.prompt_tokens = static_cast<uint32_t>(expanded_ids.empty() ? prompt_ids.size() : expanded_ids.size());
    } else {
        res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        pf_ok = engine.prefill_cached(prompt_ids, res.cached_tokens, res.err,
                                      sys_prefix_hint, extra_ckpt_hints,
                                      cancel_check, &res.prefill_cancelled);
    }
    const uint32_t max_tokens = (res.prompt_tokens < engine.max_ctx())
                                    ? std::min<uint32_t>(params.max_tokens, engine.max_ctx() - res.prompt_tokens)
                                    : 0u;
    res.prefill_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    if (!pf_ok) {
        if (res.prefill_cancelled) {
            res.client_alive = false;
            res.stop_reason = StopReasonKind::Cancelled;
            std::fprintf(stderr, "[extensa-srv] req=%s prompt=%u/%uc cancelled during prefill (%.2fs)\n",
                         params.req_id.c_str(), res.prompt_tokens, res.cached_tokens, res.prefill_sec);
        } else {
            res.prefill_failed = true;
            res.stop_reason = StopReasonKind::Error;
        }
        return;
    }

    if (cancel_check.is_cancelled()) {
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
        std::fprintf(stderr, "[extensa-srv] req=%s prompt=%u/%uc cancelled after prefill\n",
                     params.req_id.c_str(), res.prompt_tokens, res.cached_tokens);
        return;
    }

    if (cb.on_prefill_done && !cb.on_prefill_done(res.prompt_tokens, res.cached_tokens)) {
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
        return;
    }

    const int32_t eos_id = tok.eos_token_id();
    const int32_t eot_id = tok.eot_token_id();
    const bool is_inkling = (tok.chat_format() == tokenizer::ChatFormat::Inkling2);
    const int32_t think_start_id = is_inkling ? tok.special_id("<|content_thinking|>") : tok.special_id("<think>");
    const int32_t think_end_id = is_inkling ? tok.special_id("<|end_message|>") : tok.special_id("</think>");
    const int32_t ink_msg_model_id = is_inkling ? tok.special_id("<|message_model|>") : -1;
    const int32_t ink_content_text_id = is_inkling ? tok.special_id("<|content_text|>") : -1;
    bool in_think = (!is_inkling && params.chat_opts.reasoning_effort != "off" && think_start_id >= 0);

    // Keep <think>...</think> unconstrained; activate grammar / tool_choice on first token after </think>.
    if (params.grammar_runner) {
        params.grammar_runner->set_activate_after((in_think && think_end_id >= 0) ? think_end_id : -1);
    }
    if (params.tool_choice_runner) {
        params.tool_choice_runner->set_activate_after((in_think && think_end_id >= 0) ? think_end_id : -1);
    }

    const int32_t tool_call_open_id = params.tools_enabled ? tok.special_id("<tool_call>") : -1;
    const int32_t tool_call_close_id = params.tools_enabled ? tok.special_id("</tool_call>") : -1;
    StreamingToolCallParser tool_parser(params.tools_enabled ? &params.tool_schemas : nullptr);
    StopSequenceFilter stop_filter(std::move(params.stop_sequences));
    std::vector<ToolStreamEvent> tool_events;
    bool in_tool = false;
    bool stopped_by_disable_parallel = false;
    std::string utf8_pending;
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);
    res.stop_reason = StopReasonKind::MaxTokens;

    const auto t_dec0 = std::chrono::steady_clock::now();
    const uint64_t spec_rounds_before = engine.stats().spec_rounds;
    const uint64_t spec_acc_before = engine.stats().spec_accepted;

    auto dispatch_tool_events = [&]() -> bool {
        for (const auto& ev : tool_events) {
            if (cb.on_tool_event && !cb.on_tool_event(ev)) {
                res.client_alive = false;
                res.stop_reason = StopReasonKind::Cancelled;
                tool_events.clear();
                return false;
            }
        }
        tool_events.clear();
        return true;
    };

    auto emit_delta_text = [&](bool is_reasoning, std::string_view text) -> bool {
        if (text.empty()) return true;
        if (is_reasoning) res.full_reasoning.append(text.data(), text.size());
        else res.full_content.append(text.data(), text.size());
        if (cb.on_text_delta && !cb.on_text_delta(is_reasoning, text)) {
            res.client_alive = false;
            res.stop_reason = StopReasonKind::Cancelled;
            return false;
        }
        return true;
    };

    auto emit_generated_tok = [&](int32_t next_tok) -> bool {
        generated.push_back(next_tok);
        if (params.grammar_runner) {
            (void) params.grammar_runner->accept_token(next_tok);
        }
        if (params.tool_choice_runner) {
            (void) params.tool_choice_runner->accept_token(next_tok);
        }
        if (is_inkling) {
            if (next_tok == ink_msg_model_id) {
                return true;
            }
            if (next_tok == ink_content_text_id) {
                if (in_think && !utf8_pending.empty()) {
                    if (!emit_delta_text(/*is_reasoning=*/true, utf8_pending)) return false;
                    utf8_pending.clear();
                }
                in_think = false;
                return true;
            }
            if (think_start_id >= 0 && next_tok == think_start_id) {
                in_think = true;
                return true;
            }
            if (think_end_id >= 0 && next_tok == think_end_id) {
                if (!utf8_pending.empty()) {
                    if (!emit_delta_text(in_think, utf8_pending)) return false;
                    utf8_pending.clear();
                }
                in_think = false;
                return true;
            }
        }
        if (!in_tool && !is_inkling && think_end_id >= 0 && next_tok == think_end_id) {
            if (!utf8_pending.empty()) {
                if (!emit_delta_text(/*is_reasoning=*/true, utf8_pending)) return false;
                utf8_pending.clear();
            }
            in_think = false;
            return true;
        }
        if (!in_tool && !is_inkling && think_start_id >= 0 && next_tok == think_start_id) {
            in_think = true;
            return true;
        }
        if (!in_think && tool_call_open_id >= 0 && next_tok == tool_call_open_id) {
            if (!in_tool) {
                if (!utf8_pending.empty()) {
                    std::string safe_out;
                    const bool matched_stop = stop_filter.push(utf8_pending, safe_out);
                    utf8_pending.clear();
                    if (!safe_out.empty() && !emit_delta_text(/*is_reasoning=*/false, safe_out)) return false;
                    if (matched_stop) {
                        res.stop_reason = StopReasonKind::StopSequence;
                        res.matched_stop_sequence = stop_filter.matched_stop();
                        res.has_matched_stop = true;
                        return false;
                    }
                }
                std::string held;
                stop_filter.flush(held);
                if (!held.empty() && !emit_delta_text(/*is_reasoning=*/false, held)) return false;
                in_tool = true;
            }
            tool_parser.on_tool_open(tool_events);
            return dispatch_tool_events();
        }
        if (in_tool && tool_call_close_id >= 0 && next_tok == tool_call_close_id) {
            if (!utf8_pending.empty()) {
                tool_parser.on_text(utf8_pending, tool_events);
                utf8_pending.clear();
            }
            tool_parser.on_tool_close(tool_events);
            if (!dispatch_tool_events()) return false;
            if (params.tool_choice_runner && params.tool_choice_runner->should_stop_after_tool()) {
                stopped_by_disable_parallel = true;
                res.stop_reason = StopReasonKind::ToolCalls;
                return false;
            }
            return true;
        }

        utf8_pending += tok.decode_token(next_tok);
        const std::string ready = drain_valid_utf8(utf8_pending);
        if (!ready.empty()) {
            if (in_think) {
                return emit_delta_text(/*is_reasoning=*/true, ready);
            }
            if (in_tool) {
                tool_parser.on_text(ready, tool_events);
                return dispatch_tool_events();
            }
            std::string safe_out;
            const bool matched_stop = stop_filter.push(ready, safe_out);
            if (!safe_out.empty() && !emit_delta_text(/*is_reasoning=*/false, safe_out)) {
                return false;
            }
            if (matched_stop) {
                res.stop_reason = StopReasonKind::StopSequence;
                res.matched_stop_sequence = stop_filter.matched_stop();
                res.has_matched_stop = true;
                return false;
            }
        }
        return true;
    };

    if (max_tokens > 0 && !cancel_check.is_cancelled()) {
        int32_t cur_tok = -1;
        if (!engine.sample_next(params.sampling, generated, cur_tok, res.err,
                                params.grammar_runner.get(), params.tool_choice_runner.get())) {
            res.stop_reason = StopReasonKind::Error;
        } else if (cur_tok == eos_id || cur_tok == eot_id) {
            res.stop_reason = StopReasonKind::Eos;
        } else if (emit_generated_tok(cur_tok)) {
            std::vector<int32_t> step_toks;
            while (generated.size() < max_tokens && res.client_alive) {
                if (cancel_check.is_cancelled()) {
                    res.client_alive = false;
                    res.stop_reason = StopReasonKind::Cancelled;
                    break;
                }
                if (engine.has_drafter()) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (!engine.speculative_step(cur_tok, rem, params.sampling, generated, step_toks, res.err,
                                                 params.grammar_runner.get(), params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    bool stop_now = false;
                    for (int32_t t : step_toks) {
                        if (t == eos_id || t == eot_id) {
                            res.stop_reason = StopReasonKind::Eos;
                            stop_now = true;
                            break;
                        }
                        if (!emit_generated_tok(t)) {
                            stop_now = true;
                            break;
                        }
                        cur_tok = t;
                        if (generated.size() >= max_tokens) break;
                    }
                    if (stop_now) break;
                } else {
                    if (!engine.forward_token(cur_tok, /*compute_logits=*/true, res.err)) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (!engine.sample_next(params.sampling, generated, cur_tok, res.err,
                                            params.grammar_runner.get(), params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (cur_tok == eos_id || cur_tok == eot_id) {
                        res.stop_reason = StopReasonKind::Eos;
                        break;
                    }
                    if (!emit_generated_tok(cur_tok)) break;
                }
            }
        }
    } else if (max_tokens > 0 && cancel_check.is_cancelled()) {
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
    }

    // Flush any held-back stop-filter suffix when generation ended without hitting a stop sequence or tool block.
    if (res.client_alive && !in_tool && !res.has_matched_stop) {
        if (!utf8_pending.empty()) {
            if (in_think) {
                emit_delta_text(/*is_reasoning=*/true, utf8_pending);
            } else {
                std::string safe_out;
                const bool matched_stop = stop_filter.push(utf8_pending, safe_out);
                if (!safe_out.empty()) emit_delta_text(/*is_reasoning=*/false, safe_out);
                if (matched_stop) {
                    res.stop_reason = StopReasonKind::StopSequence;
                    res.matched_stop_sequence = stop_filter.matched_stop();
                    res.has_matched_stop = true;
                }
            }
            utf8_pending.clear();
        }
        if (res.client_alive && !res.has_matched_stop) {
            std::string tail;
            stop_filter.flush(tail);
            if (!tail.empty()) {
                emit_delta_text(/*is_reasoning=*/false, tail);
            }
        }
    }

    if (in_tool) {
        if (!utf8_pending.empty()) {
            tool_parser.on_text(utf8_pending, tool_events);
            utf8_pending.clear();
            if (res.client_alive) dispatch_tool_events();
            else tool_events.clear();
        }
        tool_parser.finish(tool_events);
        if (res.client_alive) dispatch_tool_events();
        else tool_events.clear();

        if (tool_parser.emitted_any_tool()) {
            res.tool_calls = tool_parser.completed_calls();
            if (res.stop_reason == StopReasonKind::Eos || stopped_by_disable_parallel ||
                (res.stop_reason == StopReasonKind::MaxTokens && tool_parser.all_valid())) {
                res.stop_reason = StopReasonKind::ToolCalls;
            }
        } else if (res.client_alive) {
            // Malformed before any tool started: fall back cleanly to plain content.
            emit_delta_text(/*is_reasoning=*/false, tool_parser.raw_text());
        }
    }

    res.completion_tokens = static_cast<uint32_t>(generated.size());
    res.decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    res.spec_rounds = engine.stats().spec_rounds - spec_rounds_before;
    res.spec_accepted = engine.stats().spec_accepted - spec_acc_before;

    const uint32_t new_pf_tokens = res.prompt_tokens - res.cached_tokens;
    std::fprintf(stderr,
                 "[extensa-srv] req=%s prompt=%u/%uc (%.1f tok/s) gen=%u (%.2f tok/s%s) finish=%s\n",
                 params.req_id.c_str(), res.prompt_tokens, res.cached_tokens,
                 new_pf_tokens / std::max(res.prefill_sec, 1e-6),
                 res.completion_tokens, res.completion_tokens / std::max(res.decode_sec, 1e-6),
                 res.spec_rounds > 0
                     ? (", dflash2=" +
                        std::to_string(1.0 + static_cast<double>(res.spec_accepted) / res.spec_rounds).substr(0, 4) +
                        "/r")
                           .c_str()
                     : "",
                 stop_reason_log_label(res.stop_reason));
}

void handle_chat_completions(socket_t fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg) {
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "invalid JSON body");
        return;
    }
    const auto& root = parsed.value;
    const auto* msgs_val = root.get("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "messages array is required");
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

    GenerationParams gen;
    for (const auto& m : msgs_val->as_array()) {
        if (!m.is_object()) continue;
        tokenizer::ChatMessage cm;
        cm.role = m.get("role") ? m.get("role")->as_string_or("user") : "user";
        if (cm.role == "developer") cm.role = "system";
        if (const auto* c = m.get("content")) {
            if (c->is_string()) {
                cm.content = c->as_string();
            } else if (c->is_array()) {
                std::string img_err;
                if (!parse_openai_content_array_raw(*c, cm, gen.images, img_err)) {
                    send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                        "invalid_request_error", img_err);
                    return;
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
                    send_error_response(
                        fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                        "invalid tool_calls entry: function.name and a JSON-object string function.arguments are required");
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
        gen.messages.push_back(std::move(cm));
    }

    if (!gen.images.empty()) {
        if (!engine.supports_vision()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "active model backend does not support image inputs");
            return;
        }
        for (const auto& img : gen.images) {
            std::string img_err;
            if (!engine.validate_image(img, img_err)) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error",
                                    "failed to decode image_url (" + img.media_type + "): " + img_err);
                return;
            }
        }
    }

    const bool stream = root.get("stream") ? root.get("stream")->as_bool(false) : false;
    gen.max_tokens = cfg.default_max_tokens;
    if (const auto* mt = root.get("max_completion_tokens"); mt && mt->is_number()) {
        gen.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, mt->as_i64(gen.max_tokens)));
    } else if (const auto* mt2 = root.get("max_tokens"); mt2 && mt2->is_number()) {
        gen.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, mt2->as_i64(gen.max_tokens)));
    }

    gen.sampling.seed = next_random_seed();
    gen.sampling.temperature = cfg.default_temperature;
    gen.sampling.top_p = cfg.default_top_p;
    gen.sampling.top_k = cfg.default_top_k;
    if (const auto* t = root.get("temperature"); t && t->is_number()) {
        gen.sampling.temperature = static_cast<float>(t->as_f64(gen.sampling.temperature));
    }
    if (const auto* tp = root.get("top_p"); tp && tp->is_number()) {
        gen.sampling.top_p = static_cast<float>(tp->as_f64(gen.sampling.top_p));
    }
    if (const auto* tk = root.get("top_k"); tk && tk->is_number()) {
        gen.sampling.top_k = static_cast<int32_t>(tk->as_i64(gen.sampling.top_k));
    }
    if (const auto* rp = root.get("repetition_penalty"); rp && rp->is_number()) {
        gen.sampling.repetition_penalty = static_cast<float>(rp->as_f64(1.0));
    }
    if (const auto* sd = root.get("seed"); sd && sd->is_number()) {
        gen.sampling.seed = static_cast<uint64_t>(sd->as_i64(0));
    }

    bool include_stream_usage = true;
    if (const auto* so = root.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage")) {
            include_stream_usage = iu->as_bool(true);
        }
    }

    if (const auto* st = root.get("stop")) {
        if (st->is_string() && !st->as_string().empty()) {
            gen.stop_sequences.push_back(st->as_string());
        } else if (st->is_array()) {
            for (const auto& s : st->as_array()) {
                if (s.is_string() && !s.as_string().empty()) gen.stop_sequences.push_back(s.as_string());
            }
        }
    }

    gen.chat_opts.reasoning_effort = normalize_reasoning_effort(cfg.default_effort, "low");
    if (const auto* re = root.get("reasoning_effort"); re && re->is_string()) {
        gen.chat_opts.reasoning_effort = normalize_reasoning_effort(re->as_string(), gen.chat_opts.reasoning_effort);
    }
    if (const auto* ctk = root.get("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->get("enable_thinking"); et && !et->as_bool(true)) {
            gen.chat_opts.reasoning_effort = "off";
        }
    }

    // Parse OpenAI `tools`, `tool_choice` ("none"|"auto"|"required"|{"type":"function","function":{"name":...}}),
    // and `parallel_tool_calls`.
    std::vector<std::string> parsed_tools_py;
    std::vector<std::string> declared_tool_names;
    std::unordered_set<std::string> declared_tool_set;
    ToolParamSchemas parsed_tool_schemas;

    if (const auto* tl = root.get("tools"); tl && !tl->is_null()) {
        if (!tl->is_array()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "tools must be an array");
            return;
        }
        if (!tl->as_array().empty()) {
            std::vector<std::string> raw;
            bool ok = raw_top_level_array(body, "tools", raw) && raw.size() == tl->as_array().size();
            for (size_t i = 0; ok && i < raw.size(); ++i) {
                const auto& t = tl->as_array()[i];
                const auto* ty = t.is_object() ? t.get("type") : nullptr;
                const auto* fn = t.is_object() ? t.get("function") : nullptr;
                const auto* fn_name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
                ok = ty && ty->is_string() && ty->as_string() == "function" &&
                     fn && fn->is_object() && fn_name && fn_name->is_string() && !fn_name->as_string().empty();
                if (ok) {
                    parsed_tools_py.push_back(py_json(raw[i]));
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                }
            }
            if (!ok) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error",
                                    "each tools entry must be {\"type\":\"function\",\"function\":{\"name\":...}}");
                return;
            }
            parsed_tool_schemas = extract_tool_param_schemas(*tl);
        }
    }

    ToolChoiceSpec tc_spec;
    if (const auto* choice = root.get("tool_choice"); choice && !choice->is_null()) {
        if (choice->is_string()) {
            const std::string& cs = choice->as_string();
            if (cs == "auto") {
                tc_spec.mode = ToolChoiceMode::Auto;
            } else if (cs == "none") {
                tc_spec.mode = ToolChoiceMode::None;
            } else if (cs == "required") {
                if (declared_tool_names.empty()) {
                    send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                        "invalid_request_error", "tool_choice \"required\" requires non-empty tools");
                    return;
                }
                tc_spec.mode = ToolChoiceMode::Required;
                tc_spec.allowed_names = declared_tool_names;
            } else {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error",
                                    "invalid tool_choice (expected \"none\", \"auto\", \"required\", or function object)");
                return;
            }
        } else if (choice->is_object()) {
            const auto* ty = choice->get("type");
            const auto* fn = choice->get("function");
            const auto* fn_name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
            if (!ty || !ty->is_string() || ty->as_string() != "function" ||
                !fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                send_error_response(
                    fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                    "tool_choice object must be {\"type\":\"function\",\"function\":{\"name\":\"...\"}}");
                return;
            }
            if (declared_tool_names.empty() || declared_tool_set.find(fn_name->as_string()) == declared_tool_set.end()) {
                send_error_response(
                    fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                    "tool_choice function \"" + fn_name->as_string() + "\" is not present in tools");
                return;
            }
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = fn_name->as_string();
            tc_spec.allowed_names = {tc_spec.forced_name};
        } else {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "tool_choice must be a string or object");
            return;
        }
    }

    if (const auto* ptc = root.get("parallel_tool_calls"); ptc && !ptc->is_null()) {
        if (!ptc->is_bool()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "parallel_tool_calls must be a boolean");
            return;
        }
        tc_spec.disable_parallel = !ptc->as_bool();
    }

    if (tc_spec.mode != ToolChoiceMode::None && !parsed_tools_py.empty()) {
        gen.chat_opts.tools = std::move(parsed_tools_py);
        gen.tool_schemas = std::move(parsed_tool_schemas);
        gen.tools_enabled = true;
    }

    const bool forcing_tool =
        gen.tools_enabled && (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::Named);
    if (gen.tools_enabled && (forcing_tool || tc_spec.disable_parallel)) {
        gen.tool_choice_runner = std::make_unique<ToolChoiceRunner>(
            std::move(tc_spec), &tok, tok.special_id("<tool_call>"), tok.special_id("</tool_call>"));
    }

    // Parse OpenAI `response_format` (`json_object` or `json_schema`) for grammar-guided speculation.
    // Note: when `tool_choice` forces a tool call, tool_choice takes precedence so constraints never conflict.
    if (const auto* rf = root.get("response_format"); rf && rf->is_object()) {
        const std::string rf_type = rf->get("type") ? rf->get("type")->as_string_or("text") : "text";
        if (rf_type == "json_object") {
            if (!forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    JsonSchemaGrammar::make_json_object(), &tok,
                    tok.eos_token_id(), tok.eot_token_id());
            }
        } else if (rf_type == "json_schema") {
            const json::Value* schema_val = nullptr;
            if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
                schema_val = js->get("schema");
                if (!schema_val) schema_val = js;
            } else {
                schema_val = rf->get("schema");
            }
            if (!schema_val || !schema_val->is_object()) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error", "response_format.json_schema.schema object is required");
                return;
            }
            JsonSchemaGrammar gram;
            std::string gerr;
            if (!JsonSchemaGrammar::from_json_schema(*schema_val, gram, gerr)) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error", "invalid json_schema: " + gerr);
                return;
            }
            if (!forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    std::move(gram), &tok,
                    tok.eos_token_id(), tok.eot_token_id());
            }
        } else if (rf_type != "text") {
            send_error_response(
                fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                "unsupported response_format.type (expected text, json_object, or json_schema)");
            return;
        }
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = g_req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    gen.req_id = "chatcmpl-extensa-" + std::to_string(created) + "-" + std::to_string(seq_no);
    const std::string req_id = gen.req_id;
    const uint64_t seed_used = gen.sampling.seed;

    auto make_call_id = [&](size_t idx) {
        return "call_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };

    GenerationCallbacks cb;
    if (stream) {
        cb.on_prefill_done = [&](uint32_t, uint32_t) -> bool {
            const std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(fd, hdr)) return false;

            const std::string role_chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}";
            return send_sse_chunk(fd, role_chunk);
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            const char* field = is_reasoning ? "reasoning_content" : "content";
            const std::string chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field) + "\":\"" +
                json_escape(text) + "\"},\"finish_reason\":null}]}";
            return send_sse_chunk(fd, chunk);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                const std::string chunk =
                    "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                    std::to_string(ev.index) + ",\"id\":\"" + make_call_id(ev.index) +
                    "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(ev.name) +
                    "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}";
                return send_sse_chunk(fd, chunk);
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                const std::string chunk =
                    "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                    std::to_string(ev.index) + ",\"function\":{\"arguments\":\"" +
                    json_escape(ev.json_delta) + "\"}}]},\"finish_reason\":null}]}";
                return send_sse_chunk(fd, chunk);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res);

    if (res.prompt_invalid) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", res.err);
        return;
    }
    if (res.prefill_failed) {
        send_error_response(fd, /*anthropic_format=*/false, 500, "Internal Server Error",
                            "server_error", res.err);
        return;
    }
    if (!res.client_alive) return;

    std::string finish_reason = "length";
    switch (res.stop_reason) {
        case StopReasonKind::Eos:
        case StopReasonKind::StopSequence: finish_reason = "stop"; break;
        case StopReasonKind::ToolCalls: finish_reason = "tool_calls"; break;
        case StopReasonKind::MaxTokens: finish_reason = "length"; break;
        case StopReasonKind::Error: finish_reason = "error"; break;
        case StopReasonKind::Cancelled: return;
    }

    const std::string usage_json =
        "{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(res.completion_tokens) +
        ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.completion_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(res.cached_tokens) + "}}";
    const std::string sys_fp = "seed-" + std::to_string(seed_used);

    if (stream) {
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
    } else {
        std::string msg_json =
            "{\"role\":\"assistant\",\"content\":" +
            ((res.tool_calls.empty() || !res.full_content.empty()) ? "\"" + json_escape(res.full_content) + "\""
                                                                   : std::string("null"));
        if (!res.tool_calls.empty()) {
            msg_json += ",\"tool_calls\":[";
            for (size_t i = 0; i < res.tool_calls.size(); ++i) {
                if (i > 0) msg_json += ",";
                msg_json += "{\"id\":\"" + make_call_id(i) +
                            "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                            json_escape(res.tool_calls[i].name) + "\",\"arguments\":\"" +
                            json_escape(res.tool_calls[i].arguments_json) + "\"}}";
            }
            msg_json += "]";
        }
        if (!res.full_reasoning.empty()) {
            msg_json += ",\"reasoning_content\":\"" + json_escape(res.full_reasoning) + "\"";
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

void handle_anthropic_messages(socket_t fd,
                               const std::string& body,
                               ServeEngine& engine,
                               const tokenizer::TiktokenTokenizer& tok,
                               const ServerConfig& cfg) {
    AnthropicDefaults defaults;
    defaults.model_id = cfg.model_id;
    defaults.reasoning_effort = cfg.default_effort;
    defaults.temperature = cfg.default_temperature;
    defaults.top_p = cfg.default_top_p;
    defaults.top_k = cfg.default_top_k;

    AnthropicRequest areq;
    std::string err_type;
    std::string err_msg;
    if (!parse_anthropic_messages_request(body, defaults, areq, err_type, err_msg)) {
        send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                            err_type.empty() ? "invalid_request_error" : err_type, err_msg);
        return;
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = g_req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::string msg_id = "msg_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no);

    GenerationParams gen;
    gen.req_id = msg_id;
    gen.messages = std::move(areq.messages);
    gen.images.reserve(areq.images.size());
    for (auto& ib : areq.images) {
        gen.images.push_back(RawImagePayload{std::move(ib.media_type), std::move(ib.bytes)});
    }
    if (!gen.images.empty()) {
        if (!engine.supports_vision()) {
            send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                                "invalid_request_error", "active model backend does not support image inputs");
            return;
        }
        for (const auto& img : gen.images) {
            std::string img_err;
            if (!engine.validate_image(img, img_err)) {
                send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                                    "invalid_request_error",
                                    "failed to decode image (" + img.media_type + "): " + img_err);
                return;
            }
        }
    }
    gen.chat_opts = std::move(areq.chat_opts);
    gen.tool_schemas = std::move(areq.tool_schemas);
    gen.tools_enabled = !gen.chat_opts.tools.empty();
    gen.max_tokens = areq.max_tokens;
    gen.sampling.seed = next_random_seed();
    gen.sampling.temperature = areq.temperature;
    gen.sampling.top_p = areq.top_p;
    gen.sampling.top_k = areq.top_k;
    gen.stop_sequences = std::move(areq.stop_sequences);

    ToolChoiceSpec tc_spec;
    tc_spec.disable_parallel = areq.tool_choice.disable_parallel_tool_use;
    switch (areq.tool_choice.type) {
        case AnthropicToolChoiceType::Auto:
            tc_spec.mode = ToolChoiceMode::Auto;
            break;
        case AnthropicToolChoiceType::None:
            tc_spec.mode = ToolChoiceMode::None;
            break;
        case AnthropicToolChoiceType::Any:
            tc_spec.mode = ToolChoiceMode::Required;
            tc_spec.allowed_names = areq.tool_names;
            break;
        case AnthropicToolChoiceType::Tool:
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = areq.tool_choice.name;
            tc_spec.allowed_names = {areq.tool_choice.name};
            break;
    }
    const bool need_tc_runner =
        gen.tools_enabled &&
        (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::Named || tc_spec.disable_parallel);
    if (need_tc_runner) {
        gen.tool_choice_runner = std::make_unique<ToolChoiceRunner>(
            std::move(tc_spec), &tok, tok.special_id("<tool_call>"), tok.special_id("</tool_call>"));
    }

    auto make_tool_use_id = [&](size_t idx) {
        return "toolu_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };

    AnthropicSseFormatter sse;
    GenerationCallbacks cb;
    if (areq.stream) {
        cb.on_prefill_done = [&](uint32_t prompt_tokens, uint32_t cached_tokens) -> bool {
            const std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(fd, hdr)) return false;

            AnthropicUsage init_usage;
            init_usage.input_tokens = prompt_tokens;
            init_usage.output_tokens = 0;
            init_usage.cache_read_input_tokens = cached_tokens;
            init_usage.cache_creation_input_tokens = 0;
            return send_chunked_frame(fd, sse.message_start(msg_id, areq.model, init_usage));
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            const std::string frame = is_reasoning ? sse.thinking_delta(text) : sse.text_delta(text);
            return frame.empty() ? true : send_chunked_frame(fd, frame);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                return send_chunked_frame(fd, sse.tool_use_start(make_tool_use_id(ev.index), ev.name));
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                return send_chunked_frame(fd, sse.tool_use_delta(ev.json_delta));
            }
            if (ev.kind == ToolStreamEvent::Kind::ToolEnd) {
                const std::string frame = sse.close_current_block();
                return frame.empty() ? true : send_chunked_frame(fd, frame);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res);

    if (res.prompt_invalid) {
        send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                            "invalid_request_error", res.err);
        return;
    }
    if (res.prefill_failed) {
        send_error_response(fd, /*anthropic_format=*/true, 500, "Internal Server Error",
                            "api_error", res.err);
        return;
    }
    if (!res.client_alive) return;

    std::string stop_reason = "end_turn";
    switch (res.stop_reason) {
        case StopReasonKind::ToolCalls: stop_reason = "tool_use"; break;
        case StopReasonKind::StopSequence: stop_reason = "stop_sequence"; break;
        case StopReasonKind::MaxTokens: stop_reason = "max_tokens"; break;
        case StopReasonKind::Eos:
        case StopReasonKind::Error:
            stop_reason = "end_turn";
            break;
        case StopReasonKind::Cancelled: return;
    }

    AnthropicUsage final_usage;
    final_usage.input_tokens = res.prompt_tokens;
    final_usage.output_tokens = res.completion_tokens;
    final_usage.cache_read_input_tokens = res.cached_tokens;
    final_usage.cache_creation_input_tokens = 0;

    if (areq.stream) {
        const std::string tail =
            sse.finish(stop_reason, final_usage, res.matched_stop_sequence, res.has_matched_stop);
        if (send_chunked_frame(fd, tail)) {
            send_chunked_eof(fd);
        }
    } else {
        AnthropicResponseData resp;
        resp.id = msg_id;
        resp.model = areq.model;
        resp.thinking = std::move(res.full_reasoning);
        resp.text = std::move(res.full_content);
        resp.tool_uses.reserve(res.tool_calls.size());
        for (size_t i = 0; i < res.tool_calls.size(); ++i) {
            AnthropicToolUseBlock blk;
            blk.id = make_tool_use_id(i);
            blk.name = res.tool_calls[i].name;
            blk.input_json = res.tool_calls[i].arguments_json;
            resp.tool_uses.push_back(std::move(blk));
        }
        resp.stop_reason = std::move(stop_reason);
        resp.stop_sequence = res.matched_stop_sequence;
        resp.has_stop_sequence = res.has_matched_stop;
        resp.usage = final_usage;
        send_json_response(fd, 200, "OK", format_anthropic_response(resp));
    }
}

std::string format_metrics_json(const ServerHooks& hooks, const ServerConfig& cfg) {
    const ServeEngine* eng = hooks.peek_engine ? hooks.peek_engine() : nullptr;
    const bool awake = (eng != nullptr && eng->valid());
    char buf[3072];
    if (!awake) {
        std::snprintf(buf, sizeof(buf),
                      "{\"status\":\"sleeping\",\"model\":\"%s\",\"max_ctx\":%u,\"requests_total\":%llu}",
                      json_escape(cfg.model_id).c_str(), cfg.max_ctx,
                      static_cast<unsigned long long>(g_req_seq.load(std::memory_order_relaxed)));
        return std::string(buf);
    }
    const auto st = eng->stats();
    const auto rc = st.radix;
    const uint64_t exp_tot = st.expert_cache_hits + st.expert_cache_misses;
    const double exp_hr = exp_tot > 0 ? (100.0 * static_cast<double>(st.expert_cache_hits) / exp_tot) : 0.0;
    const uint64_t dec_tot = st.decode_expert_hits + st.decode_expert_misses;
    const double dec_hr = dec_tot > 0 ? (100.0 * static_cast<double>(st.decode_expert_hits) / dec_tot) : 0.0;
    const double avg_al = st.spec_rounds > 0 ? (1.0 + static_cast<double>(st.spec_accepted) / st.spec_rounds) : 0.0;
    const double uniq_mib = static_cast<double>(rc.unique_ram_bytes) / (1024.0 * 1024.0);
    const double logi_mib = static_cast<double>(rc.logical_ram_bytes) / (1024.0 * 1024.0);
    const double saved_mib = std::max(0.0, logi_mib - uniq_mib);
    const double disk_mib = static_cast<double>(rc.disk_bytes) / (1024.0 * 1024.0);
    const double disk_budget_mib = static_cast<double>(rc.disk_budget_bytes) / (1024.0 * 1024.0);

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
        "\"dedup_saved_mib\":%.2f,\"hits\":%llu,\"misses\":%llu,\"tokens_saved\":%llu,\"evictions\":%llu,"
        "\"disk_enabled\":%s,\"disk_checkpoints\":%u,\"disk_mib\":%.2f,\"disk_budget_mib\":%.2f,"
        "\"disk_saves\":%llu,\"disk_hits\":%llu,\"disk_evictions\":%llu,"
        "\"disk_corrupt_deleted\":%llu,\"disk_skipped_low_space\":%llu}}",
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
        static_cast<unsigned long long>(rc.evictions),
        rc.disk_enabled ? "true" : "false",
        rc.disk_checkpoints, disk_mib, disk_budget_mib,
        static_cast<unsigned long long>(rc.disk_saves),
        static_cast<unsigned long long>(rc.disk_hits),
        static_cast<unsigned long long>(rc.disk_evictions),
        static_cast<unsigned long long>(rc.disk_corrupt_deleted),
        static_cast<unsigned long long>(rc.disk_skipped_low_space));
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

class SocketQueue {
public:
    enum class PopStatus { Ok, Timeout, Closed };

    bool push(socket_t fd) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_) return false;
            q_.push_back(fd);
        }
        cv_.notify_one();
        return true;
    }

    PopStatus pop_wait(socket_t& out_fd, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        const bool woke = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                       [&]() { return !q_.empty() || closed_; });
        if (!q_.empty()) {
            out_fd = q_.front();
            q_.pop_front();
            return PopStatus::Ok;
        }
        if (closed_) return PopStatus::Closed;
        return woke ? PopStatus::Closed : PopStatus::Timeout;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    void drain_and_close_sockets() {
        std::lock_guard<std::mutex> lk(mu_);
        while (!q_.empty()) {
            compat::close_socket(q_.front());
            q_.pop_front();
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<socket_t> q_;
    bool closed_{false};
};

bool parse_data_uri_base64_raw(std::string_view uri,
                               std::string& out_mime,
                               std::vector<uint8_t>& out_bytes,
                               std::string& err) {
    if (uri.size() < 5 || uri.substr(0, 5) != "data:") {
        err = "image_url must be a base64 data URI (data:image/...;base64,...)";
        return false;
    }
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
        err = "malformed data URI: missing ',' separator";
        return false;
    }
    const std::string_view meta = uri.substr(5, comma - 5);
    const size_t b64_pos = meta.find(";base64");
    if (b64_pos == std::string_view::npos) {
        err = "data URI must specify ;base64 encoding";
        return false;
    }
    out_mime.assign(meta.substr(0, b64_pos));
    const std::string_view b64 = uri.substr(comma + 1);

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
    out_bytes.clear();
    out_bytes.reserve((b64.size() * 3u) / 4u);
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
            err = "data URI contains non-padding characters after '='";
            return false;
        }
        const int8_t val = kTab[ch];
        if (val < 0) {
            err = "data URI contains invalid base64 character";
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out_bytes.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    if (out_bytes.empty()) {
        err = "data URI decoded to 0 bytes";
        return false;
    }
    return true;
}

}  // namespace

bool parse_openai_content_array_raw(const json::Value& content_arr,
                                    tokenizer::ChatMessage& out_msg,
                                    std::vector<RawImagePayload>& out_images,
                                    std::string& err) {
    if (!content_arr.is_array()) {
        err = "message content must be an array";
        return false;
    }
    std::vector<tokenizer::ContentPart> parts;
    bool has_image = false;
    for (const auto& part : content_arr.as_array()) {
        if (!part.is_object()) continue;
        const auto* tv = part.get("type");
        const std::string ptype = (tv && tv->is_string()) ? tv->as_string() : std::string{};
        if (ptype == "image_url") {
            const auto* iu = part.get("image_url");
            std::string url;
            if (iu && iu->is_object()) {
                const auto* uv = iu->get("url");
                if (!uv || !uv->is_string()) {
                    err = "image_url.url must be a string";
                    return false;
                }
                url = uv->as_string();
            } else if (iu && iu->is_string()) {
                url = iu->as_string();
            } else {
                err = "image_url part requires image_url.url";
                return false;
            }
            RawImagePayload payload;
            if (!parse_data_uri_base64_raw(url, payload.media_type, payload.bytes, err)) {
                return false;
            }
            out_images.push_back(std::move(payload));
            parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
            has_image = true;
        } else if (const auto* txt = part.get("text"); txt && txt->is_string()) {
            out_msg.content += txt->as_string();
            parts.push_back({tokenizer::ContentPart::Kind::Text, txt->as_string()});
        }
    }
    if (has_image) {
        out_msg.parts = std::move(parts);
    }
    return true;
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
bool parse_openai_content_array(const json::Value& content_arr,
                                tokenizer::ChatMessage& out_msg,
                                std::vector<models::qwen4_moe::RgbImage>& out_images,
                                std::string& err) {
    std::vector<RawImagePayload> raw_images;
    if (!parse_openai_content_array_raw(content_arr, out_msg, raw_images, err)) {
        return false;
    }
    out_images.reserve(out_images.size() + raw_images.size());
    for (const auto& payload : raw_images) {
        models::qwen4_moe::RgbImage img;
        if (!models::qwen4_moe::decode_image_bytes(payload.bytes.data(), payload.bytes.size(), img, err)) {
            err = "failed to decode image_url (" + payload.media_type + "): " + err;
            return false;
        }
        out_images.push_back(std::move(img));
    }
    return true;
}
#endif

int run_openai_server(const ServerHooks& hooks,
                      const tokenizer::TiktokenTokenizer& tokenizer,
                      const ServerConfig& cfg,
                      std::string& err) {
    if (!compat::ensure_sockets_initialized()) {
        err = "socket subsystem initialization failed";
        return 1;
    }

    g_stop.store(false);
    compat::install_stop_signal_handlers(on_stop_signal);

    const socket_t sfd = static_cast<socket_t>(::socket(AF_INET, SOCK_STREAM, 0));
    if (sfd == kInvalidSocket) {
        err = "socket() failed: " + compat::socket_error_string(compat::socket_last_error());
        return 1;
    }
    compat::set_reuse_addr(sfd);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        compat::close_socket(sfd);
        err = "invalid bind host: " + cfg.host;
        return 1;
    }
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        const int serr = compat::socket_last_error();
        compat::close_socket(sfd);
        err = "bind(" + cfg.host + ":" + std::to_string(cfg.port) + ") failed: " + compat::socket_error_string(serr);
        return 1;
    }
    if (::listen(sfd, 32) < 0) {
        const int serr = compat::socket_last_error();
        compat::close_socket(sfd);
        err = "listen() failed: " + compat::socket_error_string(serr);
        return 1;
    }

    SocketQueue work_queue;
    std::atomic<bool> sleeping_flag{hooks.is_awake ? !hooks.is_awake() : false};

    // Dedicated accept/fast-path thread so /health, /v1/models, and OPTIONS never block behind long prefills.
    std::thread accept_thread([&]() {
        while (!g_stop.load(std::memory_order_acquire)) {
            const int prc = compat::socket_poll_read(sfd, 500);
            if (prc == 0) continue;
            if (prc < 0) {
                if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
                break;
            }
            sockaddr_in cli{};
            socklen_t clilen = sizeof(cli);
            const socket_t cfd = static_cast<socket_t>(::accept(sfd, reinterpret_cast<sockaddr*>(&cli), &clilen));
            if (cfd == kInvalidSocket) {
                if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
                if (g_stop.load(std::memory_order_acquire)) break;
                continue;
            }
            compat::set_tcp_nodelay(cfd);
            compat::set_socket_timeout_ms(cfd, SO_RCVTIMEO, 2000);
            compat::set_socket_timeout_ms(cfd, SO_SNDTIMEO, 2000);

            char peek_buf[256];
            const compat::ssize_t pn = compat::socket_recv(cfd, peek_buf, sizeof(peek_buf), MSG_PEEK);
            if (pn <= 0) {
                compat::close_socket(cfd);
                continue;
            }
            if (is_fast_path_peek(std::string_view(peek_buf, static_cast<size_t>(pn)))) {
                HttpRequest req;
                std::string rerr;
                const HttpReadStatus rst = read_http_request(cfd, req, /*idle_timeout_ms=*/2000, kMaxHttpBodyBytes, &rerr);
                if (rst == HttpReadStatus::Ok) {
                    if (req.method == "OPTIONS") {
                        send_json_response(cfd, 200, "OK", "{}");
                    } else if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
                        const bool sleeping = sleeping_flag.load(std::memory_order_acquire);
                        send_json_response(cfd, 200, "OK",
                                           std::string("{\"status\":\"ok\",\"sleeping\":") + (sleeping ? "true" : "false") +
                                               ",\"model\":\"" + json_escape(cfg.model_id) +
                                               "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}");
                    } else if (!is_http_authorized(req, cfg)) {
                        send_error_response(cfd, /*anthropic_format=*/false, 401, "Unauthorized",
                                            "authentication_error", "invalid or missing API key");
                    } else if (req.method == "GET" && req.path == "/v1/models") {
                        send_json_response(cfd, 200, "OK",
                                           "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.model_id) +
                                               "\",\"object\":\"model\",\"owned_by\":\"extensa\",\"max_model_len\":" +
                                               std::to_string(cfg.max_ctx) + "}]}");
                    } else {
                        send_error_response(cfd, /*anthropic_format=*/false, 404, "Not Found",
                                            "not_found_error", "not found");
                    }
                } else if (rst == HttpReadStatus::PayloadTooLarge) {
                    send_error_response(cfd, /*anthropic_format=*/false, 413, "Payload Too Large",
                                        "invalid_request_error", "request body exceeds maximum allowed size");
                } else if (rst == HttpReadStatus::BadRequest) {
                    send_error_response(cfd, /*anthropic_format=*/false, 400, "Bad Request",
                                        "invalid_request_error", rerr.empty() ? "malformed HTTP request" : rerr);
                }
                compat::close_socket(cfd);
                continue;
            }

            // Clear socket timeouts while queued so queued requests never expire behind a long generation.
            compat::set_socket_timeout_ms(cfd, SO_RCVTIMEO, 0);
            compat::set_socket_timeout_ms(cfd, SO_SNDTIMEO, 0);
            if (!work_queue.push(cfd)) {
                compat::close_socket(cfd);
                break;
            }
        }
        work_queue.close();
    });

    std::fprintf(stderr, "[extensa-srv] listening on http://%s:%u (model=%s, max_ctx=%u, idle_sleep=%us, auth=%s)\n",
                 cfg.host.c_str(), cfg.port, cfg.model_id.c_str(), cfg.max_ctx, cfg.idle_sleep_sec,
                 cfg.api_key.empty() ? "off" : "bearer+x-api-key");

    using Clock = std::chrono::steady_clock;
    auto last_activity = Clock::now();

    while (!g_stop.load(std::memory_order_acquire)) {
        socket_t cfd = kInvalidSocket;
        const auto pop_st = work_queue.pop_wait(cfd, 1000);
        if (pop_st == SocketQueue::PopStatus::Timeout) {
            if (cfg.idle_sleep_sec > 0 && hooks.is_awake && hooks.sleep_now && hooks.is_awake()) {
                const auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - last_activity).count();
                if (idle_s >= static_cast<int64_t>(cfg.idle_sleep_sec)) {
                    hooks.sleep_now();
                    sleeping_flag.store(true, std::memory_order_release);
                }
            }
            continue;
        }
        if (pop_st == SocketQueue::PopStatus::Closed) break;

        // Drop already-disconnected clients before reading or waking the engine.
        if (is_client_disconnected(cfd)) {
            compat::close_socket(cfd);
            continue;
        }

        compat::set_socket_timeout_ms(cfd, SO_SNDTIMEO, 30000);

        HttpRequest req;
        std::string read_err;
        const HttpReadStatus rst = read_http_request(cfd, req, /*idle_timeout_ms=*/30000, kMaxHttpBodyBytes, &read_err);
        const bool is_anthropic_path = (req.path == "/v1/messages");

        if (rst == HttpReadStatus::PayloadTooLarge) {
            send_error_response(cfd, is_anthropic_path, 413, "Payload Too Large",
                                is_anthropic_path ? "request_too_large" : "invalid_request_error",
                                read_err.empty() ? "request body exceeds maximum allowed size" : read_err);
        } else if (rst == HttpReadStatus::BadRequest) {
            send_error_response(cfd, is_anthropic_path, 400, "Bad Request",
                                "invalid_request_error",
                                read_err.empty() ? "malformed HTTP request" : read_err);
        } else if (rst == HttpReadStatus::Ok) {
            if (req.method == "OPTIONS") {
                send_json_response(cfd, 200, "OK", "{}");
            } else if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
                const bool sleeping = hooks.is_awake ? !hooks.is_awake() : false;
                send_json_response(cfd, 200, "OK",
                                   std::string("{\"status\":\"ok\",\"sleeping\":") + (sleeping ? "true" : "false") +
                                       ",\"model\":\"" + json_escape(cfg.model_id) +
                                       "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}");
            } else if (!is_http_authorized(req, cfg)) {
                send_error_response(cfd, is_anthropic_path, 401, "Unauthorized",
                                    "authentication_error", "invalid or missing API key");
            } else if (req.method == "GET" && req.path == "/v1/models") {
                send_json_response(cfd, 200, "OK",
                                   "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.model_id) +
                                       "\",\"object\":\"model\",\"owned_by\":\"extensa\",\"max_model_len\":" +
                                       std::to_string(cfg.max_ctx) + "}]}");
            } else if (req.method == "GET" && req.path == "/metrics") {
                send_json_response(cfd, 200, "OK", format_metrics_json(hooks, cfg));
            } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/v1/messages")) {
                if (!is_client_disconnected(cfd)) {
                    last_activity = Clock::now();
                    std::string wake_err;
                    ServeEngine* eng = hooks.ensure_awake ? hooks.ensure_awake(wake_err) : nullptr;
                    sleeping_flag.store(hooks.is_awake ? !hooks.is_awake() : false, std::memory_order_release);
                    if (!eng) {
                        send_error_response(cfd, is_anthropic_path, 503, "Service Unavailable",
                                            is_anthropic_path ? "overloaded_error" : "server_error", wake_err);
                    } else if (!is_client_disconnected(cfd)) {
                        if (is_anthropic_path) {
                            handle_anthropic_messages(cfd, req.body, *eng, tokenizer, cfg);
                        } else {
                            handle_chat_completions(cfd, req.body, *eng, tokenizer, cfg);
                        }
                        last_activity = Clock::now();
                    }
                }
            } else {
                send_error_response(cfd, is_anthropic_path, 404, "Not Found",
                                    "not_found_error", "not found");
            }
        }
        compat::close_socket(cfd);
    }

    g_stop.store(true, std::memory_order_release);
    compat::close_socket(sfd);
    work_queue.close();
    if (accept_thread.joinable()) accept_thread.join();
    work_queue.drain_and_close_sockets();
    std::fprintf(stderr, "[extensa-srv] stopped cleanly.\n");
    return 0;
}

}  // namespace extensa::server
