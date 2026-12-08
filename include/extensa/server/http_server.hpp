#pragma once

#include "extensa/core/json.hpp"
#include "extensa/server/engine_iface.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/vision.hpp"
#endif

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace extensa::server {

inline constexpr size_t kMaxHttpHeaderBytes = 64u * 1024u;
inline constexpr size_t kMaxHttpBodyBytes = 32u << 20;  // 32 MiB

#ifdef _WIN32
using socket_t = uintptr_t;
inline constexpr socket_t kInvalidSocket = ~static_cast<socket_t>(0);
#else
using socket_t = int;
inline constexpr socket_t kInvalidSocket = -1;
#endif

struct ServerConfig {
    std::string host{"127.0.0.1"};
    uint16_t port{8087};
    std::string model_id{"qwen4-35b-a3b"};
    std::string default_effort{"low"};
    uint32_t default_max_tokens{4096};
    uint32_t max_ctx{16384};
    uint32_t idle_sleep_sec{0};       // 0 = stay loaded forever
    float default_temperature{0.7f};
    float default_top_p{0.95f};
    int32_t default_top_k{40};
    std::string api_key;              // empty = no Bearer/x-api-key auth required
};

struct ServerHooks {
    // Returns active engine (reloading from disk if asleep), or nullptr with err on failure.
    std::function<ServeEngine*(std::string& err)> ensure_awake;
    // Releases GPU + RAM weights while keeping the HTTP socket open.
    std::function<void()> sleep_now;
    // Returns true if weights & engine are currently loaded in VRAM.
    std::function<bool()> is_awake;
    // Returns active engine pointer if currently awake, or nullptr if sleeping (never wakes).
    std::function<ServeEngine*()> peek_engine;
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::string http_version;
    std::string authorization;
    std::string x_api_key;
    std::string anthropic_version;
    std::string anthropic_beta;
    std::string content_type;
    size_t content_length{0};
    bool has_content_length{false};
    bool chunked{false};
    bool expect_continue{false};
    std::string body;
};

enum class HttpReadStatus : uint8_t {
    Ok = 0,
    Incomplete,
    BadRequest,
    PayloadTooLarge,
    IoError,
};

// Parses HTTP/1.1 request line + headers (raw text before the terminating "\r\n\r\n").
bool parse_http_headers(std::string_view raw_headers, HttpRequest& req, std::string* err = nullptr);

// Decodes an RFC 9112 Transfer-Encoding: chunked payload up to `max_bytes`.
// Returns Ok when complete, Incomplete when more bytes are required, BadRequest on syntax error,
// or PayloadTooLarge if the decoded payload exceeds `max_bytes`.
HttpReadStatus decode_chunked_body(std::string_view raw,
                                   std::string& out_body,
                                   size_t max_bytes = kMaxHttpBodyBytes,
                                   size_t* bytes_consumed = nullptr,
                                   std::string* err = nullptr);

// Reads an HTTP/1.1 request from a socket, handling Content-Length, Transfer-Encoding: chunked,
// Expect: 100-continue, and 32 MiB max body size (PayloadTooLarge).
HttpReadStatus read_http_request(socket_t fd,
                                 HttpRequest& req,
                                 int idle_timeout_ms = 30000,
                                 size_t max_body_bytes = kMaxHttpBodyBytes,
                                 std::string* err = nullptr);

// Constant-time auth check accepting `Authorization: Bearer <key>` or `x-api-key: <key>`.
bool is_http_authorized(const HttpRequest& req, const ServerConfig& cfg);

// Non-blocking peer disconnect check using poll/WSAPoll + non-blocking MSG_PEEK.
bool is_client_disconnected(socket_t fd);

// Parse an OpenAI message `content` array (supporting `{"type":"text",...}` and `{"type":"image_url",...}`
// with `data:image/...;base64,...` URIs) into ordered ChatMessage parts and raw encoded image payloads.
bool parse_openai_content_array_raw(const json::Value& content_arr,
                                    tokenizer::ChatMessage& out_msg,
                                    std::vector<RawImagePayload>& out_images,
                                    std::string& err);

#ifdef EXTENSA_MODEL_QWEN4_MOE
// Parse an OpenAI message `content` array into ordered ChatMessage parts and decoded RGB images.
bool parse_openai_content_array(const json::Value& content_arr,
                                tokenizer::ChatMessage& out_msg,
                                std::vector<models::qwen4_moe::RgbImage>& out_images,
                                std::string& err);
#endif

// Blocking OpenAI + Anthropic-compatible HTTP/1.1 + SSE server
// (/health, /metrics, /v1/models, /v1/chat/completions, /v1/messages).
// Returns 0 on clean shutdown (SIGINT/SIGTERM), non-zero on startup error.
int run_openai_server(const ServerHooks& hooks,
                      const tokenizer::TiktokenTokenizer& tokenizer,
                      const ServerConfig& cfg,
                      std::string& err);

}  // namespace extensa::server
