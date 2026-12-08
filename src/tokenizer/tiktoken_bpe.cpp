#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include "extensa/core/json.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>

namespace extensa::tokenizer {
namespace {

constexpr const char* kQwen4PatStr =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

bool base64_decode(std::string_view in, std::string& out) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int8_t d = kDec[c];
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return std::string(s.substr(a, b - a));
}

}  // namespace

Qwen4Tokenizer::~Qwen4Tokenizer() {
    if (pcre2_code_ != nullptr) {
        pcre2_code_free(static_cast<pcre2_code*>(pcre2_code_));
        pcre2_code_ = nullptr;
    }
}

bool Qwen4Tokenizer::load(const std::string& model_dir, std::string& err) {
    if (pcre2_code_ != nullptr) {
        pcre2_code_free(static_cast<pcre2_code*>(pcre2_code_));
        pcre2_code_ = nullptr;
    }
    id_to_bytes_.clear();
    bytes_to_id_.clear();
    special_to_id_.clear();
    specials_sorted_.clear();

    // 1. Load tiktoken.model (base64_bytes rank)
    const std::string tiktoken_path = model_dir + "/tiktoken.model";
    std::ifstream tf(tiktoken_path);
    if (!tf) {
        err = "failed to open " + tiktoken_path;
        return false;
    }
    id_to_bytes_.resize(248320);
    bytes_to_id_.reserve(262144);
    uint32_t max_base_id = 0;
    std::string line;
    while (std::getline(tf, line)) {
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string raw;
        if (!base64_decode(std::string_view(line.data(), sp), raw)) {
            err = "invalid base64 in tiktoken.model";
            return false;
        }
        const int32_t rank = std::stoi(line.substr(sp + 1));
        if (rank < 0) continue;
        if (static_cast<size_t>(rank) >= id_to_bytes_.size()) {
            id_to_bytes_.resize(static_cast<size_t>(rank) + 1);
        }
        id_to_bytes_[rank] = raw;
        bytes_to_id_.emplace(std::move(raw), rank);
        if (static_cast<uint32_t>(rank) > max_base_id) max_base_id = static_cast<uint32_t>(rank);
    }

    // 2. Load special tokens from tokenizer_config.json
    const auto cfg = json::parse_file(model_dir + "/tokenizer_config.json");
    if (!cfg.ok || !cfg.value.is_object()) {
        err = "failed to parse tokenizer_config.json: " + cfg.error;
        return false;
    }
    if (const auto* atd = cfg.value.get("added_tokens_decoder"); atd && atd->is_object()) {
        for (const auto& [id_str, obj] : atd->as_object()) {
            const int32_t id = std::stoi(id_str);
            const auto* cv = obj.get("content");
            if (!cv || !cv->is_string()) continue;
            const std::string& content = cv->as_string();
            if (static_cast<size_t>(id) >= id_to_bytes_.size()) {
                id_to_bytes_.resize(static_cast<size_t>(id) + 1);
            }
            id_to_bytes_[id] = content;
            special_to_id_.emplace(content, id);
            specials_sorted_.emplace_back(content, id);
        }
    }
    // Fill reserved slots up to 248320
    for (uint32_t id = max_base_id + 1; id < id_to_bytes_.size(); ++id) {
        if (id_to_bytes_[id].empty()) {
            const std::string name = "<|reserved_token_" + std::to_string(id) + "|>";
            id_to_bytes_[id] = name;
            special_to_id_.emplace(name, static_cast<int32_t>(id));
            specials_sorted_.emplace_back(name, static_cast<int32_t>(id));
        }
    }
    std::sort(specials_sorted_.begin(), specials_sorted_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // 3. Compile PCRE2-JIT pre-tokenizer regex
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    pcre2_code* re = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(kQwen4PatStr), PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, nullptr);
    if (!re) {
        PCRE2_UCHAR buf[256];
        pcre2_get_error_message(errcode, buf, sizeof(buf));
        err = std::string("PCRE2 compile failed: ") + reinterpret_cast<char*>(buf);
        return false;
    }
    pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
    pcre2_code_ = re;
    return true;
}

int32_t Qwen4Tokenizer::special_id(std::string_view tok) const {
    auto it = special_to_id_.find(std::string(tok));
    return it == special_to_id_.end() ? -1 : it->second;
}

void Qwen4Tokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    // Fast path: whole piece is already a token in vocab
    {
        auto it = bytes_to_id_.find(std::string(piece));
        if (it != bytes_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Standard tiktoken BPE merge loop (lowest rank pair merged first)
    struct Part {
        size_t start;
        int32_t rank;  // rank of merging [this, next], or INT32_MAX if none
    };
    const size_t n = piece.size();
    std::vector<Part> parts;
    parts.reserve(n + 1);
    for (size_t i = 0; i <= n; ++i) {
        parts.push_back({i, std::numeric_limits<int32_t>::max()});
    }

    auto pair_rank = [&](size_t idx) -> int32_t {
        if (idx + 2 >= parts.size()) return std::numeric_limits<int32_t>::max();
        const std::string sub(piece.substr(parts[idx].start, parts[idx + 2].start - parts[idx].start));
        auto it = bytes_to_id_.find(sub);
        return it == bytes_to_id_.end() ? std::numeric_limits<int32_t>::max() : it->second;
    };

    for (size_t i = 0; i + 2 < parts.size(); ++i) {
        parts[i].rank = pair_rank(i);
    }

    while (parts.size() > 2) {
        int32_t min_rank = std::numeric_limits<int32_t>::max();
        size_t min_idx = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            if (parts[i].rank < min_rank) {
                min_rank = parts[i].rank;
                min_idx = i;
            }
        }
        if (min_rank == std::numeric_limits<int32_t>::max()) break;
        // Merge parts[min_idx] and parts[min_idx + 1] by erasing boundary parts[min_idx + 1]
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(min_idx + 1));
        parts[min_idx].rank = pair_rank(min_idx);
        if (min_idx > 0) parts[min_idx - 1].rank = pair_rank(min_idx - 1);
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        const std::string tok(piece.substr(parts[i].start, parts[i + 1].start - parts[i].start));
        auto it = bytes_to_id_.find(tok);
        if (it != bytes_to_id_.end()) {
            out.push_back(it->second);
        } else {
            // Fallback byte-by-byte
            for (unsigned char b : tok) {
                const std::string s(1, static_cast<char>(b));
                auto bit = bytes_to_id_.find(s);
                if (bit != bytes_to_id_.end()) out.push_back(bit->second);
            }
        }
    }
}

void Qwen4Tokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    auto* re = static_cast<pcre2_code*>(pcre2_code_);
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);

    PCRE2_SIZE offset = 0;
    const PCRE2_SIZE len = text.size();
    while (offset < len) {
        const int rc = pcre2_match(
            re, reinterpret_cast<PCRE2_SPTR>(text.data()), len, offset, 0, md, nullptr);
        if (rc <= 0) {
            bpe_encode_piece(text.substr(offset, 1), out);
            ++offset;
            continue;
        }
        const PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
        const PCRE2_SIZE s = ov[0];
        const PCRE2_SIZE e = ov[1];
        if (s > offset) {
            bpe_encode_piece(text.substr(offset, s - offset), out);
        }
        if (e > s) {
            bpe_encode_piece(text.substr(s, e - s), out);
            offset = e;
        } else {
            ++offset;
        }
    }
    pcre2_match_data_free(md);
}

std::vector<int32_t> Qwen4Tokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!allow_special) {
        encode_ordinary(text, out);
        return out;
    }
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string_view::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& [sp_str, sp_id] : specials_sorted_) {
            const size_t f = text.find(sp_str, pos);
            if (f != std::string_view::npos) {
                if (f < best_pos || (f == best_pos && sp_str.size() > best_len)) {
                    best_pos = f;
                    best_len = sp_str.size();
                    best_id = sp_id;
                }
            }
        }
        if (best_pos == std::string_view::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::vector<int32_t> Qwen4Tokenizer::encode_chat(const std::vector<ChatMessage>& messages,
                                                 const ChatOptions& opts) const {
    std::vector<int32_t> ids;
    const int32_t im_start = special_id("<|im_start|>");
    const int32_t im_end = special_id("<|im_end|>");
    const int32_t think_o = special_id("<think>");
    const int32_t think_c = special_id("</think>");
    const int32_t tool_call_o = special_id("<tool_call>");
    const int32_t tool_call_c = special_id("</tool_call>");
    const int32_t vision_start = special_id("<|vision_start|>");
    const int32_t vision_end = special_id("<|vision_end|>");
    const int32_t image_pad = special_id("<|image_pad|>");

    auto push_ord = [&](std::string_view s) { encode_ordinary(s, ids); };
    auto push_ctrl = [&](int32_t id, std::string_view fallback) {
        if (id >= 0) ids.push_back(id);
        else push_ord(fallback);
    };
    auto push_message_content = [&](const ChatMessage& m) {
        if (m.parts.empty()) {
            push_ord(m.content);
            return;
        }
        for (const auto& p : m.parts) {
            if (p.kind == ContentPart::Kind::Image) {
                push_ctrl(vision_start, "<|vision_start|>");
                push_ctrl(image_pad, "<|image_pad|>");
                push_ctrl(vision_end, "<|vision_end|>");
            } else {
                push_ord(p.text);
            }
        }
    };

    // 1. Default system turn with reasoning effort
    ids.push_back(im_start);
    push_ord("system\nReasoning effort is set to " + opts.reasoning_effort + ".");
    // Each piece below matches its own EncodeSegment in encoding_qwen4.py so BPE never merges
    // across a segment boundary.
    if (!opts.tools.empty()) {
        push_ord("\n\n");
        push_ord(
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n");
        for (const auto& t : opts.tools) {
            push_ord(t);
            push_ord("\n");
        }
        push_ord("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        push_ctrl(tool_call_o, "<tool_call>");
        push_ord("\n");
        push_ord(
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n");
        push_ctrl(tool_call_c, "</tool_call>");
    }
    ids.push_back(im_end);
    push_ord("\n");

    // Reorder each consecutive run of `tool` messages to match the preceding assistant's
    // `tool_calls` order by `tool_call_id == tool_calls[].id` (mirrors encoding_qwen4.py).
    // Any run with an unknown or missing id is kept untouched; duplicate ids are stable.
    std::vector<size_t> order;
    order.reserve(messages.size());
    {
        std::unordered_map<std::string, size_t> id_pos;
        size_t i = 0;
        const size_t n = messages.size();
        while (i < n) {
            const std::string& r = messages[i].role;
            if (r == "assistant") {
                id_pos.clear();
                for (size_t pos = 0; pos < messages[i].tool_calls.size(); ++pos) {
                    const auto& tc = messages[i].tool_calls[pos];
                    if (tc.has_id) id_pos.emplace(tc.id, pos + 1);
                }
                order.push_back(i++);
                continue;
            }
            if (r != "tool") {
                order.push_back(i++);
                continue;
            }
            const size_t run_start = i;
            bool unresolved = false;
            std::vector<std::pair<size_t, size_t>> run;
            while (i < n && messages[i].role == "tool") {
                if (!messages[i].has_tool_call_id) {
                    unresolved = true;
                } else {
                    auto it = id_pos.find(messages[i].tool_call_id);
                    if (it == id_pos.end()) {
                        unresolved = true;
                    } else {
                        run.emplace_back(it->second, i);
                    }
                }
                ++i;
            }
            if (unresolved) {
                for (size_t k = run_start; k < i; ++k) order.push_back(k);
            } else {
                std::stable_sort(run.begin(), run.end(),
                                 [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [_, idx] : run) order.push_back(idx);
            }
        }
    }

    int last_user = -1;
    if (!opts.preserve_thinking) {
        for (int i = 0; i < static_cast<int>(order.size()); ++i) {
            if (messages[order[i]].role == "user") last_user = i;
        }
    }

    // 2. Render each message with strict allow_special=false on message data
    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
        const auto& m = messages[order[i]];
        const std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            ids.push_back(im_start);
            push_ord(role);
            push_ord("\n");
            push_message_content(m);
            ids.push_back(im_end);
            push_ord("\n");
        } else if (role == "assistant") {
            const std::string rc = (!opts.preserve_thinking && i < last_user)
                                       ? std::string{}
                                       : trim_ws(m.reasoning_content);
            const std::string body = trim_ws(m.content);
            ids.push_back(im_start);
            push_ord("assistant\n");
            ids.push_back(think_o);
            push_ord(rc);
            ids.push_back(think_c);
            push_ord(body);
            for (const auto& tc : m.tool_calls) {
                push_ctrl(tool_call_o, "<tool_call>");
                push_ord("\n");
                std::string call_body = "<function=" + tc.name + ">\n";
                for (const auto& [k, v] : tc.args) {
                    call_body += "<parameter=" + k + ">\n" + v + "\n</parameter>\n";
                }
                call_body += "</function>\n";
                push_ord(call_body);
                push_ctrl(tool_call_c, "</tool_call>");
            }
            ids.push_back(im_end);
            push_ord("\n");
        } else if (role == "tool") {
            ids.push_back(im_start);
            push_ord("tool\n");
            push_ord(m.content);
            push_ord("\n");
            ids.push_back(im_end);
            push_ord("\n");
        }
    }

    // 3. Generation prompt
    if (opts.add_generation_prompt) {
        ids.push_back(im_start);
        push_ord("assistant\n");
        ids.push_back(think_o);
        if (opts.reasoning_effort == "off") {
            ids.push_back(think_c);
        }
    }
    return ids;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return "";
    return id_to_bytes_[static_cast<size_t>(id)];
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

}  // namespace extensa::tokenizer
