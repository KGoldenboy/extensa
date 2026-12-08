#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::server {

// Streaming stop-sequence filter with minimal suffix holdback.
// Holds back only the longest trailing prefix of any configured stop sequence
// (0 bytes for normal text), preventing partial stop tokens from leaking over SSE
// while preserving any text emitted immediately before an inline stop sequence.
class StopSequenceFilter {
public:
    explicit StopSequenceFilter(std::vector<std::string> stops = {}) {
        for (auto& s : stops) {
            if (!s.empty()) stops_.push_back(std::move(s));
        }
    }

    bool empty() const { return stops_.empty(); }
    bool matched() const { return matched_; }
    const std::string& matched_stop() const { return matched_stop_; }

    // Feeds a valid UTF-8 chunk. Appends safe-to-emit text to `out_emit`.
    // Returns true if a stop sequence was matched (caller should emit `out_emit` and stop).
    bool push(std::string_view chunk, std::string& out_emit) {
        out_emit.clear();
        if (stops_.empty()) {
            out_emit.assign(chunk.data(), chunk.size());
            return false;
        }
        pending_.append(chunk.data(), chunk.size());

        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t i = 0; i < stops_.size(); ++i) {
            const size_t pos = pending_.find(stops_[i]);
            if (pos != std::string::npos && pos < best_pos) {
                best_pos = pos;
                best_idx = i;
            }
        }
        if (best_pos != std::string::npos) {
            out_emit.assign(pending_, 0, best_pos);
            matched_stop_ = stops_[best_idx];
            matched_ = true;
            pending_.clear();
            return true;
        }

        size_t hold = 0;
        for (const auto& s : stops_) {
            const size_t max_k = std::min(pending_.size(), s.size() - 1);
            for (size_t k = max_k; k > hold; --k) {
                if (pending_.compare(pending_.size() - k, k, s, 0, k) == 0) {
                    hold = k;
                    break;
                }
            }
        }

        size_t safe = pending_.size() - hold;
        // Never slice across a multi-byte UTF-8 character boundary.
        while (safe > 0 && (static_cast<unsigned char>(pending_[safe]) & 0xC0u) == 0x80u) {
            --safe;
        }
        if (safe > 0) {
            out_emit.assign(pending_, 0, safe);
            pending_.erase(0, safe);
        }
        return false;
    }

    // Flushes any buffered non-matching suffix when generation finishes without hitting a stop.
    void flush(std::string& out_emit) {
        out_emit.swap(pending_);
        pending_.clear();
    }

private:
    std::vector<std::string> stops_;
    std::string pending_;
    std::string matched_stop_;
    bool matched_{false};
};

}  // namespace extensa::server
