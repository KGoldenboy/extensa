#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace extensa {

// Opt-in file-backed expert store (`--expert-store mmap` / EXTENSA_EXPERT_STORE=mmap) for hosts whose RAM is
// below the expert arena size. The routed experts are packed ONCE into a derived, deletable cache file in exactly
// the in-RAM slot layout, then mapped read-only so the page cache (not swap) backs the arena:
//
//   [0, 4096)            ExpertStoreHeader (magic, layout version, slot geometry, source fingerprint), zero padded
//   [4096, 4096+payload) slot 0 .. slot N-1, byte-identical to the in-RAM PinnedArena contents
//
// The default in-RAM path never touches this file. Linux only for now: on Windows the CLI rejects `mmap`.
enum class ExpertStoreMode : uint8_t {
    Ram = 0,   // default: PinnedArena in host RAM (2 MiB THP pinned when it fits, pageable otherwise)
    Mmap = 1,  // read-only MAP_SHARED view of <model_dir>/.extensa-expert-store.bin
};

struct ExpertStoreOptions {
    ExpertStoreMode mode{ExpertStoreMode::Ram};
    std::string path;  // empty: <model_dir>/.extensa-expert-store.bin, or the XDG cache dir if model_dir is read-only
};

// Parses "ram" / "mmap" (as accepted by --expert-store and EXTENSA_EXPERT_STORE).
bool parse_expert_store_mode(std::string_view s, ExpertStoreMode& out);

// Applies EXTENSA_EXPERT_STORE / EXTENSA_EXPERT_STORE_PATH, then the CLI values (non-empty CLI values win).
bool resolve_expert_store_options(const std::string& cli_mode, const std::string& cli_path,
                                  ExpertStoreOptions& out, std::string& err);

inline constexpr uint64_t kExpertStoreHeaderBytes = 4096;

// One contiguous source range copied into the slot payload (offsets relative to payload byte 0).
struct ExpertStoreCopyOp {
    uint32_t shard{0};
    uint32_t nbytes{0};
    uint64_t src_off{0};
    uint64_t dst_off{0};
};

struct ExpertStoreSpec {
    std::vector<std::string> shard_paths;
    std::vector<ExpertStoreCopyOp> ops;  // must cover every payload byte that is not meant to stay zero
    uint64_t slot_bytes{0};
    uint64_t num_slots{0};
    uint32_t layout_version{0};  // bump when the slot layout changes so old files are rebuilt

    uint64_t payload_bytes() const { return slot_bytes * num_slots; }
};

// Hash of the slot geometry, every copy op and each source shard's name, size and mtime.
bool expert_store_fingerprint(const ExpertStoreSpec& spec, uint64_t& out, std::string& err);

// True when `path` holds a complete store for `spec` with this fingerprint (header, file size, and a byte
// spot-check of a few sampled copy ops against the source shards). False with `why` set otherwise.
bool expert_store_is_valid(const std::string& path, const ExpertStoreSpec& spec, uint64_t fingerprint, std::string& why);

// Builds the store at `path` via `<path>.tmp.<pid>` + rename(), so an interrupted build never leaves a file that
// validates. Bounded-memory: slot groups are assembled in small buffers with pread, written with pwrite, flushed
// with sync_file_range and dropped from the page cache with POSIX_FADV_DONTNEED (RSS stays flat on 16 GB hosts).
// Checks free disk space (statvfs) up front and removes stale tmp files left by dead processes.
bool expert_store_build(const std::string& path, const ExpertStoreSpec& spec, uint64_t fingerprint,
                        uint32_t num_threads, std::string& err);

// Default store location for a model directory (see ExpertStoreOptions::path).
std::string expert_store_default_path(const std::string& model_dir, uint64_t fingerprint);

}  // namespace extensa
