#include "extensa/core/radix_prefix_cache.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#else
#include <process.h>
#endif

namespace extensa {

namespace {

constexpr uint64_t kPrime1 = 0x9E3779B185EBCA87ull;
constexpr uint64_t kPrime2 = 0xC2B2AE3D27D4EB4Full;
constexpr uint64_t kPrime3 = 0x165667B19E3779F9ull;
constexpr uint64_t kPrime4 = 0x85EBCA77C2B2AE63ull;
constexpr uint64_t kPrime5 = 0x27D4EB2F165667C5ull;

inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t round64(uint64_t acc, uint64_t input) {
    acc += input * kPrime2;
    acc = rotl64(acc, 31);
    acc *= kPrime1;
    return acc;
}

inline uint64_t merge_round64(uint64_t acc, uint64_t val) {
    val = round64(0, val);
    acc ^= val;
    acc = acc * kPrime1 + kPrime4;
    return acc;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

constexpr char kDiskMagic[8] = {'E', 'X', 'P', 'C', '0', '0', '0', '1'};
constexpr uint32_t kDiskFormatVersion = 1u;

struct DiskCheckpointHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t model_fingerprint;
    uint32_t kv_mode;
    uint32_t kv_pages;
    uint64_t kv_page_bytes;
    uint64_t state_bytes;
    uint64_t dflash_ring_bytes;
    uint32_t token_count;
    int32_t pos;
    int32_t prev_tok1;
    int32_t prev_tok2;
    uint64_t token_prefix_hash;
    uint64_t payload_checksum;
    uint64_t header_checksum;
    uint64_t reserved[4];
};
static_assert(sizeof(DiskCheckpointHeader) == 128);
static_assert(offsetof(DiskCheckpointHeader, header_checksum) == 88);

uint64_t compute_header_checksum(const DiskCheckpointHeader& h) {
    FastHash64 fh(0x517CC1B727220A95ull);
    fh.update(&h, offsetof(DiskCheckpointHeader, header_checksum));
    return fh.finish();
}

bool compute_expected_file_size(const DiskCheckpointHeader& h, uint64_t& out_size) {
    uint64_t tok_bytes = 0;
    uint64_t kv_bytes = 0;
    if (!checked_mul_u64(static_cast<uint64_t>(h.token_count), sizeof(int32_t), tok_bytes)) return false;
    if (!checked_mul_u64(static_cast<uint64_t>(h.kv_pages), h.kv_page_bytes, kv_bytes)) return false;
    uint64_t total = sizeof(DiskCheckpointHeader);
    if (!checked_add_u64(total, tok_bytes, total)) return false;
    if (!checked_add_u64(total, h.state_bytes, total)) return false;
    if (!checked_add_u64(total, h.dflash_ring_bytes, total)) return false;
    if (!checked_add_u64(total, kv_bytes, total)) return false;
    out_size = total;
    return true;
}

bool validate_header_structure(const DiskCheckpointHeader& h, uint64_t file_size, std::string& why) {
    if (std::memcmp(h.magic, kDiskMagic, sizeof(kDiskMagic)) != 0) {
        why = "bad magic";
        return false;
    }
    if (h.version != kDiskFormatVersion || h.header_bytes != sizeof(DiskCheckpointHeader)) {
        why = "unsupported header version/size";
        return false;
    }
    if (h.header_checksum != compute_header_checksum(h)) {
        why = "header checksum mismatch";
        return false;
    }
    if (h.token_count == 0 || h.pos <= 0 || static_cast<uint32_t>(h.pos) != h.token_count) {
        why = "invalid token count or position";
        return false;
    }
    if (h.kv_pages > 0 && h.kv_page_bytes == 0) {
        why = "invalid kv_page_bytes";
        return false;
    }
    uint64_t expected_size = 0;
    if (!compute_expected_file_size(h, expected_size)) {
        why = "file size overflow";
        return false;
    }
    if (file_size != expected_size) {
        why = "truncated or mismatched file size";
        return false;
    }
    return true;
}

bool header_matches_context(const DiskCheckpointHeader& h, const DiskPrefixCacheContext& ctx, std::string& why) {
    if (h.model_fingerprint != ctx.model_fingerprint) {
        why = "model fingerprint mismatch";
        return false;
    }
    if (h.kv_mode != ctx.kv_mode) {
        why = "kv_mode mismatch";
        return false;
    }
    if (ctx.state_bytes > 0 && h.state_bytes != ctx.state_bytes) {
        why = "state_bytes mismatch";
        return false;
    }
    if (ctx.kv_page_bytes > 0 && h.kv_pages > 0 && h.kv_page_bytes != ctx.kv_page_bytes) {
        why = "kv_page_bytes mismatch";
        return false;
    }
    if (ctx.check_dflash_bytes && h.dflash_ring_bytes != ctx.dflash_ring_bytes) {
        why = "dflash_ring_bytes mismatch";
        return false;
    }
    return true;
}

void hash_dir_files(FastHash64& fh, const std::string& tag, const std::string& dir, bool include_adapter_cfg) {
    namespace fs = std::filesystem;
    fh.update(tag.data(), tag.size());
    if (dir.empty()) {
        const uint8_t empty_marker = 0;
        fh.update_pod(empty_marker);
        return;
    }
    const uint8_t present_marker = 1;
    fh.update_pod(present_marker);

    std::vector<fs::path> files;
    std::error_code ec;
    if (fs::is_directory(dir, ec)) {
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string name = ent.path().filename().string();
            const bool is_st = (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0);
            const bool is_cfg = (name == "config.json") || (include_adapter_cfg && name == "adapter_config.json");
            if (is_st || is_cfg) {
                files.push_back(ent.path());
            }
        }
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().string() < b.filename().string();
    });

    if (files.empty()) {
        fh.update(dir.data(), dir.size());
        return;
    }

    const uint64_t n = files.size();
    fh.update_pod(n);
    for (const auto& p : files) {
        const std::string name = p.filename().string();
        const uint64_t name_len = name.size();
        fh.update_pod(name_len);
        fh.update(name.data(), name.size());
#ifndef _WIN32
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0) {
            fh.update_pod(static_cast<uint64_t>(st.st_size));
            fh.update_pod(static_cast<int64_t>(st.st_mtim.tv_sec));
            fh.update_pod(static_cast<int64_t>(st.st_mtim.tv_nsec));
        }
#else
        std::error_code fec;
        const uint64_t fsz = fs::file_size(p, fec);
        const auto mtime = fs::last_write_time(p, fec).time_since_epoch().count();
        fh.update_pod(fsz);
        fh.update_pod(static_cast<int64_t>(mtime));
#endif
    }
}

#ifndef _WIN32

std::string errno_str() { return std::strerror(errno); }

bool pread_full(int fd, void* dst, uint64_t n, uint64_t off) {
    auto* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, out + done, n - done, static_cast<off_t>(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) {
            errno = EIO;
            return false;
        }
        if (r < 0) return false;
        done += static_cast<uint64_t>(r);
    }
    return true;
}

bool pwrite_full(int fd, const void* src, uint64_t n, uint64_t off) {
    const auto* in = static_cast<const uint8_t*>(src);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pwrite(fd, in + done, n - done, static_cast<off_t>(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) {
            errno = EIO;
            return false;
        }
        if (r < 0) return false;
        done += static_cast<uint64_t>(r);
    }
    return true;
}

void touch_file_mtime(const std::string& path) {
    struct timespec ts[2];
    ts[0].tv_sec = 0;
    ts[0].tv_nsec = UTIME_OMIT;
    ts[1].tv_sec = 0;
    ts[1].tv_nsec = UTIME_NOW;
    (void) ::utimensat(AT_FDCWD, path.c_str(), ts, 0);
}

bool get_file_stat(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    out_size = static_cast<uint64_t>(st.st_size);
    out_mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000ll + static_cast<int64_t>(st.st_mtim.tv_nsec);
    return true;
}

bool default_query_free_space(const std::string& dir, uint64_t& out_avail_bytes) {
    struct statvfs vfs{};
    if (::statvfs(dir.c_str(), &vfs) != 0) return false;
    out_avail_bytes = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
    return true;
}

void remove_stale_tmp_files_in_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string name = ent.path().filename().string();
        const size_t pos = name.find(".tmp.");
        if (pos == std::string::npos) continue;
        const size_t pid_start = pos + 5;
        size_t pid_end = pid_start;
        while (pid_end < name.size() && name[pid_end] >= '0' && name[pid_end] <= '9') ++pid_end;
        if (pid_end == pid_start) continue;
        const std::string pid_str = name.substr(pid_start, pid_end - pid_start);
        errno = 0;
        const long pid = std::strtol(pid_str.c_str(), nullptr, 10);
        if (errno == ERANGE || pid > static_cast<long>(std::numeric_limits<pid_t>::max())) continue;
        if (pid <= 0 || (::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH)) {
            std::error_code rec;
            fs::remove(ent.path(), rec);
        }
    }
}

uint64_t current_pid() { return static_cast<uint64_t>(::getpid()); }

#else  // _WIN32

void touch_file_mtime(const std::string& path) {
    std::error_code ec;
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
}

bool get_file_stat(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    out_size = std::filesystem::file_size(path, ec);
    if (ec) return false;
    out_mtime_ns = static_cast<int64_t>(std::filesystem::last_write_time(path, ec).time_since_epoch().count());
    return !ec;
}

bool default_query_free_space(const std::string& dir, uint64_t& out_avail_bytes) {
    std::error_code ec;
    const auto sp = std::filesystem::space(dir, ec);
    if (ec) return false;
    out_avail_bytes = static_cast<uint64_t>(sp.available);
    return true;
}

void remove_stale_tmp_files_in_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string name = ent.path().filename().string();
        if (name.find(".tmp.") != std::string::npos) {
            std::error_code rec;
            fs::remove(ent.path(), rec);
        }
    }
}

uint64_t current_pid() { return static_cast<uint64_t>(::_getpid()); }

#endif  // _WIN32

bool parse_strict_u64(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    uint64_t val = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        val = val * 10ull + d;
    }
    out = val;
    return true;
}

}  // namespace

FastHash64::FastHash64(uint64_t seed) {
    v0_ = seed + kPrime1 + kPrime2;
    v1_ = seed + kPrime2;
    v2_ = seed;
    v3_ = seed - kPrime1;
}

void FastHash64::process_block(const uint8_t block[32]) {
    v0_ = round64(v0_, read_u64_le(block + 0));
    v1_ = round64(v1_, read_u64_le(block + 8));
    v2_ = round64(v2_, read_u64_le(block + 16));
    v3_ = round64(v3_, read_u64_le(block + 24));
}

void FastHash64::update(const void* data, size_t len) {
    if (len == 0 || data == nullptr) return;
    const auto* p = static_cast<const uint8_t*>(data);
    total_len_ += len;

    if (tail_len_ > 0) {
        const size_t fill = std::min(len, 32u - tail_len_);
        std::memcpy(tail_ + tail_len_, p, fill);
        tail_len_ += fill;
        p += fill;
        len -= fill;
        if (tail_len_ == 32u) {
            process_block(tail_);
            tail_len_ = 0;
        }
    }

    while (len >= 32u) {
        process_block(p);
        p += 32u;
        len -= 32u;
    }

    if (len > 0) {
        std::memcpy(tail_, p, len);
        tail_len_ = len;
    }
}

uint64_t FastHash64::finish() const {
    uint64_t h = 0;
    if (total_len_ >= 32u) {
        h = rotl64(v0_, 1) + rotl64(v1_, 7) + rotl64(v2_, 12) + rotl64(v3_, 18);
        h = merge_round64(h, v0_);
        h = merge_round64(h, v1_);
        h = merge_round64(h, v2_);
        h = merge_round64(h, v3_);
    } else {
        h = v2_ + kPrime5;
    }
    h += total_len_;

    size_t i = 0;
    while (i + 8u <= tail_len_) {
        const uint64_t k1 = round64(0, read_u64_le(tail_ + i));
        h ^= k1;
        h = rotl64(h, 27) * kPrime1 + kPrime4;
        i += 8u;
    }
    while (i < tail_len_) {
        h ^= static_cast<uint64_t>(tail_[i]) * kPrime5;
        h = rotl64(h, 11) * kPrime1;
        ++i;
    }

    h ^= h >> 33;
    h *= kPrime2;
    h ^= h >> 29;
    h *= kPrime3;
    h ^= h >> 32;
    return h;
}

uint64_t hash_token_prefix(const int32_t* tokens, size_t count) {
    FastHash64 fh(0xD6E8FEB86659FD93ull);
    const uint64_t n = count;
    fh.update_pod(n);
    if (count > 0 && tokens != nullptr) {
        fh.update(tokens, count * sizeof(int32_t));
    }
    return fh.finish();
}

std::string default_prefix_cache_dir() {
#ifndef _WIN32
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] == '/') {
        return std::string(xdg) + "/extensa/prefix-cache";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return std::string(home) + "/.cache/extensa/prefix-cache";
    }
    return {};
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] != '\0') {
        return std::string(xdg) + "\\extensa\\prefix-cache";
    }
    if (const char* local = std::getenv("LOCALAPPDATA"); local != nullptr && local[0] != '\0') {
        return std::string(local) + "\\extensa\\prefix-cache";
    }
    if (const char* home = std::getenv("USERPROFILE"); home != nullptr && home[0] != '\0') {
        return std::string(home) + "\\.cache\\extensa\\prefix-cache";
    }
    return {};
#endif
}

bool resolve_prefix_cache_options(const std::string& cli_dir,
                                  const std::string& cli_disk_mib,
                                  DiskPrefixCacheOptions& out,
                                  std::string& err) {
    out = DiskPrefixCacheOptions{};

    const char* env_mib = std::getenv("EXTENSA_PREFIX_CACHE_DISK_MIB");
    const std::string mib_str =
        !cli_disk_mib.empty() ? cli_disk_mib : (env_mib != nullptr ? std::string(env_mib) : std::string());

    uint64_t disk_mib = 0;
    if (!mib_str.empty()) {
        if (!parse_strict_u64(mib_str, disk_mib)) {
            err = "invalid prefix cache disk budget '" + mib_str + "' (expected non-negative integer MiB)";
            return false;
        }
        if (disk_mib > (std::numeric_limits<uint64_t>::max() >> 20)) {
            err = "prefix cache disk budget overflow: " + mib_str + " MiB";
            return false;
        }
    }
    out.disk_budget_bytes = disk_mib << 20;

    const char* env_dir = std::getenv("EXTENSA_PREFIX_CACHE_DIR");
    out.dir = !cli_dir.empty() ? cli_dir : (env_dir != nullptr ? std::string(env_dir) : std::string());

    if (out.disk_budget_bytes > 0 && out.dir.empty()) {
        out.dir = default_prefix_cache_dir();
        if (out.dir.empty()) {
            err = "cannot resolve default prefix cache directory (pass --prefix-cache-dir or set XDG_CACHE_HOME/HOME)";
            return false;
        }
    }
    return true;
}

uint64_t compute_model_fingerprint(const std::string& arch,
                                   const std::string& model_dir,
                                   const std::string& lora_dir,
                                   float lora_scale,
                                   const std::string& dflash_dir,
                                   bool dense_bf16) {
    FastHash64 fh(0xA0761D6478BD642Full);
    fh.update(arch.data(), arch.size());
    hash_dir_files(fh, "model:", model_dir, /*include_adapter_cfg=*/false);
    hash_dir_files(fh, "lora:", lora_dir, /*include_adapter_cfg=*/true);
    if (!lora_dir.empty()) {
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &lora_scale, sizeof(scale_bits));
        fh.update_pod(scale_bits);
    }
    hash_dir_files(fh, "dflash:", dflash_dir, /*include_adapter_cfg=*/false);
    const uint8_t bf16_flag = dense_bf16 ? 1u : 0u;
    fh.update_pod(bf16_flag);
    return fh.finish();
}

void DiskPrefixCache::close() {
    enabled_ = false;
    opts_ = {};
    ctx_ = {};
    free_space_fn_ = {};
    entries_.clear();
    total_disk_bytes_ = 0;
    lru_seq_ = 0;
    tmp_seq_ = 0;
    saves_ = 0;
    hits_ = 0;
    evictions_ = 0;
    corrupt_deleted_ = 0;
    skipped_low_space_ = 0;
}

bool DiskPrefixCache::query_free_space(uint64_t& out_avail_bytes) const {
    if (free_space_fn_) {
        return free_space_fn_(opts_.dir, out_avail_bytes);
    }
    return default_query_free_space(opts_.dir, out_avail_bytes);
}

std::string DiskPrefixCache::make_ckpt_path(uint32_t token_count, uint64_t token_hash) const {
    char name[128];
    std::snprintf(name, sizeof(name), "ckpt-%016llx-kv%u-n%u-%016llx.ecpk",
                  static_cast<unsigned long long>(ctx_.model_fingerprint),
                  ctx_.kv_mode,
                  token_count,
                  static_cast<unsigned long long>(token_hash));
    return (std::filesystem::path(opts_.dir) / name).string();
}

void DiskPrefixCache::remove_entry_at(size_t idx, bool unlink_file) {
    if (idx >= entries_.size()) return;
    if (unlink_file) {
        std::error_code ec;
        std::filesystem::remove(entries_[idx].path, ec);
    }
    if (total_disk_bytes_ >= entries_[idx].file_size) {
        total_disk_bytes_ -= entries_[idx].file_size;
    } else {
        total_disk_bytes_ = 0;
    }
    entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(idx));
}

bool DiskPrefixCache::evict_one_lru(const std::string& exclude_path) {
    size_t victim_idx = entries_.size();
    uint64_t best_seq = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (!exclude_path.empty() && entries_[i].path == exclude_path) continue;
        if (entries_[i].lru_seq < best_seq) {
            best_seq = entries_[i].lru_seq;
            victim_idx = i;
        }
    }
    if (victim_idx >= entries_.size()) return false;
    remove_entry_at(victim_idx, /*unlink_file=*/true);
    ++evictions_;
    return true;
}

bool DiskPrefixCache::open(const DiskPrefixCacheOptions& opts,
                           const DiskPrefixCacheContext& ctx,
                           std::string& err,
                           FreeSpaceFn free_space_fn) {
    close();
    if (!opts.enabled()) return true;

    opts_ = opts;
    ctx_ = ctx;
    free_space_fn_ = std::move(free_space_fn);

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(opts_.dir, ec);
    if (ec) {
        err = "cannot create prefix cache directory '" + opts_.dir + "': " + ec.message();
        return false;
    }

    remove_stale_tmp_files_in_dir(opts_.dir);

    for (const auto& ent : fs::directory_iterator(opts_.dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string path = ent.path().string();
        const std::string name = ent.path().filename().string();
        if (name.size() <= 5 || name.compare(name.size() - 5, 5, ".ecpk") != 0) continue;

        uint64_t fsz = 0;
        int64_t mtime_ns = 0;
        if (!get_file_stat(path, fsz, mtime_ns)) continue;

        auto delete_corrupt = [&]() {
            std::error_code rec;
            fs::remove(path, rec);
            ++corrupt_deleted_;
        };

        if (fsz < sizeof(DiskCheckpointHeader)) {
            delete_corrupt();
            continue;
        }

        DiskCheckpointHeader h{};
        bool read_ok = false;
#ifndef _WIN32
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            read_ok = pread_full(fd, &h, sizeof(h), 0);
            if (read_ok) {
                std::string why;
                if (!validate_header_structure(h, fsz, why)) {
                    ::close(fd);
                    delete_corrupt();
                    continue;
                }
                DiskEntry de;
                de.path = path;
                de.file_size = fsz;
                de.mtime_ns = mtime_ns;
                de.token_prefix_hash = h.token_prefix_hash;
                de.token_count = h.token_count;

                std::string ctx_why;
                if (header_matches_context(h, ctx_, ctx_why)) {
                    de.tokens.resize(h.token_count);
                    const uint64_t tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
                    if (!pread_full(fd, de.tokens.data(), tok_bytes, sizeof(DiskCheckpointHeader)) ||
                        hash_token_prefix(de.tokens.data(), de.tokens.size()) != h.token_prefix_hash) {
                        ::close(fd);
                        delete_corrupt();
                        continue;
                    }
                    de.matches_ctx = true;
                } else {
                    de.matches_ctx = false;
                }
                ::close(fd);
                total_disk_bytes_ += de.file_size;
                entries_.push_back(std::move(de));
                continue;
            }
            ::close(fd);
        }
#else
        std::ifstream ifs(path, std::ios::binary);
        if (ifs.is_open()) {
            ifs.read(reinterpret_cast<char*>(&h), sizeof(h));
            read_ok = static_cast<bool>(ifs);
            if (read_ok) {
                std::string why;
                if (!validate_header_structure(h, fsz, why)) {
                    ifs.close();
                    delete_corrupt();
                    continue;
                }
                DiskEntry de;
                de.path = path;
                de.file_size = fsz;
                de.mtime_ns = mtime_ns;
                de.token_prefix_hash = h.token_prefix_hash;
                de.token_count = h.token_count;

                std::string ctx_why;
                if (header_matches_context(h, ctx_, ctx_why)) {
                    de.tokens.resize(h.token_count);
                    const uint64_t tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
                    ifs.read(reinterpret_cast<char*>(de.tokens.data()), static_cast<std::streamsize>(tok_bytes));
                    if (!ifs || hash_token_prefix(de.tokens.data(), de.tokens.size()) != h.token_prefix_hash) {
                        ifs.close();
                        delete_corrupt();
                        continue;
                    }
                    de.matches_ctx = true;
                } else {
                    de.matches_ctx = false;
                }
                ifs.close();
                total_disk_bytes_ += de.file_size;
                entries_.push_back(std::move(de));
                continue;
            }
            ifs.close();
        }
#endif
        if (!read_ok) {
            delete_corrupt();
        }
    }

    // Order initial LRU sequence by filesystem mtime ascending (oldest evicted first across restarts).
    std::sort(entries_.begin(), entries_.end(), [](const DiskEntry& a, const DiskEntry& b) {
        return a.mtime_ns != b.mtime_ns ? a.mtime_ns < b.mtime_ns : a.path < b.path;
    });
    for (auto& e : entries_) {
        e.lru_seq = ++lru_seq_;
    }

    while (total_disk_bytes_ > opts_.disk_budget_bytes) {
        if (!evict_one_lru("")) break;
    }

    enabled_ = true;
    return true;
}

bool DiskPrefixCache::touch_if_present(const std::vector<int32_t>& tokens) {
    if (!enabled_ || tokens.empty()) return false;
    const uint64_t h = hash_token_prefix(tokens.data(), tokens.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        auto& e = entries_[i];
        if (!e.matches_ctx || e.token_count != tokens.size() || e.token_prefix_hash != h) continue;
        if (e.tokens != tokens) continue;
        uint64_t fsz = 0;
        int64_t mtime_ns = 0;
        if (!get_file_stat(e.path, fsz, mtime_ns) || fsz != e.file_size) {
            remove_entry_at(i, /*unlink_file=*/false);
            return false;
        }
        e.lru_seq = ++lru_seq_;
        touch_file_mtime(e.path);
        return true;
    }
    return false;
}

bool DiskPrefixCache::save(const PrefixCheckpoint& cp, std::string& err, bool* out_saved) {
    if (out_saved) *out_saved = false;
    if (!enabled_) return true;
    if (cp.tokens.empty() || cp.pos <= 0 || static_cast<size_t>(cp.pos) != cp.tokens.size()) return true;
    if (cp.tokens.size() < opts_.min_persist_tokens) return true;
    if (cp.tokens.size() > std::numeric_limits<uint32_t>::max()) return true;
    if (cp.kv_page_data.size() != cp.kv_pages) return true;

    uint64_t page_bytes = 0;
    for (uint32_t p = 0; p < cp.kv_pages; ++p) {
        if (!cp.kv_page_data[p]) return true;
        if (p == 0) {
            page_bytes = cp.kv_page_data[p]->size();
        } else if (cp.kv_page_data[p]->size() != page_bytes) {
            return true;
        }
    }
    if (cp.kv_pages > 0 && page_bytes == 0) return true;

    if (ctx_.state_bytes > 0 && cp.state_bytes.size() != ctx_.state_bytes) return true;
    if (ctx_.kv_page_bytes > 0 && cp.kv_pages > 0 && page_bytes != ctx_.kv_page_bytes) return true;
    if (ctx_.check_dflash_bytes && cp.dflash_ring_bytes.size() != ctx_.dflash_ring_bytes) return true;

    DiskCheckpointHeader hdr{};
    std::memcpy(hdr.magic, kDiskMagic, sizeof(kDiskMagic));
    hdr.version = kDiskFormatVersion;
    hdr.header_bytes = sizeof(DiskCheckpointHeader);
    hdr.model_fingerprint = ctx_.model_fingerprint;
    hdr.kv_mode = ctx_.kv_mode;
    hdr.kv_pages = cp.kv_pages;
    hdr.kv_page_bytes = page_bytes;
    hdr.state_bytes = cp.state_bytes.size();
    hdr.dflash_ring_bytes = cp.dflash_ring_bytes.size();
    hdr.token_count = static_cast<uint32_t>(cp.tokens.size());
    hdr.pos = cp.pos;
    hdr.prev_tok1 = cp.prev_tok1;
    hdr.prev_tok2 = cp.prev_tok2;
    hdr.token_prefix_hash = hash_token_prefix(cp.tokens.data(), cp.tokens.size());

    uint64_t needed_bytes = 0;
    if (!compute_expected_file_size(hdr, needed_bytes)) return true;
    if (needed_bytes > opts_.disk_budget_bytes) return true;

    const std::string target_path = make_ckpt_path(hdr.token_count, hdr.token_prefix_hash);

    // If this exact checkpoint already exists on disk, refresh LRU without rewriting NVMe.
    uint64_t existing_size = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].path == target_path) {
            if (entries_[i].matches_ctx && entries_[i].tokens == cp.tokens) {
                uint64_t fsz = 0;
                int64_t mtime_ns = 0;
                if (get_file_stat(target_path, fsz, mtime_ns) && fsz == needed_bytes) {
                    entries_[i].lru_seq = ++lru_seq_;
                    touch_file_mtime(target_path);
                    return true;
                }
                remove_entry_at(i, /*unlink_file=*/false);
                break;
            }
            existing_size = entries_[i].file_size;
            break;
        }
    }

    // 1. Enforce disk budget via LRU eviction (excluding the target path if replacing it).
    auto projected_total = [&]() -> uint64_t {
        const uint64_t base = (total_disk_bytes_ >= existing_size) ? (total_disk_bytes_ - existing_size) : 0ull;
        uint64_t sum = 0;
        return checked_add_u64(base, needed_bytes, sum) ? sum : std::numeric_limits<uint64_t>::max();
    };
    while (projected_total() > opts_.disk_budget_bytes) {
        if (!evict_one_lru(target_path)) break;
    }
    if (projected_total() > opts_.disk_budget_bytes) return true;

    // 2. Enforce >= min_free_disk_bytes (default 4 GiB) free space guard on the target filesystem.
    //    Atomic write (.tmp + rename) temporarily holds `needed_bytes` before replacing any old file.
    uint64_t required_avail = 0;
    if (!checked_add_u64(needed_bytes, opts_.min_free_disk_bytes, required_avail)) {
        ++skipped_low_space_;
        return true;
    }
    uint64_t avail_bytes = 0;
    if (!query_free_space(avail_bytes)) {
        ++skipped_low_space_;
        return true;
    }
    while (avail_bytes < required_avail) {
        if (!evict_one_lru(target_path)) {
            ++skipped_low_space_;
            return true;
        }
        if (!query_free_space(avail_bytes)) {
            ++skipped_low_space_;
            return true;
        }
    }

    // 3. Stream payload checksum directly from existing PrefixCheckpoint buffers (zero extra copy!).
    FastHash64 ph(0x2545F4914F6CDD1Dull);
    const uint64_t tok_bytes = static_cast<uint64_t>(cp.tokens.size()) * sizeof(int32_t);
    ph.update(cp.tokens.data(), tok_bytes);
    if (!cp.state_bytes.empty()) {
        ph.update(cp.state_bytes.data(), cp.state_bytes.size());
    }
    if (!cp.dflash_ring_bytes.empty()) {
        ph.update(cp.dflash_ring_bytes.data(), cp.dflash_ring_bytes.size());
    }
    for (uint32_t p = 0; p < cp.kv_pages; ++p) {
        ph.update(cp.kv_page_data[p]->data(), page_bytes);
    }
    hdr.payload_checksum = ph.finish();
    hdr.header_checksum = compute_header_checksum(hdr);

    // 4. Write atomically to `<target>.tmp.<pid>.<seq>`, sync, close, and rename into place.
    const std::string tmp_path =
        target_path + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(++tmp_seq_);

#ifndef _WIN32
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        err = "cannot create " + tmp_path + ": " + errno_str();
        return false;
    }
    auto fail_write = [&](const std::string& msg) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = msg;
        return false;
    };

    uint64_t off = 0;
    if (!pwrite_full(fd, &hdr, sizeof(hdr), off)) return fail_write("header write failed: " + errno_str());
    off += sizeof(hdr);
    if (!pwrite_full(fd, cp.tokens.data(), tok_bytes, off)) return fail_write("tokens write failed: " + errno_str());
    off += tok_bytes;
    if (!cp.state_bytes.empty()) {
        if (!pwrite_full(fd, cp.state_bytes.data(), cp.state_bytes.size(), off)) {
            return fail_write("state write failed: " + errno_str());
        }
        off += cp.state_bytes.size();
    }
    if (!cp.dflash_ring_bytes.empty()) {
        if (!pwrite_full(fd, cp.dflash_ring_bytes.data(), cp.dflash_ring_bytes.size(), off)) {
            return fail_write("dflash ring write failed: " + errno_str());
        }
        off += cp.dflash_ring_bytes.size();
    }
    for (uint32_t p = 0; p < cp.kv_pages; ++p) {
        if (!pwrite_full(fd, cp.kv_page_data[p]->data(), page_bytes, off)) {
            return fail_write("kv page write failed: " + errno_str());
        }
        off += page_bytes;
    }
    if (::fdatasync(fd) != 0) return fail_write("fdatasync failed: " + errno_str());
    if (::close(fd) != 0) {
        ::unlink(tmp_path.c_str());
        err = "close failed: " + errno_str();
        return false;
    }
    if (::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "rename failed: " + errno_str();
        return false;
    }
    const int dfd = ::open(opts_.dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void) ::fsync(dfd);
        ::close(dfd);
    }
#else
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            err = "cannot create " + tmp_path;
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(cp.tokens.data()), static_cast<std::streamsize>(tok_bytes));
        if (!cp.state_bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(cp.state_bytes.data()),
                      static_cast<std::streamsize>(cp.state_bytes.size()));
        }
        if (!cp.dflash_ring_bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(cp.dflash_ring_bytes.data()),
                      static_cast<std::streamsize>(cp.dflash_ring_bytes.size()));
        }
        for (uint32_t p = 0; p < cp.kv_pages; ++p) {
            ofs.write(reinterpret_cast<const char*>(cp.kv_page_data[p]->data()),
                      static_cast<std::streamsize>(page_bytes));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code rec;
            std::filesystem::remove(tmp_path, rec);
            err = "write failed on " + tmp_path;
            return false;
        }
    }
    std::error_code rec;
    std::filesystem::rename(tmp_path, target_path, rec);
    if (rec) {
        std::error_code rmec;
        std::filesystem::remove(tmp_path, rmec);
        err = "rename failed: " + rec.message();
        return false;
    }
#endif

    // 5. Update in-memory index (re-locate existing_idx in case eviction shifted indices).
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].path == target_path) {
            remove_entry_at(i, /*unlink_file=*/false);
            break;
        }
    }
    DiskEntry de;
    de.path = target_path;
    de.file_size = needed_bytes;
    de.lru_seq = ++lru_seq_;
    uint64_t fsz = 0;
    (void) get_file_stat(target_path, fsz, de.mtime_ns);
    de.token_prefix_hash = hdr.token_prefix_hash;
    de.token_count = hdr.token_count;
    de.matches_ctx = true;
    de.tokens = cp.tokens;
    total_disk_bytes_ += de.file_size;
    entries_.push_back(std::move(de));
    ++saves_;
    if (out_saved) *out_saved = true;
    return true;
}

uint32_t DiskPrefixCache::find_longest_prefix_len(const std::vector<int32_t>& prompt, bool allow_exact) const {
    if (!enabled_ || prompt.empty()) return 0u;
    uint32_t best_len = 0u;
    for (const auto& e : entries_) {
        if (!e.matches_ctx || e.tokens.empty()) continue;
        const size_t n = e.tokens.size();
        if (n > prompt.size() || (!allow_exact && n == prompt.size())) continue;
        if (n <= best_len) continue;
        if (std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
            best_len = static_cast<uint32_t>(n);
        }
    }
    return best_len;
}

bool DiskPrefixCache::load_file(const std::string& path,
                                std::unique_ptr<PrefixCheckpoint>& out_cp,
                                std::string& err,
                                bool delete_if_corrupt) {
    out_cp.reset();
    uint64_t fsz = 0;
    int64_t mtime_ns = 0;
    if (!get_file_stat(path, fsz, mtime_ns)) {
        err = "checkpoint file not found: " + path;
        return false;
    }

    auto fail_corrupt = [&](const std::string& why) {
        if (delete_if_corrupt) {
            std::error_code rec;
            std::filesystem::remove(path, rec);
            ++corrupt_deleted_;
        }
        err = "corrupt checkpoint (" + why + "): " + path;
        return false;
    };

    if (fsz < sizeof(DiskCheckpointHeader)) {
        return fail_corrupt("file smaller than header");
    }

    DiskCheckpointHeader h{};
    auto cp = std::make_unique<PrefixCheckpoint>();
    uint64_t tok_bytes = 0;

#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path + ": " + errno_str();
        return false;
    }
    auto close_fd = [&]() { ::close(fd); };
    if (!pread_full(fd, &h, sizeof(h), 0)) {
        close_fd();
        return fail_corrupt("unreadable header");
    }
    std::string why;
    if (!validate_header_structure(h, fsz, why)) {
        close_fd();
        return fail_corrupt(why);
    }
    if (!header_matches_context(h, ctx_, why)) {
        close_fd();
        err = "checkpoint context mismatch (" + why + "): " + path;
        return false;
    }

    tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
    cp->tokens.resize(h.token_count);
    cp->pos = h.pos;
    cp->prev_tok1 = h.prev_tok1;
    cp->prev_tok2 = h.prev_tok2;
    cp->state_bytes.resize(h.state_bytes);
    cp->dflash_ring_bytes.resize(h.dflash_ring_bytes);
    cp->kv_pages = h.kv_pages;
    cp->kv_page_data.resize(h.kv_pages);

    uint64_t off = sizeof(DiskCheckpointHeader);
    if (!pread_full(fd, cp->tokens.data(), tok_bytes, off)) {
        close_fd();
        return fail_corrupt("tokens read failed");
    }
    off += tok_bytes;
    if (h.state_bytes > 0) {
        if (!pread_full(fd, cp->state_bytes.data(), h.state_bytes, off)) {
            close_fd();
            return fail_corrupt("state read failed");
        }
        off += h.state_bytes;
    }
    if (h.dflash_ring_bytes > 0) {
        if (!pread_full(fd, cp->dflash_ring_bytes.data(), h.dflash_ring_bytes, off)) {
            close_fd();
            return fail_corrupt("dflash ring read failed");
        }
        off += h.dflash_ring_bytes;
    }
    for (uint32_t p = 0; p < h.kv_pages; ++p) {
        auto pg = std::make_shared<std::vector<uint8_t>>(h.kv_page_bytes);
        if (!pread_full(fd, pg->data(), h.kv_page_bytes, off)) {
            close_fd();
            return fail_corrupt("kv page read failed");
        }
        off += h.kv_page_bytes;
        cp->kv_page_data[p] = std::move(pg);
    }
    close_fd();
#else
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        err = "cannot open " + path;
        return false;
    }
    ifs.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!ifs) {
        ifs.close();
        return fail_corrupt("unreadable header");
    }
    std::string why;
    if (!validate_header_structure(h, fsz, why)) {
        ifs.close();
        return fail_corrupt(why);
    }
    if (!header_matches_context(h, ctx_, why)) {
        ifs.close();
        err = "checkpoint context mismatch (" + why + "): " + path;
        return false;
    }

    tok_bytes = static_cast<uint64_t>(h.token_count) * sizeof(int32_t);
    cp->tokens.resize(h.token_count);
    cp->pos = h.pos;
    cp->prev_tok1 = h.prev_tok1;
    cp->prev_tok2 = h.prev_tok2;
    cp->state_bytes.resize(h.state_bytes);
    cp->dflash_ring_bytes.resize(h.dflash_ring_bytes);
    cp->kv_pages = h.kv_pages;
    cp->kv_page_data.resize(h.kv_pages);

    ifs.read(reinterpret_cast<char*>(cp->tokens.data()), static_cast<std::streamsize>(tok_bytes));
    if (!ifs) {
        ifs.close();
        return fail_corrupt("tokens read failed");
    }
    if (h.state_bytes > 0) {
        ifs.read(reinterpret_cast<char*>(cp->state_bytes.data()), static_cast<std::streamsize>(h.state_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("state read failed");
        }
    }
    if (h.dflash_ring_bytes > 0) {
        ifs.read(reinterpret_cast<char*>(cp->dflash_ring_bytes.data()),
                 static_cast<std::streamsize>(h.dflash_ring_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("dflash ring read failed");
        }
    }
    for (uint32_t p = 0; p < h.kv_pages; ++p) {
        auto pg = std::make_shared<std::vector<uint8_t>>(h.kv_page_bytes);
        ifs.read(reinterpret_cast<char*>(pg->data()), static_cast<std::streamsize>(h.kv_page_bytes));
        if (!ifs) {
            ifs.close();
            return fail_corrupt("kv page read failed");
        }
        cp->kv_page_data[p] = std::move(pg);
    }
    ifs.close();
#endif

    if (hash_token_prefix(cp->tokens.data(), cp->tokens.size()) != h.token_prefix_hash) {
        return fail_corrupt("token prefix hash mismatch");
    }

    FastHash64 ph(0x2545F4914F6CDD1Dull);
    ph.update(cp->tokens.data(), tok_bytes);
    if (!cp->state_bytes.empty()) {
        ph.update(cp->state_bytes.data(), cp->state_bytes.size());
    }
    if (!cp->dflash_ring_bytes.empty()) {
        ph.update(cp->dflash_ring_bytes.data(), cp->dflash_ring_bytes.size());
    }
    for (uint32_t p = 0; p < h.kv_pages; ++p) {
        ph.update(cp->kv_page_data[p]->data(), h.kv_page_bytes);
    }
    if (ph.finish() != h.payload_checksum) {
        return fail_corrupt("payload checksum mismatch");
    }

    out_cp = std::move(cp);
    return true;
}

bool DiskPrefixCache::load_longest_prefix(const std::vector<int32_t>& prompt,
                                          bool allow_exact,
                                          std::unique_ptr<PrefixCheckpoint>& out_cp,
                                          std::string& err,
                                          uint64_t* out_file_bytes) {
    out_cp.reset();
    if (out_file_bytes) *out_file_bytes = 0;
    if (!enabled_ || prompt.empty()) return false;

    while (true) {
        size_t best_idx = entries_.size();
        size_t best_len = 0;
        uint64_t best_seq = 0;

        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (!e.matches_ctx || e.tokens.empty()) continue;
            const size_t n = e.tokens.size();
            if (n > prompt.size() || (!allow_exact && n == prompt.size())) continue;
            if (n < best_len || (n == best_len && e.lru_seq <= best_seq)) continue;
            if (std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin())) {
                best_idx = i;
                best_len = n;
                best_seq = e.lru_seq;
            }
        }
        if (best_idx >= entries_.size()) return false;

        std::string load_err;
        const std::string cand_path = entries_[best_idx].path;
        const uint64_t cand_size = entries_[best_idx].file_size;
        if (load_file(cand_path, out_cp, load_err, /*delete_if_corrupt=*/true)) {
            if (out_cp && out_cp->tokens == entries_[best_idx].tokens) {
                entries_[best_idx].lru_seq = ++lru_seq_;
                touch_file_mtime(cand_path);
                ++hits_;
                if (out_file_bytes) *out_file_bytes = cand_size;
                return true;
            }
            out_cp.reset();
        }

        // File was corrupted, deleted externally, or mismatched -> drop stale index entry and try next longest!
        remove_entry_at(best_idx, /*unlink_file=*/false);
        err = load_err;
    }
}

uint32_t DiskPrefixCache::matching_checkpoint_count() const {
    uint32_t count = 0;
    for (const auto& e : entries_) {
        if (e.matches_ctx) ++count;
    }
    return count;
}

void DiskPrefixCache::fill_stats(RadixCacheStats& st) const {
    st.disk_enabled = enabled_;
    st.disk_checkpoints = matching_checkpoint_count();
    st.disk_bytes = total_disk_bytes_;
    st.disk_budget_bytes = opts_.disk_budget_bytes;
    st.disk_saves = saves_;
    st.disk_hits = hits_;
    st.disk_evictions = evictions_;
    st.disk_corrupt_deleted = corrupt_deleted_;
    st.disk_skipped_low_space = skipped_low_space_;
}

}  // namespace extensa
