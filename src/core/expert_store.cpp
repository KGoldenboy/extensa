#include "extensa/core/expert_store.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace extensa {

bool parse_expert_store_mode(std::string_view s, ExpertStoreMode& out) {
    if (s == "ram") {
        out = ExpertStoreMode::Ram;
        return true;
    }
    if (s == "mmap") {
        out = ExpertStoreMode::Mmap;
        return true;
    }
    return false;
}

bool resolve_expert_store_options(const std::string& cli_mode, const std::string& cli_path,
                                  ExpertStoreOptions& out, std::string& err) {
    out = ExpertStoreOptions{};
    const char* env_mode = std::getenv("EXTENSA_EXPERT_STORE");
    const std::string mode = !cli_mode.empty() ? cli_mode : (env_mode != nullptr ? std::string(env_mode) : std::string());
    if (!mode.empty() && !parse_expert_store_mode(mode, out.mode)) {
        err = "invalid expert store mode '" + mode + "' (expected ram or mmap)";
        return false;
    }
#ifdef _WIN32
    if (out.mode == ExpertStoreMode::Mmap) {
        err = "--expert-store mmap is not supported on Windows yet (Linux only)";
        return false;
    }
#endif
    const char* env_path = std::getenv("EXTENSA_EXPERT_STORE_PATH");
    out.path = !cli_path.empty() ? cli_path : (env_path != nullptr ? std::string(env_path) : std::string());
    return true;
}

#ifndef _WIN32

namespace {

constexpr char kMagic[8] = {'E', 'X', 'T', 'S', 'T', 'O', 'R', 'E'};

struct ExpertStoreHeader {
    char magic[8];
    uint32_t header_bytes;
    uint32_t layout_version;
    uint64_t slot_bytes;
    uint64_t num_slots;
    uint64_t payload_bytes;
    uint64_t fingerprint;
};
static_assert(sizeof(ExpertStoreHeader) <= kExpertStoreHeaderBytes);

// Slots assembled per worker buffer (32 x 1.69 MiB = 54 MiB for the Qwen4 slot).
constexpr uint64_t kGroupSlots = 32;
// Source ranges at least this large are dropped from the page cache after reading.
constexpr uint32_t kDropSrcMinBytes = 64u << 10;

struct Fnv1a {
    uint64_t h{0xcbf29ce484222325ull};
    void bytes(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 0x100000001b3ull;
        }
    }
    template <typename T>
    void pod(const T& v) { bytes(&v, sizeof(v)); }
};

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

double gib(uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); }

std::string parent_dir(const std::string& path) {
    const std::filesystem::path p(path);
    return p.has_parent_path() ? p.parent_path().string() : std::string(".");
}

// Remove `<path>.tmp.<pid>` files whose process is gone (e.g. a build interrupted with Ctrl-C).
void remove_stale_tmp_files(const std::string& path) {
    namespace fs = std::filesystem;
    const std::string prefix = fs::path(path).filename().string() + ".tmp.";
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(parent_dir(path), ec)) {
        const std::string name = ent.path().filename().string();
        if (name.size() <= prefix.size() || name.compare(0, prefix.size(), prefix) != 0) continue;
        const std::string pid_str = name.substr(prefix.size());
        if (pid_str.find_first_not_of("0123456789") != std::string::npos) continue;
        errno = 0;
        const long pid = std::strtol(pid_str.c_str(), nullptr, 10);
        if (errno == ERANGE || pid > static_cast<long>(std::numeric_limits<pid_t>::max())) continue;
        if (pid <= 0 || (::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH)) {
            std::error_code rec;
            fs::remove(ent.path(), rec);
            if (!rec) std::fprintf(stderr, "[extensa] removed stale partial expert store %s\n", ent.path().c_str());
        }
    }
}

struct FdCloser {
    std::vector<int> fds;
    ~FdCloser() {
        for (int fd : fds) {
            if (fd >= 0) ::close(fd);
        }
    }
};

bool open_shards(const ExpertStoreSpec& spec, FdCloser& out, std::string& err) {
    out.fds.assign(spec.shard_paths.size(), -1);
    for (size_t i = 0; i < spec.shard_paths.size(); ++i) {
        out.fds[i] = ::open(spec.shard_paths[i].c_str(), O_RDONLY | O_CLOEXEC);
        if (out.fds[i] < 0) {
            err = "cannot open " + spec.shard_paths[i] + ": " + errno_str();
            return false;
        }
        // Expert tensors are stored in name order (experts.1, experts.10, experts.100, ...), so kernel readahead
        // (8 MiB on WSL2) mostly prefetches ranges another group needs much later and bloats the page cache.
        // Every pread already covers a whole tensor, so readahead buys nothing here.
        (void) ::posix_fadvise(out.fds[i], 0, 0, POSIX_FADV_RANDOM);
    }
    return true;
}

bool check_spec(const ExpertStoreSpec& spec, std::string& err) {
    if (spec.slot_bytes == 0 || spec.num_slots == 0 || spec.ops.empty() || spec.shard_paths.empty()) {
        err = "empty expert store spec";
        return false;
    }
    if (spec.slot_bytes > std::numeric_limits<uint64_t>::max() / spec.num_slots) {
        err = "expert store payload size overflow";
        return false;
    }
    const uint64_t payload = spec.payload_bytes();
    for (const auto& op : spec.ops) {
        if (op.shard >= spec.shard_paths.size() || op.nbytes == 0 ||
            op.dst_off > payload || op.nbytes > payload - op.dst_off ||
            op.dst_off / spec.slot_bytes != (op.dst_off + op.nbytes - 1) / spec.slot_bytes) {
            err = "invalid expert store copy op (dst_off=" + std::to_string(op.dst_off) + ")";
            return false;
        }
    }
    return true;
}

}  // namespace

bool expert_store_fingerprint(const ExpertStoreSpec& spec, uint64_t& out, std::string& err) {
    if (!check_spec(spec, err)) return false;
    Fnv1a f;
    f.bytes(kMagic, sizeof(kMagic));
    f.pod(spec.layout_version);
    f.pod(spec.slot_bytes);
    f.pod(spec.num_slots);
    for (const auto& p : spec.shard_paths) {
        struct stat st{};
        if (::stat(p.c_str(), &st) != 0) {
            err = "cannot stat " + p + ": " + errno_str();
            return false;
        }
        const std::string name = std::filesystem::path(p).filename().string();
        f.bytes(name.data(), name.size());
        f.pod(static_cast<uint64_t>(st.st_size));
        f.pod(static_cast<int64_t>(st.st_mtim.tv_sec));
        f.pod(static_cast<int64_t>(st.st_mtim.tv_nsec));
    }
    for (const auto& op : spec.ops) {
        f.pod(op.shard);
        f.pod(op.nbytes);
        f.pod(op.src_off);
        f.pod(op.dst_off);
    }
    out = f.h;
    return true;
}

bool expert_store_is_valid(const std::string& path, const ExpertStoreSpec& spec, uint64_t fingerprint, std::string& why) {
    if (!check_spec(spec, why)) return false;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        why = "not found";
        return false;
    }
    FdCloser store_fd{{fd}};
    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) != kExpertStoreHeaderBytes + spec.payload_bytes()) {
        why = "unexpected file size";
        return false;
    }
    ExpertStoreHeader h{};
    if (!pread_full(fd, &h, sizeof(h), 0)) {
        why = "unreadable header";
        return false;
    }
    if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0 || h.header_bytes != kExpertStoreHeaderBytes ||
        h.layout_version != spec.layout_version || h.slot_bytes != spec.slot_bytes ||
        h.num_slots != spec.num_slots || h.payload_bytes != spec.payload_bytes()) {
        why = "header/layout mismatch";
        return false;
    }
    if (h.fingerprint != fingerprint) {
        why = "model files changed since the store was built";
        return false;
    }
    // Cheap content spot-check: first 4 KiB of 8 evenly spaced copy ops must match the source shards.
    FdCloser shard_fds;
    std::string err;
    if (!open_shards(spec, shard_fds, err)) {
        why = err;
        return false;
    }
    std::vector<uint8_t> a(4096), b(4096);
    constexpr size_t kSamples = 8;
    for (size_t s = 0; s < kSamples; ++s) {
        const auto& op = spec.ops[(spec.ops.size() - 1) * s / (kSamples - 1)];
        const uint64_t n = std::min<uint64_t>(op.nbytes, a.size());
        if (!pread_full(shard_fds.fds[op.shard], a.data(), n, op.src_off) ||
            !pread_full(fd, b.data(), n, kExpertStoreHeaderBytes + op.dst_off) ||
            std::memcmp(a.data(), b.data(), n) != 0) {
            why = "content spot-check failed";
            return false;
        }
    }
    return true;
}

bool expert_store_build(const std::string& path, const ExpertStoreSpec& spec, uint64_t fingerprint,
                        uint32_t num_threads, std::string& err) {
    using Clock = std::chrono::steady_clock;
    if (!check_spec(spec, err)) return false;
    const uint64_t payload = spec.payload_bytes();
    const uint64_t total = kExpertStoreHeaderBytes + payload;
    const std::string dir = parent_dir(path);
    {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    remove_stale_tmp_files(path);

    // Free space check: the old store (if any) is only replaced at rename(), so the new file needs full space.
    struct statvfs vfs{};
    if (::statvfs(dir.c_str(), &vfs) != 0) {
        err = "statvfs(" + dir + ") failed: " + errno_str();
        return false;
    }
    const uint64_t free_bytes = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
    if (free_bytes < total + (256ull << 20)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "not enough disk space for the expert store in %s: need %.2f GiB, %.2f GiB free "
                      "(use --expert-store-path on another drive)",
                      dir.c_str(), gib(total + (256ull << 20)), gib(free_bytes));
        err = buf;
        return false;
    }

    FdCloser shard_fds;
    if (!open_shards(spec, shard_fds, err)) return false;

    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int out = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (out < 0) {
        err = "cannot create " + tmp + ": " + errno_str() + " (use --expert-store-path on a writable drive)";
        return false;
    }
    auto fail = [&](const std::string& e) {
        ::close(out);
        ::unlink(tmp.c_str());
        err = e;
        return false;
    };
    // Reserve the blocks up front so a full disk fails now instead of at 90%.
    if (::fallocate(out, 0, 0, static_cast<off_t>(total)) != 0) {
        if (errno != EOPNOTSUPP && errno != ENOSYS) return fail("fallocate(" + tmp + ") failed: " + errno_str());
        if (::ftruncate(out, static_cast<off_t>(total)) != 0) return fail("ftruncate(" + tmp + ") failed: " + errno_str());
    }

    std::vector<ExpertStoreCopyOp> ops = spec.ops;
    std::sort(ops.begin(), ops.end(), [](const ExpertStoreCopyOp& a, const ExpertStoreCopyOp& b) {
        return a.dst_off < b.dst_off;
    });
    const uint64_t group_bytes = kGroupSlots * spec.slot_bytes;
    const uint64_t n_groups = (spec.num_slots + kGroupSlots - 1) / kGroupSlots;
    num_threads = std::max<uint32_t>(1, std::min<uint32_t>(num_threads, static_cast<uint32_t>(n_groups)));

    std::atomic<uint64_t> next_group{0};
    std::atomic<uint64_t> done_groups{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string worker_err;
    const auto t0 = Clock::now();
    std::fprintf(stderr, "[extensa] building expert store %s (%.2f GiB, one-time)...\n", path.c_str(), gib(total));

    auto worker = [&]() {
        std::vector<uint8_t> buf(group_bytes);
        std::vector<ExpertStoreCopyOp> gops;
        auto set_err = [&](const std::string& e) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!failed.exchange(true)) worker_err = e;
        };
        while (!failed.load(std::memory_order_relaxed)) {
            const uint64_t g = next_group.fetch_add(1);
            if (g >= n_groups) break;
            const uint64_t g0 = g * group_bytes;
            const uint64_t g1 = std::min(g0 + group_bytes, payload);
            const auto lo = std::lower_bound(ops.begin(), ops.end(), g0,
                                             [](const ExpertStoreCopyOp& op, uint64_t v) { return op.dst_off < v; });
            const auto hi = std::lower_bound(lo, ops.end(), g1,
                                             [](const ExpertStoreCopyOp& op, uint64_t v) { return op.dst_off < v; });
            // Read in (shard, offset) order so each worker streams through its source regions.
            gops.assign(lo, hi);
            std::sort(gops.begin(), gops.end(), [](const ExpertStoreCopyOp& a, const ExpertStoreCopyOp& b) {
                return a.shard != b.shard ? a.shard < b.shard : a.src_off < b.src_off;
            });
            std::memset(buf.data(), 0, g1 - g0);
            for (const auto& op : gops) {
                const int sfd = shard_fds.fds[op.shard];
                if (!pread_full(sfd, buf.data() + (op.dst_off - g0), op.nbytes, op.src_off)) {
                    set_err("read failed on " + spec.shard_paths[op.shard] + ": " + errno_str());
                    return;
                }
                if (op.nbytes >= kDropSrcMinBytes) {
                    (void) ::posix_fadvise(sfd, static_cast<off_t>(op.src_off), op.nbytes, POSIX_FADV_DONTNEED);
                }
            }
            const uint64_t file_off = kExpertStoreHeaderBytes + g0;
            if (!pwrite_full(out, buf.data(), g1 - g0, file_off)) {
                set_err("write failed on " + tmp + ": " + errno_str());
                return;
            }
            // Flush this range and drop it from the page cache so the build never accumulates dirty pages.
            (void) ::sync_file_range(out, static_cast<off_t>(file_off), static_cast<off_t>(g1 - g0),
                                     SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
            (void) ::posix_fadvise(out, static_cast<off_t>(file_off), static_cast<off_t>(g1 - g0), POSIX_FADV_DONTNEED);

            const uint64_t done = done_groups.fetch_add(1) + 1;
            if ((done * 10) / n_groups != ((done - 1) * 10) / n_groups) {
                const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                std::fprintf(stderr, "[extensa]   expert store %3u%% (%.1f s)\n",
                             static_cast<unsigned>((done * 100) / n_groups), sec);
            }
        }
    };
    {
        std::vector<std::thread> ts;
        ts.reserve(num_threads);
        for (uint32_t i = 0; i < num_threads; ++i) ts.emplace_back(worker);
        for (auto& t : ts) t.join();
    }
    if (failed.load()) return fail(worker_err);

    // Header last: a file is only ever valid once every slot is on disk.
    std::vector<uint8_t> hdr(kExpertStoreHeaderBytes, 0);
    ExpertStoreHeader h{};
    std::memcpy(h.magic, kMagic, sizeof(kMagic));
    h.header_bytes = static_cast<uint32_t>(kExpertStoreHeaderBytes);
    h.layout_version = spec.layout_version;
    h.slot_bytes = spec.slot_bytes;
    h.num_slots = spec.num_slots;
    h.payload_bytes = payload;
    h.fingerprint = fingerprint;
    std::memcpy(hdr.data(), &h, sizeof(h));
    if (!pwrite_full(out, hdr.data(), hdr.size(), 0)) return fail("header write failed on " + tmp + ": " + errno_str());
    if (::fdatasync(out) != 0) return fail("fdatasync(" + tmp + ") failed: " + errno_str());
    (void) ::posix_fadvise(out, 0, 0, POSIX_FADV_DONTNEED);
    if (::close(out) != 0) {
        ::unlink(tmp.c_str());
        err = "close(" + tmp + ") failed: " + errno_str();
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        err = "rename(" + tmp + " -> " + path + ") failed: " + errno_str();
        ::unlink(tmp.c_str());
        return false;
    }
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void) ::fsync(dfd);
        ::close(dfd);
    }
    std::fprintf(stderr, "[extensa] expert store ready in %.1f s\n",
                 std::chrono::duration<double>(Clock::now() - t0).count());
    return true;
}

std::string expert_store_default_path(const std::string& model_dir, uint64_t fingerprint) {
    const std::string in_model_dir = model_dir + "/.extensa-expert-store.bin";
    std::error_code ec;
    if (std::filesystem::exists(in_model_dir, ec) || ::access(model_dir.c_str(), W_OK) == 0) return in_model_dir;
    // Read-only model dir: fall back to $XDG_CACHE_HOME/extensa (or ~/.cache/extensa), keyed by fingerprint.
    std::string base;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] == '/') {
        base = xdg;
    } else if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        base = std::string(home) + "/.cache";
    } else {
        return in_model_dir;
    }
    char name[64];
    std::snprintf(name, sizeof(name), "/extensa/expert-store-%016llx.bin", static_cast<unsigned long long>(fingerprint));
    return base + name;
}

#else  // _WIN32: the store builder and mapping are POSIX-only for now; the CLI rejects --expert-store mmap.

namespace {
constexpr const char* kWinUnsupported = "--expert-store mmap is not supported on Windows yet (Linux only)";
}  // namespace

bool expert_store_fingerprint(const ExpertStoreSpec&, uint64_t& out, std::string& err) {
    out = 0;
    err = kWinUnsupported;
    return false;
}

bool expert_store_is_valid(const std::string&, const ExpertStoreSpec&, uint64_t, std::string& why) {
    why = kWinUnsupported;
    return false;
}

bool expert_store_build(const std::string&, const ExpertStoreSpec&, uint64_t, uint32_t, std::string& err) {
    err = kWinUnsupported;
    return false;
}

std::string expert_store_default_path(const std::string& model_dir, uint64_t) {
    return model_dir + "/.extensa-expert-store.bin";
}

#endif  // _WIN32

}  // namespace extensa
