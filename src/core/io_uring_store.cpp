#include "extensa/core/io_uring_store.hpp"

#include "extensa/core/assert.hpp"

#ifdef _WIN32

#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace extensa {

namespace {

struct OverlappedSlot {
    OVERLAPPED ov{};
    size_t req_idx{0};
    size_t head_skip{0};
    uint32_t expected_read{0};
    uint8_t* bounce_ptr{nullptr};
};
static_assert(offsetof(OverlappedSlot, ov) == 0, "OVERLAPPED must be the first member of OverlappedSlot");

}  // namespace

IoUringStore::~IoUringStore() {
    close();
}

void IoUringStore::close() {
    for (void* h : handles_) {
        if (h != nullptr && h != INVALID_HANDLE_VALUE) {
            ::CloseHandle(static_cast<HANDLE>(h));
        }
    }
    handles_.clear();
    completed_.clear();
    if (iocp_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(iocp_));
        iocp_ = nullptr;
    }
    if (bounce_pool_ != nullptr) {
        compat::aligned_free_bytes(bounce_pool_);
        bounce_pool_ = nullptr;
    }
    bounce_pool_bytes_ = 0;
    queue_depth_ = 0;
    timeout_ms_ = kDefaultTimeoutMs;
    direct_io_ = false;
    fallback_to_pread_ = false;
    pread_fallback_events_ = 0;
}

bool IoUringStore::init(const std::vector<std::string>& paths, uint32_t queue_depth, bool use_direct_io,
                        std::string& err) {
    close();
    if (paths.empty()) {
        err = "IoUringStore::init called with empty path list";
        return false;
    }
    if (queue_depth < 16) queue_depth = 16;

    timeout_ms_ = kDefaultTimeoutMs;
    if (const char* env_to = std::getenv("EXTENSA_IOURING_TIMEOUT_MS"); env_to && env_to[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env_to, &end, 10);
        if (end != env_to && *end == '\0') {
            timeout_ms_ = static_cast<uint32_t>(std::min<unsigned long>(v, 600000ul));
        }
    }

    HANDLE iocp = ::CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    if (iocp == nullptr) {
        err = "CreateIoCompletionPort failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    iocp_ = static_cast<void*>(iocp);

    auto open_all = [&](bool direct, bool& rejected_direct) -> bool {
        rejected_direct = false;
        const DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS |
                            (direct ? FILE_FLAG_NO_BUFFERING : 0u);
        handles_.reserve(paths.size());
        for (size_t i = 0; i < paths.size(); ++i) {
            HANDLE h = ::CreateFileA(paths[i].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                     OPEN_EXISTING, flags, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                const DWORD gle = ::GetLastError();
                if (direct && (gle == ERROR_INVALID_PARAMETER || gle == ERROR_NOT_SUPPORTED)) {
                    rejected_direct = true;
                    return false;
                }
                err = "IoUringStore CreateFileA(" + paths[i] + ") failed: " + compat::win32_error_string(gle);
                return false;
            }
            if (::CreateIoCompletionPort(h, iocp, static_cast<ULONG_PTR>(i), 0) == nullptr) {
                const DWORD gle = ::GetLastError();
                ::CloseHandle(h);
                err = "CreateIoCompletionPort(associate " + paths[i] + ") failed: " + compat::win32_error_string(gle);
                return false;
            }
            handles_.push_back(static_cast<void*>(h));
        }
        return true;
    };

    bool actual_direct = use_direct_io;
    bool rejected_direct = false;
    if (!open_all(actual_direct, rejected_direct)) {
        if (rejected_direct && actual_direct) {
            for (void* h : handles_) {
                if (h != nullptr && h != INVALID_HANDLE_VALUE) ::CloseHandle(static_cast<HANDLE>(h));
            }
            handles_.clear();
            actual_direct = false;
            if (!open_all(false, rejected_direct)) {
                close();
                return false;
            }
        } else {
            close();
            return false;
        }
    }

    queue_depth_ = queue_depth;
    direct_io_ = actual_direct;
    completed_.assign(queue_depth_, 0u);

    if (direct_io_) {
        bounce_pool_bytes_ = static_cast<size_t>(queue_depth_) * kMaxBounceBytes;
        void* p = compat::aligned_alloc_bytes(kBlockAlign, bounce_pool_bytes_);
        if (p == nullptr) {
            err = "aligned_alloc_bytes failed for IoUringStore FILE_FLAG_NO_BUFFERING bounce pool";
            close();
            return false;
        }
        bounce_pool_ = static_cast<uint8_t*>(p);
    }
    return true;
}

bool IoUringStore::pread_one(const IoReadReq& r, std::string& err) const {
    EXTENSA_ASSERT(r.file_index < handles_.size());
    EXTENSA_ASSERT(r.dst != nullptr);
    if (r.nbytes == 0) return true;

    HANDLE h = static_cast<HANDLE>(handles_[r.file_index]);
    HANDLE ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        err = "CreateEventA failed for sync fallback: " + compat::win32_error_string(::GetLastError());
        return false;
    }

    // Setting low bit of OVERLAPPED.hEvent suppresses posting to the associated IOCP.
    OVERLAPPED ov{};
    ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | 1u);

    if (direct_io_) {
        const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
        const uint64_t aligned_end =
            (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const DWORD read_len = static_cast<DWORD>(aligned_end - aligned_off);
        EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "direct sync fallback read exceeds bounce slot size");

        alignas(kBlockAlign) uint8_t aligned_buf[kMaxBounceBytes];
        ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);

        const BOOL ok = ::ReadFile(h, aligned_buf, read_len, nullptr, &ov);
        if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
            const DWORD gle = ::GetLastError();
            ::CloseHandle(ev);
            err = "direct sync ReadFile fallback failed: " + compat::win32_error_string(gle);
            return false;
        }
        DWORD xfer = 0;
        if (!::GetOverlappedResult(h, &ov, &xfer, TRUE)) {
            const DWORD gle = ::GetLastError();
            ::CloseHandle(ev);
            err = "direct sync GetOverlappedResult failed: " + compat::win32_error_string(gle);
            return false;
        }
        ::CloseHandle(ev);
        if (static_cast<uint64_t>(xfer) < head_skip + r.nbytes) {
            err = "short direct sync fallback read";
            return false;
        }
        std::memcpy(r.dst, aligned_buf + head_skip, r.nbytes);
        return true;
    }

    ov.Offset = static_cast<DWORD>(r.file_offset & 0xFFFFFFFFull);
    ov.OffsetHigh = static_cast<DWORD>(r.file_offset >> 32);
    const BOOL ok = ::ReadFile(h, r.dst, static_cast<DWORD>(r.nbytes), nullptr, &ov);
    if (!ok && ::GetLastError() != ERROR_IO_PENDING) {
        const DWORD gle = ::GetLastError();
        ::CloseHandle(ev);
        err = "buffered sync ReadFile fallback failed: " + compat::win32_error_string(gle);
        return false;
    }
    DWORD xfer = 0;
    if (!::GetOverlappedResult(h, &ov, &xfer, TRUE)) {
        const DWORD gle = ::GetLastError();
        ::CloseHandle(ev);
        err = "buffered sync GetOverlappedResult failed: " + compat::win32_error_string(gle);
        return false;
    }
    ::CloseHandle(ev);
    if (static_cast<uint32_t>(xfer) != r.nbytes) {
        err = "short buffered sync fallback read";
        return false;
    }
    return true;
}

bool IoUringStore::read_batch_pread(const IoReadReq* reqs, size_t count, std::string& err) const {
    for (size_t i = 0; i < count; ++i) {
        if (!pread_one(reqs[i], err)) return false;
    }
    return true;
}

bool IoUringStore::read_batch(const IoReadReq* reqs, size_t count, std::string& err) {
    EXTENSA_ASSERT(iocp_ != nullptr || fallback_to_pread_);
    if (count == 0) return true;
    if (fallback_to_pread_) {
        return read_batch_pread(reqs, count, err);
    }
    if (timeout_ms_ == 0u) {
        fallback_to_pread_ = true;
        ++pread_fallback_events_;
        return read_batch_pread(reqs, count, err);
    }

    HANDLE iocp = static_cast<HANDLE>(iocp_);
    std::vector<OverlappedSlot> slots(queue_depth_);
    std::vector<OVERLAPPED_ENTRY> entries(queue_depth_);

    auto drain_inflight = [&](size_t inflight) {
        if (inflight == 0) return;
        for (void* h : handles_) {
            if (h != nullptr && h != INVALID_HANDLE_VALUE) {
                (void) ::CancelIoEx(static_cast<HANDLE>(h), nullptr);
            }
        }
        size_t drained = 0;
        while (drained < inflight) {
            ULONG removed = 0;
            if (!::GetQueuedCompletionStatusEx(iocp, entries.data(),
                                               static_cast<ULONG>(inflight - drained),
                                               &removed, kDefaultTimeoutMs, FALSE) ||
                removed == 0) {
                break;
            }
            drained += removed;
        }
    };

    size_t offset = 0;
    while (offset < count) {
        const size_t batch = std::min(count - offset, static_cast<size_t>(queue_depth_));
        std::fill(completed_.begin(), completed_.begin() + static_cast<ptrdiff_t>(batch), uint8_t{0});
        size_t submitted = 0;

        for (size_t i = 0; i < batch; ++i) {
            const auto& r = reqs[offset + i];
            EXTENSA_ASSERT(r.file_index < handles_.size());
            EXTENSA_ASSERT(r.dst != nullptr);

            OverlappedSlot& slot = slots[i];
            slot.ov = OVERLAPPED{};
            slot.req_idx = offset + i;

            void* read_buf = nullptr;
            uint64_t read_off = 0;
            uint32_t read_len = 0;

            if (direct_io_) {
                const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
                const uint64_t aligned_end =
                    (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                read_len = static_cast<uint32_t>(aligned_end - aligned_off);
                EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "direct I/O read exceeds bounce slot size");

                uint8_t* bslot = bounce_pool_ + i * kMaxBounceBytes;
                slot.head_skip = head_skip;
                slot.expected_read = read_len;
                slot.bounce_ptr = bslot;
                read_buf = bslot;
                read_off = aligned_off;
            } else {
                slot.head_skip = 0;
                slot.expected_read = r.nbytes;
                slot.bounce_ptr = nullptr;
                read_buf = r.dst;
                read_off = r.file_offset;
                read_len = r.nbytes;
            }

            slot.ov.Offset = static_cast<DWORD>(read_off & 0xFFFFFFFFull);
            slot.ov.OffsetHigh = static_cast<DWORD>(read_off >> 32);

            HANDLE h = static_cast<HANDLE>(handles_[r.file_index]);
            const BOOL ok = ::ReadFile(h, read_buf, static_cast<DWORD>(read_len), nullptr, &slot.ov);
            if (!ok) {
                const DWORD gle = ::GetLastError();
                if (gle != ERROR_IO_PENDING) {
                    err = "IOCP ReadFile failed: " + compat::win32_error_string(gle);
                    drain_inflight(submitted);
                    return false;
                }
            }
            // Note: without FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, both synchronous TRUE and
            // ERROR_IO_PENDING post a completion packet to the IOCP.
            ++submitted;
        }

        size_t completed = 0;
        bool batch_ok = true;
        while (completed < submitted) {
            ULONG removed = 0;
            const BOOL gq_ok = ::GetQueuedCompletionStatusEx(
                iocp, entries.data(), static_cast<ULONG>(submitted - completed),
                &removed, static_cast<DWORD>(timeout_ms_), FALSE);
            if (!gq_ok) {
                const DWORD gle = ::GetLastError();
                drain_inflight(submitted - completed);
                if (gle == WAIT_TIMEOUT && batch_ok) {
                    fallback_to_pread_ = true;
                    ++pread_fallback_events_;
                    for (size_t i = 0; i < batch; ++i) {
                        if (!completed_[i]) {
                            if (!pread_one(reqs[offset + i], err)) return false;
                        }
                    }
                    return read_batch_pread(reqs + offset + batch, count - (offset + batch), err);
                }
                if (batch_ok) {
                    err = "GetQueuedCompletionStatusEx failed: " + compat::win32_error_string(gle);
                }
                return false;
            }
            for (ULONG e = 0; e < removed; ++e) {
                OVERLAPPED* lpov = entries[e].lpOverlapped;
                ++completed;
                if (lpov == nullptr) {
                    if (batch_ok) {
                        err = "IOCP returned null OVERLAPPED pointer";
                        batch_ok = false;
                    }
                    continue;
                }
                auto* slot = reinterpret_cast<OverlappedSlot*>(lpov);
                const size_t slot_idx = static_cast<size_t>(slot - slots.data());
                const auto& r = reqs[slot->req_idx];
                HANDLE h = static_cast<HANDLE>(handles_[r.file_index]);

                DWORD xfer = 0;
                if (!::GetOverlappedResult(h, lpov, &xfer, FALSE)) {
                    const DWORD gle = ::GetLastError();
                    if (batch_ok) {
                        err = "IOCP overlapped read failed: " + compat::win32_error_string(gle);
                        batch_ok = false;
                    }
                    continue;
                }
                if (direct_io_) {
                    if (static_cast<uint64_t>(xfer) < slot->head_skip + r.nbytes) {
                        if (batch_ok) {
                            err = "short direct IOCP read";
                            batch_ok = false;
                        }
                        continue;
                    }
                    std::memcpy(r.dst, slot->bounce_ptr + slot->head_skip, r.nbytes);
                } else if (static_cast<uint32_t>(xfer) != r.nbytes) {
                    if (batch_ok) {
                        err = "short buffered IOCP read";
                        batch_ok = false;
                    }
                    continue;
                }
                if (slot_idx < batch) completed_[slot_idx] = 1u;
            }
        }
        if (!batch_ok) return false;
        offset += batch;
    }
    return true;
}

}  // namespace extensa

#else  // !_WIN32 (Linux liburing with timeout + pread fallback — untouched)

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <unistd.h>

namespace extensa {

IoUringStore::~IoUringStore() {
    close();
}

void IoUringStore::close() {
    if (ring_ != nullptr) {
        io_uring_queue_exit(ring_);
        delete ring_;
        ring_ = nullptr;
    }
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
    fds_.clear();
    pending_.clear();
    completed_.clear();
    if (bounce_pool_ != nullptr) {
        std::free(bounce_pool_);
        bounce_pool_ = nullptr;
    }
    bounce_pool_bytes_ = 0;
    queue_depth_ = 0;
    timeout_ms_ = kDefaultTimeoutMs;
    direct_io_ = false;
    fallback_to_pread_ = false;
    pread_fallback_events_ = 0;
}

bool IoUringStore::init(const std::vector<std::string>& paths, uint32_t queue_depth, bool use_direct_io,
                        std::string& err) {
    close();
    if (paths.empty()) {
        err = "IoUringStore::init called with empty path list";
        return false;
    }
    if (queue_depth < 16) queue_depth = 16;

    timeout_ms_ = kDefaultTimeoutMs;
    if (const char* env_to = std::getenv("EXTENSA_IOURING_TIMEOUT_MS"); env_to && env_to[0] != '\0') {
        char* end = nullptr;
        const unsigned long v = std::strtoul(env_to, &end, 10);
        if (end != env_to && *end == '\0') {
            timeout_ms_ = static_cast<uint32_t>(std::min<unsigned long>(v, 600000ul));
        }
    }

    int flags = O_RDONLY | (use_direct_io ? O_DIRECT : 0);
    fds_.reserve(paths.size());
    bool actual_direct = use_direct_io;
    for (const auto& p : paths) {
        int fd = ::open(p.c_str(), flags);
        if (fd < 0 && use_direct_io && (errno == EINVAL || errno == EPERM)) {
            // Filesystem (e.g. tmpfs) rejected O_DIRECT; fall back cleanly to buffered io_uring.
            actual_direct = false;
            flags = O_RDONLY;
            fd = ::open(p.c_str(), flags);
        }
        if (fd < 0) {
            err = "IoUringStore open(" + p + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        fds_.push_back(fd);
    }

    ring_ = new io_uring{};
    const int rc = io_uring_queue_init(queue_depth, ring_, 0);
    if (rc < 0) {
        delete ring_;
        ring_ = nullptr;
        err = std::string("io_uring_queue_init failed: ") + std::strerror(-rc);
        close();
        return false;
    }
    queue_depth_ = queue_depth;
    direct_io_ = actual_direct;
    pending_.resize(queue_depth_);
    completed_.assign(queue_depth_, 0u);

    if (direct_io_) {
        bounce_pool_bytes_ = static_cast<size_t>(queue_depth_) * kMaxBounceBytes;
        void* p = nullptr;
        if (::posix_memalign(&p, kBlockAlign, bounce_pool_bytes_) != 0 || p == nullptr) {
            err = "posix_memalign failed for IoUringStore O_DIRECT bounce pool";
            close();
            return false;
        }
        bounce_pool_ = static_cast<uint8_t*>(p);
    }
    return true;
}

bool IoUringStore::pread_one(const IoReadReq& r, std::string& err) const {
    EXTENSA_ASSERT(r.file_index < fds_.size());
    EXTENSA_ASSERT(r.dst != nullptr);
    if (r.nbytes == 0) return true;

    const int fd = fds_[r.file_index];
    if (direct_io_) {
        const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
        const uint64_t aligned_end =
            (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
        const size_t read_len = static_cast<size_t>(aligned_end - aligned_off);
        EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "O_DIRECT pread fallback exceeds bounce slot size");

        alignas(kBlockAlign) uint8_t aligned_buf[kMaxBounceBytes];
        size_t got = 0;
        const size_t need = head_skip + r.nbytes;
        while (got < need) {
            const ssize_t n =
                ::pread(fd, aligned_buf + got, read_len - got, static_cast<off_t>(aligned_off + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                err = std::string("O_DIRECT pread fallback failed: ") + std::strerror(errno);
                return false;
            }
            if (n == 0) break;
            got += static_cast<size_t>(n);
        }
        if (got < need) {
            err = "short O_DIRECT pread fallback read";
            return false;
        }
        std::memcpy(r.dst, aligned_buf + head_skip, r.nbytes);
        return true;
    }

    auto* dst_bytes = static_cast<uint8_t*>(r.dst);
    size_t got = 0;
    while (got < r.nbytes) {
        const ssize_t n =
            ::pread(fd, dst_bytes + got, r.nbytes - got, static_cast<off_t>(r.file_offset + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("pread fallback failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "short buffered pread fallback read";
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

bool IoUringStore::read_batch_pread(const IoReadReq* reqs, size_t count, std::string& err) const {
    for (size_t i = 0; i < count; ++i) {
        if (!pread_one(reqs[i], err)) return false;
    }
    return true;
}

bool IoUringStore::read_batch(const IoReadReq* reqs, size_t count, std::string& err) {
    EXTENSA_ASSERT(ring_ != nullptr || fallback_to_pread_);
    if (count == 0) return true;
    if (fallback_to_pread_) {
        return read_batch_pread(reqs, count, err);
    }

    size_t offset = 0;
    while (offset < count) {
        const size_t batch = std::min(count - offset, static_cast<size_t>(queue_depth_));
        std::memset(completed_.data(), 0, batch);

        for (size_t i = 0; i < batch; ++i) {
            const auto& r = reqs[offset + i];
            EXTENSA_ASSERT(r.file_index < fds_.size());
            EXTENSA_ASSERT(r.dst != nullptr);

            if (direct_io_) {
                const uint64_t aligned_off = r.file_offset & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                const size_t head_skip = static_cast<size_t>(r.file_offset - aligned_off);
                const uint64_t aligned_end =
                    (r.file_offset + r.nbytes + kBlockAlign - 1) & ~(static_cast<uint64_t>(kBlockAlign) - 1);
                const uint32_t read_len = static_cast<uint32_t>(aligned_end - aligned_off);
                EXTENSA_ASSERT_MSG(read_len <= kMaxBounceBytes, "O_DIRECT read exceeds bounce slot size");

                uint8_t* slot = bounce_pool_ + i * kMaxBounceBytes;
                pending_[i] = {offset + i, head_skip, read_len, slot};
                if (timeout_ms_ > 0u) {
                    io_uring_sqe* sqe = io_uring_get_sqe(ring_);
                    if (!sqe) {
                        err = "io_uring_get_sqe returned null";
                        return false;
                    }
                    io_uring_prep_read(sqe, fds_[r.file_index], slot, read_len, aligned_off);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(i));
                }
            } else {
                pending_[i] = {offset + i, 0, r.nbytes, nullptr};
                if (timeout_ms_ > 0u) {
                    io_uring_sqe* sqe = io_uring_get_sqe(ring_);
                    if (!sqe) {
                        err = "io_uring_get_sqe returned null";
                        return false;
                    }
                    io_uring_prep_read(sqe, fds_[r.file_index], r.dst, r.nbytes, r.file_offset);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(i));
                }
            }
        }

        if (timeout_ms_ > 0u) {
            const int sub = io_uring_submit(ring_);
            if (sub < 0) {
                err = std::string("io_uring_submit failed: ") + std::strerror(-sub);
                return false;
            }
        }

        for (size_t done = 0; done < batch; ++done) {
            io_uring_cqe* cqe = nullptr;
            int rc = io_uring_peek_cqe(ring_, &cqe);
            if (rc == -EAGAIN) {
                __kernel_timespec ts{};
                if (timeout_ms_ == 0u) {
                    ts.tv_sec = 0;
                    ts.tv_nsec = 1;
                } else {
                    ts.tv_sec = static_cast<long long>(timeout_ms_ / 1000u);
                    ts.tv_nsec = static_cast<long long>((timeout_ms_ % 1000u) * 1000000ull);
                }
                rc = io_uring_wait_cqe_timeout(ring_, &cqe, &ts);
                if (rc == -EINTR) {
                    const auto deadline =
                        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);
                    while (rc == -EINTR) {
                        const auto now = std::chrono::steady_clock::now();
                        if (now >= deadline) {
                            rc = -ETIME;
                            break;
                        }
                        const auto rem_ns =
                            std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
                        ts.tv_sec = static_cast<long long>(rem_ns / 1000000000ll);
                        ts.tv_nsec = static_cast<long long>(rem_ns % 1000000000ll);
                        rc = io_uring_wait_cqe_timeout(ring_, &cqe, &ts);
                    }
                }
            }

            if (rc == -ETIME) {
                // Tear down the stalled ring before pread() so kernel async SQEs are cancelled first
                // and stale CQEs can never corrupt future batches.
                io_uring_queue_exit(ring_);
                delete ring_;
                ring_ = nullptr;
                fallback_to_pread_ = true;
                ++pread_fallback_events_;
                std::fprintf(stderr,
                             "[extensa] io_uring wait timed out after %u ms (%zu/%zu CQEs done); "
                             "falling back to pread()\n",
                             timeout_ms_, done, batch);
                for (size_t i = 0; i < batch; ++i) {
                    if (!completed_[i]) {
                        if (!pread_one(reqs[pending_[i].req_idx], err)) return false;
                    }
                }
                return read_batch_pread(reqs + offset + batch, count - (offset + batch), err);
            }

            if (rc < 0) {
                err = std::string("io_uring_wait_cqe_timeout failed: ") + std::strerror(-rc);
                return false;
            }
            const uint64_t slot_idx = io_uring_cqe_get_data64(cqe);
            const int32_t res = cqe->res;
            io_uring_cqe_seen(ring_, cqe);

            if (res < 0) {
                err = std::string("io_uring read failed: ") + std::strerror(-res);
                return false;
            }
            if (slot_idx >= batch) {
                err = "io_uring returned out-of-range CQE slot index";
                return false;
            }
            const auto& p = pending_[slot_idx];
            const auto& r = reqs[p.req_idx];
            if (direct_io_) {
                if (static_cast<uint64_t>(res) < p.head_skip + r.nbytes) {
                    err = "short O_DIRECT io_uring read";
                    return false;
                }
                std::memcpy(r.dst, p.bounce_ptr + p.head_skip, r.nbytes);
            } else if (static_cast<uint32_t>(res) != r.nbytes) {
                err = "short buffered io_uring read";
                return false;
            }
            completed_[slot_idx] = 1u;
        }
        offset += batch;
    }
    return true;
}

}  // namespace extensa

#endif  // _WIN32
