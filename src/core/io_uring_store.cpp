#include "extensa/core/io_uring_store.hpp"

#include "extensa/core/assert.hpp"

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
