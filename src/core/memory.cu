#include "extensa/core/memory.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa {

namespace {
bool check_cuda(cudaError_t st, const char* op, std::string& err) {
    if (st == cudaSuccess) return true;
    err = std::string(op) + " failed: " + cudaGetErrorString(st);
    return false;
}
}  // namespace

bool query_device_info(int device_id, DeviceInfo& out, std::string& err) {
    int count = 0;
    if (!check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err)) return false;
    if (device_id < 0 || device_id >= count) {
        err = "invalid CUDA device id " + std::to_string(device_id) + " (count=" + std::to_string(count) + ")";
        return false;
    }
    if (!check_cuda(cudaSetDevice(device_id), "cudaSetDevice", err)) return false;

    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties", err)) return false;

    size_t free_b = 0, total_b = 0;
    if (!check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;

    out.device_id = device_id;
    out.name = prop.name;
    out.cc_major = prop.major;
    out.cc_minor = prop.minor;
    out.sm_count = prop.multiProcessorCount;
    out.vram_total_bytes = static_cast<uint64_t>(total_b);
    out.vram_free_bytes = static_cast<uint64_t>(free_b);
    out.l2_cache_bytes = static_cast<uint64_t>(prop.l2CacheSize);
    out.max_persisting_l2_bytes = static_cast<uint64_t>(prop.persistingL2CacheMaxSize);
    out.pcie_gen = 0;
    out.pcie_width = 0;
    return true;
}

bool query_vram_usage(uint64_t& free_bytes, uint64_t& total_bytes, std::string& err) {
    size_t f = 0, t = 0;
    if (!check_cuda(cudaMemGetInfo(&f, &t), "cudaMemGetInfo", err)) return false;
    free_bytes = static_cast<uint64_t>(f);
    total_bytes = static_cast<uint64_t>(t);
    return true;
}

VramArena::~VramArena() { release(); }

bool VramArena::init(uint64_t capacity_bytes, std::string& err) {
    release();
    capacity_bytes = align_up(capacity_bytes, 256);
    void* p = nullptr;
    if (!check_cuda(cudaMalloc(&p, capacity_bytes), "cudaMalloc(VramArena)", err)) return false;
    base_ = static_cast<uint8_t*>(p);
    capacity_ = capacity_bytes;
    used_ = 0;
    return true;
}

void VramArena::release() {
    if (base_ != nullptr) {
        cudaFree(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    used_ = 0;
}

void* VramArena::alloc(uint64_t bytes, uint64_t alignment) {
    EXTENSA_ASSERT(alignment >= 1 && (alignment & (alignment - 1)) == 0);
    const uint64_t off = align_up(used_, alignment);
    EXTENSA_ASSERT_MSG(off + bytes <= capacity_, "VramArena out of capacity");
    used_ = off + bytes;
    return base_ + off;
}

HostMemInfo query_host_mem_info() {
    HostMemInfo info{};
    compat::query_host_mem_bytes(info.total_bytes, info.available_bytes, info.swap_free_bytes);
    return info;
}

uint64_t query_host_mem_available() {
    return query_host_mem_info().available_bytes;
}

PinnedArena::~PinnedArena() { release(); }

bool PinnedArena::init(uint64_t capacity_bytes, bool gpu_mapped, std::string& err, uint64_t ram_headroom_bytes) {
    release();
    capacity_bytes = align_up(capacity_bytes, 4096);
    const uint64_t mem_avail = query_host_mem_available();
    const bool try_pin = (mem_avail == 0) || (mem_avail >= capacity_bytes + ram_headroom_bytes);

    if (try_pin) {
        // Stage 5A: On large host arenas (>= 4 MiB), prefer 2 MiB THP-backed posix_memalign + madvise(MADV_HUGEPAGE)
        // + touch + cudaHostRegister so CPU MoE gets 512x fewer dTLB misses (8,650 2 MiB pages vs 4.5M 4 KB pages)!
        const bool disable_thp_pin = (std::getenv("EXTENSA_DISABLE_THP_PIN") != nullptr &&
                                      std::atoi(std::getenv("EXTENSA_DISABLE_THP_PIN")) != 0);
        if (!disable_thp_pin && capacity_bytes >= (4ull << 20)) {
            const uint64_t aligned_cap = align_up(capacity_bytes, 2ull << 20);
            void* p = compat::aligned_alloc_bytes(2ull << 20, aligned_cap);
            if (p != nullptr) {
                compat::advise_hugepage(p, aligned_cap);
                // Fault 1 byte per 2 MiB stride in parallel BEFORE cudaHostRegister so Linux allocates true 2 MiB hugepages fast!
                const uint64_t n_pages = aligned_cap >> 21;
                const uint32_t nt = (n_pages >= 64u) ? 8u : 1u;
                auto* bytes = static_cast<volatile uint8_t*>(p);
                if (nt == 1u) {
                    for (uint64_t i = 0; i < n_pages; ++i) bytes[i << 21] = 0;
                } else {
                    std::vector<std::thread> ts;
                    ts.reserve(nt);
                    for (uint32_t ti = 0; ti < nt; ++ti) {
                        const uint64_t b0 = (n_pages * ti) / nt;
                        const uint64_t b1 = (n_pages * (ti + 1u)) / nt;
                        ts.emplace_back([bytes, b0, b1]() {
                            for (uint64_t i = b0; i < b1; ++i) bytes[i << 21] = 0;
                        });
                    }
                    for (auto& t : ts) t.join();
                }
                const unsigned int rflags = gpu_mapped ? cudaHostRegisterMapped : cudaHostRegisterDefault;
                if (cudaHostRegister(p, aligned_cap, rflags) == cudaSuccess) {
                    host_base_ = static_cast<uint8_t*>(p);
                    capacity_ = aligned_cap;
                    pinned_ = true;
                    registered_ = true;
                    if (gpu_mapped) {
                        void* dp = nullptr;
                        if (cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess) {
                            dev_base_ = static_cast<uint8_t*>(dp);
                        }
                    }
                    return true;
                }
                (void) cudaGetLastError();
                compat::aligned_free_bytes(p);
            }
        }

        void* p = nullptr;
        const unsigned int flags = gpu_mapped ? cudaHostAllocMapped : cudaHostAllocDefault;
        if (cudaHostAlloc(&p, capacity_bytes, flags) == cudaSuccess && p != nullptr) {
            host_base_ = static_cast<uint8_t*>(p);
            capacity_ = capacity_bytes;
            pinned_ = true;
            registered_ = false;
            if (gpu_mapped) {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess) {
                    dev_base_ = static_cast<uint8_t*>(dp);
                }
            }
            return true;
        }
        (void) cudaGetLastError();  // Clear CUDA error before pageable fallback
    }

    // Laptop-safe fallback: 2 MiB-aligned THP host RAM (huge pages cut CPU TLB misses on 17.6 GiB expert arena!).
    void* p = compat::aligned_alloc_bytes(2ull << 20, capacity_bytes);
    if (p == nullptr) {
        p = compat::aligned_alloc_bytes(4096, capacity_bytes);
        if (p == nullptr) {
            err = "aligned_alloc_bytes failed for host expert arena (" + std::to_string(capacity_bytes >> 20) + " MiB)";
            return false;
        }
    } else {
        compat::advise_hugepage(p, capacity_bytes);
    }
    host_base_ = static_cast<uint8_t*>(p);
    dev_base_ = nullptr;
    capacity_ = capacity_bytes;
    pinned_ = false;
    registered_ = false;
    return true;
}

#ifndef _WIN32
bool PinnedArena::init_file_backed(const std::string& path, uint64_t file_offset, uint64_t capacity_bytes,
                                   MapAdvice advice, std::string& err) {
    release();
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || file_offset % static_cast<uint64_t>(page) != 0 || capacity_bytes == 0) {
        err = "expert store offset is not page aligned";
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open expert store " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0 ||
        file_offset > static_cast<uint64_t>(st.st_size) ||
        capacity_bytes > static_cast<uint64_t>(st.st_size) - file_offset) {
        ::close(fd);
        err = "expert store " + path + " is truncated";
        return false;
    }
    void* p = ::mmap(nullptr, capacity_bytes, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(file_offset));
    const int map_errno = errno;
    ::close(fd);  // the mapping keeps the file referenced
    if (p == MAP_FAILED) {
        err = "mmap(expert store " + path + ") failed: " + std::strerror(map_errno);
        return false;
    }
    const int madv = advice == MapAdvice::Random       ? MADV_RANDOM
                     : advice == MapAdvice::Sequential ? MADV_SEQUENTIAL
                                                       : MADV_NORMAL;
    (void) ::madvise(p, capacity_bytes, madv);
    host_base_ = static_cast<uint8_t*>(p);
    dev_base_ = nullptr;
    capacity_ = capacity_bytes;
    pinned_ = false;
    registered_ = false;
    file_backed_ = true;
    return true;
}

void PinnedArena::advise_willneed(uint64_t offset, uint64_t bytes) const {
    if (!file_backed_ || bytes == 0 || offset >= capacity_) return;
    const uint64_t begin = offset & ~4095ull;
    const uint64_t end = offset + std::min(bytes, capacity_ - offset);
    (void) ::madvise(host_base_ + begin, end - begin, MADV_WILLNEED);
}
#else
bool PinnedArena::init_file_backed(const std::string& path, uint64_t, uint64_t, MapAdvice, std::string& err) {
    release();
    err = "--expert-store mmap is not supported on Windows yet (cannot map " + path + ")";
    return false;
}

void PinnedArena::advise_willneed(uint64_t, uint64_t) const {}
#endif

void PinnedArena::release() {
    if (host_base_ != nullptr) {
        if (file_backed_) {
#ifndef _WIN32
            (void) ::munmap(host_base_, capacity_);
#endif
        } else if (registered_) {
            (void) cudaHostUnregister(host_base_);
            compat::aligned_free_bytes(host_base_);
        } else if (pinned_) {
            cudaFreeHost(host_base_);
        } else {
            compat::aligned_free_bytes(host_base_);
        }
        host_base_ = nullptr;
    }
    dev_base_ = nullptr;
    capacity_ = 0;
    pinned_ = false;
    registered_ = false;
    file_backed_ = false;
}

bool cuda_copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes, std::string& err) {
    return check_cuda(cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy(H2D)", err);
}

bool cuda_copy_d2h(void* dst_host, const void* src_dev, uint64_t bytes, std::string& err) {
    return check_cuda(cudaMemcpy(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(D2H)", err);
}

bool cuda_copy_h2d_async(void* dst_dev, const void* src_host, uint64_t bytes, void* stream, std::string& err) {
    return check_cuda(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice,
                                      static_cast<cudaStream_t>(stream)),
                      "cudaMemcpyAsync(H2D)", err);
}

bool cuda_copy_d2h_async(void* dst_host, const void* src_dev, uint64_t bytes, void* stream, std::string& err) {
    return check_cuda(cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost,
                                      static_cast<cudaStream_t>(stream)),
                      "cudaMemcpyAsync(D2H)", err);
}

bool cuda_copy_d2d_async(void* dst_dev, const void* src_dev, uint64_t bytes, void* stream, std::string& err) {
    return check_cuda(cudaMemcpyAsync(dst_dev, src_dev, bytes, cudaMemcpyDeviceToDevice,
                                      static_cast<cudaStream_t>(stream)),
                      "cudaMemcpyAsync(D2D)", err);
}

bool cuda_memset_zero(void* dst_dev, uint64_t bytes, std::string& err) {
    return check_cuda(cudaMemset(dst_dev, 0, bytes), "cudaMemset", err);
}

bool cuda_memset_zero_async(void* dst_dev, uint64_t bytes, void* stream, std::string& err) {
    return check_cuda(cudaMemsetAsync(dst_dev, 0, bytes, static_cast<cudaStream_t>(stream)),
                      "cudaMemsetAsync", err);
}

bool cuda_sync(std::string& err) {
    return check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize", err);
}

bool cuda_stream_create(void*& out_stream, std::string& err) {
    cudaStream_t s = nullptr;
    if (!check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate", err)) return false;
    out_stream = static_cast<void*>(s);
    return true;
}

void cuda_stream_destroy(void* stream) {
    if (stream != nullptr) {
        cudaStreamDestroy(static_cast<cudaStream_t>(stream));
    }
}

bool cuda_stream_sync(void* stream, std::string& err) {
    return check_cuda(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)), "cudaStreamSynchronize", err);
}

bool cuda_alloc_pinned_small(void*& out_host, uint64_t bytes, std::string& err) {
    out_host = nullptr;
    return check_cuda(cudaHostAlloc(&out_host, bytes, cudaHostAllocDefault), "cudaHostAlloc(small)", err);
}

bool cuda_alloc_pinned_mapped(void*& out_host, void*& out_dev, uint64_t bytes, std::string& err) {
    out_host = nullptr;
    out_dev = nullptr;
    if (!check_cuda(cudaHostAlloc(&out_host, bytes, cudaHostAllocMapped), "cudaHostAlloc(mapped)", err)) return false;
    if (!check_cuda(cudaHostGetDevicePointer(&out_dev, out_host, 0), "cudaHostGetDevicePointer", err)) {
        cudaFreeHost(out_host);
        out_host = nullptr;
        return false;
    }
    return true;
}

void cuda_free_pinned_small(void* host_ptr) {
    if (host_ptr != nullptr) {
        cudaFreeHost(host_ptr);
    }
}

bool cuda_event_create(void*& out_event, std::string& err) {
    cudaEvent_t ev = nullptr;
    if (!check_cuda(cudaEventCreate(&ev), "cudaEventCreate", err)) return false;
    out_event = static_cast<void*>(ev);
    return true;
}

bool cuda_event_create_disable_timing(void*& out_event, std::string& err) {
    cudaEvent_t ev = nullptr;
    if (!check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreateWithFlags", err)) return false;
    out_event = static_cast<void*>(ev);
    return true;
}

void cuda_event_destroy(void* event) {
    if (event != nullptr) cudaEventDestroy(static_cast<cudaEvent_t>(event));
}

bool cuda_event_record(void* event, void* stream, std::string& err) {
    return check_cuda(cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)),
                      "cudaEventRecord", err);
}

bool cuda_event_sync(void* event, std::string& err) {
    return check_cuda(cudaEventSynchronize(static_cast<cudaEvent_t>(event)), "cudaEventSynchronize", err);
}

bool cuda_event_query_ready(void* event) {
    return cudaEventQuery(static_cast<cudaEvent_t>(event)) == cudaSuccess;
}

float cuda_event_elapsed_ms(void* start_ev, void* end_ev) {
    float ms = 0.0f;
    cudaEventSynchronize(static_cast<cudaEvent_t>(end_ev));
    cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start_ev), static_cast<cudaEvent_t>(end_ev));
    return ms;
}

bool cuda_stream_wait_event(void* stream, void* event, std::string& err) {
    return check_cuda(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0),
                      "cudaStreamWaitEvent", err);
}

bool cuda_stream_begin_capture(void* stream, std::string& err) {
    return check_cuda(cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeRelaxed),
                      "cudaStreamBeginCapture", err);
}

bool cuda_stream_end_capture_instantiate(void* stream, void*& out_graph_exec, std::string& err) {
    out_graph_exec = nullptr;
    cudaGraph_t graph = nullptr;
    if (!check_cuda(cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph), "cudaStreamEndCapture", err)) {
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t st = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (!check_cuda(st, "cudaGraphInstantiate", err)) return false;
    out_graph_exec = static_cast<void*>(exec);
    return true;
}

bool cuda_graph_launch(void* graph_exec, void* stream, std::string& err) {
    return check_cuda(cudaGraphLaunch(static_cast<cudaGraphExec_t>(graph_exec), static_cast<cudaStream_t>(stream)),
                      "cudaGraphLaunch", err);
}

void cuda_graph_exec_destroy(void* graph_exec) {
    if (graph_exec != nullptr) {
        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph_exec));
    }
}

void cuda_device_reset() {
    cudaDeviceSynchronize();
    cudaDeviceReset();
}

}  // namespace extensa
