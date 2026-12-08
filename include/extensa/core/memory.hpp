#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa {

struct DeviceInfo {
    int device_id{0};
    std::string name;
    int cc_major{0};
    int cc_minor{0};
    int sm_count{0};
    uint64_t vram_total_bytes{0};
    uint64_t vram_free_bytes{0};
    uint64_t l2_cache_bytes{0};
    uint64_t max_persisting_l2_bytes{0};
    int pcie_gen{0};
    int pcie_width{0};
};

bool query_device_info(int device_id, DeviceInfo& out, std::string& err);
bool query_vram_usage(uint64_t& free_bytes, uint64_t& total_bytes, std::string& err);

inline constexpr uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + (a - 1)) & ~(a - 1);
}

// Monotonic 256-byte-aligned VRAM bump arena (owns one cudaMalloc slab).
class VramArena {
public:
    VramArena() = default;
    ~VramArena();

    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;

    bool init(uint64_t capacity_bytes, std::string& err);
    void release();

    void* alloc(uint64_t bytes, uint64_t alignment = 256);
    void reset() { used_ = 0; }

    uint8_t* base() const { return base_; }
    uint64_t capacity() const { return capacity_; }
    uint64_t used() const { return used_; }
    uint64_t remaining() const { return capacity_ - used_; }

private:
    uint8_t* base_{nullptr};
    uint64_t capacity_{0};
    uint64_t used_{0};
};

// madvise() hint for a file-backed PinnedArena (MADV_NORMAL / MADV_RANDOM / MADV_SEQUENTIAL).
enum class MapAdvice : uint8_t {
    Normal = 0,
    Random = 1,
    Sequential = 2,
};

// Host RAM arena for offloaded experts:
// Uses GPU-mapped page-locked RAM when MemAvailable comfortably exceeds capacity + headroom,
// and gracefully falls back to 4 KiB-aligned pageable RAM (never OOM-killing desktop apps).
class PinnedArena {
public:
    PinnedArena() = default;
    ~PinnedArena();

    PinnedArena(const PinnedArena&) = delete;
    PinnedArena& operator=(const PinnedArena&) = delete;

    bool init(uint64_t capacity_bytes, bool gpu_mapped, std::string& err, uint64_t ram_headroom_bytes = (2ull << 30));
    // Opt-in `--expert-store mmap`: read-only MAP_SHARED view of `capacity_bytes` at page-aligned `file_offset`
    // in a prebuilt expert store file. Never pinned or GPU-mapped: the page cache backs it instead of RAM + swap.
    // `advice` applies to the whole mapping. POSIX only: returns false with `err` set on Windows.
    bool init_file_backed(const std::string& path, uint64_t file_offset, uint64_t capacity_bytes, MapAdvice advice,
                          std::string& err);
    // File-backed only (no-op otherwise): start async readahead of [offset, offset + bytes) with MADV_WILLNEED,
    // for one-shot bulk reads such as warm-cache hydration.
    void advise_willneed(uint64_t offset, uint64_t bytes) const;
    void release();

    uint8_t* host_base() const { return host_base_; }
    uint8_t* dev_base() const { return dev_base_; }
    uint64_t capacity() const { return capacity_; }
    bool is_pinned() const { return pinned_; }
    bool is_thp_registered() const { return registered_; }
    bool is_file_backed() const { return file_backed_; }

private:
    uint8_t* host_base_{nullptr};
    uint8_t* dev_base_{nullptr};
    uint64_t capacity_{0};
    bool pinned_{false};
    bool registered_{false};
    bool file_backed_{false};
};

struct HostMemInfo {
    uint64_t total_bytes{0};
    uint64_t available_bytes{0};
    uint64_t swap_free_bytes{0};
};

HostMemInfo query_host_mem_info();
uint64_t query_host_mem_available();

// Simple synchronous & stream-async CUDA helpers for loader, runtime & tests.
bool cuda_copy_h2d(void* dst_dev, const void* src_host, uint64_t bytes, std::string& err);
bool cuda_copy_d2h(void* dst_host, const void* src_dev, uint64_t bytes, std::string& err);
bool cuda_copy_h2d_async(void* dst_dev, const void* src_host, uint64_t bytes, void* stream, std::string& err);
bool cuda_copy_d2h_async(void* dst_host, const void* src_dev, uint64_t bytes, void* stream, std::string& err);
bool cuda_copy_d2d_async(void* dst_dev, const void* src_dev, uint64_t bytes, void* stream, std::string& err);
bool cuda_memset_zero(void* dst_dev, uint64_t bytes, std::string& err);
bool cuda_memset_zero_async(void* dst_dev, uint64_t bytes, void* stream, std::string& err);
bool cuda_sync(std::string& err);
bool cuda_stream_create(void*& out_stream, std::string& err);
void cuda_stream_destroy(void* stream);
bool cuda_stream_sync(void* stream, std::string& err);
bool cuda_alloc_pinned_small(void*& out_host, uint64_t bytes, std::string& err);
bool cuda_alloc_pinned_mapped(void*& out_host, void*& out_dev, uint64_t bytes, std::string& err);
void cuda_free_pinned_small(void* host_ptr);
bool cuda_event_create(void*& out_event, std::string& err);
bool cuda_event_create_disable_timing(void*& out_event, std::string& err);
void cuda_event_destroy(void* event);
bool cuda_event_record(void* event, void* stream, std::string& err);
bool cuda_event_sync(void* event, std::string& err);
bool cuda_event_query_ready(void* event);
float cuda_event_elapsed_ms(void* start_ev, void* end_ev);
bool cuda_stream_wait_event(void* stream, void* event, std::string& err);
bool cuda_stream_begin_capture(void* stream, std::string& err);
bool cuda_stream_end_capture_instantiate(void* stream, void*& out_graph_exec, std::string& err);
bool cuda_graph_launch(void* graph_exec, void* stream, std::string& err);
void cuda_graph_exec_destroy(void* graph_exec);
void cuda_device_reset();

}  // namespace extensa
