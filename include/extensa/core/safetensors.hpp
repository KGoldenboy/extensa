#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace extensa {

enum class DType : uint8_t {
    BF16 = 0,
    F16 = 1,
    F32 = 2,
    F8_E4M3 = 3,
    U8 = 4,
    I8 = 5,
    I32 = 6,
    I64 = 7,
    UNKNOWN = 255,
};

const char* dtype_name(DType dt);
size_t dtype_bytes(DType dt);
DType parse_dtype(std::string_view s);

struct TensorInfo {
    std::string name;
    DType dtype{DType::UNKNOWN};
    std::vector<int64_t> shape;
    uint32_t shard_index{0};
    uint64_t file_offset{0};  // Absolute byte offset in shard file (including 8 + header_len)
    uint64_t nbytes{0};

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return shape.empty() ? 1 : n;
    }
};

struct ShardMapping {
    std::string path;
#ifdef _WIN32
    void* file_handle{nullptr};
    void* mapping_handle{nullptr};
#else
    int fd{-1};
#endif
    uint64_t file_size{0};
    uint64_t data_base_offset{0};
    const uint8_t* mapped{nullptr};  // Only mapped on demand or when map_data=true
};

class SafeTensorsArchive {
public:
    SafeTensorsArchive() = default;
    ~SafeTensorsArchive();

    SafeTensorsArchive(const SafeTensorsArchive&) = delete;
    SafeTensorsArchive& operator=(const SafeTensorsArchive&) = delete;

    // Scans all model-*.safetensors (or model.safetensors) headers in model_dir.
    // Does NOT map file bodies into virtual address space until map_shard() is called.
    bool open(const std::string& model_dir, std::string& err);
    void close();

    // Lazily mmap a shard read-only (MADV_SEQUENTIAL). Safe to call repeatedly.
    bool map_shard(uint32_t shard_index, std::string& err);
    void unmap_shard(uint32_t shard_index);

    const TensorInfo* find(std::string_view name) const;
    const uint8_t* tensor_ptr(const TensorInfo& t, std::string& err);

    // Direct pread into dst (useful for tiny tensors without mmap'ing a whole 5 GB shard).
    bool read_tensor(const TensorInfo& t, void* dst, std::string& err) const;

    const std::vector<ShardMapping>& shards() const { return shards_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    uint64_t total_tensor_bytes() const { return total_tensor_bytes_; }

private:
    std::vector<ShardMapping> shards_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string_view, uint32_t> index_;
    uint64_t total_tensor_bytes_{0};
};

}  // namespace extensa
