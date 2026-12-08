#include "extensa/core/safetensors.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/json.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#ifdef _WIN32
#include "extensa/core/win_compat.hpp"
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa {

namespace fs = std::filesystem;

#ifdef _WIN32
namespace {
bool win32_pread_exact(HANDLE h, void* dst, uint64_t nbytes, uint64_t offset, std::string& err) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < nbytes) {
        const uint64_t rem = nbytes - done;
        const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(rem, 1ull << 30));
        const uint64_t cur_off = offset + done;
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        DWORD got = 0;
        if (!::ReadFile(h, out + done, chunk, &got, &ov) || got == 0) {
            err = compat::win32_error_string(::GetLastError());
            return false;
        }
        done += static_cast<uint64_t>(got);
    }
    return true;
}
}  // namespace
#endif

const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::BF16: return "BF16";
        case DType::F16: return "F16";
        case DType::F32: return "F32";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::U8: return "U8";
        case DType::I8: return "I8";
        case DType::I32: return "I32";
        case DType::I64: return "I64";
        default: return "UNKNOWN";
    }
}

size_t dtype_bytes(DType dt) {
    switch (dt) {
        case DType::BF16:
        case DType::F16: return 2;
        case DType::F32:
        case DType::I32: return 4;
        case DType::I64: return 8;
        case DType::F8_E4M3:
        case DType::U8:
        case DType::I8: return 1;
        default: return 0;
    }
}

DType parse_dtype(std::string_view s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
    if (s == "I32") return DType::I32;
    if (s == "I64") return DType::I64;
    return DType::UNKNOWN;
}

SafeTensorsArchive::~SafeTensorsArchive() {
    close();
}

void SafeTensorsArchive::close() {
    for (auto& s : shards_) {
#ifdef _WIN32
        if (s.mapped != nullptr) {
            ::UnmapViewOfFile(s.mapped);
            s.mapped = nullptr;
        }
        if (s.mapping_handle != nullptr) {
            ::CloseHandle(static_cast<HANDLE>(s.mapping_handle));
            s.mapping_handle = nullptr;
        }
        if (s.file_handle != nullptr && s.file_handle != INVALID_HANDLE_VALUE) {
            ::CloseHandle(static_cast<HANDLE>(s.file_handle));
            s.file_handle = nullptr;
        }
#else
        if (s.mapped != nullptr) {
            ::munmap(const_cast<uint8_t*>(s.mapped), s.file_size);
            s.mapped = nullptr;
        }
        if (s.fd >= 0) {
            ::close(s.fd);
            s.fd = -1;
        }
#endif
    }
    shards_.clear();
    index_.clear();
    tensors_.clear();
    total_tensor_bytes_ = 0;
}

bool SafeTensorsArchive::open(const std::string& model_dir, std::string& err) {
    close();
    std::vector<std::string> files;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.ends_with(".safetensors")) {
            files.push_back(entry.path().string());
        }
    }
    if (ec) {
        err = "failed to list model directory " + model_dir + ": " + ec.message();
        return false;
    }
    if (files.empty()) {
        err = "no .safetensors files found in " + model_dir;
        return false;
    }
    std::sort(files.begin(), files.end());

    // First pass: parse all headers and collect TensorInfo without storing dangling string_views.
    for (uint32_t si = 0; si < files.size(); ++si) {
        uint64_t file_sz = 0;
        uint64_t hdr_len = 0;
        std::string hdr_str;
#ifdef _WIN32
        HANDLE h = ::CreateFileA(files[si].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "CreateFileA(" + files[si] + ") failed: " + compat::win32_error_string(::GetLastError());
            close();
            return false;
        }
        LARGE_INTEGER li{};
        if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
            err = "GetFileSizeEx(" + files[si] + ") failed: " + compat::win32_error_string(::GetLastError());
            ::CloseHandle(h);
            close();
            return false;
        }
        file_sz = static_cast<uint64_t>(li.QuadPart);
        std::string rerr;
        if (!win32_pread_exact(h, &hdr_len, sizeof(hdr_len), 0, rerr)) {
            err = "failed to read safetensors header length in " + files[si] + ": " + rerr;
            ::CloseHandle(h);
            close();
            return false;
        }
        if (file_sz < 8 || hdr_len == 0 || hdr_len > file_sz - 8ull) {
            err = "corrupt safetensors header length in " + files[si];
            ::CloseHandle(h);
            close();
            return false;
        }
        hdr_str.resize(hdr_len, '\0');
        if (!win32_pread_exact(h, hdr_str.data(), hdr_len, 8, rerr)) {
            err = "short read on safetensors header in " + files[si] + ": " + rerr;
            ::CloseHandle(h);
            close();
            return false;
        }
#else
        const int fd = ::open(files[si].c_str(), O_RDONLY);
        if (fd < 0) {
            err = "open(" + files[si] + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            err = "fstat(" + files[si] + ") failed: " + std::strerror(errno);
            ::close(fd);
            close();
            return false;
        }
        file_sz = static_cast<uint64_t>(st.st_size);
        if (::pread(fd, &hdr_len, sizeof(hdr_len), 0) != static_cast<ssize_t>(sizeof(hdr_len))) {
            err = "failed to read safetensors header length in " + files[si];
            ::close(fd);
            close();
            return false;
        }
        if (st.st_size < 8 || hdr_len == 0 || hdr_len > file_sz - 8ull) {
            err = "corrupt safetensors header length in " + files[si];
            ::close(fd);
            close();
            return false;
        }
        hdr_str.resize(hdr_len, '\0');
        size_t got = 0;
        while (got < hdr_len) {
            const ssize_t n = ::pread(fd, hdr_str.data() + got, hdr_len - got, static_cast<off_t>(8 + got));
            if (n <= 0) {
                err = "short read on safetensors header in " + files[si];
                ::close(fd);
                close();
                return false;
            }
            got += static_cast<size_t>(n);
        }
#endif

        const auto parsed = json::parse(hdr_str);
        if (!parsed.ok || !parsed.value.is_object()) {
            err = "JSON parse error in " + files[si] + ": " + parsed.error;
#ifdef _WIN32
            ::CloseHandle(h);
#else
            ::close(fd);
#endif
            close();
            return false;
        }

        ShardMapping sm;
        sm.path = files[si];
#ifdef _WIN32
        sm.file_handle = static_cast<void*>(h);
#else
        sm.fd = fd;
#endif
        sm.file_size = file_sz;
        sm.data_base_offset = 8 + hdr_len;
        shards_.push_back(std::move(sm));

        const uint64_t base = 8 + hdr_len;
        for (const auto& [name, val] : parsed.value.as_object()) {
            if (name == "__metadata__") continue;
            if (!val.is_object()) continue;
            const auto* dt_v = val.get("dtype");
            const auto* sh_v = val.get("shape");
            const auto* off_v = val.get("data_offsets");
            if (!dt_v || !sh_v || !off_v || !off_v->is_array() || off_v->as_array().size() != 2) {
                err = "malformed tensor entry '" + name + "' in " + files[si];
                close();
                return false;
            }
            const int64_t o0_s = off_v->as_array()[0].as_i64(-1);
            const int64_t o1_s = off_v->as_array()[1].as_i64(-1);
            const uint64_t o0 = static_cast<uint64_t>(o0_s);
            const uint64_t o1 = static_cast<uint64_t>(o1_s);
            if (o0_s < 0 || o1_s < 0 || o1 < o0 || o1 > file_sz - base) {
                err = "out-of-bounds data_offsets for '" + name + "' in " + files[si];
                close();
                return false;
            }
            TensorInfo ti;
            ti.name = name;
            ti.dtype = parse_dtype(dt_v->as_string_or(""));
            if (sh_v->is_array()) {
                ti.shape.reserve(sh_v->as_array().size());
                uint64_t elems = 1;
                for (const auto& d : sh_v->as_array()) {
                    const int64_t dim = d.as_i64(-1);
                    if (dim < 0 || (dim > 0 && elems > (UINT64_MAX / static_cast<uint64_t>(dim)))) {
                        err = "invalid/overflow tensor shape for '" + name + "' in " + files[si];
                        close();
                        return false;
                    }
                    elems *= static_cast<uint64_t>(dim);
                    ti.shape.push_back(dim);
                }
            }
            ti.shard_index = si;
            ti.file_offset = base + o0;
            ti.nbytes = o1 - o0;
            total_tensor_bytes_ += ti.nbytes;
            tensors_.push_back(std::move(ti));
        }
    }

    // Build string_view index AFTER tensors_ is finalized so views never dangle.
    index_.reserve(tensors_.size());
    for (uint32_t i = 0; i < tensors_.size(); ++i) {
        index_.emplace(tensors_[i].name, i);
    }
    return true;
}

bool SafeTensorsArchive::map_shard(uint32_t shard_index, std::string& err) {
    EXTENSA_ASSERT(shard_index < shards_.size());
    auto& s = shards_[shard_index];
    if (s.mapped != nullptr) return true;
#ifdef _WIN32
    HANDLE hm = ::CreateFileMappingA(static_cast<HANDLE>(s.file_handle), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hm == nullptr) {
        err = "CreateFileMappingA(" + s.path + ") failed: " + compat::win32_error_string(::GetLastError());
        return false;
    }
    void* p = ::MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (p == nullptr) {
        const DWORD gle = ::GetLastError();
        ::CloseHandle(hm);
        err = "MapViewOfFile(" + s.path + ") failed: " + compat::win32_error_string(gle);
        return false;
    }
    s.mapping_handle = static_cast<void*>(hm);
    s.mapped = static_cast<const uint8_t*>(p);
    return true;
#else
    void* p = ::mmap(nullptr, s.file_size, PROT_READ, MAP_PRIVATE, s.fd, 0);
    if (p == MAP_FAILED) {
        err = "mmap(" + s.path + ") failed: " + std::strerror(errno);
        return false;
    }
    ::madvise(p, s.file_size, MADV_SEQUENTIAL);
    ::madvise(p, s.file_size, MADV_WILLNEED);
    s.mapped = static_cast<const uint8_t*>(p);
    return true;
#endif
}

void SafeTensorsArchive::unmap_shard(uint32_t shard_index) {
    EXTENSA_ASSERT(shard_index < shards_.size());
    auto& s = shards_[shard_index];
#ifdef _WIN32
    if (s.mapped != nullptr) {
        ::UnmapViewOfFile(s.mapped);
        s.mapped = nullptr;
    }
    if (s.mapping_handle != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(s.mapping_handle));
        s.mapping_handle = nullptr;
    }
#else
    if (s.mapped != nullptr) {
        ::munmap(const_cast<uint8_t*>(s.mapped), s.file_size);
        s.mapped = nullptr;
    }
    if (s.fd >= 0) {
        (void) ::posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
}

const TensorInfo* SafeTensorsArchive::find(std::string_view name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors_[it->second];
}

const uint8_t* SafeTensorsArchive::tensor_ptr(const TensorInfo& t, std::string& err) {
    if (!map_shard(t.shard_index, err)) return nullptr;
    return shards_[t.shard_index].mapped + t.file_offset;
}

bool SafeTensorsArchive::read_tensor(const TensorInfo& t, void* dst, std::string& err) const {
    EXTENSA_ASSERT(t.shard_index < shards_.size());
#ifdef _WIN32
    std::string rerr;
    if (!win32_pread_exact(static_cast<HANDLE>(shards_[t.shard_index].file_handle),
                           dst, t.nbytes, t.file_offset, rerr)) {
        err = "ReadFile failed on tensor " + t.name + ": " + rerr;
        return false;
    }
    return true;
#else
    const int fd = shards_[t.shard_index].fd;
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < t.nbytes) {
        const ssize_t n = ::pread(fd, out + done, t.nbytes - done, static_cast<off_t>(t.file_offset + done));
        if (n <= 0) {
            err = "pread failed on tensor " + t.name + ": " + std::strerror(errno);
            return false;
        }
        done += static_cast<uint64_t>(n);
    }
    return true;
#endif
}

}  // namespace extensa
