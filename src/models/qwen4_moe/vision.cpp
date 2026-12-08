#include "extensa/models/qwen4_moe/vision.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace extensa::models::qwen4_moe {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline uint16_t read_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}
inline uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}
inline uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}
inline uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline int32_t read_le32s(const uint8_t* p) {
    return static_cast<int32_t>(read_le32(p));
}
inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}
inline uint8_t clamp_f_u8(float v) {
    const int iv = static_cast<int>(std::lround(v));
    return clamp_u8(iv);
}
inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "cannot open file: " + path;
        return false;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0) {
        err = "empty or unreadable file: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "failed reading file: " + path;
        return false;
    }
    return true;
}

// ============================================================================
// RFC 1951 DEFLATE + RFC 1950 zlib Inflate (zero external dependencies)
// ============================================================================
struct InflateBitReader {
    const uint8_t* data{nullptr};
    size_t size{0};
    size_t pos{0};
    uint32_t buf{0};
    int bits{0};

    bool ensure(int n) {
        while (bits < n) {
            if (pos >= size) return false;
            buf |= static_cast<uint32_t>(data[pos++]) << bits;
            bits += 8;
        }
        return true;
    }
    bool read_bits(int n, uint32_t& out) {
        if (n == 0) { out = 0; return true; }
        if (!ensure(n)) return false;
        out = buf & ((1u << n) - 1u);
        buf >>= n;
        bits -= n;
        return true;
    }
    void align_byte() {
        const int drop = bits & 7;
        buf >>= drop;
        bits -= drop;
    }
    bool read_bytes_aligned(uint8_t* dst, size_t n) {
        align_byte();
        while (n > 0 && bits >= 8) {
            *dst++ = static_cast<uint8_t>(buf & 0xFFu);
            buf >>= 8;
            bits -= 8;
            --n;
        }
        if (pos + n > size) return false;
        if (n > 0) {
            std::memcpy(dst, data + pos, n);
            pos += n;
        }
        return true;
    }
};

struct DeflateHuff {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::vector<uint16_t> symbols;

    bool build(const uint8_t* lengths, int num_syms) {
        count.fill(0);
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > kMaxBits) return false;
            if (lengths[i] > 0) count[lengths[i]]++;
        }
        int total = 0;
        for (int b = 1; b <= kMaxBits; ++b) total += count[b];
        symbols.assign(static_cast<size_t>(total), 0);
        std::array<int, kMaxBits + 1> offs{};
        int off = 0;
        for (int b = 1; b <= kMaxBits; ++b) {
            offs[b] = off;
            off += count[b];
        }
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > 0) {
                symbols[static_cast<size_t>(offs[lengths[i]]++)] = static_cast<uint16_t>(i);
            }
        }
        return true;
    }

    bool decode(InflateBitReader& br, uint16_t& sym) const {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            uint32_t bit = 0;
            if (!br.read_bits(1, bit)) return false;
            code = (code << 1) | static_cast<int>(bit);
            const int cnt = count[len];
            if (code - cnt < first) {
                sym = symbols[static_cast<size_t>(index + (code - first))];
                return true;
            }
            index += cnt;
            first = (first + cnt) << 1;
        }
        return false;
    }
};

bool zlib_inflate(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out, size_t max_out, std::string& err) {
    if (src_len < 6) {
        err = "PNG zlib stream truncated";
        return false;
    }
    const uint8_t cmf = src[0];
    const uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u || ((static_cast<uint32_t>(cmf) * 256u + flg) % 31u) != 0u) {
        err = "PNG invalid zlib header";
        return false;
    }
    if ((flg & 0x20u) != 0u) {
        err = "PNG preset zlib dictionary not supported";
        return false;
    }

    InflateBitReader br{src + 2, src_len - 2, 0, 0, 0};
    out.clear();

    static constexpr uint16_t kLenBase[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr uint16_t kDistBase[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static constexpr uint8_t kClOrder[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
            err = "PNG DEFLATE truncated block header";
            return false;
        }
        if (btype == 0u) {
            uint8_t hdr[4];
            if (!br.read_bytes_aligned(hdr, 4)) {
                err = "PNG DEFLATE truncated stored block";
                return false;
            }
            const uint16_t len = read_le16(hdr);
            const uint16_t nlen = read_le16(hdr + 2);
            if (static_cast<uint16_t>(len ^ nlen) != 0xFFFFu) {
                err = "PNG DEFLATE stored block length mismatch";
                return false;
            }
            if (out.size() + len > max_out) {
                err = "PNG decompressed output exceeds limit";
                return false;
            }
            const size_t old = out.size();
            out.resize(old + len);
            if (!br.read_bytes_aligned(out.data() + old, len)) {
                err = "PNG DEFLATE truncated stored payload";
                return false;
            }
        } else if (btype == 1u || btype == 2u) {
            DeflateHuff lit_huff, dist_huff;
            if (btype == 1u) {
                uint8_t ll[288];
                uint8_t dl[32];
                for (int i = 0; i <= 143; ++i) ll[i] = 8;
                for (int i = 144; i <= 255; ++i) ll[i] = 9;
                for (int i = 256; i <= 279; ++i) ll[i] = 7;
                for (int i = 280; i <= 287; ++i) ll[i] = 8;
                for (int i = 0; i < 32; ++i) dl[i] = 5;
                if (!lit_huff.build(ll, 288) || !dist_huff.build(dl, 32)) {
                    err = "PNG DEFLATE fixed Huffman build failed";
                    return false;
                }
            } else {
                uint32_t hlit = 0, hdist = 0, hclen = 0;
                if (!br.read_bits(5, hlit) || !br.read_bits(5, hdist) || !br.read_bits(4, hclen)) {
                    err = "PNG DEFLATE truncated dynamic header";
                    return false;
                }
                hlit += 257u;
                hdist += 1u;
                hclen += 4u;
                if (hlit > 286u || hdist > 30u) {
                    err = "PNG DEFLATE invalid dynamic table counts";
                    return false;
                }
                uint8_t cl_lens[19]{};
                for (uint32_t i = 0; i < hclen; ++i) {
                    uint32_t v = 0;
                    if (!br.read_bits(3, v)) {
                        err = "PNG DEFLATE truncated code-length table";
                        return false;
                    }
                    cl_lens[kClOrder[i]] = static_cast<uint8_t>(v);
                }
                DeflateHuff cl_huff;
                if (!cl_huff.build(cl_lens, 19)) {
                    err = "PNG DEFLATE invalid code-length Huffman table";
                    return false;
                }
                std::vector<uint8_t> all_lens(hlit + hdist, 0);
                uint32_t idx = 0;
                while (idx < hlit + hdist) {
                    uint16_t sym = 0;
                    if (!cl_huff.decode(br, sym)) {
                        err = "PNG DEFLATE code-length decode failed";
                        return false;
                    }
                    if (sym < 16u) {
                        all_lens[idx++] = static_cast<uint8_t>(sym);
                    } else if (sym == 16u) {
                        uint32_t rep = 0;
                        if (idx == 0 || !br.read_bits(2, rep)) {
                            err = "PNG DEFLATE invalid repeat code 16";
                            return false;
                        }
                        rep += 3u;
                        const uint8_t prev = all_lens[idx - 1u];
                        if (idx + rep > hlit + hdist) {
                            err = "PNG DEFLATE repeat overflow";
                            return false;
                        }
                        for (uint32_t r = 0; r < rep; ++r) all_lens[idx++] = prev;
                    } else if (sym == 17u) {
                        uint32_t rep = 0;
                        if (!br.read_bits(3, rep)) { err = "PNG DEFLATE truncated code 17"; return false; }
                        rep += 3u;
                        if (idx + rep > hlit + hdist) { err = "PNG DEFLATE code 17 overflow"; return false; }
                        for (uint32_t r = 0; r < rep; ++r) all_lens[idx++] = 0;
                    } else if (sym == 18u) {
                        uint32_t rep = 0;
                        if (!br.read_bits(7, rep)) { err = "PNG DEFLATE truncated code 18"; return false; }
                        rep += 11u;
                        if (idx + rep > hlit + hdist) { err = "PNG DEFLATE code 18 overflow"; return false; }
                        for (uint32_t r = 0; r < rep; ++r) all_lens[idx++] = 0;
                    } else {
                        err = "PNG DEFLATE invalid code-length symbol";
                        return false;
                    }
                }
                if (!lit_huff.build(all_lens.data(), static_cast<int>(hlit)) ||
                    !dist_huff.build(all_lens.data() + hlit, static_cast<int>(hdist))) {
                    err = "PNG DEFLATE dynamic Huffman build failed";
                    return false;
                }
            }

            while (true) {
                uint16_t sym = 0;
                if (!lit_huff.decode(br, sym)) {
                    err = "PNG DEFLATE symbol decode failed";
                    return false;
                }
                if (sym < 256u) {
                    if (out.size() >= max_out) {
                        err = "PNG decompressed output exceeds limit";
                        return false;
                    }
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256u) {
                    break;
                } else {
                    const uint32_t lcode = sym - 257u;
                    if (lcode >= 29u) {
                        err = "PNG DEFLATE invalid length symbol";
                        return false;
                    }
                    uint32_t lextra = 0;
                    if (!br.read_bits(kLenExtra[lcode], lextra)) {
                        err = "PNG DEFLATE truncated length extra bits";
                        return false;
                    }
                    const uint32_t length = kLenBase[lcode] + lextra;

                    uint16_t dsym = 0;
                    if (!dist_huff.decode(br, dsym) || dsym >= 30u) {
                        err = "PNG DEFLATE invalid distance symbol";
                        return false;
                    }
                    uint32_t dextra = 0;
                    if (!br.read_bits(kDistExtra[dsym], dextra)) {
                        err = "PNG DEFLATE truncated distance extra bits";
                        return false;
                    }
                    const uint32_t dist = kDistBase[dsym] + dextra;
                    if (dist == 0u || dist > out.size()) {
                        err = "PNG DEFLATE distance out of range";
                        return false;
                    }
                    if (out.size() + length > max_out) {
                        err = "PNG decompressed output exceeds limit";
                        return false;
                    }
                    for (uint32_t i = 0; i < length; ++i) {
                        out.push_back(out[out.size() - dist]);
                    }
                }
            }
        } else {
            err = "PNG DEFLATE invalid block type 3";
            return false;
        }
    } while (!bfinal);
    return true;
}

// ============================================================================
// Self-contained PNG Decoder
// ============================================================================
uint8_t paeth_predictor(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

bool decode_png(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (size < 33 || std::memcmp(data, kSig, 8) != 0) {
        err = "invalid PNG signature";
        return false;
    }

    uint32_t width = 0, height = 0;
    uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    bool have_ihdr = false;
    std::vector<uint8_t> palette;
    std::vector<uint8_t> idat;

    size_t pos = 8;
    while (pos + 12 <= size) {
        const uint32_t len = read_be32(data + pos);
        const uint8_t* type = data + pos + 4;
        pos += 8;
        if (pos + len + 4 > size) {
            err = "PNG truncated chunk";
            return false;
        }
        const uint8_t* payload = data + pos;
        pos += len + 4;  // skip data + CRC

        if (std::memcmp(type, "IHDR", 4) == 0) {
            if (len != 13) { err = "PNG invalid IHDR length"; return false; }
            width = read_be32(payload);
            height = read_be32(payload + 4);
            bit_depth = payload[8];
            color_type = payload[9];
            const uint8_t comp = payload[10];
            const uint8_t filt = payload[11];
            interlace = payload[12];
            if (width == 0 || height == 0 || width > 16384 || height > 16384) {
                err = "PNG dimensions out of range";
                return false;
            }
            if (comp != 0 || filt != 0 || interlace > 1) {
                err = "PNG unsupported compression/filter/interlace";
                return false;
            }
            have_ihdr = true;
        } else if (std::memcmp(type, "PLTE", 4) == 0) {
            palette.assign(payload, payload + len);
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), payload, payload + len);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
    }
    if (!have_ihdr || idat.empty()) {
        err = "PNG missing IHDR or IDAT";
        return false;
    }

    uint32_t channels = 0;
    switch (color_type) {
        case 0: channels = 1; break;  // grayscale
        case 2: channels = 3; break;  // RGB
        case 3: channels = 1; break;  // indexed
        case 4: channels = 2; break;  // gray + alpha
        case 6: channels = 4; break;  // RGBA
        default:
            err = "PNG unsupported color type";
            return false;
    }
    if (bit_depth != 1 && bit_depth != 2 && bit_depth != 4 && bit_depth != 8 && bit_depth != 16) {
        err = "PNG unsupported bit depth";
        return false;
    }
    if (color_type == 3 && palette.size() < 3) {
        err = "PNG indexed image missing PLTE";
        return false;
    }

    const uint32_t bpp_bits = channels * bit_depth;
    const uint32_t filter_bpp = std::max<uint32_t>(1u, (bpp_bits + 7u) / 8u);
    const size_t max_raw = static_cast<size_t>(height) * (static_cast<size_t>(width) * filter_bpp + 1u) * 2u + 4096u;
    std::vector<uint8_t> raw;
    if (!zlib_inflate(idat.data(), idat.size(), raw, max_raw, err)) return false;

    out.width = width;
    out.height = height;
    out.pixels.assign(static_cast<size_t>(width) * height * 3u, 0);

    auto write_pixel = [&](uint32_t x, uint32_t y, const uint8_t* row, uint32_t col_idx) {
        uint8_t r = 0, g = 0, b = 0;
        if (bit_depth < 8) {
            const uint32_t ppb = 8u / bit_depth;
            const uint8_t byte = row[col_idx / ppb];
            const uint32_t shift = 8u - bit_depth * (1u + (col_idx % ppb));
            const uint32_t mask = (1u << bit_depth) - 1u;
            const uint32_t val = (byte >> shift) & mask;
            if (color_type == 3) {
                const size_t pi = static_cast<size_t>(val) * 3u;
                if (pi + 2 < palette.size()) {
                    r = palette[pi];
                    g = palette[pi + 1];
                    b = palette[pi + 2];
                }
            } else {
                const uint8_t gv = static_cast<uint8_t>((val * 255u) / mask);
                r = g = b = gv;
            }
        } else if (bit_depth == 8) {
            const uint8_t* p = row + static_cast<size_t>(col_idx) * channels;
            if (color_type == 0 || color_type == 4) {
                r = g = b = p[0];
            } else if (color_type == 2 || color_type == 6) {
                r = p[0]; g = p[1]; b = p[2];
            } else if (color_type == 3) {
                const size_t pi = static_cast<size_t>(p[0]) * 3u;
                if (pi + 2 < palette.size()) {
                    r = palette[pi]; g = palette[pi + 1]; b = palette[pi + 2];
                }
            }
        } else {
            // 16-bit big-endian: high byte gives 8-bit sample
            const uint8_t* p = row + static_cast<size_t>(col_idx) * channels * 2u;
            if (color_type == 0 || color_type == 4) {
                r = g = b = p[0];
            } else {
                r = p[0]; g = p[2]; b = p[4];
            }
        }
        uint8_t* dst = out.pixels.data() + (static_cast<size_t>(y) * width + x) * 3u;
        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
    };

    auto decode_pass = [&](uint32_t x0, uint32_t y0, uint32_t dx, uint32_t dy, size_t& raw_pos) -> bool {
        if (x0 >= width || y0 >= height) return true;
        const uint32_t pw = (width - x0 + dx - 1u) / dx;
        const uint32_t ph = (height - y0 + dy - 1u) / dy;
        const size_t stride = (static_cast<size_t>(pw) * bpp_bits + 7u) / 8u;
        std::vector<uint8_t> prev(stride, 0);
        std::vector<uint8_t> cur(stride, 0);
        for (uint32_t py = 0; py < ph; ++py) {
            if (raw_pos + 1u + stride > raw.size()) {
                err = "PNG decompressed scanline data truncated";
                return false;
            }
            const uint8_t ftype = raw[raw_pos++];
            const uint8_t* src = raw.data() + raw_pos;
            raw_pos += stride;
            for (size_t i = 0; i < stride; ++i) {
                const int a = (i >= filter_bpp) ? cur[i - filter_bpp] : 0;
                const int b = prev[i];
                const int c = (i >= filter_bpp) ? prev[i - filter_bpp] : 0;
                int v = src[i];
                switch (ftype) {
                    case 0: break;
                    case 1: v = (v + a) & 0xFF; break;
                    case 2: v = (v + b) & 0xFF; break;
                    case 3: v = (v + ((a + b) >> 1)) & 0xFF; break;
                    case 4: v = (v + paeth_predictor(a, b, c)) & 0xFF; break;
                    default:
                        err = "PNG invalid scanline filter type";
                        return false;
                }
                cur[i] = static_cast<uint8_t>(v);
            }
            const uint32_t y = y0 + py * dy;
            for (uint32_t px = 0; px < pw; ++px) {
                write_pixel(x0 + px * dx, y, cur.data(), px);
            }
            prev.swap(cur);
        }
        return true;
    };

    size_t raw_pos = 0;
    if (interlace == 0) {
        if (!decode_pass(0, 0, 1, 1, raw_pos)) return false;
    } else {
        static constexpr uint32_t kX0[7] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr uint32_t kY0[7] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr uint32_t kDX[7] = {8, 8, 4, 4, 2, 2, 1};
        static constexpr uint32_t kDY[7] = {8, 8, 8, 4, 4, 2, 2};
        for (int p = 0; p < 7; ++p) {
            if (!decode_pass(kX0[p], kY0[p], kDX[p], kDY[p], raw_pos)) return false;
        }
    }
    return true;
}

// ============================================================================
// Self-contained JPEG Decoder (SOF0 Baseline + SOF1 Extended + SOF2 Progressive)
// ============================================================================
struct JpegHuff {
    bool valid{false};
    std::array<int, 17> max_code{};
    std::array<int, 17> min_code{};
    std::array<int, 17> val_ptr{};
    std::vector<uint8_t> huff_val;

    void build(const uint8_t bits[16], const uint8_t* vals, int total) {
        huff_val.assign(vals, vals + total);
        int code = 0;
        int k = 0;
        for (int i = 1; i <= 16; ++i) {
            if (bits[i - 1] == 0) {
                max_code[i] = -1;
                min_code[i] = 0;
                val_ptr[i] = 0;
            } else {
                val_ptr[i] = k;
                min_code[i] = code;
                code += bits[i - 1];
                max_code[i] = code - 1;
                k += bits[i - 1];
            }
            code <<= 1;
        }
        valid = true;
    }
};

struct JpegBitStream {
    const uint8_t* data{nullptr};
    size_t size{0};
    size_t pos{0};
    uint32_t bit_buf{0};
    int bit_cnt{0};
    bool hit_marker{false};

    void reset_bits() {
        bit_buf = 0;
        bit_cnt = 0;
        hit_marker = false;
    }

    bool fill(int need) {
        while (bit_cnt < need) {
            if (pos >= size) {
                bit_buf <<= 8;
                bit_cnt += 8;
                continue;
            }
            uint8_t b = data[pos++];
            if (b == 0xFFu) {
                while (pos < size && data[pos] == 0xFFu) ++pos;
                if (pos >= size) {
                    hit_marker = true;
                    bit_buf <<= 8;
                    bit_cnt += 8;
                    continue;
                }
                const uint8_t nxt = data[pos];
                if (nxt == 0x00u) {
                    ++pos;  // byte-stuffed 0xFF
                } else {
                    // Unread marker (0xFF followed by marker code)
                    --pos;
                    hit_marker = true;
                    bit_buf <<= 8;
                    bit_cnt += 8;
                    continue;
                }
            }
            bit_buf = (bit_buf << 8) | b;
            bit_cnt += 8;
        }
        return true;
    }

    int get_bits(int n) {
        if (n == 0) return 0;
        fill(n);
        bit_cnt -= n;
        return static_cast<int>((bit_buf >> bit_cnt) & ((1u << n) - 1u));
    }

    int decode_huff(const JpegHuff& h) {
        int code = 0;
        for (int len = 1; len <= 16; ++len) {
            code = (code << 1) | get_bits(1);
            if (code <= h.max_code[len]) {
                const int idx = h.val_ptr[len] + (code - h.min_code[len]);
                if (idx < 0 || static_cast<size_t>(idx) >= h.huff_val.size()) return -1;
                return h.huff_val[static_cast<size_t>(idx)];
            }
        }
        return -1;
    }

    int receive_extend(int ssss) {
        if (ssss == 0) return 0;
        int v = get_bits(ssss);
        if (v < (1 << (ssss - 1))) {
            v += (-1 << ssss) + 1;
        }
        return v;
    }
};

void jpeg_idct_8x8(const int16_t coeff[64], const uint16_t quant[64], uint8_t out[64]) {
    static constexpr uint8_t kUnzigzag[64] = {
        0,  1,  5,  6, 14, 15, 27, 28,
        2,  4,  7, 13, 16, 26, 29, 42,
        3,  8, 12, 17, 25, 30, 41, 43,
        9, 11, 18, 24, 31, 40, 44, 53,
       10, 19, 23, 32, 39, 45, 52, 54,
       20, 22, 33, 38, 46, 51, 55, 60,
       21, 34, 37, 47, 50, 56, 59, 61,
       35, 36, 48, 49, 57, 58, 62, 63
    };
    static const auto kCosTable = []() {
        std::array<std::array<float, 8>, 8> t{};
        for (int u = 0; u < 8; ++u) {
            const float cu = (u == 0) ? 0.3535533905932738f : 0.5f;  // (1/sqrt(2) or 1) * 0.5
            for (int x = 0; x < 8; ++x) {
                t[u][x] = cu * static_cast<float>(std::cos((2.0 * x + 1.0) * u * kPi / 16.0));
            }
        }
        return t;
    }();

    float deq[64];
    for (int i = 0; i < 64; ++i) {
        const int zz = kUnzigzag[i];
        deq[i] = static_cast<float>(coeff[zz]) * static_cast<float>(quant[zz]);
    }
    float tmp[64];
    for (int r = 0; r < 8; ++r) {
        for (int x = 0; x < 8; ++x) {
            float sum = 0.0f;
            for (int u = 0; u < 8; ++u) {
                sum += deq[r * 8 + u] * kCosTable[u][x];
            }
            tmp[r * 8 + x] = sum;
        }
    }
    for (int c = 0; c < 8; ++c) {
        for (int y = 0; y < 8; ++y) {
            float sum = 0.0f;
            for (int v = 0; v < 8; ++v) {
                sum += tmp[v * 8 + c] * kCosTable[v][y];
            }
            out[y * 8 + c] = clamp_f_u8(sum + 128.0f);
        }
    }
}

bool decode_jpeg(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    if (size < 4 || data[0] != 0xFFu || data[1] != 0xD8u) {
        err = "invalid JPEG SOI";
        return false;
    }

    uint16_t quant[4][64]{};
    bool quant_valid[4]{};
    JpegHuff huff_dc[4]{};
    JpegHuff huff_ac[4]{};
    uint16_t restart_interval = 0;

    struct Comp {
        uint8_t id{0};
        uint8_t h_samp{1};
        uint8_t v_samp{1};
        uint8_t q_id{0};
        uint8_t dc_id{0};
        uint8_t ac_id{0};
        int dc_pred{0};
        uint32_t blocks_w{0};
        uint32_t blocks_h{0};
        std::vector<int16_t> coeffs;  // [blocks_h * blocks_w * 64]
        std::vector<uint8_t> pixels;  // [blocks_h * 8 * blocks_w * 8]
    };

    uint32_t width = 0, height = 0;
    uint8_t ncomp = 0;
    bool progressive = false;
    bool have_sof = false;
    uint8_t max_h = 1, max_v = 1;
    uint32_t mcu_w = 0, mcu_h = 0;
    Comp comps[4]{};

    size_t pos = 2;
    while (pos < size) {
        if (data[pos] != 0xFFu) {
            ++pos;
            continue;
        }
        while (pos < size && data[pos] == 0xFFu) ++pos;
        if (pos >= size) break;
        const uint8_t marker = data[pos++];
        if (marker == 0xD9u) break;  // EOI
        if (marker == 0x00u || (marker >= 0xD0u && marker <= 0xD7u) || marker == 0x01u) continue;

        if (pos + 2 > size) { err = "JPEG truncated marker length"; return false; }
        const uint16_t mlen = read_be16(data + pos);
        if (mlen < 2 || pos + mlen > size) { err = "JPEG invalid marker length"; return false; }
        const uint8_t* mp = data + pos + 2;
        const size_t payload_len = mlen - 2;
        pos += mlen;

        if (marker == 0xDBu) {
            // DQT
            size_t qpos = 0;
            while (qpos < payload_len) {
                const uint8_t pq_tq = mp[qpos++];
                const uint8_t pq = pq_tq >> 4;
                const uint8_t tq = pq_tq & 0x0Fu;
                if (tq >= 4u) { err = "JPEG invalid DQT id"; return false; }
                if (pq == 0u) {
                    if (qpos + 64 > payload_len) { err = "JPEG truncated 8-bit DQT"; return false; }
                    for (int i = 0; i < 64; ++i) quant[tq][i] = mp[qpos++];
                } else {
                    if (qpos + 128 > payload_len) { err = "JPEG truncated 16-bit DQT"; return false; }
                    for (int i = 0; i < 64; ++i) { quant[tq][i] = read_be16(mp + qpos); qpos += 2; }
                }
                quant_valid[tq] = true;
            }
        } else if (marker == 0xC4u) {
            // DHT
            size_t hpos = 0;
            while (hpos < payload_len) {
                if (hpos + 17 > payload_len) { err = "JPEG truncated DHT"; return false; }
                const uint8_t tc_th = mp[hpos++];
                const uint8_t tc = tc_th >> 4;
                const uint8_t th = tc_th & 0x0Fu;
                if (tc > 1u || th >= 4u) { err = "JPEG invalid DHT class/id"; return false; }
                const uint8_t* bits = mp + hpos;
                hpos += 16;
                int total = 0;
                for (int i = 0; i < 16; ++i) total += bits[i];
                if (hpos + static_cast<size_t>(total) > payload_len) {
                    err = "JPEG truncated DHT values";
                    return false;
                }
                if (tc == 0u) huff_dc[th].build(bits, mp + hpos, total);
                else huff_ac[th].build(bits, mp + hpos, total);
                hpos += static_cast<size_t>(total);
            }
        } else if (marker == 0xDDu) {
            if (payload_len < 2) { err = "JPEG invalid DRI"; return false; }
            restart_interval = read_be16(mp);
        } else if (marker == 0xC0u || marker == 0xC1u || marker == 0xC2u) {
            if (payload_len < 6) { err = "JPEG truncated SOF"; return false; }
            const uint8_t prec = mp[0];
            if (prec != 8u) { err = "JPEG only 8-bit precision supported"; return false; }
            height = read_be16(mp + 1);
            width = read_be16(mp + 3);
            ncomp = mp[5];
            progressive = (marker == 0xC2u);
            if (width == 0 || height == 0 || width > 16384 || height > 16384 ||
                (ncomp != 1 && ncomp != 3 && ncomp != 4)) {
                err = "JPEG unsupported dimensions or component count";
                return false;
            }
            if (payload_len < 6u + static_cast<size_t>(ncomp) * 3u) {
                err = "JPEG truncated SOF components";
                return false;
            }
            max_h = 1;
            max_v = 1;
            for (uint8_t c = 0; c < ncomp; ++c) {
                comps[c].id = mp[6 + c * 3];
                comps[c].h_samp = mp[6 + c * 3 + 1] >> 4;
                comps[c].v_samp = mp[6 + c * 3 + 1] & 0x0Fu;
                comps[c].q_id = mp[6 + c * 3 + 2];
                if (comps[c].h_samp == 0 || comps[c].v_samp == 0 || comps[c].q_id >= 4u) {
                    err = "JPEG invalid component sampling or quant id";
                    return false;
                }
                max_h = std::max(max_h, comps[c].h_samp);
                max_v = std::max(max_v, comps[c].v_samp);
            }
            mcu_w = (width + max_h * 8u - 1u) / (max_h * 8u);
            mcu_h = (height + max_v * 8u - 1u) / (max_v * 8u);
            for (uint8_t c = 0; c < ncomp; ++c) {
                comps[c].blocks_w = mcu_w * comps[c].h_samp;
                comps[c].blocks_h = mcu_h * comps[c].v_samp;
                comps[c].coeffs.assign(static_cast<size_t>(comps[c].blocks_w) * comps[c].blocks_h * 64u, 0);
            }
            have_sof = true;
        } else if (marker == 0xDAu) {
            // SOS: decode entropy-coded scan
            if (!have_sof) { err = "JPEG SOS before SOF"; return false; }
            if (payload_len < 1) { err = "JPEG truncated SOS"; return false; }
            const uint8_t ns = mp[0];
            if (ns == 0 || ns > ncomp || payload_len < 1u + static_cast<size_t>(ns) * 2u + 3u) {
                err = "JPEG invalid SOS header";
                return false;
            }
            uint8_t scan_comp[4]{};
            for (uint8_t s = 0; s < ns; ++s) {
                const uint8_t cid = mp[1 + s * 2];
                const uint8_t td_ta = mp[1 + s * 2 + 1];
                uint8_t found = 255;
                for (uint8_t c = 0; c < ncomp; ++c) {
                    if (comps[c].id == cid) { found = c; break; }
                }
                if (found == 255) { err = "JPEG unknown SOS component id"; return false; }
                scan_comp[s] = found;
                comps[found].dc_id = td_ta >> 4;
                comps[found].ac_id = td_ta & 0x0Fu;
            }
            const uint8_t ss = mp[1 + ns * 2];
            const uint8_t se = mp[1 + ns * 2 + 1];
            const uint8_t ah = mp[1 + ns * 2 + 2] >> 4;
            const uint8_t al = mp[1 + ns * 2 + 2] & 0x0Fu;
            if (ss > 63 || se > 63 || ss > se) { err = "JPEG invalid spectral selection"; return false; }

            JpegBitStream bs{data, size, pos, 0, 0, false};
            for (uint8_t c = 0; c < ncomp; ++c) comps[c].dc_pred = 0;
            int eob_run = 0;
            uint32_t mcu_todo = restart_interval;

            auto handle_restart = [&]() {
                if (restart_interval == 0) return;
                if (--mcu_todo == 0) {
                    mcu_todo = restart_interval;
                    bs.reset_bits();
                    if (bs.pos + 1 < bs.size && bs.data[bs.pos] == 0xFFu &&
                        bs.data[bs.pos + 1] >= 0xD0u && bs.data[bs.pos + 1] <= 0xD7u) {
                        bs.pos += 2;
                    }
                    for (uint8_t c = 0; c < ncomp; ++c) comps[c].dc_pred = 0;
                    eob_run = 0;
                }
            };

            auto decode_baseline_block = [&](Comp& comp, int16_t* blk) -> bool {
                if (comp.dc_id >= 4 || !huff_dc[comp.dc_id].valid || comp.ac_id >= 4 || !huff_ac[comp.ac_id].valid) {
                    err = "JPEG missing Huffman table";
                    return false;
                }
                const int t = bs.decode_huff(huff_dc[comp.dc_id]);
                if (t < 0 || t > 11) { err = "JPEG invalid DC Huffman symbol"; return false; }
                comp.dc_pred += bs.receive_extend(t);
                blk[0] = static_cast<int16_t>(comp.dc_pred);
                int k = 1;
                while (k < 64) {
                    const int rs = bs.decode_huff(huff_ac[comp.ac_id]);
                    if (rs < 0) { err = "JPEG invalid AC Huffman symbol"; return false; }
                    const int r = rs >> 4;
                    const int s = rs & 0x0F;
                    if (s == 0) {
                        if (r == 15) { k += 16; continue; }
                        break;  // EOB
                    }
                    k += r;
                    if (k >= 64) break;
                    blk[k++] = static_cast<int16_t>(bs.receive_extend(s));
                }
                return true;
            };

            auto decode_prog_block = [&](Comp& comp, int16_t* blk) -> bool {
                if (ss == 0 && se == 0) {
                    if (ah == 0) {
                        if (comp.dc_id >= 4 || !huff_dc[comp.dc_id].valid) { err = "JPEG missing DC table"; return false; }
                        const int t = bs.decode_huff(huff_dc[comp.dc_id]);
                        if (t < 0 || t > 11) { err = "JPEG invalid prog DC symbol"; return false; }
                        comp.dc_pred += bs.receive_extend(t);
                        blk[0] = static_cast<int16_t>(comp.dc_pred << al);
                    } else {
                        if (bs.get_bits(1)) blk[0] = static_cast<int16_t>(blk[0] | (1 << al));
                    }
                    return true;
                }
                if (comp.ac_id >= 4 || !huff_ac[comp.ac_id].valid) { err = "JPEG missing AC table"; return false; }
                const int p1 = 1 << al;
                const int m1 = -1 << al;
                if (ah == 0) {
                    if (eob_run > 0) {
                        --eob_run;
                        return true;
                    }
                    int k = ss;
                    while (k <= se) {
                        const int rs = bs.decode_huff(huff_ac[comp.ac_id]);
                        if (rs < 0) { err = "JPEG invalid prog AC symbol"; return false; }
                        const int r = rs >> 4;
                        const int s = rs & 0x0F;
                        if (s == 0) {
                            if (r == 15) {
                                k += 16;
                            } else {
                                eob_run = (1 << r) + bs.get_bits(r) - 1;
                                break;
                            }
                        } else {
                            k += r;
                            if (k > se) break;
                            blk[k++] = static_cast<int16_t>(bs.receive_extend(s) << al);
                        }
                    }
                    return true;
                } else {
                    int k = ss;
                    if (eob_run > 0) {
                        for (; k <= se; ++k) {
                            if (blk[k] != 0 && bs.get_bits(1)) {
                                blk[k] = static_cast<int16_t>(blk[k] + (blk[k] > 0 ? p1 : m1));
                            }
                        }
                        --eob_run;
                        return true;
                    }
                    while (k <= se) {
                        const int rs = bs.decode_huff(huff_ac[comp.ac_id]);
                        if (rs < 0) { err = "JPEG invalid prog AC refine symbol"; return false; }
                        int r = rs >> 4;
                        const int s = rs & 0x0F;
                        int val = 0;
                        if (s != 0) {
                            val = bs.get_bits(1) ? p1 : m1;
                        } else if (r != 15) {
                            eob_run = (1 << r) + bs.get_bits(r);
                            for (; k <= se; ++k) {
                                if (blk[k] != 0 && bs.get_bits(1)) {
                                    blk[k] = static_cast<int16_t>(blk[k] + (blk[k] > 0 ? p1 : m1));
                                }
                            }
                            --eob_run;
                            break;
                        }
                        while (k <= se) {
                            if (blk[k] != 0) {
                                if (bs.get_bits(1)) {
                                    blk[k] = static_cast<int16_t>(blk[k] + (blk[k] > 0 ? p1 : m1));
                                }
                            } else {
                                if (r == 0) {
                                    blk[k] = static_cast<int16_t>(val);
                                    ++k;
                                    break;
                                }
                                --r;
                            }
                            ++k;
                        }
                    }
                    return true;
                }
            };

            if (ns == 1 && (progressive || ncomp > 1)) {
                Comp& comp = comps[scan_comp[0]];
                const uint32_t active_bw = (width * comp.h_samp + max_h * 8u - 1u) / (max_h * 8u);
                const uint32_t active_bh = (height * comp.v_samp + max_v * 8u - 1u) / (max_v * 8u);
                for (uint32_t by = 0; by < active_bh; ++by) {
                    for (uint32_t bx = 0; bx < active_bw; ++bx) {
                        int16_t* blk = comp.coeffs.data() + (static_cast<size_t>(by) * comp.blocks_w + bx) * 64u;
                        const bool ok = progressive ? decode_prog_block(comp, blk) : decode_baseline_block(comp, blk);
                        if (!ok) return false;
                        handle_restart();
                    }
                }
            } else {
                for (uint32_t my = 0; my < mcu_h; ++my) {
                    for (uint32_t mx = 0; mx < mcu_w; ++mx) {
                        for (uint8_t s = 0; s < ns; ++s) {
                            Comp& comp = comps[scan_comp[s]];
                            for (uint8_t vy = 0; vy < comp.v_samp; ++vy) {
                                for (uint8_t hx = 0; hx < comp.h_samp; ++hx) {
                                    const uint32_t bx = mx * comp.h_samp + hx;
                                    const uint32_t by = my * comp.v_samp + vy;
                                    int16_t* blk = comp.coeffs.data() + (static_cast<size_t>(by) * comp.blocks_w + bx) * 64u;
                                    const bool ok = progressive ? decode_prog_block(comp, blk) : decode_baseline_block(comp, blk);
                                    if (!ok) return false;
                                }
                            }
                        }
                        handle_restart();
                    }
                }
            }
            pos = bs.pos;
        }
    }

    if (!have_sof) {
        err = "JPEG missing SOF marker";
        return false;
    }

    // Run IDCT on all component blocks
    for (uint8_t c = 0; c < ncomp; ++c) {
        Comp& comp = comps[c];
        if (!quant_valid[comp.q_id]) {
            err = "JPEG missing quantization table";
            return false;
        }
        const uint32_t pw = comp.blocks_w * 8u;
        const uint32_t ph = comp.blocks_h * 8u;
        comp.pixels.assign(static_cast<size_t>(pw) * ph, 0);
        uint8_t blk_out[64];
        for (uint32_t by = 0; by < comp.blocks_h; ++by) {
            for (uint32_t bx = 0; bx < comp.blocks_w; ++bx) {
                const int16_t* cf = comp.coeffs.data() + (static_cast<size_t>(by) * comp.blocks_w + bx) * 64u;
                jpeg_idct_8x8(cf, quant[comp.q_id], blk_out);
                for (uint32_t y = 0; y < 8u; ++y) {
                    std::memcpy(comp.pixels.data() + static_cast<size_t>(by * 8u + y) * pw + bx * 8u,
                                blk_out + y * 8u, 8u);
                }
            }
        }
    }

    out.width = width;
    out.height = height;
    out.pixels.resize(static_cast<size_t>(width) * height * 3u);

    auto sample_comp = [&](uint8_t c, uint32_t x, uint32_t y) -> uint8_t {
        const Comp& comp = comps[c];
        const uint32_t sx = (x * comp.h_samp) / max_h;
        const uint32_t sy = (y * comp.v_samp) / max_v;
        const uint32_t pw = comp.blocks_w * 8u;
        return comp.pixels[static_cast<size_t>(sy) * pw + sx];
    };

    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t* dst = out.pixels.data() + (static_cast<size_t>(y) * width + x) * 3u;
            if (ncomp == 1) {
                const uint8_t g = sample_comp(0, x, y);
                dst[0] = dst[1] = dst[2] = g;
            } else if (ncomp == 3) {
                const float Y = static_cast<float>(sample_comp(0, x, y));
                const float Cb = static_cast<float>(sample_comp(1, x, y)) - 128.0f;
                const float Cr = static_cast<float>(sample_comp(2, x, y)) - 128.0f;
                dst[0] = clamp_f_u8(Y + 1.402f * Cr);
                dst[1] = clamp_f_u8(Y - 0.344136f * Cb - 0.714136f * Cr);
                dst[2] = clamp_f_u8(Y + 1.772f * Cb);
            } else {
                // 4-component Adobe YCCK/CMYK fallback
                const float C = static_cast<float>(sample_comp(0, x, y));
                const float M = static_cast<float>(sample_comp(1, x, y));
                const float Y = static_cast<float>(sample_comp(2, x, y));
                const float K = static_cast<float>(sample_comp(3, x, y));
                dst[0] = clamp_f_u8((C * K) / 255.0f);
                dst[1] = clamp_f_u8((M * K) / 255.0f);
                dst[2] = clamp_f_u8((Y * K) / 255.0f);
            }
        }
    }
    return true;
}

// ============================================================================
// Self-contained PPM / PGM (P5 / P6) and BMP (24/32-bit) Decoders
// ============================================================================
bool decode_pnm(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    if (size < 7 || data[0] != 'P' || (data[1] != '5' && data[1] != '6')) {
        err = "invalid PNM magic";
        return false;
    }
    const bool is_rgb = (data[1] == '6');
    size_t pos = 2;
    auto next_int = [&](uint32_t& val) -> bool {
        while (pos < size) {
            if (data[pos] == '#') {
                while (pos < size && data[pos] != '\n') ++pos;
            } else if (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n') {
                ++pos;
            } else {
                break;
            }
        }
        if (pos >= size || data[pos] < '0' || data[pos] > '9') return false;
        uint64_t v = 0;
        while (pos < size && data[pos] >= '0' && data[pos] <= '9') {
            v = v * 10u + static_cast<uint64_t>(data[pos++] - '0');
            if (v > 65535u) return false;
        }
        val = static_cast<uint32_t>(v);
        return true;
    };

    uint32_t w = 0, h = 0, maxv = 0;
    if (!next_int(w) || !next_int(h) || !next_int(maxv) || pos >= size) {
        err = "malformed PNM header";
        return false;
    }
    if (w == 0 || h == 0 || w > 16384 || h > 16384 || maxv != 255u) {
        err = "unsupported PNM dimensions or maxval";
        return false;
    }
    ++pos;  // single whitespace byte separating header from binary raster
    const size_t need = static_cast<size_t>(w) * h * (is_rgb ? 3u : 1u);
    if (pos + need > size) {
        err = "PNM pixel payload truncated";
        return false;
    }
    out.width = w;
    out.height = h;
    out.pixels.resize(static_cast<size_t>(w) * h * 3u);
    if (is_rgb) {
        std::memcpy(out.pixels.data(), data + pos, need);
    } else {
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            const uint8_t g = data[pos + i];
            out.pixels[i * 3u + 0u] = g;
            out.pixels[i * 3u + 1u] = g;
            out.pixels[i * 3u + 2u] = g;
        }
    }
    return true;
}

bool decode_bmp(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    if (size < 54 || data[0] != 'B' || data[1] != 'M') {
        err = "invalid BMP header";
        return false;
    }
    const uint32_t data_off = read_le32(data + 10);
    const int32_t w_s = read_le32s(data + 18);
    const int32_t h_s = read_le32s(data + 22);
    const uint16_t bpp = read_le16(data + 28);
    const uint32_t comp = read_le32(data + 30);
    if (w_s <= 0 || h_s == 0 || w_s > 16384 || std::abs(h_s) > 16384 || comp != 0 || (bpp != 24 && bpp != 32)) {
        err = "unsupported BMP format (need uncompressed 24/32-bit)";
        return false;
    }
    const uint32_t w = static_cast<uint32_t>(w_s);
    const uint32_t h = static_cast<uint32_t>(std::abs(h_s));
    const bool top_down = (h_s < 0);
    const uint32_t ch = bpp / 8u;
    const size_t row_stride = ((static_cast<size_t>(w) * ch + 3u) & ~3u);
    if (data_off + row_stride * h > size) {
        err = "BMP pixel payload truncated";
        return false;
    }
    out.width = w;
    out.height = h;
    out.pixels.resize(static_cast<size_t>(w) * h * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t src_y = top_down ? y : (h - 1u - y);
        const uint8_t* src_row = data + data_off + static_cast<size_t>(src_y) * row_stride;
        uint8_t* dst_row = out.pixels.data() + static_cast<size_t>(y) * w * 3u;
        for (uint32_t x = 0; x < w; ++x) {
            dst_row[x * 3u + 0u] = src_row[x * ch + 2u];
            dst_row[x * 3u + 1u] = src_row[x * ch + 1u];
            dst_row[x * 3u + 2u] = src_row[x * ch + 0u];
        }
    }
    return true;
}

// Keys cubic kernel (a = -0.5, matching Pillow Image.BICUBIC)
inline float cubic_weight(float x) {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

}  // namespace

bool decode_base64(std::string_view b64, std::vector<uint8_t>& out, std::string& err) {
    static const auto kTable = []() {
        std::array<int8_t, 256> t;
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        t[static_cast<size_t>('-')] = 62;  // URL-safe variant
        t[static_cast<size_t>('_')] = 63;
        return t;
    }();

    out.clear();
    out.reserve((b64.size() * 3u) / 4u);
    uint32_t acc = 0;
    int bits = 0;
    bool saw_pad = false;
    for (unsigned char ch : b64) {
        if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') continue;
        if (ch == '=') {
            saw_pad = true;
            continue;
        }
        if (saw_pad) {
            err = "invalid base64: non-padding character after '='";
            return false;
        }
        const int8_t val = kTable[ch];
        if (val < 0) {
            err = "invalid base64 character";
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

bool parse_data_uri_base64(std::string_view uri,
                           std::string& out_mime,
                           std::vector<uint8_t>& out_bytes,
                           std::string& err) {
    if (uri.size() < 5u || uri.substr(0, 5u) != "data:") {
        err = "image_url must be a base64 data: URI (e.g. data:image/png;base64,...)";
        return false;
    }
    const size_t comma = uri.find(',', 5u);
    if (comma == std::string_view::npos) {
        err = "malformed data URI: missing comma separator";
        return false;
    }
    const std::string_view meta = uri.substr(5u, comma - 5u);
    const size_t b64_pos = meta.find(";base64");
    if (b64_pos == std::string_view::npos) {
        err = "data URI must be base64-encoded (;base64)";
        return false;
    }
    out_mime = std::string(meta.substr(0, b64_pos));
    return decode_base64(uri.substr(comma + 1u), out_bytes, err);
}

bool decode_image_bytes(const uint8_t* data, size_t size, RgbImage& out, std::string& err) {
    if (!data || size < 4u) {
        err = "image payload too small";
        return false;
    }
    if (size >= 8u && data[0] == 0x89u && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        return decode_png(data, size, out, err);
    }
    if (data[0] == 0xFFu && data[1] == 0xD8u) {
        return decode_jpeg(data, size, out, err);
    }
    if (data[0] == 'P' && (data[1] == '5' || data[1] == '6')) {
        return decode_pnm(data, size, out, err);
    }
    if (data[0] == 'B' && data[1] == 'M') {
        return decode_bmp(data, size, out, err);
    }
    err = "unsupported image format (supported: PNG, JPEG, PPM/PGM, BMP)";
    return false;
}

bool decode_image_file(const std::string& path, RgbImage& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!read_file_bytes(path, raw, err)) return false;
    return decode_image_bytes(raw.data(), raw.size(), out, err);
}

bool smart_resize(uint32_t height,
                  uint32_t width,
                  uint32_t factor,
                  uint64_t min_pixels,
                  uint64_t max_pixels,
                  uint32_t& out_h,
                  uint32_t& out_w,
                  std::string& err) {
    if (height == 0 || width == 0 || factor == 0) {
        err = "smart_resize requires positive dimensions and factor";
        return false;
    }
    const double hi = static_cast<double>(std::max(height, width));
    const double lo = static_cast<double>(std::min(height, width));
    if (hi / lo > 200.0) {
        err = "image aspect ratio exceeds 200:1";
        return false;
    }
    const double df = static_cast<double>(factor);
    int64_t h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::llround(static_cast<double>(height) / df)) * factor);
    int64_t w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::llround(static_cast<double>(width) / df)) * factor);

    const uint64_t prod = static_cast<uint64_t>(h_bar) * static_cast<uint64_t>(w_bar);
    if (prod > max_pixels) {
        const double beta = std::sqrt((static_cast<double>(height) * static_cast<double>(width)) / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / df)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / df)) * factor);
    } else if (prod < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * static_cast<double>(width)));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / df)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / df)) * factor);
    }
    out_h = static_cast<uint32_t>(h_bar);
    out_w = static_cast<uint32_t>(w_bar);
    return true;
}

RgbImage resize_rgb_bicubic(const RgbImage& src, uint32_t dst_w, uint32_t dst_h) {
    if (src.width == dst_w && src.height == dst_h) return src;
    RgbImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.pixels.resize(static_cast<size_t>(dst_w) * dst_h * 3u);

    // Separable horizontal pass -> float intermediate [src.height, dst_w, 3]
    std::vector<float> tmp(static_cast<size_t>(src.height) * dst_w * 3u, 0.0f);
    {
        const float scale = static_cast<float>(src.width) / static_cast<float>(dst_w);
        const float filter_scale = std::max(1.0f, scale);
        const float support = 2.0f * filter_scale;
        const int max_taps = static_cast<int>(std::ceil(support * 2.0f)) + 2;
        std::vector<float> wts(static_cast<size_t>(max_taps));

        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const float center = (static_cast<float>(dx) + 0.5f) * scale - 0.5f;
            const int x0 = std::max(0, static_cast<int>(std::floor(center - support)));
            const int x1 = std::min(static_cast<int>(src.width) - 1, static_cast<int>(std::ceil(center + support)));
            float wsum = 0.0f;
            const int n = x1 - x0 + 1;
            for (int i = 0; i < n; ++i) {
                const float w = cubic_weight((static_cast<float>(x0 + i) - center) / filter_scale);
                wts[static_cast<size_t>(i)] = w;
                wsum += w;
            }
            const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
            for (int i = 0; i < n; ++i) wts[static_cast<size_t>(i)] *= inv;

            for (uint32_t y = 0; y < src.height; ++y) {
                const uint8_t* srow = src.pixels.data() + static_cast<size_t>(y) * src.width * 3u;
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int i = 0; i < n; ++i) {
                    const float w = wts[static_cast<size_t>(i)];
                    const uint8_t* sp = srow + static_cast<size_t>(x0 + i) * 3u;
                    r += sp[0] * w;
                    g += sp[1] * w;
                    b += sp[2] * w;
                }
                float* dp = tmp.data() + (static_cast<size_t>(y) * dst_w + dx) * 3u;
                dp[0] = r; dp[1] = g; dp[2] = b;
            }
        }
    }

    // Separable vertical pass -> RGB8 [dst_h, dst_w, 3]
    {
        const float scale = static_cast<float>(src.height) / static_cast<float>(dst_h);
        const float filter_scale = std::max(1.0f, scale);
        const float support = 2.0f * filter_scale;
        const int max_taps = static_cast<int>(std::ceil(support * 2.0f)) + 2;
        std::vector<float> wts(static_cast<size_t>(max_taps));

        for (uint32_t dy = 0; dy < dst_h; ++dy) {
            const float center = (static_cast<float>(dy) + 0.5f) * scale - 0.5f;
            const int y0 = std::max(0, static_cast<int>(std::floor(center - support)));
            const int y1 = std::min(static_cast<int>(src.height) - 1, static_cast<int>(std::ceil(center + support)));
            float wsum = 0.0f;
            const int n = y1 - y0 + 1;
            for (int i = 0; i < n; ++i) {
                const float w = cubic_weight((static_cast<float>(y0 + i) - center) / filter_scale);
                wts[static_cast<size_t>(i)] = w;
                wsum += w;
            }
            const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
            for (int i = 0; i < n; ++i) wts[static_cast<size_t>(i)] *= inv;

            uint8_t* drow = dst.pixels.data() + static_cast<size_t>(dy) * dst_w * 3u;
            for (uint32_t x = 0; x < dst_w; ++x) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int i = 0; i < n; ++i) {
                    const float w = wts[static_cast<size_t>(i)];
                    const float* sp = tmp.data() + (static_cast<size_t>(y0 + i) * dst_w + x) * 3u;
                    r += sp[0] * w;
                    g += sp[1] * w;
                    b += sp[2] * w;
                }
                drow[x * 3u + 0u] = clamp_f_u8(r);
                drow[x * 3u + 1u] = clamp_f_u8(g);
                drow[x * 3u + 2u] = clamp_f_u8(b);
            }
        }
    }
    return dst;
}

bool preprocess_image(const RgbImage& img,
                      const VisionConfig& cfg,
                      PreprocessedImage& out,
                      std::string& err,
                      uint64_t max_pixels_override) {
    const uint32_t factor = cfg.patch_size * cfg.spatial_merge_size;
    const uint64_t max_px = (max_pixels_override > 0) ? std::min(cfg.max_pixels, max_pixels_override) : cfg.max_pixels;
    uint32_t rh = 0, rw = 0;
    if (!smart_resize(img.height, img.width, factor, cfg.min_pixels, max_px, rh, rw, err)) return false;

    const RgbImage resized = resize_rgb_bicubic(img, rw, rh);
    const uint32_t grid_h = rh / cfg.patch_size;
    const uint32_t grid_w = rw / cfg.patch_size;
    const uint32_t ms = cfg.spatial_merge_size;
    const uint32_t ps = cfg.patch_size;
    const uint32_t tp = cfg.temporal_patch_size;
    const uint32_t patch_dim = cfg.patch_input_dim();

    out.grid = ImageGridTHW{1u, grid_h, grid_w};
    out.patches.resize(static_cast<size_t>(grid_h) * grid_w * patch_dim);

    const float inv255 = 1.0f / 255.0f;
    size_t patch_idx = 0;
    // Exact spatial-merge-block patch order: [grid_h/ms, grid_w/ms, ms, ms]
    // Each patch flattened as [C=3, T=temporal_patch_size, P=patch_size, P=patch_size] matching Conv3d weight layout.
    for (uint32_t bh = 0; bh < grid_h / ms; ++bh) {
        for (uint32_t bw = 0; bw < grid_w / ms; ++bw) {
            for (uint32_t ih = 0; ih < ms; ++ih) {
                for (uint32_t iw = 0; iw < ms; ++iw) {
                    const uint32_t r0 = (bh * ms + ih) * ps;
                    const uint32_t c0 = (bw * ms + iw) * ps;
                    float* dst = out.patches.data() + patch_idx * patch_dim;
                    for (uint32_t ch = 0; ch < 3u; ++ch) {
                        const float mean = cfg.image_mean[ch];
                        const float inv_std = 1.0f / cfg.image_std[ch];
                        for (uint32_t t = 0; t < tp; ++t) {
                            float* plane = dst + (ch * tp + t) * (ps * ps);
                            for (uint32_t py = 0; py < ps; ++py) {
                                const uint8_t* srow = resized.pixels.data() + static_cast<size_t>(r0 + py) * rw * 3u;
                                for (uint32_t px = 0; px < ps; ++px) {
                                    const float v = static_cast<float>(srow[(c0 + px) * 3u + ch]) * inv255;
                                    plane[py * ps + px] = (v - mean) * inv_std;
                                }
                            }
                        }
                    }
                    ++patch_idx;
                }
            }
        }
    }
    return true;
}

bool expand_image_pads(std::vector<int32_t>& token_ids,
                       const std::vector<ImageGridTHW>& grids,
                       const VisionConfig& cfg,
                       std::string& err) {
    size_t n_pads = 0;
    for (int32_t id : token_ids) {
        if (id == cfg.image_token_id) ++n_pads;
    }
    if (n_pads != grids.size()) {
        err = "image placeholder count (" + std::to_string(n_pads) + ") does not match provided images (" +
              std::to_string(grids.size()) + ")";
        return false;
    }
    if (grids.empty()) return true;

    std::vector<int32_t> expanded;
    size_t extra = 0;
    for (const auto& g : grids) extra += g.merged_tokens(cfg.spatial_merge_size);
    expanded.reserve(token_ids.size() + extra);

    size_t img_i = 0;
    for (int32_t id : token_ids) {
        if (id == cfg.image_token_id) {
            const uint32_t cnt = grids[img_i++].merged_tokens(cfg.spatial_merge_size);
            expanded.insert(expanded.end(), cnt, cfg.image_token_id);
        } else {
            expanded.push_back(id);
        }
    }
    token_ids.swap(expanded);
    return true;
}

bool compute_mrope_positions(const std::vector<int32_t>& token_ids,
                             const std::vector<ImageGridTHW>& grids,
                             const VisionConfig& cfg,
                             std::vector<RopePos3D>& out_pos3d,
                             int32_t& out_rope_delta,
                             std::string& err) {
    const size_t seq_len = token_ids.size();
    out_pos3d.resize(seq_len);
    const uint32_t ms = cfg.spatial_merge_size;

    int32_t current_pos = 0;
    size_t img_idx = 0;
    size_t i = 0;
    int32_t max_pos = -1;

    while (i < seq_len) {
        if (token_ids[i] != cfg.image_token_id) {
            out_pos3d[i] = RopePos3D{current_pos, current_pos, current_pos};
            max_pos = std::max(max_pos, current_pos);
            ++current_pos;
            ++i;
        } else {
            if (img_idx >= grids.size()) {
                err = "more <|image_pad|> spans than image_grid_thw entries";
                return false;
            }
            const ImageGridTHW& g = grids[img_idx++];
            const uint32_t llm_t = g.t;
            const uint32_t llm_h = g.h / ms;
            const uint32_t llm_w = g.w / ms;
            const uint32_t need = llm_t * llm_h * llm_w;
            if (i + need > seq_len) {
                err = "<|image_pad|> run shorter than grid merged tokens";
                return false;
            }
            for (uint32_t k = 0; k < need; ++k) {
                if (token_ids[i + k] != cfg.image_token_id) {
                    err = "non-contiguous <|image_pad|> span";
                    return false;
                }
            }
            size_t k = 0;
            for (uint32_t it = 0; it < llm_t; ++it) {
                for (uint32_t ih = 0; ih < llm_h; ++ih) {
                    for (uint32_t iw = 0; iw < llm_w; ++iw) {
                        const int32_t pt = current_pos + static_cast<int32_t>(it);
                        const int32_t ph = current_pos + static_cast<int32_t>(ih);
                        const int32_t pw = current_pos + static_cast<int32_t>(iw);
                        out_pos3d[i + k] = RopePos3D{pt, ph, pw};
                        max_pos = std::max({max_pos, pt, ph, pw});
                        ++k;
                    }
                }
            }
            current_pos += static_cast<int32_t>(std::max(llm_h, llm_w));
            i += need;
        }
    }

    if (img_idx != grids.size()) {
        err = "unused image_grid_thw entries (" + std::to_string(img_idx) + "/" + std::to_string(grids.size()) + ")";
        return false;
    }
    out_rope_delta = (seq_len > 0) ? (max_pos + 1 - static_cast<int32_t>(seq_len)) : 0;
    return true;
}

bool load_vision_config(const std::string& model_dir, VisionConfig& out, std::string& err) {
    out = VisionConfig{};
    const auto cfg_res = json::parse_file(model_dir + "/config.json");
    if (!cfg_res.ok || !cfg_res.value.is_object()) {
        err = "failed to parse config.json: " + cfg_res.error;
        return false;
    }
    const auto& root = cfg_res.value;
    if (const auto* v = root.get("vision_start_token_id"); v && v->is_number())
        out.vision_start_token_id = static_cast<int32_t>(v->as_i64(248053));
    if (const auto* v = root.get("vision_end_token_id"); v && v->is_number())
        out.vision_end_token_id = static_cast<int32_t>(v->as_i64(248054));
    if (const auto* v = root.get("image_token_id"); v && v->is_number())
        out.image_token_id = static_cast<int32_t>(v->as_i64(248056));
    if (const auto* v = root.get("video_token_id"); v && v->is_number())
        out.video_token_id = static_cast<int32_t>(v->as_i64(248057));

    const auto* vc = root.get("vision_config");
    if (!vc || !vc->is_object()) {
        out.has_vision = false;
        return true;
    }
    out.has_vision = true;
    auto u32 = [&](const char* k, uint32_t def) {
        const auto* v = vc->get(k);
        return (v && v->is_number()) ? static_cast<uint32_t>(v->as_i64(def)) : def;
    };
    out.depth = u32("depth", 27);
    out.hidden_size = u32("hidden_size", 1152);
    out.intermediate_size = u32("intermediate_size", 4304);
    out.num_heads = u32("num_heads", 16);
    out.head_dim = out.hidden_size / std::max(1u, out.num_heads);
    out.in_channels = u32("in_channels", 3);
    out.patch_size = u32("patch_size", 16);
    out.temporal_patch_size = u32("temporal_patch_size", 2);
    out.spatial_merge_size = u32("spatial_merge_size", 2);
    out.out_hidden_size = u32("out_hidden_size", 2048);
    out.num_position_embeddings = u32("num_position_embeddings", 2304);
    if (const auto* rp = vc->get("rope_parameters"); rp && rp->is_object()) {
        if (const auto* rt = rp->get("rope_theta"); rt && rt->is_number()) {
            out.rope_theta = rt->as_f64(10000.0);
        }
    }

    // Optional preprocessor_config.json
    const auto pp_res = json::parse_file(model_dir + "/preprocessor_config.json");
    if (pp_res.ok && pp_res.value.is_object()) {
        const auto& pp = pp_res.value;
        if (const auto* sz = pp.get("size"); sz && sz->is_object()) {
            if (const auto* lo = sz->get("shortest_edge"); lo && lo->is_number())
                out.min_pixels = static_cast<uint64_t>(lo->as_i64(65536));
            if (const auto* hi = sz->get("longest_edge"); hi && hi->is_number())
                out.max_pixels = static_cast<uint64_t>(hi->as_i64(16777216));
        }
        if (const auto* mn = pp.get("image_mean"); mn && mn->is_array() && mn->as_array().size() == 3) {
            for (int c = 0; c < 3; ++c) out.image_mean[c] = static_cast<float>(mn->as_array()[c].as_f64(0.5));
        }
        if (const auto* sd = pp.get("image_std"); sd && sd->is_array() && sd->as_array().size() == 3) {
            for (int c = 0; c < 3; ++c) out.image_std[c] = static_cast<float>(sd->as_array()[c].as_f64(0.5));
        }
    }
    return true;
}

// ============================================================================
// Qwen4VisionEncoder (On-Demand Host Loader + Borrowed/Transient GPU Forward)
// ============================================================================
void Qwen4VisionEncoder::compute_layouts() {
    auto bump = [](uint64_t& off, uint64_t bytes) -> uint64_t {
        off = align_up(off, 256ull);
        const uint64_t r = off;
        off += bytes;
        return r;
    };
    const uint64_t H = cfg_.hidden_size;
    const uint64_t I = cfg_.intermediate_size;
    const uint64_t P = cfg_.patch_input_dim();
    const uint64_t M = cfg_.merge_hidden_size();
    const uint64_t O = cfg_.out_hidden_size;

    uint64_t off = 0;
    patch_pos_layout_.patch_w_off = bump(off, H * P * sizeof(uint16_t));
    patch_pos_layout_.patch_b_off = bump(off, H * sizeof(float));
    patch_pos_layout_.pos_w_off = bump(off, static_cast<uint64_t>(cfg_.num_position_embeddings) * H * sizeof(uint16_t));
    patch_pos_layout_.total_bytes = align_up(off, 256ull);

    off = 0;
    block_layout_.norm1_w_off = bump(off, H * sizeof(float));
    block_layout_.norm1_b_off = bump(off, H * sizeof(float));
    block_layout_.qkv_w_off = bump(off, (3ull * H) * H * sizeof(uint16_t));
    block_layout_.qkv_b_off = bump(off, (3ull * H) * sizeof(float));
    block_layout_.proj_w_off = bump(off, H * H * sizeof(uint16_t));
    block_layout_.proj_b_off = bump(off, H * sizeof(float));
    block_layout_.norm2_w_off = bump(off, H * sizeof(float));
    block_layout_.norm2_b_off = bump(off, H * sizeof(float));
    block_layout_.fc1_w_off = bump(off, I * H * sizeof(uint16_t));
    block_layout_.fc1_b_off = bump(off, I * sizeof(float));
    block_layout_.fc2_w_off = bump(off, H * I * sizeof(uint16_t));
    block_layout_.fc2_b_off = bump(off, H * sizeof(float));
    block_layout_.total_bytes = align_up(off, 256ull);

    off = 0;
    merger_layout_.norm_w_off = bump(off, H * sizeof(float));
    merger_layout_.norm_b_off = bump(off, H * sizeof(float));
    merger_layout_.fc1_w_off = bump(off, M * M * sizeof(uint16_t));
    merger_layout_.fc1_b_off = bump(off, M * sizeof(float));
    merger_layout_.fc2_w_off = bump(off, O * M * sizeof(uint16_t));
    merger_layout_.fc2_b_off = bump(off, O * sizeof(float));
    merger_layout_.total_bytes = align_up(off, 256ull);
}

bool Qwen4VisionEncoder::init(const std::string& model_dir, std::string& err) {
    release();
    model_dir_ = model_dir;
    if (!load_vision_config(model_dir, cfg_, err)) return false;
    if (cfg_.has_vision) compute_layouts();
    return true;
}

void Qwen4VisionEncoder::release() {
    host_patch_pos_.clear();
    host_patch_pos_.shrink_to_fit();
    host_blocks_.clear();
    host_blocks_.shrink_to_fit();
    host_merger_.clear();
    host_merger_.shrink_to_fit();
    loaded_ = false;
}

bool Qwen4VisionEncoder::ensure_weights_loaded(std::string& err) {
    if (loaded_) return true;
    if (!cfg_.has_vision) {
        err = "checkpoint has no vision_config";
        return false;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir_, err)) return false;

    auto read_bf16 = [&](const std::string& name, uint8_t* dst, uint64_t expected_elems) -> bool {
        const TensorInfo* ti = ar.find(name);
        if (!ti) {
            err = "missing vision tensor: " + name;
            return false;
        }
        if (static_cast<uint64_t>(ti->numel()) != expected_elems) {
            err = "vision tensor shape mismatch for " + name;
            return false;
        }
        if (ti->dtype != DType::BF16) {
            err = "vision tensor expected BF16 for " + name;
            return false;
        }
        return ar.read_tensor(*ti, dst, err);
    };

    auto read_f32_from_any = [&](const std::string& name, float* dst, uint64_t expected_elems) -> bool {
        const TensorInfo* ti = ar.find(name);
        if (!ti) {
            err = "missing vision tensor: " + name;
            return false;
        }
        if (static_cast<uint64_t>(ti->numel()) != expected_elems) {
            err = "vision tensor shape mismatch for " + name;
            return false;
        }
        if (ti->dtype == DType::F32) {
            return ar.read_tensor(*ti, dst, err);
        }
        if (ti->dtype == DType::BF16) {
            std::vector<uint16_t> tmp(expected_elems);
            if (!ar.read_tensor(*ti, tmp.data(), err)) return false;
            for (uint64_t i = 0; i < expected_elems; ++i) dst[i] = bf16_to_f32_host(tmp[i]);
            return true;
        }
        err = "unsupported dtype for vision 1D tensor " + name;
        return false;
    };

    const uint64_t H = cfg_.hidden_size;
    const uint64_t I = cfg_.intermediate_size;
    const uint64_t P = cfg_.patch_input_dim();
    const uint64_t M = cfg_.merge_hidden_size();
    const uint64_t O = cfg_.out_hidden_size;

    // 1. PatchEmbed + PosEmbed
    host_patch_pos_.assign(patch_pos_layout_.total_bytes, 0);
    if (!read_bf16("model.visual.patch_embed.proj.weight", host_patch_pos_.data() + patch_pos_layout_.patch_w_off, H * P))
        return false;
    if (!read_f32_from_any("model.visual.patch_embed.proj.bias",
                           reinterpret_cast<float*>(host_patch_pos_.data() + patch_pos_layout_.patch_b_off), H))
        return false;
    if (!read_bf16("model.visual.pos_embed.weight", host_patch_pos_.data() + patch_pos_layout_.pos_w_off,
                   static_cast<uint64_t>(cfg_.num_position_embeddings) * H))
        return false;

    // 2. 27 ViT blocks
    host_blocks_.resize(cfg_.depth);
    for (uint32_t l = 0; l < cfg_.depth; ++l) {
        const std::string pfx = "model.visual.blocks." + std::to_string(l) + ".";
        auto& slab = host_blocks_[l];
        slab.assign(block_layout_.total_bytes, 0);
        uint8_t* base = slab.data();
        if (!read_f32_from_any(pfx + "norm1.weight", reinterpret_cast<float*>(base + block_layout_.norm1_w_off), H)) return false;
        if (!read_f32_from_any(pfx + "norm1.bias", reinterpret_cast<float*>(base + block_layout_.norm1_b_off), H)) return false;
        if (!read_bf16(pfx + "attn.qkv.weight", base + block_layout_.qkv_w_off, 3ull * H * H)) return false;
        if (!read_f32_from_any(pfx + "attn.qkv.bias", reinterpret_cast<float*>(base + block_layout_.qkv_b_off), 3ull * H)) return false;
        if (!read_bf16(pfx + "attn.proj.weight", base + block_layout_.proj_w_off, H * H)) return false;
        if (!read_f32_from_any(pfx + "attn.proj.bias", reinterpret_cast<float*>(base + block_layout_.proj_b_off), H)) return false;
        if (!read_f32_from_any(pfx + "norm2.weight", reinterpret_cast<float*>(base + block_layout_.norm2_w_off), H)) return false;
        if (!read_f32_from_any(pfx + "norm2.bias", reinterpret_cast<float*>(base + block_layout_.norm2_b_off), H)) return false;
        if (!read_bf16(pfx + "mlp.linear_fc1.weight", base + block_layout_.fc1_w_off, I * H)) return false;
        if (!read_f32_from_any(pfx + "mlp.linear_fc1.bias", reinterpret_cast<float*>(base + block_layout_.fc1_b_off), I)) return false;
        if (!read_bf16(pfx + "mlp.linear_fc2.weight", base + block_layout_.fc2_w_off, H * I)) return false;
        if (!read_f32_from_any(pfx + "mlp.linear_fc2.bias", reinterpret_cast<float*>(base + block_layout_.fc2_b_off), H)) return false;
    }

    // 3. PatchMerger
    host_merger_.assign(merger_layout_.total_bytes, 0);
    {
        uint8_t* base = host_merger_.data();
        if (!read_f32_from_any("model.visual.merger.norm.weight", reinterpret_cast<float*>(base + merger_layout_.norm_w_off), H)) return false;
        if (!read_f32_from_any("model.visual.merger.norm.bias", reinterpret_cast<float*>(base + merger_layout_.norm_b_off), H)) return false;
        if (!read_bf16("model.visual.merger.linear_fc1.weight", base + merger_layout_.fc1_w_off, M * M)) return false;
        if (!read_f32_from_any("model.visual.merger.linear_fc1.bias", reinterpret_cast<float*>(base + merger_layout_.fc1_b_off), M)) return false;
        if (!read_bf16("model.visual.merger.linear_fc2.weight", base + merger_layout_.fc2_w_off, O * M)) return false;
        if (!read_f32_from_any("model.visual.merger.linear_fc2.bias", reinterpret_cast<float*>(base + merger_layout_.fc2_b_off), O)) return false;
    }

    loaded_ = true;
    return true;
}

uint64_t Qwen4VisionEncoder::estimate_workspace_bytes(uint32_t total_patches) const {
    const uint64_t N = std::max<uint64_t>(4ull, total_patches);
    const uint64_t H = cfg_.hidden_size;
    const uint64_t I = cfg_.intermediate_size;
    const uint64_t P = cfg_.patch_input_dim();
    const uint64_t M = cfg_.merge_hidden_size();
    const uint64_t O = cfg_.out_hidden_size;
    const uint64_t ms2 = static_cast<uint64_t>(cfg_.spatial_merge_size) * cfg_.spatial_merge_size;
    const uint64_t N_merged = std::max<uint64_t>(1ull, N / ms2);
    const uint64_t tile_p = std::min<uint64_t>(N, 512ull);
    const uint64_t tile_m = std::min<uint64_t>(N_merged, 256ull);

    uint64_t off = 0;
    auto bump = [&](uint64_t b) { off = align_up(off, 256ull) + b; };
    const uint64_t w_a_bytes = std::max({patch_pos_layout_.total_bytes, block_layout_.total_bytes, merger_layout_.total_bytes});
    bump(w_a_bytes);                                     // w_buf_a
    bump(block_layout_.total_bytes);                     // w_buf_b (double-buffered block staging)
    bump(N * H * sizeof(float));                         // d_hidden
    bump(N * H * sizeof(float));                         // d_normed
    bump(N * 3ull * H * sizeof(float));                  // d_qkv
    bump(N * H * sizeof(float));                         // d_attn_out
    bump(std::max({tile_p * P, tile_p * I, tile_m * M}) * sizeof(float));  // d_tile_f32
    bump(tile_m * O * sizeof(float));                    // d_merger_out_f32
    bump(std::max({N * H, tile_p * P, tile_p * I, tile_m * M}) * sizeof(uint16_t));  // d_x_bf16
    bump(N * 3ull * H * sizeof(uint16_t));               // d_qkv_heads_bf16 (for Tensor Core tiled attention)
    bump(24ull << 20);                                   // d_attn_scores_scratch (S_f32 + P_bf16 + O_tile_f32)
    bump(N_merged * O * sizeof(uint16_t));               // d_out_bf16
    bump(16ull << 20);                                   // cuBLAS workspace (16 MiB)
    return align_up(off, 256ull);
}

bool Qwen4VisionEncoder::encode_images(const std::vector<PreprocessedImage>& images,
                                       VisionEmbeddingBatch& out,
                                       ops::BlasContext* blas,
                                       void* stream,
                                       void* copy_stream,
                                       uint8_t* borrowed_vram,
                                       uint64_t borrowed_vram_bytes,
                                       std::string& err) {
    out = VisionEmbeddingBatch{};
    if (images.empty()) return true;
    if (!ensure_weights_loaded(err)) return false;

    uint32_t total_patches = 0;
    uint32_t total_merged = 0;
    const uint32_t ms = cfg_.spatial_merge_size;
    for (const auto& im : images) {
        if (im.grid.h == 0 || im.grid.w == 0 || (im.grid.h % ms) != 0 || (im.grid.w % ms) != 0) {
            err = "vision image grid dimensions must be non-zero multiples of spatial_merge_size";
            return false;
        }
        const uint32_t np = im.grid.num_patches();
        if (im.patches.size() != static_cast<size_t>(np) * cfg_.patch_input_dim()) {
            err = "vision preprocessed patch buffer size mismatch";
            return false;
        }
        total_patches += np;
        total_merged += im.grid.merged_tokens(ms);
        out.grids.push_back(im.grid);
    }

    const uint64_t need_bytes = estimate_workspace_bytes(total_patches);
    VramArena transient_arena;
    uint8_t* ws_base = borrowed_vram;
    if (ws_base != nullptr) {
        if (borrowed_vram_bytes < need_bytes) {
            err = "borrowed VRAM too small for vision encoder (" + std::to_string(borrowed_vram_bytes >> 20) +
                  " MiB < " + std::to_string(need_bytes >> 20) + " MiB needed)";
            return false;
        }
    } else {
        if (!transient_arena.init(need_bytes, err)) return false;
        ws_base = transient_arena.base();
    }

    ops::BlasContext local_blas;
    ops::BlasContext* active_blas = blas;
    void* owned_stream = nullptr;
    void* active_stream = stream;
    void* owned_copy_stream = nullptr;
    void* active_copy_stream = copy_stream;

    auto cleanup = [&]() {
        std::string ignored;
        if (active_blas) (void) active_blas->set_workspace(nullptr, 0, ignored);
        if (owned_copy_stream) cuda_stream_destroy(owned_copy_stream);
        if (owned_stream) cuda_stream_destroy(owned_stream);
    };

    if (!active_stream) {
        if (!cuda_stream_create(owned_stream, err)) return false;
        active_stream = owned_stream;
    }
    if (!active_copy_stream) {
        if (!cuda_stream_create(owned_copy_stream, err)) { cleanup(); return false; }
        active_copy_stream = owned_copy_stream;
    }
    if (!active_blas) {
        if (!local_blas.init(active_stream, err)) { cleanup(); return false; }
        active_blas = &local_blas;
    }

    // Carve workspace buffers (all 256-byte aligned)
    uint64_t off = 0;
    auto alloc = [&](uint64_t b) -> uint8_t* {
        off = align_up(off, 256ull);
        uint8_t* p = ws_base + off;
        off += b;
        return p;
    };
    const uint64_t N = total_patches;
    const uint64_t H = cfg_.hidden_size;
    const uint64_t I = cfg_.intermediate_size;
    const uint64_t P = cfg_.patch_input_dim();
    const uint64_t M = cfg_.merge_hidden_size();
    const uint64_t O = cfg_.out_hidden_size;
    const uint32_t tile_p = static_cast<uint32_t>(std::min<uint64_t>(N, 512ull));
    const uint32_t tile_m = static_cast<uint32_t>(std::min<uint64_t>(total_merged, 256ull));

    const uint64_t w_a_bytes = std::max({patch_pos_layout_.total_bytes, block_layout_.total_bytes, merger_layout_.total_bytes});
    uint8_t* d_w_a = alloc(w_a_bytes);
    uint8_t* d_w_b = alloc(block_layout_.total_bytes);
    auto* d_hidden = reinterpret_cast<float*>(alloc(N * H * sizeof(float)));
    auto* d_normed = reinterpret_cast<float*>(alloc(N * H * sizeof(float)));
    auto* d_qkv = reinterpret_cast<float*>(alloc(N * 3ull * H * sizeof(float)));
    auto* d_attn_out = reinterpret_cast<float*>(alloc(N * H * sizeof(float)));
    auto* d_tile_f32 = reinterpret_cast<float*>(alloc(std::max({static_cast<uint64_t>(tile_p) * P,
                                                                 static_cast<uint64_t>(tile_p) * I,
                                                                 static_cast<uint64_t>(tile_m) * M}) * sizeof(float)));
    auto* d_merger_out = reinterpret_cast<float*>(alloc(static_cast<uint64_t>(tile_m) * O * sizeof(float)));
    auto* d_x_bf16 = reinterpret_cast<uint16_t*>(alloc(std::max({N * H, static_cast<uint64_t>(tile_p) * P,
                                                                  static_cast<uint64_t>(tile_p) * I,
                                                                  static_cast<uint64_t>(tile_m) * M}) * sizeof(uint16_t)));
    auto* d_qkv_heads_bf16 = reinterpret_cast<uint16_t*>(alloc(N * 3ull * H * sizeof(uint16_t)));
    constexpr uint64_t kAttnScratchBytes = 24ull << 20;
    uint8_t* d_attn_scratch = alloc(kAttnScratchBytes);
    auto* d_out_bf16 = reinterpret_cast<uint16_t*>(alloc(static_cast<uint64_t>(total_merged) * O * sizeof(uint16_t)));
    uint8_t* d_blas_ws = alloc(16ull << 20);
    EXTENSA_ASSERT(off <= need_bytes);

    if (!active_blas->set_workspace(d_blas_ws, 16ull << 20, err)) { cleanup(); return false; }

    // 1. PatchEmbed + Learned 2D Bilinear PosEmbed
    if (!cuda_copy_h2d_async(d_w_a, host_patch_pos_.data(), patch_pos_layout_.total_bytes, active_stream, err)) {
        cleanup(); return false;
    }
    const auto* d_patch_w = reinterpret_cast<const uint16_t*>(d_w_a + patch_pos_layout_.patch_w_off);
    const auto* d_patch_b = reinterpret_cast<const float*>(d_w_a + patch_pos_layout_.patch_b_off);
    const auto* d_pos_w = reinterpret_cast<const uint16_t*>(d_w_a + patch_pos_layout_.pos_w_off);

    uint32_t seg_off = 0;
    const uint32_t pos_side = cfg_.pos_grid_side();
    for (const auto& im : images) {
        const uint32_t np = im.grid.num_patches();
        for (uint32_t local = 0; local < np; local += tile_p) {
            const uint32_t tc = std::min<uint32_t>(tile_p, np - local);
            const float* src = im.patches.data() + static_cast<size_t>(local) * P;
            if (!cuda_copy_h2d_async(d_tile_f32, src, static_cast<uint64_t>(tc) * P * sizeof(float), active_stream, err)) {
                cleanup(); return false;
            }
            float* dst_h = d_hidden + static_cast<size_t>(seg_off + local) * H;
            if (!active_blas->gemm_bf16_batch(d_patch_w, d_tile_f32, dst_h, tc, static_cast<uint32_t>(H),
                                              static_cast<uint32_t>(P), d_x_bf16, active_stream, err)) {
                cleanup(); return false;
            }
            if (!vision_kernels::add_bias_f32(dst_h, d_patch_b, tc, static_cast<uint32_t>(H), active_stream, err)) {
                cleanup(); return false;
            }
        }
        if (!vision_kernels::add_pos_embed_bilinear(d_hidden + static_cast<size_t>(seg_off) * H, d_pos_w, pos_side,
                                                    im.grid.t, im.grid.h, im.grid.w, ms, static_cast<uint32_t>(H),
                                                    active_stream, err)) {
            cleanup(); return false;
        }
        seg_off += np;
    }

    // 2. 27 ViT Blocks with double-buffered async weight prefetching on copy_stream
    void* ev_ready[2]{nullptr, nullptr};
    void* ev_free[2]{nullptr, nullptr};
    auto destroy_events = [&]() {
        for (int i = 0; i < 2; ++i) {
            if (ev_ready[i]) cuda_event_destroy(ev_ready[i]);
            if (ev_free[i]) cuda_event_destroy(ev_free[i]);
        }
    };
    for (int i = 0; i < 2; ++i) {
        if (!cuda_event_create(ev_ready[i], err) || !cuda_event_create(ev_free[i], err)) {
            destroy_events(); cleanup(); return false;
        }
    }

    // Wait for patch/pos stage to finish reading d_w_a before staging block 0 into d_w_a
    if (!cuda_event_record(ev_free[0], active_stream, err) ||
        !cuda_stream_wait_event(active_copy_stream, ev_free[0], err)) {
        destroy_events(); cleanup(); return false;
    }
    if (cfg_.depth > 0) {
        if (!cuda_copy_h2d_async(d_w_a, host_blocks_[0].data(), block_layout_.total_bytes, active_copy_stream, err) ||
            !cuda_event_record(ev_ready[0], active_copy_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
    }

    uint8_t* w_bufs[2] = {d_w_a, d_w_b};
    for (uint32_t l = 0; l < cfg_.depth; ++l) {
        const int cur = static_cast<int>(l & 1u);
        const int nxt = cur ^ 1;
        if (!cuda_stream_wait_event(active_stream, ev_ready[cur], err)) {
            destroy_events(); cleanup(); return false;
        }
        if (l + 1u < cfg_.depth) {
            if (l > 0u) {
                if (!cuda_stream_wait_event(active_copy_stream, ev_free[nxt], err)) {
                    destroy_events(); cleanup(); return false;
                }
            }
            if (!cuda_copy_h2d_async(w_bufs[nxt], host_blocks_[l + 1u].data(), block_layout_.total_bytes,
                                     active_copy_stream, err) ||
                !cuda_event_record(ev_ready[nxt], active_copy_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
        }

        uint8_t* wb = w_bufs[cur];
        const auto* norm1_w = reinterpret_cast<const float*>(wb + block_layout_.norm1_w_off);
        const auto* norm1_b = reinterpret_cast<const float*>(wb + block_layout_.norm1_b_off);
        const auto* qkv_w = reinterpret_cast<const uint16_t*>(wb + block_layout_.qkv_w_off);
        const auto* qkv_b = reinterpret_cast<const float*>(wb + block_layout_.qkv_b_off);
        const auto* proj_w = reinterpret_cast<const uint16_t*>(wb + block_layout_.proj_w_off);
        const auto* proj_b = reinterpret_cast<const float*>(wb + block_layout_.proj_b_off);
        const auto* norm2_w = reinterpret_cast<const float*>(wb + block_layout_.norm2_w_off);
        const auto* norm2_b = reinterpret_cast<const float*>(wb + block_layout_.norm2_b_off);
        const auto* fc1_w = reinterpret_cast<const uint16_t*>(wb + block_layout_.fc1_w_off);
        const auto* fc1_b = reinterpret_cast<const float*>(wb + block_layout_.fc1_b_off);
        const auto* fc2_w = reinterpret_cast<const uint16_t*>(wb + block_layout_.fc2_w_off);
        const auto* fc2_b = reinterpret_cast<const float*>(wb + block_layout_.fc2_b_off);

        // Norm1 -> QKV GEMM
        if (!vision_kernels::layernorm_f32(d_hidden, norm1_w, norm1_b, d_normed, total_patches,
                                           static_cast<uint32_t>(H), 1e-6f, active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
        if (!active_blas->gemm_bf16_batch(qkv_w, d_normed, d_qkv, total_patches, static_cast<uint32_t>(3u * H),
                                          static_cast<uint32_t>(H), d_x_bf16, active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }

        // Per-image 2D axial RoPE + bidirectional self-attention
        // Uses Blackwell BF16 Tensor Core tiled attention for large images (N > 256) -> ~25x faster than scalar!
        uint32_t s_off = 0;
        for (const auto& im : images) {
            const uint32_t np = im.grid.num_patches();
            float* seg_qkv = d_qkv + static_cast<size_t>(s_off) * (3u * H);
            float* seg_out = d_attn_out + static_cast<size_t>(s_off) * H;
            if (!vision_kernels::apply_rope_2d_qkv(seg_qkv, qkv_b, im.grid.t, im.grid.h, im.grid.w, ms,
                                                   cfg_.num_heads, cfg_.head_dim,
                                                   static_cast<float>(cfg_.rope_theta), active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
            if (np <= 256u) {
                if (!vision_kernels::flash_attn_bidir_f32(seg_qkv, seg_out, np, cfg_.num_heads, cfg_.head_dim,
                                                          active_stream, err)) {
                    destroy_events(); cleanup(); return false;
                }
            } else {
                const uint32_t nh = cfg_.num_heads;
                const uint32_t hd = cfg_.head_dim;
                uint16_t* q_h_all = d_qkv_heads_bf16;
                uint16_t* k_h_all = q_h_all + static_cast<size_t>(nh) * np * hd;
                uint16_t* v_ht_all = k_h_all + static_cast<size_t>(nh) * np * hd;
                if (!vision_kernels::pack_qkv_heads_bf16(seg_qkv, q_h_all, k_h_all, v_ht_all, np, nh, hd,
                                                         active_stream, err)) {
                    destroy_events(); cleanup(); return false;
                }
                // Carve S_f32 [bq, np], P_bf16 [bq, np], O_tile_f32 [bq, hd] inside kAttnScratchBytes (24 MiB)
                const uint64_t bytes_per_q = static_cast<uint64_t>(np) * 6ull + static_cast<uint64_t>(hd) * 4ull + 64ull;
                const uint32_t max_bq = static_cast<uint32_t>(std::clamp<uint64_t>(
                    (kAttnScratchBytes - 1024ull) / std::max<uint64_t>(1ull, bytes_per_q), 16ull, 512ull));
                const uint32_t bq_tile = std::min<uint32_t>(np, max_bq);
                const uint64_t s_bytes = align_up(static_cast<uint64_t>(bq_tile) * np * sizeof(float), 256ull);
                const uint64_t p_bytes = align_up(static_cast<uint64_t>(bq_tile) * np * sizeof(uint16_t), 256ull);
                auto* d_s_f32 = reinterpret_cast<float*>(d_attn_scratch);
                auto* d_p_bf16 = reinterpret_cast<uint16_t*>(d_attn_scratch + s_bytes);
                auto* d_o_tile = reinterpret_cast<float*>(d_attn_scratch + s_bytes + p_bytes);

                for (uint32_t h = 0; h < nh; ++h) {
                    const uint16_t* q_h = q_h_all + static_cast<size_t>(h) * np * hd;
                    const uint16_t* k_h = k_h_all + static_cast<size_t>(h) * np * hd;
                    const uint16_t* v_ht = v_ht_all + static_cast<size_t>(h) * hd * np;
                    for (uint32_t q0 = 0; q0 < np; q0 += bq_tile) {
                        const uint32_t bq = std::min<uint32_t>(bq_tile, np - q0);
                        // S_f32[bq, np] = Q_h[q0..q0+bq, hd] @ K_h[np, hd]^T
                        if (!active_blas->gemm_bf16_raw(k_h, q_h + static_cast<size_t>(q0) * hd, d_s_f32,
                                                        bq, np, hd, active_stream, err)) {
                            destroy_events(); cleanup(); return false;
                        }
                        if (!vision_kernels::softmax_rows_f32_to_bf16(d_s_f32, d_p_bf16, bq, np, active_stream, err)) {
                            destroy_events(); cleanup(); return false;
                        }
                        // O_tile[bq, hd] = P_bf16[bq, np] @ (V_ht[hd, np])^T
                        if (!active_blas->gemm_bf16_raw(v_ht, d_p_bf16, d_o_tile, bq, hd, np, active_stream, err)) {
                            destroy_events(); cleanup(); return false;
                        }
                        if (!vision_kernels::scatter_head_out_f32(d_o_tile, seg_out, q0, bq, h, nh, hd,
                                                                  active_stream, err)) {
                            destroy_events(); cleanup(); return false;
                        }
                    }
                }
            }
            s_off += np;
        }

        // Output proj + residual
        if (!active_blas->gemm_bf16_batch(proj_w, d_attn_out, d_normed, total_patches, static_cast<uint32_t>(H),
                                          static_cast<uint32_t>(H), d_x_bf16, active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
        if (!vision_kernels::residual_add_bias_f32(d_hidden, d_normed, proj_b, total_patches,
                                                   static_cast<uint32_t>(H), active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }

        // Norm2 + tiled MLP (gelu_pytorch_tanh) + residual
        if (!vision_kernels::layernorm_f32(d_hidden, norm2_w, norm2_b, d_normed, total_patches,
                                           static_cast<uint32_t>(H), 1e-6f, active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
        for (uint32_t off_p = 0; off_p < total_patches; off_p += tile_p) {
            const uint32_t tc = std::min<uint32_t>(tile_p, total_patches - off_p);
            if (!active_blas->gemm_bf16_batch(fc1_w, d_normed + static_cast<size_t>(off_p) * H, d_tile_f32, tc,
                                              static_cast<uint32_t>(I), static_cast<uint32_t>(H), d_x_bf16,
                                              active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
            if (!vision_kernels::bias_gelu_tanh_f32(d_tile_f32, fc1_b, tc, static_cast<uint32_t>(I), active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
            if (!active_blas->gemm_bf16_batch(fc2_w, d_tile_f32, d_attn_out + static_cast<size_t>(off_p) * H, tc,
                                              static_cast<uint32_t>(H), static_cast<uint32_t>(I), d_x_bf16,
                                              active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
            if (!vision_kernels::residual_add_bias_f32(d_hidden + static_cast<size_t>(off_p) * H,
                                                       d_attn_out + static_cast<size_t>(off_p) * H, fc2_b, tc,
                                                       static_cast<uint32_t>(H), active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
        }

        if (!cuda_event_record(ev_free[cur], active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
    }
    destroy_events();

    // 3. PatchMerger (pre-shuffle LayerNorm -> 2x2 concat [N_merged, 4608] -> fc1 + exact GELU -> fc2 -> BF16)
    if (!cuda_stream_sync(active_copy_stream, err)) { cleanup(); return false; }
    if (!cuda_copy_h2d_async(d_w_a, host_merger_.data(), merger_layout_.total_bytes, active_stream, err)) {
        cleanup(); return false;
    }
    const auto* m_norm_w = reinterpret_cast<const float*>(d_w_a + merger_layout_.norm_w_off);
    const auto* m_norm_b = reinterpret_cast<const float*>(d_w_a + merger_layout_.norm_b_off);
    const auto* m_fc1_w = reinterpret_cast<const uint16_t*>(d_w_a + merger_layout_.fc1_w_off);
    const auto* m_fc1_b = reinterpret_cast<const float*>(d_w_a + merger_layout_.fc1_b_off);
    const auto* m_fc2_w = reinterpret_cast<const uint16_t*>(d_w_a + merger_layout_.fc2_w_off);
    const auto* m_fc2_b = reinterpret_cast<const float*>(d_w_a + merger_layout_.fc2_b_off);

    if (!vision_kernels::layernorm_f32(d_hidden, m_norm_w, m_norm_b, d_normed, total_patches,
                                       static_cast<uint32_t>(H), 1e-6f, active_stream, err)) {
        cleanup(); return false;
    }
    for (uint32_t off_m = 0; off_m < total_merged; off_m += tile_m) {
        const uint32_t tm = std::min<uint32_t>(tile_m, total_merged - off_m);
        if (!active_blas->gemm_bf16_batch(m_fc1_w, d_normed + static_cast<size_t>(off_m) * M, d_tile_f32, tm,
                                          static_cast<uint32_t>(M), static_cast<uint32_t>(M), d_x_bf16,
                                          active_stream, err)) {
            cleanup(); return false;
        }
        if (!vision_kernels::bias_gelu_exact_f32(d_tile_f32, m_fc1_b, tm, static_cast<uint32_t>(M), active_stream, err)) {
            cleanup(); return false;
        }
        if (!active_blas->gemm_bf16_batch(m_fc2_w, d_tile_f32, d_merger_out, tm, static_cast<uint32_t>(O),
                                          static_cast<uint32_t>(M), d_x_bf16, active_stream, err)) {
            cleanup(); return false;
        }
        if (!vision_kernels::add_bias_f32_to_bf16(d_merger_out, m_fc2_b,
                                                  d_out_bf16 + static_cast<size_t>(off_m) * O, tm,
                                                  static_cast<uint32_t>(O), active_stream, err)) {
            cleanup(); return false;
        }
    }

    out.total_tokens = total_merged;
    out.embeddings_bf16.resize(static_cast<size_t>(total_merged) * O);
    if (!cuda_copy_d2h_async(out.embeddings_bf16.data(), d_out_bf16,
                             static_cast<uint64_t>(total_merged) * O * sizeof(uint16_t), active_stream, err)) {
        cleanup(); return false;
    }
    if (!cuda_stream_sync(active_stream, err)) {
        cleanup(); return false;
    }
    cleanup();
    return true;
}

}  // namespace extensa::models::qwen4_moe
