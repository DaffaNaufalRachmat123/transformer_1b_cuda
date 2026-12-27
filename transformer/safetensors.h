#pragma once
// =============================================================================
// SafeTensors I/O  (subset implementation)
// Supports BF16 and F32 tensors — sufficient for training + export.
//
// Format spec: https://huggingface.co/docs/safetensors/index
//   bytes 0-7   : uint64_le  N = length of JSON header
//   bytes 8..8+N: UTF-8 JSON  {"tensor_name": {"dtype":"BF16","shape":[…],"data_offsets":[s,e]}, …}
//   bytes 8+N.. : raw tensor data (tightly packed, no alignment gaps)
//
// Usage:
//   // Save
//   SafeTensorsWriter w("model.safetensors");
//   w.add_tensor("embed.weight", TensorDesc::BF16, {65536, 1152}, ptr);
//   w.finalize();
//
//   // Load
//   SafeTensorsLoader r("model.safetensors");
//   auto desc = r.tensor("embed.weight");
//   r.read_into_f32("embed.weight", out_ptr);
// =============================================================================

#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

// ---------------------------------------------------------------------------
// Dtype enum
// ---------------------------------------------------------------------------
enum class STDtype : uint8_t {
    F32  = 0,
    BF16 = 1,
    F16  = 2,
    I32  = 3,
    I8   = 4,
};

#ifdef USE_BF16
inline constexpr STDtype kActSTDtype = STDtype::BF16;
#else
inline constexpr STDtype kActSTDtype = STDtype::F16;
#endif

inline size_t dtype_bytes(STDtype d) {
    switch (d) {
        case STDtype::F32:  return 4;
        case STDtype::BF16: return 2;
        case STDtype::F16:  return 2;
        case STDtype::I32:  return 4;
        case STDtype::I8:   return 1;
    }
    return 4;
}

inline std::string dtype_str(STDtype d) {
    switch (d) {
        case STDtype::F32:  return "F32";
        case STDtype::BF16: return "BF16";
        case STDtype::F16:  return "F16";
        case STDtype::I32:  return "I32";
        case STDtype::I8:   return "I8";
    }
    return "F32";
}

inline STDtype dtype_from_str(const std::string& s) {
    if (s == "F32")  return STDtype::F32;
    if (s == "BF16") return STDtype::BF16;
    if (s == "F16")  return STDtype::F16;
    if (s == "I32")  return STDtype::I32;
    if (s == "I8")   return STDtype::I8;
    throw std::runtime_error("Unsupported safetensors dtype: " + s);
}

// ---------------------------------------------------------------------------
// BF16 ↔ F32 conversion utilities (IEEE-754 RNE + quiet-NaN preservation)
// ---------------------------------------------------------------------------
inline float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        // Preserve quiet NaN (prevents 0x7fffffff + 0x8000 wraparound to -Inf)
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    // Round to nearest even
    uint32_t rounding_bias = 0x7fffu + ((u >> 16) & 1u);
    u += rounding_bias;
    return (uint16_t)(u >> 16);
}

// Convert array BF16→F32 in-place into dst (dst must have numel floats)
inline void bf16_to_f32_array(const uint16_t* src, float* dst, size_t numel) {
    for (size_t i = 0; i < numel; ++i)
        dst[i] = bf16_to_f32(src[i]);
}

// F32 → FP16 conversion (IEEE-754 half-precision RNE + subnormals + quiet-NaN)
inline uint16_t f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign  = (u >> 16) & 0x8000u;
    uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) {
        uint32_t payload = (u >> 13) & 0x03ffu;
        return (uint16_t)(sign | 0x7e00u | (payload ? payload : 1u));
    }
    if (abs_u >= 0x47800000u) {
        return (uint16_t)(sign | 0x7c00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return (uint16_t)sign;
        uint32_t exp_f    = (abs_u >> 23) & 0xffu;
        uint32_t shift    = 126u - exp_f; // [14..24]
        uint32_t sig      = (abs_u & 0x007fffffu) | 0x00800000u;
        uint32_t mant     = sig >> shift;
        uint32_t rem      = sig & ((1u << shift) - 1u);
        uint32_t half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (mant & 1u))) mant++;
        return (uint16_t)(sign | mant);
    }
    uint32_t exp_h  = (abs_u >> 23) - 127u + 15u;
    uint32_t mant_f = abs_u & 0x007fffffu;
    uint32_t mant   = mant_f >> 13;
    uint32_t rem    = mant_f & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        mant++;
        if (mant == 0x0400u) {
            mant = 0;
            exp_h++;
            if (exp_h >= 31u) return (uint16_t)(sign | 0x7c00u);
        }
    }
    return (uint16_t)(sign | (exp_h << 10) | mant);
}

// FP16 → F32 conversion (IEEE 754 half-precision)
inline float f16_to_f32(uint16_t v) {
    uint32_t sign     = (v >> 15) & 0x1;
    uint32_t exponent = (v >> 10) & 0x1F;
    uint32_t mantissa = v & 0x3FF;
    if (exponent == 0)
        return (sign ? -1.0f : 1.0f) * (mantissa / 1024.0f) * 6.103515625e-5f;
    if (exponent == 31) {
        uint32_t bits = (sign << 31) | (0xFF << 23) | (mantissa << 13);
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
    uint32_t bits = (sign << 31) | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// Convert array F16→F32
inline void f16_to_f32_array(const uint16_t* src, float* dst, size_t numel) {
    for (size_t i = 0; i < numel; ++i)
        dst[i] = f16_to_f32(src[i]);
}

// Convert array F32→BF16 into dst (dst must have numel uint16_t)
inline void f32_to_bf16_array(const float* src, uint16_t* dst, size_t numel) {
    for (size_t i = 0; i < numel; ++i)
        dst[i] = f32_to_bf16(src[i]);
}

// ---------------------------------------------------------------------------
// Tensor descriptor (metadata only, no data ownership)
// ---------------------------------------------------------------------------
struct TensorDesc {
    std::string name;
    STDtype     dtype = STDtype::F32;
    std::vector<uint32_t> shape;
    uint64_t    data_offset_start = 0;
    uint64_t    data_offset_end   = 0;

    size_t numel() const {
        // Per SafeTensors spec, 0-D scalar shape={} has 1 element.
        size_t n = 1;
        for (auto d : shape) {
            if (d == 0) return 0;
            if (n > (static_cast<size_t>(-1) / static_cast<size_t>(d)))
                throw std::runtime_error("TensorDesc::numel overflow for " + name);
            n *= d;
        }
        return n;
    }

    size_t byte_size() const {
        size_t n = numel();
        size_t b = dtype_bytes(dtype);
        if (b > 0 && n > (static_cast<size_t>(-1) / b))
            throw std::runtime_error("TensorDesc::byte_size overflow for " + name);
        return n * b;
    }
};

// ---------------------------------------------------------------------------
// Minimal JSON emitter (no dependencies)
// ---------------------------------------------------------------------------
namespace detail {

inline std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"')  out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else out += c;
    }
    out += '"';
    return out;
}

inline std::string shape_to_json(const std::vector<uint32_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

// Minimal JSON parser — parses only the SafeTensors header structure.
// Returns map: name → TensorDesc (shape + dtype + offsets)
// Does NOT validate full JSON — only the subset SafeTensors uses.
struct MiniParser {
    const char* p;
    const char* end;

    MiniParser(const char* data, size_t len) : p(data), end(data + len) {}

    void skip_ws() { while (p < end && (*p==' '||*p=='\t'||*p=='\n'||*p=='\r')) ++p; }

    char peek() { skip_ws(); return (p < end) ? *p : 0; }
    char consume() { skip_ws(); return (p < end) ? *p++ : 0; }

    void expect(char c) {
        char got = consume();
        if (got != c) throw std::runtime_error(std::string("JSON parse: expected '") + c + "' got '" + got + "'");
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) throw std::runtime_error("JSON parse: unterminated escape in string");
                switch (*p) {
                    case '"':  out += '"';  break;
                    case '\\': out += '\\'; break;
                    case '/':  out += '/';  break;
                    case 'b':  out += '\b'; break;
                    case 'f':  out += '\f'; break;
                    case 'n':  out += '\n'; break;
                    case 'r':  out += '\r'; break;
                    case 't':  out += '\t'; break;
                    default:   out += *p;   break;
                }
            } else {
                out += *p;
            }
            ++p;
        }
        expect('"');
        return out;
    }

    uint64_t parse_u64() {
        skip_ws();
        if (p >= end) throw std::runtime_error("JSON parse: unexpected EOF expecting integer");
        if (*p == '-') throw std::runtime_error("JSON parse: negative value not allowed in shape/offsets");
        if (*p < '0' || *p > '9')
            throw std::runtime_error(std::string("JSON parse: expected digit, got '") + *p + "'");
        uint64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            uint64_t d = (uint64_t)(*p - '0');
            if (v > (UINT64_MAX - d) / 10ULL)
                throw std::runtime_error("JSON parse: uint64 overflow");
            v = v * 10ULL + d;
            ++p;
        }
        return v;
    }

    std::vector<uint32_t> parse_array_int() {
        expect('[');
        std::vector<uint32_t> arr;
        if (peek() == ']') { ++p; return arr; }
        while (true) {
            uint64_t v = parse_u64();
            if (v > UINT32_MAX) throw std::runtime_error("JSON parse: shape dim exceeds uint32");
            arr.push_back((uint32_t)v);
            char c = peek();
            if (c == ',') { ++p; continue; }
            break;
        }
        expect(']');
        return arr;
    }

    // Properly skips any JSON value (strings with escaped quotes/braces, nested
    // objects/arrays, literals true/false/null, and numbers) with full bounds checking.
    void skip_json_value(int depth = 0) {
        if (depth > 64) throw std::runtime_error("JSON parse: nesting too deep");
        char c = peek();
        if (c == 0) throw std::runtime_error("JSON parse: unexpected EOF in value");
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++p;
            if (peek() == '}') { ++p; return; }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_json_value(depth + 1);
                if (peek() == ',') { ++p; continue; }
                break;
            }
            expect('}');
        } else if (c == '[') {
            ++p;
            if (peek() == ']') { ++p; return; }
            while (true) {
                skip_json_value(depth + 1);
                if (peek() == ',') { ++p; continue; }
                break;
            }
            expect(']');
        } else if (c == 't') {
            if ((size_t)(end - p) < 4 || std::memcmp(p, "true", 4) != 0)
                throw std::runtime_error("JSON parse: invalid token (expected true)");
            p += 4;
        } else if (c == 'f') {
            if ((size_t)(end - p) < 5 || std::memcmp(p, "false", 5) != 0)
                throw std::runtime_error("JSON parse: invalid token (expected false)");
            p += 5;
        } else if (c == 'n') {
            if ((size_t)(end - p) < 4 || std::memcmp(p, "null", 4) != 0)
                throw std::runtime_error("JSON parse: invalid token (expected null)");
            p += 4;
        } else {
            // Number token
            while (p < end && *p != ',' && *p != '}' && *p != ']' &&
                   *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
                ++p;
            }
        }
    }

    std::map<std::string, TensorDesc> parse_header() {
        std::map<std::string, TensorDesc> result;
        expect('{');
        while (peek() != '}') {
            if (p >= end) throw std::runtime_error("JSON parse: unterminated header object");
            std::string key = parse_string();
            expect(':');
            if (key == "__metadata__") {
                skip_json_value();
            } else {
                TensorDesc td;
                td.name = key;
                bool has_dtype = false, has_shape = false, has_offsets = false;
                expect('{');
                while (peek() != '}') {
                    if (p >= end) throw std::runtime_error("JSON parse: unterminated tensor object");
                    std::string field = parse_string();
                    expect(':');
                    if (field == "dtype") {
                        td.dtype = dtype_from_str(parse_string());
                        has_dtype = true;
                    } else if (field == "shape") {
                        td.shape = parse_array_int();
                        has_shape = true;
                    } else if (field == "data_offsets") {
                        expect('[');
                        td.data_offset_start = parse_u64();
                        expect(',');
                        td.data_offset_end   = parse_u64();
                        expect(']');
                        has_offsets = true;
                    } else {
                        skip_json_value();
                    }
                    if (peek() == ',') { ++p; }
                }
                expect('}');
                if (!has_dtype || !has_shape || !has_offsets)
                    throw std::runtime_error("SafeTensors: incomplete descriptor for tensor " + key);
                result[key] = td;
            }
            if (peek() == ',') ++p;
        }
        expect('}');
        return result;
    }
};

} // namespace detail

// =============================================================================
// SafeTensorsWriter
// =============================================================================
class SafeTensorsWriter {
public:
    struct PendingTensor {
        std::string            name;
        STDtype                dtype;
        std::vector<uint32_t>  shape;
        const void*            data;   // BF16 or F32 data in the requested dtype
    };

    void add_tensor(const std::string& name,
                    STDtype dtype,
                    std::vector<uint32_t> shape,
                    const void* data) {
        pending_.push_back({name, dtype, std::move(shape), data});
    }

    // Add F32 tensor, auto-convert to BF16 before writing
    void add_tensor_f32_as_bf16(const std::string& name,
                                 std::vector<uint32_t> shape,
                                 const float* data,
                                 std::vector<uint16_t>& scratch) {
        size_t n = 1;
        for (auto d : shape) n *= d;
        scratch.resize(n);
        f32_to_bf16_array(data, scratch.data(), n);
        add_tensor(name, STDtype::BF16, shape, scratch.data());
    }

    void finalize(const std::string& path) {
        // Build header JSON
        uint64_t offset = 0;
        std::string header = "{";
        bool first = true;
        for (const auto& t : pending_) {
            size_t nb = 1;
            for (auto d : t.shape) nb *= d;
            nb *= dtype_bytes(t.dtype);

            if (!first) header += ",";
            first = false;
            header += detail::json_string(t.name) + ":{";
            header += "\"dtype\":\"" + dtype_str(t.dtype) + "\",";
            header += "\"shape\":" + detail::shape_to_json(t.shape) + ",";
            header += "\"data_offsets\":[" + std::to_string(offset) + ","
                      + std::to_string(offset + nb) + "]";
            header += "}";
            offset += nb;
        }
        header += "}";

        // Pad header to 64-byte alignment
        while ((8 + header.size()) % 64 != 0) header += ' ';

        // Write to a sibling temp file and rename into place. A checkpoint here
        // is ~983 MB of weights or ~3.9 GB of optimizer moments, written a few
        // thousand times over the run; truncating the live path first means any
        // interruption inside that multi-second window destroys the only copy.
        // rename() is atomic on POSIX, so readers see either the old file or
        // the complete new one.
        const std::string tmp_path = path + ".tmp";
        {
            std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
            if (!f) throw std::runtime_error("Cannot open for writing: " + tmp_path);

            uint64_t hlen = header.size();
            f.write(reinterpret_cast<const char*>(&hlen), 8);
            f.write(header.data(), hlen);

            for (const auto& t : pending_) {
                size_t nb = 1;
                for (auto d : t.shape) nb *= d;
                nb *= dtype_bytes(t.dtype);
                f.write(reinterpret_cast<const char*>(t.data), nb);
            }
            f.flush();
            if (!f) throw std::runtime_error("Write failed (disk full?): " + tmp_path);
        }
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            throw std::runtime_error("Cannot commit checkpoint: " + path);
        }
    }

private:
    std::vector<PendingTensor> pending_;
};

// =============================================================================
// SafeTensorsLoader
// =============================================================================
class SafeTensorsLoader {
public:
    explicit SafeTensorsLoader(const std::string& path) {
        f_.open(path, std::ios::binary);
        if (!f_) throw std::runtime_error("Cannot open: " + path);

        f_.seekg(0, std::ios::end);
        std::streamoff fsz = f_.tellg();
        if (fsz < 8) throw std::runtime_error("File too small for safetensors: " + path);
        file_size_ = static_cast<uint64_t>(fsz);
        f_.seekg(0, std::ios::beg);

        uint64_t hlen = 0;
        f_.read(reinterpret_cast<char*>(&hlen), 8);
        if (!f_ || hlen == 0 || hlen > 100ULL * 1024 * 1024 || hlen > file_size_ - 8ULL)
            throw std::runtime_error("Invalid safetensors header length in " + path);

        std::string header_json(hlen, '\0');
        f_.read(header_json.data(), static_cast<std::streamsize>(hlen));
        if (!f_) throw std::runtime_error("Truncated header in " + path);

        data_base_offset_ = 8ULL + hlen;

        detail::MiniParser parser(header_json.data(), hlen);
        tensors_ = parser.parse_header();

        // Validate every tensor's byte span against its declared shape/dtype and actual file size
        const uint64_t payload_bytes = file_size_ - data_base_offset_;
        for (const auto& kv : tensors_) {
            const TensorDesc& td = kv.second;
            if (td.data_offset_end < td.data_offset_start) {
                throw std::runtime_error("SafeTensors: reversed data_offsets for " + td.name);
            }
            const uint64_t span = td.data_offset_end - td.data_offset_start;
            if (span != static_cast<uint64_t>(td.byte_size())) {
                throw std::runtime_error("SafeTensors: byte_size mismatch for " + td.name +
                                         " (offsets span " + std::to_string(span) +
                                         ", expected " + std::to_string(td.byte_size()) + ")");
            }
            if (td.data_offset_end > payload_bytes) {
                throw std::runtime_error("SafeTensors: truncated data for " + td.name +
                                         " (offset_end " + std::to_string(td.data_offset_end) +
                                         " > payload " + std::to_string(payload_bytes) + ")");
            }
        }
    }

    bool has_tensor(const std::string& name) const {
        return tensors_.count(name) > 0;
    }

    const TensorDesc& tensor(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end())
            throw std::runtime_error("Tensor not found: " + name);
        return it->second;
    }

    // Read tensor data into pre-allocated buffer.
    // Pass `expected_numel > 0` to enforce exact element-count validation before writing `dst`.
    void read_into_f32(const std::string& name, float* dst, size_t expected_numel = 0) {
        const TensorDesc& td = tensor(name);
        if (expected_numel > 0 && td.numel() != expected_numel) {
            throw std::runtime_error("read_into_f32: numel mismatch for " + name +
                                     " (file=" + std::to_string(td.numel()) +
                                     ", expected=" + std::to_string(expected_numel) + ")");
        }
        if (td.byte_size() == 0) return;
        uint64_t file_offset = data_base_offset_ + td.data_offset_start;
        f_.clear();
        f_.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);

        if (td.dtype == STDtype::F32) {
            f_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(td.byte_size()));
        } else if (td.dtype == STDtype::BF16) {
            std::vector<uint16_t> tmp(td.numel());
            f_.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(td.byte_size()));
            if (f_) bf16_to_f32_array(tmp.data(), dst, td.numel());
        } else if (td.dtype == STDtype::F16) {
            std::vector<uint16_t> tmp(td.numel());
            f_.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(td.byte_size()));
            if (f_) f16_to_f32_array(tmp.data(), dst, td.numel());
        } else {
            throw std::runtime_error("read_into_f32: unsupported dtype for " + name);
        }
        if (!f_) throw std::runtime_error("Read error for tensor: " + name);
    }

    // Read tensor into FP16 (__half) buffer. Converts from BF16/F32 if needed.
    void read_into_fp16(const std::string& name, void* dst, size_t expected_numel = 0) {
        const TensorDesc& td = tensor(name);
        if (expected_numel > 0 && td.numel() != expected_numel) {
            throw std::runtime_error("read_into_fp16: numel mismatch for " + name +
                                     " (file=" + std::to_string(td.numel()) +
                                     ", expected=" + std::to_string(expected_numel) + ")");
        }
        if (td.byte_size() == 0) return;
        uint64_t file_offset = data_base_offset_ + td.data_offset_start;
        f_.clear();
        f_.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);

        if (td.dtype == STDtype::F16) {
            f_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(td.byte_size()));
        } else if (td.dtype == STDtype::BF16) {
            std::vector<uint16_t> tmp(td.numel());
            f_.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(td.byte_size()));
            if (f_) {
                uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                for (size_t i = 0; i < td.numel(); i++) {
                    float v = bf16_to_f32(tmp[i]);
                    out[i] = f32_to_f16(v);
                }
            }
        } else if (td.dtype == STDtype::F32) {
            std::vector<float> tmp(td.numel());
            f_.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(td.byte_size()));
            if (f_) {
                uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                for (size_t i = 0; i < td.numel(); i++) {
                    out[i] = f32_to_f16(tmp[i]);
                }
            }
        } else {
            throw std::runtime_error("read_into_fp16: unsupported dtype for " + name);
        }
        if (!f_) throw std::runtime_error("Read error for tensor: " + name);
    }

    // Read tensor into BF16 (__nv_bfloat16) buffer. Converts from F16/F32 if needed.
    void read_into_bf16(const std::string& name, void* dst, size_t expected_numel = 0) {
        const TensorDesc& td = tensor(name);
        if (expected_numel > 0 && td.numel() != expected_numel) {
            throw std::runtime_error("read_into_bf16: numel mismatch for " + name +
                                     " (file=" + std::to_string(td.numel()) +
                                     ", expected=" + std::to_string(expected_numel) + ")");
        }
        if (td.byte_size() == 0) return;
        uint64_t file_offset = data_base_offset_ + td.data_offset_start;
        f_.clear();
        f_.seekg(static_cast<std::streamoff>(file_offset), std::ios::beg);

        if (td.dtype == STDtype::BF16) {
            f_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(td.byte_size()));
        } else if (td.dtype == STDtype::F16) {
            std::vector<uint16_t> tmp(td.numel());
            f_.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(td.byte_size()));
            if (f_) {
                uint16_t* out = reinterpret_cast<uint16_t*>(dst);
                for (size_t i = 0; i < td.numel(); i++) {
                    out[i] = f32_to_bf16(f16_to_f32(tmp[i]));
                }
            }
        } else if (td.dtype == STDtype::F32) {
            std::vector<float> tmp(td.numel());
            f_.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(td.byte_size()));
            if (f_) {
                f32_to_bf16_array(tmp.data(), reinterpret_cast<uint16_t*>(dst), td.numel());
            }
        } else {
            throw std::runtime_error("read_into_bf16: unsupported dtype for " + name);
        }
        if (!f_) throw std::runtime_error("Read error for tensor: " + name);
    }

    // Read tensor into active build precision (BF16 when USE_BF16, else FP16)
    void read_into_act(const std::string& name, void* dst, size_t expected_numel = 0) {
#ifdef USE_BF16
        read_into_bf16(name, dst, expected_numel);
#else
        read_into_fp16(name, dst, expected_numel);
#endif
    }

    // List all tensor names
    std::vector<std::string> tensor_names() const {
        std::vector<std::string> names;
        for (const auto& kv : tensors_) names.push_back(kv.first);
        return names;
    }

    // Get tensor shape as uint64_t vector
    std::vector<uint64_t> tensor_shape(const std::string& name) const {
        const TensorDesc& td = tensor(name);
        std::vector<uint64_t> s;
        for (auto d : td.shape) s.push_back(d);
        return s;
    }

    // Load tensor data as F32 vector
    std::vector<float> load_tensor_f32(const std::string& name) {
        const TensorDesc& td = tensor(name);
        std::vector<float> data(td.numel());
        read_into_f32(name, data.data());
        return data;
    }

    void print_info(std::ostream& os = std::cout) const {
        os << "SafeTensors: " << tensors_.size() << " tensors\n";
        size_t total = 0;
        for (const auto& kv : tensors_) {
            const auto& td = kv.second;
            os << "  " << td.name << "  dtype=" << dtype_str(td.dtype)
               << "  shape=[";
            for (size_t i = 0; i < td.shape.size(); ++i) {
                if (i) os << ",";
                os << td.shape[i];
            }
            os << "]  bytes=" << td.byte_size() << "\n";
            total += td.byte_size();
        }
        os << "  TOTAL: " << (total / 1024.0 / 1024.0) << " MB\n";
    }

private:
    std::ifstream f_;
    uint64_t      file_size_        = 0;
    uint64_t      data_base_offset_ = 0;
    std::map<std::string, TensorDesc> tensors_;
};
