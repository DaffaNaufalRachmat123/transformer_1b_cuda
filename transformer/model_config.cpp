#include "model_config.h"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// =============================================================================
// Minimal JSON writer/parser — no external dependencies.
// Token-based parser handles both pretty-printed and minified single-line JSON.
// =============================================================================

// ---------------------------------------------------------------------------
// Writer: builds a pretty-printed JSON object string
// ---------------------------------------------------------------------------
struct JsonWriter {
    std::ostringstream buf;
    bool first = true;

    void begin() { buf << "{\n"; }
    void end()   { buf << "\n}\n"; }

    void sep() {
        if (!first) buf << ",\n";
        first = false;
        buf << "  ";
    }

    static std::string escape_str(const std::string& v) {
        std::string out;
        out.reserve(v.size() + 4);
        for (char c : v) {
            if (c == '"')       out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else                out += c;
        }
        return out;
    }

    void write(const std::string& key, uint32_t v) {
        sep(); buf << "\"" << escape_str(key) << "\": " << v;
    }
    void write(const std::string& key, float v) {
        sep();
        buf << "\"" << escape_str(key) << "\": ";
        // Write full precision so round-trip is lossless
        std::ostringstream tmp;
        tmp << std::setprecision(9) << v;
        buf << tmp.str();
    }
    void write(const std::string& key, bool v) {
        sep(); buf << "\"" << escape_str(key) << "\": " << (v ? "true" : "false");
    }
    void write(const std::string& key, const std::string& v) {
        sep(); buf << "\"" << escape_str(key) << "\": \"" << escape_str(v) << "\"";
    }
    void write_array(const std::string& key, const std::vector<std::string>& vals) {
        sep(); buf << "\"" << escape_str(key) << "\": [";
        for (size_t i = 0; i < vals.size(); ++i) {
            if (i) buf << ", ";
            buf << "\"" << escape_str(vals[i]) << "\"";
        }
        buf << "]";
    }

    std::string str() const { return buf.str(); }
};

// ---------------------------------------------------------------------------
// Token-based JSON object reader: handles minified & multi-line JSON cleanly,
// parses string arrays, rejects negative values on unsigned fields, and throws
// descriptive errors instead of silently swallowing invalid values.
// ---------------------------------------------------------------------------
struct JsonReader {
    std::unordered_map<std::string, std::string>              kv;
    std::unordered_map<std::string, std::vector<std::string>> arrays;

    const char* p   = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    char peek() { skip_ws(); return (p < end) ? *p : '\0'; }
    void expect(char c) {
        skip_ws();
        if (p >= end || *p != c) {
            std::string got = (p < end) ? std::string(1, *p) : std::string("EOF");
            throw std::runtime_error(std::string("Config JSON: expected '") + c + "' got '" + got + "'");
        }
        ++p;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) throw std::runtime_error("Config JSON: unterminated string escape");
                switch (*p) {
                    case '"':  out += '"';  break;
                    case '\\': out += '\\'; break;
                    case '/':  out += '/';  break;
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

    void skip_nested(int depth = 0) {
        if (depth > 32) throw std::runtime_error("Config JSON: nesting too deep");
        char c = peek();
        if (c == '"') { (void)parse_string(); return; }
        if (c == '{') {
            ++p;
            if (peek() == '}') { ++p; return; }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_nested(depth + 1);
                if (peek() == ',') { ++p; continue; }
                break;
            }
            expect('}');
            return;
        }
        if (c == '[') {
            ++p;
            if (peek() == ']') { ++p; return; }
            while (true) {
                skip_nested(depth + 1);
                if (peek() == ',') { ++p; continue; }
                break;
            }
            expect(']');
            return;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
    }

    std::string parse_scalar_token() {
        skip_ws();
        const char* start = p;
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
        if (p == start) throw std::runtime_error("Config JSON: empty value token");
        return std::string(start, p);
    }

    void parse(std::istream& in) {
        std::ostringstream ss;
        ss << in.rdbuf();
        std::string content = ss.str();
        p   = content.data();
        end = content.data() + content.size();

        // Strip optional UTF-8 BOM
        if (content.size() >= 3 &&
            (unsigned char)p[0] == 0xEF && (unsigned char)p[1] == 0xBB && (unsigned char)p[2] == 0xBF) {
            p += 3;
        }

        expect('{');
        while (peek() != '}') {
            if (p >= end) throw std::runtime_error("Config JSON: unterminated root object");
            std::string key = parse_string();
            expect(':');
            char c = peek();
            if (c == '"') {
                kv[key] = parse_string();
            } else if (c == '[') {
                ++p;
                std::vector<std::string> items;
                bool all_strings = true;
                if (peek() != ']') {
                    while (true) {
                        char ic = peek();
                        if (ic == '"') {
                            items.push_back(parse_string());
                        } else {
                            all_strings = false;
                            skip_nested();
                        }
                        if (peek() == ',') { ++p; continue; }
                        break;
                    }
                }
                expect(']');
                if (all_strings) arrays[key] = std::move(items);
            } else if (c == '{') {
                skip_nested();
            } else {
                kv[key] = parse_scalar_token();
            }
            if (peek() == ',') ++p;
        }
        expect('}');
    }

    // Typed accessors with strict validation (rejects negative numbers on unsigned fields)
    uint32_t get_u32(const std::string& k, uint32_t def) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        const std::string& s = it->second;
        if (s.empty() || s[0] == '-') {
            throw std::runtime_error("Config JSON: invalid unsigned integer for '" + k + "': " + s);
        }
        size_t pos = 0;
        unsigned long long v = 0;
        try {
            v = std::stoull(s, &pos, 10);
        } catch (const std::exception&) {
            throw std::runtime_error("Config JSON: invalid unsigned integer for '" + k + "': " + s);
        }
        if (pos != s.size() || v > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Config JSON: out-of-range uint32 for '" + k + "': " + s);
        }
        return static_cast<uint32_t>(v);
    }

    float get_float(const std::string& k, float def) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        const std::string& s = it->second;
        size_t pos = 0;
        float v = 0.0f;
        try {
            v = std::stof(s, &pos);
        } catch (const std::exception&) {
            throw std::runtime_error("Config JSON: invalid float for '" + k + "': " + s);
        }
        if (pos != s.size() || !std::isfinite(v)) {
            throw std::runtime_error("Config JSON: invalid float for '" + k + "': " + s);
        }
        return v;
    }

    bool get_bool(const std::string& k, bool def) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        std::string low;
        low.reserve(it->second.size());
        for (char c : it->second) low += (char)std::tolower((unsigned char)c);
        if (low == "true"  || low == "1") return true;
        if (low == "false" || low == "0") return false;
        throw std::runtime_error("Config JSON: invalid boolean for '" + k + "': " + it->second);
    }

    std::vector<std::string> get_string_array(const std::string& k,
                                              const std::vector<std::string>& def) const {
        auto it = arrays.find(k);
        if (it == arrays.end()) return def;
        return it->second;
    }
};

// =============================================================================
// ModelConfig implementations
// =============================================================================

void ModelConfig::print() const {
    std::cout << "\n=== Model Config ===\n";
    std::cout << std::left << std::setw(20) << "vocab_size"   << vocab_size   << "\n";
    std::cout << std::left << std::setw(20) << "d_model"      << d_model      << "\n";
    std::cout << std::left << std::setw(20) << "n_layers"     << n_layers     << "\n";
    std::cout << std::left << std::setw(20) << "n_q_heads"    << n_q_heads    << "\n";
    std::cout << std::left << std::setw(20) << "n_kv_heads"   << n_kv_heads   << "\n";
    std::cout << std::left << std::setw(20) << "d_head"       << d_head       << "\n";
    std::cout << std::left << std::setw(20) << "ffn_dim"      << ffn_dim      << "\n";
    std::cout << std::left << std::setw(20) << "max_seq_len"  << max_seq_len  << "\n";
    std::cout << std::left << std::setw(20) << "rope_theta_global" << rope_theta_global << "\n";
    std::cout << std::left << std::setw(20) << "rope_theta_local"  << rope_theta_local  << "\n";
    std::cout << std::left << std::setw(20) << "swa_window"        << swa_window        << "\n";
    std::cout << std::left << std::setw(20) << "global_attn_every" << global_attn_every << "\n";
    std::cout << std::left << std::setw(20) << "qk_norm"      << (qk_norm ? "true" : "false") << "\n";
    std::cout << std::left << std::setw(20) << "weight_tying" << (weight_tying ? "true" : "false") << "\n";

    uint64_t params = param_count();
    double params_m = params / 1e6;
    double int4_mb  = params * 0.5 / (1024.0 * 1024.0);

    std::cout << "\n--- Parameter Estimate ---\n";
    std::cout << std::left << std::setw(20) << "total_params"
              << std::fixed << std::setprecision(1) << params_m << "M\n";
    std::cout << std::left << std::setw(20) << "INT4_size_MB"
              << std::fixed << std::setprecision(1) << int4_mb << " MB\n";
    std::cout << "=========================================\n\n";
}

void ModelConfig::save(const std::string& path) const {
    JsonWriter j;
    j.begin();
    j.write("vocab_size",   vocab_size);
    j.write("d_model",      d_model);
    j.write("n_layers",     n_layers);
    j.write("n_q_heads",    n_q_heads);
    j.write("n_kv_heads",   n_kv_heads);
    j.write("d_head",       d_head);
    j.write("ffn_dim",      ffn_dim);
    j.write("max_seq_len",       max_seq_len);
    j.write("rope_theta",        rope_theta_global);
    j.write("rope_theta_global", rope_theta_global);
    j.write("rope_theta_local",  rope_theta_local);
    j.write("swa_window",        swa_window);
    j.write("global_attn_every", global_attn_every);
    j.write("rope_scale",        rope_scale);
    j.write("qk_norm",           qk_norm);
    j.write("weight_decay",      weight_decay);
    j.write("grad_clip",         grad_clip);
    j.write("weight_tying",      weight_tying);
    j.write("pad_token_id",      pad_token_id);
    j.write("eos_token_id",      eos_token_id);
    j.write("bos_token_id",      bos_token_id);
    std::string arch_tag = std::to_string(param_count() / 1000000) + "m_gqa";
    if (swa_window > 0 && global_attn_every > 1)
        arch_tag += "_swa" + std::to_string(global_attn_every - 1) + "1_dualrope";
    else
        arch_tag += "_rope";
    arch_tag += "_swiglu";
    if (qk_norm) arch_tag += "_qknorm";
    if (!languages.empty()) arch_tag += "_" + std::to_string(languages.size()) + "lang";
    j.write("architecture", arch_tag);
    j.write_array("languages", languages);
    j.end();

    std::ofstream f(path);
    if (!f.is_open())
        throw std::runtime_error("Cannot write config: " + path);
    f << j.str();
    std::cout << "[Config] Saved: " << path << "\n";
}

ModelConfig ModelConfig::load(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open())
        throw std::runtime_error("Cannot open config: " + path);

    JsonReader r;
    r.parse(f);

    // Missing keys fall back to the struct defaults in model_config.h rather
    // than to literals here, except legacy-unsafe toggles (`swa_window`,
    // `global_attn_every`, `qk_norm`) which default OFF when absent from JSON
    // so older checkpoints without those keys load cleanly.
    ModelConfig cfg;
    cfg.vocab_size   = r.get_u32  ("vocab_size",   cfg.vocab_size);
    cfg.d_model      = r.get_u32  ("d_model",      cfg.d_model);
    cfg.n_layers     = r.get_u32  ("n_layers",     cfg.n_layers);
    cfg.n_q_heads    = r.get_u32  ("n_q_heads",    cfg.n_q_heads);
    cfg.n_kv_heads   = r.get_u32  ("n_kv_heads",   cfg.n_kv_heads);
    cfg.d_head       = r.get_u32  ("d_head",       cfg.d_head);
    cfg.ffn_dim      = r.get_u32  ("ffn_dim",      cfg.ffn_dim);
    cfg.max_seq_len  = r.get_u32  ("max_seq_len",  cfg.max_seq_len);
    cfg.rope_theta   = r.get_float("rope_theta",   cfg.rope_theta);
    // Backward-compatible defaults for older JSON configs lacking SWA / dual-RoPE keys:
    // if omitted from JSON, treat as full causal attention using single `rope_theta`.
    cfg.rope_theta_global = r.get_float("rope_theta_global", cfg.rope_theta);
    cfg.rope_theta        = cfg.rope_theta_global;
    cfg.rope_theta_local  = r.get_float("rope_theta_local",  cfg.rope_theta_global);
    cfg.swa_window        = r.get_u32  ("swa_window",        0u);
    cfg.global_attn_every = r.get_u32  ("global_attn_every", 1u);
    cfg.rope_scale        = r.get_bool ("rope_scale",        false);
    cfg.qk_norm           = r.get_bool ("qk_norm",           false);
    cfg.weight_decay      = r.get_float("weight_decay",      cfg.weight_decay);
    cfg.grad_clip         = r.get_float("grad_clip",         cfg.grad_clip);
    cfg.weight_tying      = r.get_bool ("weight_tying",      cfg.weight_tying);
    cfg.pad_token_id      = r.get_u32  ("pad_token_id",      cfg.pad_token_id);
    cfg.eos_token_id      = r.get_u32  ("eos_token_id",      cfg.eos_token_id);
    cfg.bos_token_id      = r.get_u32  ("bos_token_id",      cfg.bos_token_id);
    cfg.languages         = r.get_string_array("languages",  cfg.languages);
    return cfg;
}

ModelConfig ModelConfig::default_1b() {
    return ModelConfig{}; // all Tier A 1.37B defaults already set in struct
}

ModelConfig ModelConfig::default_100m() {
    return default_1b(); // legacy alias
}
