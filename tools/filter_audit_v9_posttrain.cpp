// =============================================================================
// filter_audit_v9_posttrain.cpp — Exact C++ BPEEncoder (bpe_v10.bin / vocab_10)
// filter & auditor mirroring train_cuda_unified.cu's load_sft_data,
// load_dpo_data, and load_rl_data byte-for-byte.
// =============================================================================
#include "../bpe/bpe_tokenizer.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

static void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back((char)(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

static bool parse_hex4(const std::string& s, size_t pos, uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        char c = s[pos + i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(10 + c - 'A');
        else return false;
    }
    out = v;
    return true;
}

static bool parse_json_str(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(s, pos, cp)) return false;
                    pos += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= s.size() &&
                        s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(s, pos + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    append_utf8_cp(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static void skip_json_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n'))
        ++pos;
}

static bool skip_json_value(const std::string& s, size_t& pos) {
    skip_json_ws(s, pos);
    if (pos >= s.size()) return false;
    char c = s[pos];
    if (c == '"') { std::string tmp; return parse_json_str(s, pos, tmp); }
    if (c == '{' || c == '[') {
        char close_c = (c == '{') ? '}' : ']';
        int depth = 0;
        bool in_str = false;
        while (pos < s.size()) {
            char ch = s[pos++];
            if (in_str) {
                if (ch == '\\' && pos < s.size()) { ++pos; continue; }
                if (ch == '"') in_str = false;
            } else {
                if (ch == '"') in_str = true;
                else if (ch == c) ++depth;
                else if (ch == close_c) { if (--depth == 0) return true; }
            }
        }
        return false;
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') ++pos;
    return true;
}

static std::unordered_map<std::string, std::string>
parse_json_top_level_strings(const std::string& line) {
    std::unordered_map<std::string, std::string> kv;
    size_t pos = 0;
    skip_json_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return kv;
    ++pos;
    while (pos < line.size()) {
        skip_json_ws(line, pos);
        if (pos >= line.size() || line[pos] == '}') break;
        if (line[pos] == ',') { ++pos; continue; }
        std::string key;
        if (!parse_json_str(line, pos, key)) break;
        skip_json_ws(line, pos);
        if (pos >= line.size() || line[pos] != ':') break;
        ++pos;
        skip_json_ws(line, pos);
        if (pos < line.size() && line[pos] == '"') {
            std::string val;
            if (!parse_json_str(line, pos, val)) break;
            kv[std::move(key)] = std::move(val);
        } else {
            if (!skip_json_value(line, pos)) break;
        }
    }
    return kv;
}

static std::string get_kv(const std::unordered_map<std::string, std::string>& kv, const char* k) {
    auto it = kv.find(k);
    return (it == kv.end()) ? std::string() : it->second;
}

static bool ends_with_end_token_trimmed(const std::string& text) {
    size_t n = text.size();
    while (n > 0 && (text[n - 1] == ' ' || text[n - 1] == '\t' ||
                     text[n - 1] == '\n' || text[n - 1] == '\r')) --n;
    const std::string_view end_tok = SpecialTokens::END;
    return n >= end_tok.size() &&
           std::string_view(text.data(), n).substr(n - end_tok.size()) == end_tok;
}

static size_t count_assistant_mask(const std::vector<TokenID>& tokens,
                                   TokenID tok_sys, TokenID tok_usr,
                                   TokenID tok_ast, TokenID tok_end,
                                   bool& any_end) {
    bool in_assistant = false;
    size_t masked = 0;
    any_end = false;
    for (size_t i = 0; i < tokens.size(); i++) {
        TokenID t = tokens[i];
        if (t == tok_ast) {
            in_assistant = true;
            masked++;
        } else if (t == tok_end) {
            in_assistant = false;
            any_end = true;
        } else if (t == tok_usr || t == tok_sys) {
            in_assistant = false;
        } else if (in_assistant) {
            masked++;
        }
    }
    return masked;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <bpe_v10.bin|vocab_dir> <sft|dpo|rl> <jsonl_path> [max_seq]\n", argv[0]);
        return 1;
    }
    std::string bpe_path = argv[1];
    std::string mode     = argv[2];
    std::string path     = argv[3];
    if (mode != "sft" && mode != "dpo" && mode != "rl") {
        fprintf(stderr, "[ERR] invalid mode '%s' (must be one of: sft, dpo, rl)\n", mode.c_str());
        return 1;
    }
    int max_seq = (argc >= 5) ? std::stoi(argv[4]) : (mode == "rl" ? 360 : 1000);
    if (max_seq <= 1) {
        fprintf(stderr, "[ERR] max_seq must be > 1 (got %d)\n", max_seq);
        return 1;
    }

    BPEEncoder tok;
    std::error_code ec;
    if (fs::is_directory(bpe_path, ec)) {
        tok.load_vocab(bpe_path);
    } else if (!tok.load(bpe_path)) {
        fprintf(stderr, "[ERR] Cannot load %s\n", bpe_path.c_str());
        return 1;
    }

    const TokenID tok_sys = tok.special_id(SpecialTokens::SYSTEM);
    const TokenID tok_usr = tok.special_id(SpecialTokens::USER);
    const TokenID tok_ast = tok.special_id(SpecialTokens::ASSISTANT);
    const TokenID tok_end = tok.special_id(SpecialTokens::END);
    if (tok_ast == UINT32_MAX || tok_end == UINT32_MAX) {
        fprintf(stderr, "[ERR] Tokenizer missing required special tokens (<|assistant|>/<|end|>)\n");
        return 1;
    }

    std::ifstream in(path);
    if (!in.is_open()) {
        fprintf(stderr, "[ERR] Cannot open input file: %s\n", path.c_str());
        return 1;
    }
    std::string tmp_path = path + ".filtered_tmp";
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        fprintf(stderr, "[ERR] Cannot open temp output file: %s\n", tmp_path.c_str());
        return 1;
    }

    std::string line;
    size_t kept = 0, dropped_len = 0, dropped_mask = 0;
    uint64_t total_toks = 0, total_masked = 0;
    int max_seen = 0;

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto kv = parse_json_top_level_strings(line);
        if (mode == "sft") {
            std::string text = get_kv(kv, "text");
            if (text.empty()) { dropped_mask++; continue; }
            bool has_end = ends_with_end_token_trimmed(text);
            auto ids = tok.encode(text, true, !has_end);
            if ((int)ids.size() > max_seq) { dropped_len++; continue; }
            bool any_end = false;
            size_t m = count_assistant_mask(ids, tok_sys, tok_usr, tok_ast, tok_end, any_end);
            if (m == 0 || !any_end) { dropped_mask++; continue; }
            out << line << "\n";
            kept++;
            total_toks += ids.size();
            total_masked += m;
            if ((int)ids.size() > max_seen) max_seen = (int)ids.size();
        } else if (mode == "dpo") {
            std::string sys_t = get_kv(kv, "system");
            std::string prm_t = get_kv(kv, "prompt");
            std::string cho_t = get_kv(kv, "chosen");
            std::string rej_t = get_kv(kv, "rejected");
            if (prm_t.empty() || cho_t.empty() || rej_t.empty()) { dropped_mask++; continue; }
            if (cho_t == rej_t) { dropped_mask++; continue; }
            std::string pfx = "<|system|>" + sys_t + "<|user|>" + prm_t + "<|assistant|>";
            auto c_ids = tok.encode(pfx + cho_t + "<|end|>", true, false);
            auto r_ids = tok.encode(pfx + rej_t + "<|end|>", true, false);
            if ((int)c_ids.size() > max_seq || (int)r_ids.size() > max_seq) { dropped_len++; continue; }
            bool ce = false, re = false;
            size_t cm = count_assistant_mask(c_ids, tok_sys, tok_usr, tok_ast, tok_end, ce);
            size_t rm = count_assistant_mask(r_ids, tok_sys, tok_usr, tok_ast, tok_end, re);
            if (cm == 0 || rm == 0) { dropped_mask++; continue; }
            out << line << "\n";
            kept++;
            total_toks += c_ids.size() + r_ids.size();
            total_masked += cm + rm;
            int mx = std::max((int)c_ids.size(), (int)r_ids.size());
            if (mx > max_seen) max_seen = mx;
        } else if (mode == "rl") {
            std::string prm_t = get_kv(kv, "prompt");
            std::string exp_t = get_kv(kv, "expected_output");
            std::string tst_t = get_kv(kv, "tests");
            std::string sys_t = get_kv(kv, "system");
            if (prm_t.empty() || (exp_t.empty() && tst_t.empty())) { dropped_mask++; continue; }
            if (sys_t.empty()) sys_t = "You are a coding assistant.";
            std::string pfx = "<|system|>" + sys_t + "<|user|>" + prm_t + "<|assistant|>";
            auto ids = tok.encode(pfx, true, false);
            if ((int)ids.size() > max_seq) { dropped_len++; continue; }
            out << line << "\n";
            kept++;
            total_toks += ids.size();
            if ((int)ids.size() > max_seen) max_seen = (int)ids.size();
        }
    }
    in.close();
    out.flush();
    bool write_ok = out.good();
    out.close();

    if (!write_ok) {
        fprintf(stderr, "[ERR] Write error while writing %s — original file left untouched!\n", tmp_path.c_str());
        fs::remove(tmp_path, ec);
        return 1;
    }
    if (kept == 0) {
        fprintf(stderr, "[ERR] 0 rows kept (dropped_len=%zu dropped_bad=%zu) — refusing to wipe %s!\n",
                dropped_len, dropped_mask, path.c_str());
        fs::remove(tmp_path, ec);
        return 1;
    }

    fs::rename(tmp_path, path, ec);
    if (ec) {
        // On Windows, fs::rename may fail if destination exists; remove & retry safely.
        std::error_code ec2;
        fs::remove(path, ec2);
        ec.clear();
        fs::rename(tmp_path, path, ec);
        if (ec) {
            fprintf(stderr, "[ERR] Failed to replace %s with %s: %s\n",
                    path.c_str(), tmp_path.c_str(), ec.message().c_str());
            return 1;
        }
    }

    printf("[CPP-BPE-AUDIT %s] %s: kept=%zu | dropped_len=%zu | dropped_bad=%zu | max_tok=%d | total_tok=%.2fM | masked_tok=%.2fM\n",
           mode.c_str(), path.c_str(), kept, dropped_len, dropped_mask, max_seen,
           total_toks / 1e6, total_masked / 1e6);
    return 0;
}
