#pragma once
// =============================================================================
// curriculum.h — Shared CPU curriculum schedule & projection utilities
// Used by both transformer/train_cuda.cu and CPU test suites.
// =============================================================================

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pretrain_dataset.h"

namespace curriculum {

inline std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// IEEE-754 bit-level finiteness check immune to -ffast-math / -ffinite-math-only
inline bool is_finite_double(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

// Parse human-readable token counts (e.g. 100B, 1.5B, 250M, 500K, 260000000000).
// Returns 0 on empty, non-positive, non-finite, overflowing, or malformed strings.
inline uint64_t parse_token_count(const std::string& raw) {
    if (raw.empty()) return 0;
    std::string s = raw;
    double mult = 1.0;
    bool has_suffix = false;
    char last = s.back();
    if (last == 'k' || last == 'K')      { mult = 1e3;  s.pop_back(); has_suffix = true; }
    else if (last == 'm' || last == 'M') { mult = 1e6;  s.pop_back(); has_suffix = true; }
    else if (last == 'b' || last == 'B') { mult = 1e9;  s.pop_back(); has_suffix = true; }
    else if (last == 't' || last == 'T') { mult = 1e12; s.pop_back(); has_suffix = true; }
    if (s.empty() || (!std::isdigit(static_cast<unsigned char>(s.front())) && s.front() != '.'))
        return 0;

    // Exact 64-bit integer path when there is no suffix and only ASCII digits
    if (!has_suffix) {
        bool all_digits = true;
        for (unsigned char c : s) {
            if (!std::isdigit(c)) { all_digits = false; break; }
        }
        if (all_digits) {
            char* end = nullptr;
            errno = 0;
            unsigned long long u = std::strtoull(s.c_str(), &end, 10);
            if (errno != 0 || !end || *end != '\0' || u == 0ULL) return 0;
            return static_cast<uint64_t>(u);
        }
    }

    char* end = nullptr;
    errno = 0;
    double val = std::strtod(s.c_str(), &end);
    if (errno != 0 || !end || *end != '\0' || !is_finite_double(val) || !(val > 0.0)) return 0;
    double scaled = val * mult;
    if (!is_finite_double(scaled) || !(scaled >= 1.0 && scaled < 18446744073709551616.0)) return 0;
    return static_cast<uint64_t>(scaled + 0.5);
}

inline bool parse_strict_positive_int(const std::string& s, int& out) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s.front()))) return false;
    char* end = nullptr;
    errno = 0;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0' || v <= 0 || v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_strict_positive_float(const std::string& s, float& out) {
    if (s.empty() || (!std::isdigit(static_cast<unsigned char>(s.front())) && s.front() != '.')) return false;
    char* end = nullptr;
    errno = 0;
    double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || !end || *end != '\0' || !is_finite_double(v) ||
        !(v > 0.0 && v <= static_cast<double>(std::numeric_limits<float>::max()))) return false;
    out = static_cast<float>(v);
    return true;
}

struct PhaseConfig {
    int seq_len;
    uint64_t tokens;
    float rope_theta_global = 0.0f; // 0 = keep current ROPE_THETA_GLOBAL
    std::string label;
};

inline std::vector<PhaseConfig> compute_phases(
    const std::string& curriculum_spec,
    uint64_t total_tokens,
    int base_seq,
    int max_seq_len,
    uint64_t switch_tokens = 9'000'000'000ULL,
    int switch_seq = 2048)
{
    if (max_seq_len <= 0) {
        throw std::invalid_argument("max_seq_len must be > 0");
    }
    if (!curriculum_spec.empty()) {
        std::vector<PhaseConfig> out;
        const std::string spec_lower = to_lower_ascii(curriculum_spec);
        if (spec_lower == "100b") {
            // Approved 100B Muon+WSD curriculum (quality equiv ~150B AdamW):
            //   72B@4K -> 10B@8K -> 6B@16K -> 4B@32K (theta->1M) -> 6B@4K anneal -> 2B@32K anneal
            out = {
                { 4096, 72'000'000'000ULL,  500000.0f, "base_4k"   },
                { 8192, 10'000'000'000ULL,  500000.0f, "mid_8k"    },
                {16384,  6'000'000'000ULL,  750000.0f, "long_16k"  },
                {32768,  4'000'000'000ULL, 1000000.0f, "long_32k"  },
                { 4096,  6'000'000'000ULL, 1000000.0f, "anneal_4k" },
                {32768,  2'000'000'000ULL, 1000000.0f, "anneal_32k"},
            };
        } else if (spec_lower == "180b_128k") {
            out = {
                {  4096, 120'000'000'000ULL,  500000.0f, "base_4k"   },
                {  8192,  20'000'000'000ULL,  500000.0f, "mid_8k"    },
                { 16384,  12'000'000'000ULL,  750000.0f, "long_16k"  },
                { 32768,  10'000'000'000ULL, 1000000.0f, "long_32k"  },
                { 65536,   9'000'000'000ULL, 2500000.0f, "long_64k"  },
                {131072,   9'000'000'000ULL, 5000000.0f, "long_128k" },
            };
        } else if (spec_lower == "220b_128k") {
            out = {
                {  4096, 130'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  22'000'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  14'000'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  12'000'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  10'000'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  12'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  12'000'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   8'000'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else if (spec_lower == "225b_128k") {
            out = {
                {  4096, 133'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  23'000'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  14'500'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  12'000'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  10'000'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  12'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  12'500'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   8'000'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else if (spec_lower == "235b_128k") {
            out = {
                {  4096, 139'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  24'000'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  15'000'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  13'000'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  10'500'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  12'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  13'000'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   8'500'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else if (spec_lower == "240b_128k") {
            out = {
                {  4096, 142'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  24'500'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  15'500'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  13'000'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  11'000'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  12'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  13'500'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   8'500'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else if (spec_lower == "260b_128k") {
            // Tier A 1.37B 6-language Plan v3.5 8-phase progressive curriculum (260B exact)
            out = {
                {  4096, 152'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  26'500'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  17'000'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  14'500'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  12'000'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  13'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  15'500'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   9'500'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else {
            // Parse comma-separated "seq:tokens[@theta]" entries strictly
            size_t start = 0;
            int idx = 0;
            while (start <= curriculum_spec.size()) {
                size_t comma = curriculum_spec.find(',', start);
                std::string tok = (comma == std::string::npos)
                                ? curriculum_spec.substr(start)
                                : curriculum_spec.substr(start, comma - start);
                if (tok.empty()) {
                    throw std::invalid_argument("Empty entry in --curriculum '" + curriculum_spec + "'");
                }
                size_t colon = tok.find(':');
                if (colon == std::string::npos) {
                    throw std::invalid_argument("Invalid --curriculum entry '" + tok + "' (expected seq:tokens[@theta])");
                }
                int seq_val = 0;
                if (!parse_strict_positive_int(tok.substr(0, colon), seq_val)) {
                    throw std::invalid_argument("Invalid seq_len in --curriculum entry '" + tok + "'");
                }
                std::string rest = tok.substr(colon + 1);
                float theta_val = 0.0f;
                size_t at_pos = rest.find('@');
                if (at_pos != std::string::npos) {
                    if (!parse_strict_positive_float(rest.substr(at_pos + 1), theta_val)) {
                        throw std::invalid_argument("Invalid @theta in --curriculum entry '" + tok + "'");
                    }
                    rest = rest.substr(0, at_pos);
                }
                uint64_t tok_val = parse_token_count(rest);
                if (tok_val == 0) {
                    throw std::invalid_argument("Invalid token count in --curriculum entry '" + tok + "'");
                }
                out.push_back({seq_val, tok_val, theta_val, "p" + std::to_string(++idx)});
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        }
        if (out.empty()) {
            throw std::invalid_argument("Empty --curriculum specification");
        }
        for (const auto& p : out) {
            if (p.seq_len <= 0 || p.seq_len > max_seq_len) {
                throw std::invalid_argument(
                    "Curriculum seq_len=" + std::to_string(p.seq_len) +
                    " exceeds max_seq_len=" + std::to_string(max_seq_len) + " in arch config");
            }
        }
        return out;
    }

    // Automatic long-context extension trigger (legacy fallback when --curriculum is not set)
    if (base_seq <= 0 || base_seq > max_seq_len) {
        throw std::invalid_argument("base_seq out of range [1, max_seq_len]");
    }
    if (total_tokens == 0) {
        throw std::invalid_argument("total_tokens must be > 0");
    }
    if (switch_seq > max_seq_len) switch_seq = max_seq_len;
    if (switch_tokens > 0 && total_tokens > switch_tokens && base_seq < switch_seq) {
        return {
            {base_seq, switch_tokens, 0.0f, "p1"},
            {switch_seq, total_tokens - switch_tokens, 0.0f, "p2"}
        };
    }
    return {{base_seq, total_tokens, 0.0f, "p1"}};
}

inline const PhaseConfig& get_phase_for_tokens(uint64_t processed, const std::vector<PhaseConfig>& phases) {
    if (phases.empty()) throw std::invalid_argument("empty schedule");
    uint64_t cum = 0;
    for (const auto& p : phases) {
        if (p.tokens > UINT64_MAX - cum) return p;
        cum += p.tokens;
        if (processed < cum) return p;
    }
    return phases.back();
}

inline uint64_t get_seq_len_for_tokens(uint64_t processed, const std::vector<PhaseConfig>& phases) {
    if (phases.empty()) return 256;
    return static_cast<uint64_t>(get_phase_for_tokens(processed, phases).seq_len);
}

inline size_t get_phase_idx_for_tokens(uint64_t processed, const std::vector<PhaseConfig>& phases) {
    if (phases.empty()) return 0;
    uint64_t cum = 0;
    for (size_t i = 0; i < phases.size(); i++) {
        if (phases[i].tokens > UINT64_MAX - cum) return i;
        cum += phases[i].tokens;
        if (processed < cum) return i;
    }
    return phases.size() - 1;
}

// Prove whether a restored previous-stage sampler snapshot represents an exact single-step
// boundary crossing from `last_update_phase` (before the step) into `current_phase` (after).
inline bool is_valid_boundary_crossing(
    uint32_t saved_stage,
    int current_phase,
    int last_update_phase,
    uint64_t prev_budget_progress,
    uint64_t cur_budget_progress,
    const std::vector<PhaseConfig>& phases)
{
    if (phases.empty() || current_phase < 0 || last_update_phase < 0) return false;
    if (static_cast<size_t>(current_phase) >= phases.size()) return false;
    if (static_cast<size_t>(current_phase) != static_cast<size_t>(saved_stage) + 1) return false;
    if (static_cast<uint32_t>(last_update_phase) != saved_stage) return false;
    if (!(prev_budget_progress < cur_budget_progress)) return false;
    return get_phase_idx_for_tokens(prev_budget_progress, phases) == static_cast<size_t>(last_update_phase) &&
           get_phase_idx_for_tokens(cur_budget_progress, phases) == static_cast<size_t>(current_phase);
}

inline std::vector<CurriculumStage> project_to_dataset_curriculum(
    const std::vector<PhaseConfig>& phases, int max_seq_len)
{
    if (phases.empty()) throw std::invalid_argument("empty schedule");
    std::vector<CurriculumStage> out;
    out.reserve(phases.size());
    for (const auto& p : phases) {
        if (p.seq_len <= 0 || p.seq_len > max_seq_len || p.tokens == 0) {
            throw std::invalid_argument("invalid schedule row");
        }
        out.push_back({static_cast<uint32_t>(p.seq_len), p.tokens, p.label});
    }
    return out;
}

// Compute effective microbatch size for phase `target_idx`: apply override/scaling
// ONLY when sequence length changes relative to the preceding row; inherit on repeat.
inline int batch_for_phase(const std::vector<PhaseConfig>& phases,
                           size_t target_idx,
                           int cli_batch_size,
                           int seq_switch_batch_override = 0)
{
    if (phases.empty()) throw std::invalid_argument("empty schedule");
    if (target_idx >= phases.size()) throw std::out_of_range("phase index out of range");
    const int cli_seq = phases.front().seq_len;
    if (cli_batch_size <= 0 || cli_seq <= 0)
        throw std::invalid_argument("invalid reference microbatch geometry");
    int cur_b = cli_batch_size;
    for (size_t k = 1; k <= target_idx; ++k) {
        if (phases[k].seq_len <= 0) throw std::invalid_argument("invalid schedule row seq_len");
        if (phases[k].seq_len != phases[k - 1].seq_len) {
            if (seq_switch_batch_override > 0) {
                cur_b = seq_switch_batch_override;
            } else {
                int64_t scaled = (static_cast<int64_t>(cli_batch_size) * static_cast<int64_t>(cli_seq))
                                 / static_cast<int64_t>(phases[k].seq_len);
                scaled = std::max<int64_t>(1, std::min<int64_t>(INT_MAX, scaled));
                cur_b = static_cast<int>(scaled);
            }
        }
    }
    return cur_b;
}

// Resolve effective running RoPE global theta for every phase row given the architecture's
// initial rope_theta_global (rows with rope_theta_global == 0 inherit the preceding phase's theta).
inline std::vector<float> resolve_effective_thetas(
    const std::vector<PhaseConfig>& phases, float initial_rope_theta_global)
{
    std::vector<float> out;
    out.reserve(phases.size());
    float cur = initial_rope_theta_global;
    for (const auto& p : phases) {
        if (p.rope_theta_global > 0.0f) cur = p.rope_theta_global;
        out.push_back(cur);
    }
    return out;
}

// Deterministic 64-bit FNV-1a digest of ordered (seq_len, tokens, effective_theta, label) rows
inline std::string schedule_digest(
    const std::vector<PhaseConfig>& phases, float initial_rope_theta_global = 0.0f)
{
    const auto thetas = (initial_rope_theta_global > 0.0f)
        ? resolve_effective_thetas(phases, initial_rope_theta_global)
        : std::vector<float>{};
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const std::string& s) {
        for (unsigned char c : s) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        h ^= 0xFFULL;
        h *= 1099511628211ULL;
    };
    for (size_t i = 0; i < phases.size(); ++i) {
        const auto& p = phases[i];
        const float eff_theta = (!thetas.empty()) ? thetas[i] : p.rope_theta_global;
        std::ostringstream os;
        os.imbue(std::locale::classic());
        os << p.seq_len << ":" << p.tokens << ":" << std::fixed << std::setprecision(1)
           << eff_theta << ":" << p.label;
        mix(os.str());
    }
    std::ostringstream hex;
    hex.imbue(std::locale::classic());
    hex << std::hex << std::setw(16) << std::setfill('0') << h;
    return hex.str();
}

} // namespace curriculum
