#pragma once
// =============================================================================
// grad_ckpt_plan.h — Pure-C++ per-layer selective activation checkpoint planner
//
// Modes:
//   - off         : 0 layers checkpointed (full activation cache)
//   - on          : all L layers checkpointed (minimum VRAM)
//   - auto        : legacy default (off if S < 8192 and full cache <= 55% arena, else on)
//   - selective   : VRAM-budget-aware partial checkpointing; keeps as many layers
//                   un-checkpointed as safely fit in 80% of arena capacity,
//                   prioritizing Global Attention layers first (highest FLOPs
//                   saved per byte of VRAM!), then evenly-spaced SWA layers.
//                   Safely degrades to full `on` when headroom is tight.
//   - swa         : (alias `global_keep`) checkpoint only local SWA layers;
//                   keep all Global Attention layers cached.
//   - every2      : checkpoint alternating layers (l % 2 == 1 -> ~50% less recompute).
//
// Kept header-only without CUDA includes so host unit tests can verify every
// memory bound and mask edge case directly on CPU.
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

enum class GradCkptMode { Off, On, Auto, Selective, SwaOnly, Every2 };

inline const char* grad_ckpt_mode_name(GradCkptMode m) {
    switch (m) {
        case GradCkptMode::Off:       return "off";
        case GradCkptMode::On:        return "on";
        case GradCkptMode::Auto:      return "auto";
        case GradCkptMode::Selective: return "selective";
        case GradCkptMode::SwaOnly:   return "swa";
        case GradCkptMode::Every2:    return "every2";
    }
    return "auto";
}

inline bool parse_grad_ckpt_mode(const std::string& cm, GradCkptMode& out) {
    if (cm == "off")            { out = GradCkptMode::Off;       return true; }
    if (cm == "on")             { out = GradCkptMode::On;        return true; }
    if (cm == "auto")           { out = GradCkptMode::Auto;      return true; }
    if (cm == "selective")      { out = GradCkptMode::Selective; return true; }
    if (cm == "swa" || cm == "global_keep") { out = GradCkptMode::SwaOnly; return true; }
    if (cm == "every2")         { out = GradCkptMode::Every2;    return true; }
    return false;
}

struct GradCkptGeometry {
    int    B = 1;
    int    S = 2048;
    int    L = 26;
    int    D = 2048;
    int    HQ = 32;
    int    HKV = 8;
    int    DH = 64;
    int    FFN = 5632;
    int    V = 98304;
    int    ce_chunk_size = 2048;
    int    swa_window = 2048;
    int    global_attn_every = 4;
    bool   qk_norm = true;
    size_t act_bytes = 2;
    size_t arena_capacity = 0;

    bool is_global_layer(int l) const {
        if (swa_window <= 0 || global_attn_every <= 1) return true;
        return ((l + 1) % global_attn_every == 0) || (l + 1 == L);
    }
};

// Exact arena footprint of ONE un-checkpointed layer's activations (including
// bump-allocated pre-QK-norm Q/K buffers that live until arena.reset()), with
// a 10% alignment/fragmentation safety factor.
inline size_t estimate_cached_layer_arena_bytes(const GradCkptGeometry& g) {
    const size_t bs = (size_t)std::max(0, g.B) * (size_t)std::max(0, g.S);
    const size_t kv_dim = (size_t)std::max(0, g.HKV) * (size_t)std::max(0, g.DH);
    const size_t d_mult  = g.qk_norm ? 8ULL : 6ULL;
    const size_t kv_mult = g.qk_norm ? 4ULL : 3ULL;
    const size_t act_elems = d_mult * (size_t)g.D + kv_mult * kv_dim + 4ULL * (size_t)g.FFN;
    const size_t fp32_elems = g.qk_norm
        ? (2ULL * (size_t)g.HQ + (size_t)g.HKV + 2ULL)
        : ((size_t)g.HQ + 2ULL);
    const size_t raw = bs * (act_elems * g.act_bytes + fp32_elems * sizeof(float));
    return raw + (raw / 10ULL); // +10% alignment / bump-allocator safety margin
}

// Residual input tensor saved per checkpointed layer ([B, S, D] act_t).
inline size_t estimate_ckpt_input_bytes(const GradCkptGeometry& g) {
    const size_t bs = (size_t)std::max(0, g.B) * (size_t)std::max(0, g.S);
    return bs * (size_t)std::max(0, g.D) * g.act_bytes;
}

// Reusable per-layer backward scratch + residual/final-norm buffers across a micro-batch.
inline size_t estimate_bwd_scratch_bytes(const GradCkptGeometry& g) {
    const size_t bs = (size_t)std::max(0, g.B) * (size_t)std::max(0, g.S);
    const size_t kv_dim = (size_t)std::max(0, g.HKV) * (size_t)std::max(0, g.DH);
    const size_t act_elems = 3ULL * (size_t)g.FFN
                           + (g.qk_norm ? 6ULL : 5ULL) * (size_t)g.D
                           + (g.qk_norm ? 3ULL : 2ULL) * kv_dim;
    const size_t d_buf_bytes = bs * (size_t)std::max(0, g.HQ) * sizeof(float); // FlashAttn bwd d_D
    return bs * act_elems * g.act_bytes + d_buf_bytes;
}

// Chunked LM-head logits + d_logits + dx_final + 5 int32 input buffers.
inline size_t estimate_ce_stage_bytes(const GradCkptGeometry& g) {
    const size_t bs = (size_t)std::max(0, g.B) * (size_t)std::max(0, g.S);
    const size_t ce_chunk = (g.ce_chunk_size > 0)
        ? std::min<size_t>(bs, (size_t)g.ce_chunk_size)
        : bs;
    return 2ULL * ce_chunk * (size_t)std::max(0, g.V) * g.act_bytes
         + bs * (size_t)std::max(0, g.D) * g.act_bytes
         + bs * 5ULL * sizeof(int);
}

inline int count_ckpt_layers(const std::vector<uint8_t>& mask) {
    int n = 0;
    for (uint8_t v : mask) if (v != 0) n++;
    return n;
}

// Build per-layer checkpoint mask of length `g.L`:
//   mask[l] == 1 -> checkpoint layer l (save only input residual, recompute in bwd)
//   mask[l] == 0 -> keep layer l activations cached (zero recompute in bwd)
inline std::vector<uint8_t> build_grad_ckpt_mask(GradCkptMode mode, const GradCkptGeometry& g) {
    const int L = std::max(0, g.L);
    if (L == 0) return {};

    if (mode == GradCkptMode::Off) {
        return std::vector<uint8_t>((size_t)L, 0);
    }
    if (mode == GradCkptMode::On) {
        return std::vector<uint8_t>((size_t)L, 1);
    }
    if (mode == GradCkptMode::Auto) {
        // Exact legacy behavior preserved for existing 1B training scripts
        if (g.S >= 8192) return std::vector<uint8_t>((size_t)L, 1);
        const size_t kv = (size_t)g.HKV * (size_t)g.DH;
        const size_t per_tok_layer = (size_t)12 * (size_t)g.D + 6 * kv + 8 * (size_t)g.FFN
                                   + 8 * (size_t)g.HQ + 4 * (size_t)g.HKV + 8;
        const size_t est_act_bytes = (size_t)g.B * (size_t)g.S * (size_t)L * per_tok_layer;
        const bool ckpt_all = (g.arena_capacity > 0 &&
                               est_act_bytes > (g.arena_capacity * 55ULL) / 100ULL);
        return std::vector<uint8_t>((size_t)L, ckpt_all ? 1 : 0);
    }
    if (mode == GradCkptMode::SwaOnly) {
        std::vector<uint8_t> mask((size_t)L, 1);
        for (int l = 0; l < L; l++) {
            if (g.is_global_layer(l)) mask[(size_t)l] = 0;
        }
        return mask;
    }
    if (mode == GradCkptMode::Every2) {
        std::vector<uint8_t> mask((size_t)L, 0);
        for (int l = 0; l < L; l++) {
            mask[(size_t)l] = (uint8_t)(l & 1);
        }
        return mask;
    }

    // GradCkptMode::Selective — budget-aware auto-K within 80% of arena capacity
    if (g.arena_capacity == 0) {
        return std::vector<uint8_t>((size_t)L, 1);
    }

    const size_t budget         = (g.arena_capacity * 80ULL) / 100ULL;
    const size_t safety_margin  = 512ULL << 20; // 512 MiB cuBLAS/FlashAttn/arena headroom
    const size_t one_cached     = estimate_cached_layer_arena_bytes(g);
    const size_t one_input      = estimate_ckpt_input_bytes(g);
    const size_t bwd_scratch    = estimate_bwd_scratch_bytes(g);
    const size_t ce_bytes       = estimate_ce_stage_bytes(g);

    // Fast check: can ALL L layers fit un-checkpointed (zero recompute buffer needed)?
    const size_t full_needed = (size_t)L * one_cached + bwd_scratch + ce_bytes + safety_margin;
    if (full_needed <= budget) {
        return std::vector<uint8_t>((size_t)L, 0);
    }

    // Otherwise at least 1 layer is checkpointed, so backward needs 1 transient recompute layer
    const size_t base_all_ckpt = (size_t)L * one_input
                               + bwd_scratch
                               + std::max(one_cached, ce_bytes)
                               + safety_margin;
    if (base_all_ckpt >= budget || one_cached <= one_input) {
        return std::vector<uint8_t>((size_t)L, 1);
    }

    const size_t net_per_cached = one_cached - one_input;
    const int max_cached = (int)std::min<size_t>((size_t)(L - 1),
                                                 (budget - base_all_ckpt) / net_per_cached);
    if (max_cached <= 0) {
        return std::vector<uint8_t>((size_t)L, 1);
    }

    // Priority 1: keep Global Attention layers un-checkpointed first (highest FLOPs saved / byte)
    std::vector<uint8_t> mask((size_t)L, 1);
    std::vector<int> global_layers, swa_layers;
    global_layers.reserve((size_t)L);
    swa_layers.reserve((size_t)L);
    for (int l = 0; l < L; l++) {
        if (g.is_global_layer(l)) global_layers.push_back(l);
        else                      swa_layers.push_back(l);
    }

    int rem = max_cached;
    if (rem >= (int)global_layers.size()) {
        for (int l : global_layers) mask[(size_t)l] = 0;
        rem -= (int)global_layers.size();
    } else if (!global_layers.empty()) {
        // Spread across global layers evenly
        const int ng = (int)global_layers.size();
        for (int i = 0; i < rem; i++) {
            int idx = (i * ng) / rem;
            mask[(size_t)global_layers[(size_t)idx]] = 0;
        }
        rem = 0;
    }

    // Priority 2: fill remaining budget with evenly-spaced SWA layers
    if (rem > 0 && !swa_layers.empty()) {
        const int ns = (int)swa_layers.size();
        const int take = std::min(rem, ns);
        for (int i = 0; i < take; i++) {
            int idx = (i * ns) / take;
            mask[(size_t)swa_layers[(size_t)idx]] = 0;
        }
    }

    return mask;
}
